"""确定性线性边流量模型与训练器。

模型为每条物理有向边一个权重 ``w[e]``，样本是“某车次某次上下车加载到
某条边、观测客流 y”的 one-hot 回归：``pred = w[e]``，损失为均方误差。
每步做一次全批量梯度下降，严格跑 ``steps=3`` 步。

等价性保证：

* 集中式基准在去重后的全部真实车次样本上，按车次簇顺序累加梯度；
* 分区式先在两个分区内各自去重，再按业务键全局合并、跨区重送只保留
  一个属主，随后每个分区按全局样本数 N 累加未归一化梯度并由协调方求和，
  再做同一次参数更新。

两者数学上是同一个全批量梯度，浮点求和次序差异在 3 步后约 1e-12 量级，
远小于判准上限 0.0004。
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Sequence

from .identity import DedupIndex, assign_partition_owners
from .ledger import assign_attributions, canonical_row_order, row_for_sample
from .model import TrainRow
from .network import RoadNetwork


@dataclass(frozen=True, slots=True)
class TrainConfig:
    steps: int = 3
    lr: float = 0.1

    def __post_init__(self) -> None:
        if self.steps < 1:
            raise ValueError("steps 至少为 1")
        if self.lr <= 0:
            raise ValueError("lr 必须为正")


class EdgeModel:
    """边权重向量（坐标按 edge_id 字典序固定）。"""

    def __init__(self, edge_ids: Sequence[str], weights: Sequence[float] | None = None) -> None:
        self.edge_ids = list(edge_ids)
        self.index = {eid: i for i, eid in enumerate(self.edge_ids)}
        if weights is None:
            self.weights = [0.0] * len(self.edge_ids)
        else:
            if len(weights) != len(self.edge_ids):
                raise ValueError("初始权重维度与边数不一致")
            self.weights = [float(w) for w in weights]

    def clone_weights(self) -> list[float]:
        return list(self.weights)

    def predict_edge(self, edge_id: str) -> float:
        return self.weights[self.index[edge_id]]

    def predict_station_mean(self, incident_edges: Sequence[str]) -> float:
        if not incident_edges:
            return 0.0
        return sum(self.weights[self.index[e]] for e in incident_edges) / len(incident_edges)


def accumulate_gradient(
    rows: Sequence[TrainRow],
    weights: Sequence[float],
    edge_index: dict[str, int],
    total_n: int,
) -> list[float]:
    """累加 MSE 梯度 ``grad[j] = (2/N) * Σ (w[j] - y)``。

    每个样本只落在一个边坐标上；``total_n`` 为全局规范样本数（分区聚合时
    各分片都用同一个 N，保证合并后与集中式归一化一致）。
    """
    grad = [0.0] * len(weights)
    n = max(total_n, 1)
    scale = 2.0 / n
    for row in rows:
        j = edge_index[row.edge_id]
        grad[j] += scale * (weights[j] - row.y)
    return grad


def apply_update(weights: list[float], grad: Sequence[float], lr: float) -> None:
    for i, g in enumerate(grad):
        weights[i] -= lr * g


@dataclass(slots=True)
class StepRecord:
    step: int
    max_grad: float
    weights_after: list[float]
    max_coord_delta: float


@dataclass(slots=True)
class TrainResult:
    weights_history: list[list[float]]
    step_records: list[StepRecord]
    rows: list[TrainRow]
    config: TrainConfig
    edge_ids: list[str]

    @property
    def final_weights(self) -> list[float]:
        return self.weights_history[-1]


class CentralizedTrainer:
    """单进程：只按真实车次簇集中更新 3 步（基准）。"""

    def __init__(self, edge_ids: Sequence[str], initial_weights: Sequence[float],
                 config: TrainConfig | None = None) -> None:
        self.config = config or TrainConfig()
        self.model = EdgeModel(edge_ids, initial_weights)
        self.edge_ids = self.model.edge_ids
        self.history: list[list[float]] = [self.model.clone_weights()]
        self.step_records: list[StepRecord] = []

    def fit(self, rows: Sequence[TrainRow]) -> TrainResult:
        ordered = canonical_row_order(rows)
        n = len(ordered)
        for step in range(1, self.config.steps + 1):
            before = self.model.clone_weights()
            grad = accumulate_gradient(ordered, self.model.weights, self.model.index, n)
            apply_update(self.model.weights, grad, self.config.lr)
            after = self.model.clone_weights()
            max_delta = max((abs(a - b) for a, b in zip(before, after)), default=0.0)
            self.history.append(after)
            self.step_records.append(
                StepRecord(
                    step=step,
                    max_grad=max((abs(g) for g in grad), default=0.0),
                    weights_after=list(after),
                    max_coord_delta=max_delta,
                )
            )
        return TrainResult(
            weights_history=[list(w) for w in self.history],
            step_records=list(self.step_records),
            rows=ordered,
            config=self.config,
            edge_ids=list(self.edge_ids),
        )


@dataclass(slots=True)
class PartitionShard:
    name: str
    rows: list[TrainRow]
    raw_count: int = 0
    local_unique: int = 0
    local_duplicates: int = 0


@dataclass(slots=True)
class PartitionedTrainer:
    """两个训练分区同步梯度聚合：每步各算本地梯度，求和后统一更新。"""

    edge_ids: list[str]
    initial_weights: list[float]
    config: TrainConfig
    shards: list[PartitionShard]
    model: EdgeModel = field(init=False)
    history: list[list[float]] = field(default_factory=list)
    step_records: list[StepRecord] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.model = EdgeModel(self.edge_ids, self.initial_weights)
        self.history = [self.model.clone_weights()]

    @property
    def total_rows(self) -> int:
        return sum(len(s.rows) for s in self.shards)

    def fit(self) -> TrainResult:
        n = self.total_rows
        for step in range(1, self.config.steps + 1):
            before = self.model.clone_weights()
            grad_total = [0.0] * len(self.edge_ids)
            for shard in self.shards:
                g = accumulate_gradient(
                    canonical_row_order(shard.rows),
                    self.model.weights,
                    self.model.index,
                    n,
                )
                for i, v in enumerate(g):
                    grad_total[i] += v
            apply_update(self.model.weights, grad_total, self.config.lr)
            after = self.model.clone_weights()
            max_delta = max((abs(a - b) for a, b in zip(before, after)), default=0.0)
            self.history.append(after)
            self.step_records.append(
                StepRecord(
                    step=step,
                    max_grad=max((abs(g) for g in grad_total), default=0.0),
                    weights_after=list(after),
                    max_coord_delta=max_delta,
                )
            )
        all_rows = [r for s in self.shards for r in s.rows]
        return TrainResult(
            weights_history=[list(w) for w in self.history],
            step_records=list(self.step_records),
            rows=canonical_row_order(all_rows),
            config=self.config,
            edge_ids=list(self.edge_ids),
        )


def run_centralized(
    records: Sequence[TrainRow] | Sequence,
    network: RoadNetwork,
    initial_weights: Sequence[float],
    config: TrainConfig | None = None,
) -> TrainResult:
    """便捷入口：records 可以是 RawEvent（先经账本去重建图）或 TrainRow。"""
    from .ledger import EventLedger  # 局部导入避免循环

    if records and isinstance(records[0], TrainRow):
        rows = list(records)  # type: ignore[arg-type]
    else:
        ledger = EventLedger(network)
        ledger.ingest(records)  # type: ignore[arg-type]
        rows = ledger.rows()
    trainer = CentralizedTrainer(network.edge_ids(), initial_weights, config)
    return trainer.fit(rows)


def build_partitioned_run(
    streams: dict[str, list],
    network: RoadNetwork,
    initial_weights: Sequence[float] | None = None,
    config: TrainConfig | None = None,
) -> tuple[TrainResult, dict]:
    """把同批事件按分区流式导入，经跨区全局去重后做分区等价训练。

    ``streams``: ``{region: [RawEvent, ...]}``，其中可以故意包含跨区重送。
    返回 ``(训练结果, 统计信息)``。
    """
    config = config or TrainConfig()
    local_indexes: dict[str, DedupIndex] = {}
    raw_counts: dict[str, int] = {}
    for region in sorted(streams):
        recs = streams[region]
        idx = DedupIndex()
        for order, ev in enumerate(recs):
            _, created = idx.observe(ev, order)
            if created and network.get_trip(ev.trip_key()) is None:
                network.note_event_stop(
                    ev.trip_key(), ev.stop_index, ev.station_id,
                    capacity=ev.train_capacity, status_hint=ev.train_status,
                )
        local_indexes[region] = idx
        raw_counts[region] = len(recs)
    # 所有分区的停靠位收集齐后再一次性建图，避免半程行程被固化。
    network.finalize_discovered_trips()

    global_index = DedupIndex()
    merge_stats: dict[str, dict] = {}
    for region in sorted(local_indexes):
        before = len(global_index)
        stats = global_index.merge_from(local_indexes[region])
        merge_stats[region] = stats
        _ = before

    samples = global_index.samples()
    assign_attributions(samples, network)
    regions = tuple(sorted(streams))
    assign_partition_owners(samples, regions)

    shards: list[PartitionShard] = []
    for region in regions:
        owned = [s for s in samples if s.partition_owner == region]
        rows = canonical_row_order([row_for_sample(s) for s in owned])
        local = local_indexes[region]
        shards.append(
            PartitionShard(
                name=region,
                rows=rows,
                raw_count=raw_counts[region],
                local_unique=len(local),
                local_duplicates=local.duplicate_hits,
            )
        )

    if initial_weights is None:
        initial_weights = [0.0] * len(network.edge_ids())
    trainer = PartitionedTrainer(network.edge_ids(), initial_weights, config, shards)
    result = trainer.fit()

    cross_duplicates = sum(stats.get("merged_cross_duplicates", 0) for stats in merge_stats.values())
    stats_out = {
        "raw_total": sum(raw_counts.values()),
        "raw_by_partition": raw_counts,
        "canonical_total": len(samples),
        "cross_partition_duplicate_keys": cross_duplicates,
        "local_duplicate_hits": {r: local_indexes[r].duplicate_hits for r in regions},
        "shard_row_counts": {s.name: len(s.rows) for s in shards},
        "merge_stats": merge_stats,
    }
    return result, stats_out
