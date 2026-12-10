"""端到端试带构造与判准执行。

包含三套可复现试带：

1. ``equivalence``：L1 上 G101(08:00) 与 G103(08:14) 并排两班真车 +
   新发现加班车 G9991(09:30)；同一批事件含跨区重送，对比集中基准与
   双分区聚合的逐站留出预测（上限 0.0004），并验证回传顺序无关。
2. ``checkpoint``：L2 上 Q1 青溪、Q2 白沙两站同见 G201(07:50)，已有
   3 步检查点；混入跨区重发与 G201→G203 的真实归属更正，验证旧影响
   可追溯撤销、受影响站发新版本、无影响站沿用 v1、检查点可逐步还原。
3. 性能基准在 ``roadnet.bench``。
"""

from __future__ import annotations

import random
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from .checkpoint import load_checkpoint, verify_checkpoint
from .evaluation import HeldOutCase, HeldOutSet, weights_hash
from .identity import split_by_region
from .ledger import EventLedger
from .model import (
    EQUIV_TOL,
    RawEvent,
    max_abs_diff,
    pairwise_station_diff,
)
from .network import RoadNetwork
from .query import trip_training_detail
from .training import (
    CentralizedTrainer,
    EdgeModel,
    TrainConfig,
    build_partitioned_run,
)
from .workspace import BenchWorkspace

FIXED_AT_CK = "2026-12-10T08:30:00Z"
FIXED_AT_CORR = "2026-12-10T09:15:00Z"
CFG = TrainConfig(steps=3, lr=0.1)


def _check(name: str, passed: bool, detail: str, metrics: dict[str, float] | None = None) -> dict[str, Any]:
    return {"name": name, "passed": bool(passed), "detail": detail, "metrics": metrics or {}}


# ---------------------------------------------------------------------------
# 场景一：等价性 + 真车/加班识别 + 顺序调换
# ---------------------------------------------------------------------------

EQ_LINE = "L1"
EQ_STATIONS: list[tuple[str, str]] = [
    ("S01", "望江"),
    ("S02", "青溪"),
    ("S03", "白沙"),
    ("S04", "东港"),
    ("S05", "云桥"),
    ("S06", "临港"),
]
EQ_STOP_IDS = [sid for sid, _ in EQ_STATIONS]

EQ_BASE_TRIPS: list[dict[str, Any]] = [
    {
        "train_no": "G101",
        "depart_time": "08:00",
        "stops": list(EQ_STOP_IDS),
        "capacity": 560,
        "status": "scheduled",
        "seed": 11,
    },
    {
        "train_no": "G103",
        "depart_time": "08:14",
        "stops": list(EQ_STOP_IDS),
        "capacity": 560,
        "status": "scheduled",
        "seed": 23,
    },
]
EQ_EXTRA_TRIP: dict[str, Any] = {
    "train_no": "G9991",
    "depart_time": "09:30",
    "stops": ["S01", "S02", "S04", "S06"],
    "capacity": 480,
    "status": "extra",
    "seed": 37,
}


def eq_edge_id(a: str, b: str) -> str:
    return RoadNetwork.edge_id(EQ_LINE, a, b)


def build_equivalence_heldout() -> HeldOutSet:
    cases: list[HeldOutCase] = []
    for i, (sid, _name) in enumerate(EQ_STATIONS):
        edges: list[str] = []
        if i > 0:
            edges.append(eq_edge_id(EQ_STOP_IDS[i - 1], sid))
        if i < len(EQ_STOP_IDS) - 1:
            edges.append(eq_edge_id(sid, EQ_STOP_IDS[i + 1]))
        cases.append(HeldOutCase(f"HO-{sid}", sid, tuple(edges)))
    return HeldOutSet(cases)


def _gen_trip_events(spec: dict[str, Any], *, start_seq: int, region_parity: bool = True
                     ) -> tuple[list[RawEvent], int]:
    """为一趟车按停靠位生成确定性的上/下车事件，每个事件有稳定业务 uid。"""
    events: list[RawEvent] = []
    seq = start_seq
    stops = spec["stops"]
    seed = spec["seed"]
    for k, sid in enumerate(stops):
        if k < len(stops) - 1:  # 上车：驶出 k 区间
            pax = 28 + ((seed * 7 + k * 19) % 55)
            uid = f"UID-{spec['train_no']}-{k}-BOARD"
            region = f"P{seq % 2}" if region_parity else "P0"
            events.append(
                RawEvent(
                    raw_id=f"RAW-{seq:05d}-{spec['train_no']}-B{k}",
                    line_id=EQ_LINE,
                    train_no=spec["train_no"],
                    depart_time=spec["depart_time"],
                    station_id=sid,
                    stop_index=k,
                    kind="board",
                    passengers=pax,
                    region=region,
                    push_seq=seq,
                    service_day="2026-12-10",
                    event_uid=uid,
                    received_at="2026-12-10T07:50:00Z",
                    train_capacity=int(spec.get("capacity", 0)),
                    train_status=str(spec.get("status", "")),
                )
            )
            seq += 1
        if k >= 1:  # 下车：驶入 k-1 区间
            pax = 18 + ((seed * 13 + k * 29) % 48)
            uid = f"UID-{spec['train_no']}-{k}-ALIGHT"
            region = f"P{seq % 2}" if region_parity else "P0"
            events.append(
                RawEvent(
                    raw_id=f"RAW-{seq:05d}-{spec['train_no']}-A{k}",
                    line_id=EQ_LINE,
                    train_no=spec["train_no"],
                    depart_time=spec["depart_time"],
                    station_id=sid,
                    stop_index=k,
                    kind="alight",
                    passengers=pax,
                    region=region,
                    push_seq=seq,
                    service_day="2026-12-10",
                    event_uid=uid,
                    received_at="2026-12-10T08:05:00Z",
                    train_capacity=int(spec.get("capacity", 0)),
                    train_status=str(spec.get("status", "")),
                )
            )
            seq += 1
    return events, seq


@dataclass
class EquivalenceTape:
    canonical_records: list[RawEvent]
    mixed_records: list[RawEvent]
    resend_records: list[RawEvent]
    heldout: HeldOutSet
    edge_universe: list[str]

    def make_network(self) -> RoadNetwork:
        net = RoadNetwork()
        for sid, name in EQ_STATIONS:
            net.add_station(sid, name=name, line_id=EQ_LINE)
        from .network import Trip

        for spec in EQ_BASE_TRIPS:
            net.register_trip(
                Trip(
                    line_id=EQ_LINE,
                    train_no=spec["train_no"],
                    depart_time=spec["depart_time"],
                    stops=list(spec["stops"]),
                    service_day="2026-12-10",
                    capacity=spec["capacity"],
                    status=spec["status"],
                    name=f"{spec['train_no']} 城际快车",
                )
            )
        # G9991 不预注册：由导入事件发现为新加开班次。
        return net


def build_equivalence_tape() -> EquivalenceTape:
    canonical: list[RawEvent] = []
    seq = 0
    for spec in [*EQ_BASE_TRIPS, EQ_EXTRA_TRIP]:
        evs, seq = _gen_trip_events(spec, start_seq=seq)
        canonical.extend(evs)

    by_uid = {e.event_uid: e for e in canonical}
    resends: list[RawEvent] = []
    rs_seq = 0

    def add_resend(src: RawEvent, *, cross: bool, tag: str) -> None:
        nonlocal rs_seq
        rs_seq += 1
        region = ("P1" if src.region == "P0" else "P0") if cross else src.region
        resends.append(
            RawEvent(
                raw_id=f"RS-{tag}-{rs_seq:03d}",
                line_id=src.line_id,
                train_no=src.train_no,
                depart_time=src.depart_time,
                station_id=src.station_id,
                stop_index=src.stop_index,
                kind=src.kind,
                passengers=src.passengers,
                region=region,
                push_seq=10_000 + rs_seq,
                service_day=src.service_day,
                event_uid=src.event_uid,
                received_at="2026-12-10T10:20:00Z",
            )
        )

    # 跨区重送：每个车次挑选若干事件，复制到对方分区。
    cross_uids = [
        "UID-G101-0-BOARD", "UID-G101-2-ALIGHT", "UID-G101-3-BOARD",
        "UID-G103-1-BOARD", "UID-G103-4-ALIGHT", "UID-G103-4-BOARD",
        "UID-G9991-0-BOARD", "UID-G9991-2-ALIGHT", "UID-G9991-3-ALIGHT",
    ]
    for uid in cross_uids:
        add_resend(by_uid[uid], cross=True, tag="X")

    # 同分区重复推送（区内重发）。
    for uid in ["UID-G101-1-BOARD", "UID-G103-2-BOARD", "UID-G9991-1-BOARD"]:
        add_resend(by_uid[uid], cross=False, tag="S")

    mixed = list(canonical) + resends

    universe_set: set[str] = set()
    for spec in [*EQ_BASE_TRIPS, EQ_EXTRA_TRIP]:
        stops = spec["stops"]
        for a, b in zip(stops, stops[1:]):
            universe_set.add(eq_edge_id(a, b))
    heldout = build_equivalence_heldout()
    return EquivalenceTape(
        canonical_records=canonical,
        mixed_records=mixed,
        resend_records=resends,
        heldout=heldout,
        edge_universe=sorted(universe_set),
    )


def _train_predictions(net: RoadNetwork, rows: Sequence[Any], init: Sequence[float],
                       heldout: HeldOutSet) -> tuple[Any, dict[str, float]]:
    trainer = CentralizedTrainer(net.edge_ids(), init, CFG)
    result = trainer.fit(list(rows))
    model = EdgeModel(net.edge_ids(), result.final_weights)
    return result, heldout.predict(model)


def run_equivalence_check() -> dict[str, Any]:
    tape = build_equivalence_tape()
    # 两场训练共用同一套初始权重（零向量，坐标按边 ID 字典序对齐同一边宇宙）。
    init = [0.0] * len(tape.edge_universe)

    net_base = tape.make_network()
    ledger_base = EventLedger(net_base)
    stats_base = ledger_base.ingest(tape.mixed_records)
    assert net_base.edge_ids() == tape.edge_universe
    base_result, preds_base = _train_predictions(
        net_base, ledger_base.rows(), init, tape.heldout
    )

    net_part = tape.make_network()
    streams = split_by_region(tape.mixed_records)
    part_result, pstats = build_partitioned_run(streams, net_part, init, CFG)
    assert net_part.edge_ids() == tape.edge_universe
    preds_part = tape.heldout.predict(EdgeModel(net_part.edge_ids(), part_result.final_weights))

    diffs = pairwise_station_diff(preds_base, preds_part)
    max_diff = max(diffs.values()) if diffs else 0.0
    count_match = pstats["canonical_total"] == stats_base["unique_count"] == len(tape.canonical_records)
    tol_ok = max_diff <= EQUIV_TOL

    detail = (
        f"基准规范样本 {stats_base['unique_count']}（原始 {stats_base['raw_count']}，"
        f"重送折叠 {stats_base['duplicate_count']}）；分区合并规范样本 "
        f"{pstats['canonical_total']}，跨区重送键 {pstats['cross_partition_duplicate_keys']}；"
        f"逐站最大偏差 {max_diff:.3e}（上限 {EQUIV_TOL}）"
    )
    return _check(
        "集中基准 vs 双分区去重训练（3 步，逐站留出预测）",
        tol_ok and count_match,
        detail,
        {"max_abs_diff": max_diff, "tolerance": EQUIV_TOL,
         "canonical_base": stats_base["unique_count"],
         "canonical_partition": pstats["canonical_total"],
         "cross_duplicate_keys": pstats["cross_partition_duplicate_keys"]},
    ) | {"station_diffs": diffs, "preds_base": preds_base, "preds_part": preds_part,
         "partition_stats": pstats}


def run_identity_fidelity_check() -> dict[str, Any]:
    """验证去重不误杀并排真车，加班车照常计入运力与训练边。"""
    tape = build_equivalence_tape()
    net = tape.make_network()
    ledger = EventLedger(net)
    ledger.ingest(tape.mixed_records)

    g101 = net.find_trips("G101", "08:00")
    g103 = net.find_trips("G103", "08:14")
    g9991 = net.find_trips("G9991", "09:30")

    distinct_parallel = (
        len(g101) == 1 and len(g103) == 1
        and g101[0].trip_id != g103[0].trip_id
        and g101[0].edges() and g103[0].edges()
    )
    extra_ok = len(g9991) == 1 and g9991[0].status == "extra" and g9991[0].capacity == 480
    capacity = net.capacity_total()
    capacity_includes_extra = capacity >= sum(t.capacity for t in [*g101, *g103, *g9991])

    rows = ledger.rows()
    extra_rows = [r for r in rows if r.trip_key == g9991[0].trip_key] if g9991 else []
    g101_rows = [r for r in rows if g101 and r.trip_key == g101[0].trip_key]
    g103_rows = [r for r in rows if g103 and r.trip_key == g103[0].trip_key]

    detail_a = trip_training_detail(net, ledger.samples(), "G101", "08:00")
    detail_b = trip_training_detail(net, ledger.samples(), "G103", "08:14")
    detail_x = trip_training_detail(net, ledger.samples(), "G9991", "09:30")
    clickable = (
        detail_a["match_count"] == 1 and detail_b["match_count"] == 1 and detail_x["match_count"] == 1
        and all(e["contributor_count"] > 0 for e in detail_a["trips"][0]["edges"])
        and all(e["contributor_count"] > 0 for e in detail_b["trips"][0]["edges"])
    )

    passed = bool(distinct_parallel and extra_ok and capacity_includes_extra
                  and len(extra_rows) > 0 and len(g101_rows) > 0 and len(g103_rows) > 0 and clickable)
    detail = (
        f"并排真车 G101@08:00（{len(g101_rows)} 样本/{len(g101[0].edge_ids)} 边）与 "
        f"G103@08:14（{len(g103_rows)} 样本/{len(g103[0].edge_ids)} 边）各自独立可查；"
        f"新加开 G9991@09:30 自动建图（{len(extra_rows)} 样本），运力合计 {capacity} 含其 "
        f"{g9991[0].capacity if g9991 else 0} 座；反查明细均含逐边贡献与副本链"
    )
    return _check(
        "去重保真：并排两班真车独立可查 + 加班车计入运力",
        passed,
        detail,
        {"capacity_total": capacity, "g101_samples": len(g101_rows),
         "g103_samples": len(g103_rows), "g9991_samples": len(extra_rows)},
    ) | {
        "detail_g101": detail_a,
        "detail_g103": detail_b,
        "detail_g9991": detail_x,
    }


def run_order_swap_check() -> dict[str, Any]:
    tape = build_equivalence_tape()
    orders: dict[str, list[RawEvent]] = {
        "原始回传顺序": list(tape.canonical_records),
        "完全逆序": list(reversed(tape.canonical_records)),
        "固定打乱 seed=7": _shuffled(tape.canonical_records, 7),
        "固定打乱 seed=42": _shuffled(tape.canonical_records, 42),
    }
    reference: dict[str, float] | None = None
    per_order_max: dict[str, float] = {}
    for name, recs in orders.items():
        net = tape.make_network()
        ledger = EventLedger(net)
        ledger.ingest(recs)
        result, preds = _train_predictions(
            net, ledger.rows(), [0.0] * len(net.edge_ids()), tape.heldout
        )
        if reference is None:
            reference = preds
            per_order_max[name] = 0.0
        else:
            per_order_max[name] = max(pairwise_station_diff(preds, reference).values())
    worst = max(per_order_max.values())
    passed = worst <= 1e-12
    detail = "同一盘行程带在 4 种回传顺序下重训，逐站预测最大偏差 " f"{worst:.3e}（规范排序后求和一致）"
    return _check(
        "同盘行程带调换回传顺序反复试训（顺序无关）",
        passed,
        detail,
        {"worst_max_abs_diff": worst, **{f"order_{k}": v for k, v in per_order_max.items()}},
    ) | {"per_order_max_diff": per_order_max}


def _shuffled(records: Sequence[RawEvent], seed: int) -> list[RawEvent]:
    out = list(records)
    random.Random(seed).shuffle(out)
    return out


# ---------------------------------------------------------------------------
# 场景二：检查点 + 跨区重发 + 车次归属更正 + 版本化站点评估
# ---------------------------------------------------------------------------

CK_LINE_L2 = "L2"
CK_LINE_L3 = "L3"
CK_Q_STATIONS: list[tuple[str, str]] = [("Q1", "青溪"), ("Q2", "白沙"), ("Q3", "东港")]
CK_R_STATIONS: list[tuple[str, str]] = [("R1", "北岭"), ("R2", "南坡")]

G201_KEY = (CK_LINE_L2, "G201", "07:50", "2026-12-10")
G203_KEY = (CK_LINE_L2, "G203", "08:05", "2026-12-10")
G301_KEY = (CK_LINE_L3, "G301", "07:20", "2026-12-10")

E_Q1Q2 = RoadNetwork.edge_id(CK_LINE_L2, "Q1", "Q2")
E_Q2Q3 = RoadNetwork.edge_id(CK_LINE_L2, "Q2", "Q3")
E_Q1Q3 = RoadNetwork.edge_id(CK_LINE_L2, "Q1", "Q3")
E_R1R2 = RoadNetwork.edge_id(CK_LINE_L3, "R1", "R2")

MIS_UIDS = ["UID-MIS-1-Q1-BOARD", "UID-MIS-2-Q3-ALIGHT"]


def build_checkpoint_heldout() -> HeldOutSet:
    cases = [
        HeldOutCase("HO-Q1", "Q1", (E_Q1Q2, E_Q1Q3)),
        HeldOutCase("HO-Q2", "Q2", (E_Q1Q2, E_Q2Q3)),
        HeldOutCase("HO-Q3", "Q3", (E_Q1Q3, E_Q2Q3)),
        HeldOutCase("HO-R1", "R1", (E_R1R2,)),
        HeldOutCase("HO-R2", "R2", (E_R1R2,)),
    ]
    return HeldOutSet(cases)


def build_checkpoint_records() -> list[RawEvent]:
    """CK0 试带：G201 被 Q1/Q2 两站共同见证，另有两条被错挂到 G201 的批次。"""
    day = "2026-12-10"
    recs: list[RawEvent] = [
        # 真实 G201 本地车（Q1 青溪、Q2 白沙都有事件）
        RawEvent("CK-001", CK_LINE_L2, "G201", "07:50", "Q1", 0, "board", 52,
                 region="P0", push_seq=1, service_day=day, event_uid="UID-G201-Q1-BOARD"),
        RawEvent("CK-002", CK_LINE_L2, "G201", "07:50", "Q2", 1, "alight", 30,
                 region="P0", push_seq=2, service_day=day, event_uid="UID-G201-Q2-ALIGHT"),
        RawEvent("CK-003", CK_LINE_L2, "G201", "07:50", "Q2", 1, "board", 44,
                 region="P0", push_seq=3, service_day=day, event_uid="UID-G201-Q2-BOARD"),
        RawEvent("CK-004", CK_LINE_L2, "G201", "07:50", "Q3", 2, "alight", 66,
                 region="P0", push_seq=4, service_day=day, event_uid="UID-G201-Q3-ALIGHT"),
        # G203 快车（Q1→Q3 直达边）自身的真实事件
        RawEvent("CK-005", CK_LINE_L2, "G203", "08:05", "Q1", 0, "board", 70,
                 region="P0", push_seq=5, service_day=day, event_uid="UID-G203-Q1-BOARD"),
        RawEvent("CK-006", CK_LINE_L2, "G203", "08:05", "Q3", 1, "alight", 58,
                 region="P0", push_seq=6, service_day=day, event_uid="UID-G203-Q3-ALIGHT"),
        # 无关线路 L3：用于验证无影响站沿用原发布
        RawEvent("CK-007", CK_LINE_L3, "G301", "07:20", "R1", 0, "board", 25,
                 region="P0", push_seq=7, service_day=day, event_uid="UID-G301-R1-BOARD"),
        RawEvent("CK-008", CK_LINE_L3, "G301", "07:20", "R2", 1, "alight", 19,
                 region="P0", push_seq=8, service_day=day, event_uid="UID-G301-R2-ALIGHT"),
        # 错挂批次：导入时被记成 G201/07:50，实际属于 G203 快车
        RawEvent("CK-009", CK_LINE_L2, "G201", "07:50", "Q1", 0, "board", 41,
                 region="P0", push_seq=9, service_day=day, event_uid=MIS_UIDS[0]),
        RawEvent("CK-010", CK_LINE_L2, "G201", "07:50", "Q3", 2, "alight", 37,
                 region="P0", push_seq=10, service_day=day, event_uid=MIS_UIDS[1]),
    ]
    return recs


def register_checkpoint_topology(net: RoadNetwork) -> None:
    from .network import Trip

    for sid, name in CK_Q_STATIONS:
        net.add_station(sid, name=name, line_id=CK_LINE_L2)
    for sid, name in CK_R_STATIONS:
        net.add_station(sid, name=name, line_id=CK_LINE_L3)
    net.register_trip(Trip(
        line_id=CK_LINE_L2, train_no="G201", depart_time="07:50",
        stops=["Q1", "Q2", "Q3"], service_day="2026-12-10",
        capacity=600, status="scheduled", name="G201 山前本地车",
    ))
    net.register_trip(Trip(
        line_id=CK_LINE_L2, train_no="G203", depart_time="08:05",
        stops=["Q1", "Q3"], service_day="2026-12-10",
        capacity=640, status="scheduled", name="G203 山前快车",
    ))
    net.register_trip(Trip(
        line_id=CK_LINE_L3, train_no="G301", depart_time="07:20",
        stops=["R1", "R2"], service_day="2026-12-10",
        capacity=300, status="scheduled", name="G301 岭南支线",
    ))


def build_mixed_resend_records(initial: Sequence[RawEvent]) -> list[RawEvent]:
    """构造混入的跨区重发批次（全部复制自已在检查点中的事件）。"""
    by_uid = {e.event_uid: e for e in initial}
    pick_uids = [
        "UID-G201-Q1-BOARD", "UID-G201-Q2-ALIGHT", "UID-G201-Q2-BOARD",
        "UID-G201-Q3-ALIGHT", "UID-G301-R1-BOARD", *MIS_UIDS,
    ]
    out: list[RawEvent] = []
    for i, uid in enumerate(pick_uids, start=1):
        src = by_uid[uid]
        out.append(RawEvent(
            raw_id=f"MIX-RS-{i:02d}",
            line_id=src.line_id,
            train_no=src.train_no,
            depart_time=src.depart_time,
            station_id=src.station_id,
            stop_index=src.stop_index,
            kind=src.kind,
            passengers=src.passengers,
            region="P1",  # 跨区重送到另一分区
            push_seq=200 + i,
            service_day=src.service_day,
            event_uid=src.event_uid,
            received_at="2026-12-10T09:05:00Z",
        ))
    # 一条同分区（P0）的区内重发
    src = by_uid["UID-G203-Q1-BOARD"]
    out.append(RawEvent(
        raw_id="MIX-RS-08", line_id=src.line_id, train_no=src.train_no,
        depart_time=src.depart_time, station_id=src.station_id,
        stop_index=src.stop_index, kind=src.kind, passengers=src.passengers,
        region="P0", push_seq=208, service_day=src.service_day,
        event_uid=src.event_uid, received_at="2026-12-10T09:06:00Z",
    ))
    return out


@dataclass
class CheckpointScenario:
    ws: BenchWorkspace
    ck0: Any
    ck0_path: Path
    initial_records: list[RawEvent]
    mixed_records: list[RawEvent]
    mis_sample_ids: list[str] = field(default_factory=list)
    correction: Any = None
    new_result: Any = None
    new_predictions: dict[str, float] = field(default_factory=dict)
    affected: set[str] = field(default_factory=set)
    publish_outcome: dict[str, Any] = field(default_factory=dict)
    ck_verify: dict[str, Any] = field(default_factory=dict)
    weight_delta: dict[str, float] = field(default_factory=dict)


def build_checkpoint_scenario(data_dir: str | Path) -> CheckpointScenario:
    ws = BenchWorkspace(data_dir, CFG)
    register_checkpoint_topology(ws.network)
    ws.heldout = build_checkpoint_heldout()
    initial = build_checkpoint_records()
    ws.ledger.ingest(initial, at=FIXED_AT_CK)
    ws.init_zero_weights()
    ws.train_current()
    ws.publish_current(at=FIXED_AT_CK)
    ck0 = ws.snapshot_checkpoint(
        "CK-TRIAL-0001",
        note="两站同见 G201 且已有 3 步训练检查点的试带",
        at=FIXED_AT_CK,
    )
    mixed = build_mixed_resend_records(initial)
    scn = CheckpointScenario(
        ws=ws, ck0=ck0, ck0_path=ws.checkpoint_path("CK-TRIAL-0001"),
        initial_records=initial, mixed_records=mixed,
    )
    return scn


def apply_correction_scenario(scn: CheckpointScenario) -> CheckpointScenario:
    ws = scn.ws
    ingest_stats = ws.ledger.ingest(scn.mixed_records, at=FIXED_AT_CORR)
    scn.publish_outcome["ingest_stats"] = ingest_stats

    uid_to_sample = {s.event_uid: s for s in ws.ledger.samples()}
    scn.mis_sample_ids = [uid_to_sample[u].sample_id for u in MIS_UIDS]

    scn.correction = ws.ledger.correct_attribution(
        scn.mis_sample_ids,
        G203_KEY,
        reason="调度更正：CK-009/CK-010 归属应由 G201@07:50 更正为 G203@08:05 快车",
        at=FIXED_AT_CORR,
    )

    scn.new_result = ws.train_current()
    scn.new_predictions = ws.current_predictions(scn.new_result)
    scn.affected = ws.heldout.affected_stations(scn.correction.touched_edges)
    scn.publish_outcome["publish"] = ws.publish_current(
        stations=scn.affected, at=FIXED_AT_CORR,
        checkpoint_id=None,
    )

    # 从磁盘重新加载检查点并逐步核对（真正的还原路径）。
    restored = load_checkpoint(scn.ck0_path)
    scn.ck_verify = verify_checkpoint(restored, tol=1e-9)
    scn.ck0 = restored

    # 权重影响 delta：检查点终态 vs 更正后重训终态。
    ck_final = restored.weight_history[-1]
    new_final = scn.new_result.final_weights
    edge_index = {eid: i for i, eid in enumerate(ws.network.edge_ids())}
    scn.weight_delta = {
        eid: new_final[i] - ck_final[i]
        for eid, i in edge_index.items()
    }
    return scn


def evaluate_checkpoint_scenario(scn: CheckpointScenario) -> dict[str, Any]:
    ws = scn.ws
    ck = scn.ck0
    v = scn.ck_verify
    corr = scn.correction

    before_eval_ids = dict(ck.eval_ids)
    version_rows = ws.registry.version_table()
    after = {row["station_id"]: row for row in version_rows}

    affected_expected = {"Q1", "Q2", "Q3"}
    unaffected = {"R1", "R2"}

    ck_ok = bool(v["ok"])
    step_max = max(v["step_weight_max_diffs"])
    hist_vs_current = {
        s: abs(ck.predictions[s] - scn.new_predictions.get(s, 0.0))
        for s in ck.predictions
    }
    historical_not_current = max(hist_vs_current.values()) > 1e-9

    unaffected_retained = all(
        ws.registry.get(s) is not None
        and ws.registry.get(s).version == 1
        and ws.registry.get(s).eval_id == before_eval_ids.get(s)
        and abs(ws.registry.get(s).prediction - ck.predictions[s]) < 1e-12
        for s in unaffected
    )
    affected_new_version = all(
        after[s]["version"] == 2 and after[s]["eval_id"] != before_eval_ids[s]
        for s in affected_expected
    )

    # 权重变化只允许落在更正触碰的边坐标上。
    touched = corr.touched_edges if corr else set()
    unexpected_delta = {e: d for e, d in scn.weight_delta.items()
                        if e not in touched and abs(d) > 1e-12}
    touched_delta_nonzero = all(abs(scn.weight_delta.get(e, 0.0)) > 1e-9 for e in touched)

    # 快照里 MIS 样本仍是旧归属 G201；当前账本已是 G203（按 sample_id 关联）。
    mis_ids = set(scn.mis_sample_ids)
    snap_mis = [s for s in ck.samples if s["sample_id"] in mis_ids]
    snapshot_old_attr = all(tuple(s["trip_key"]) == G201_KEY for s in snap_mis)
    current_new_attr = all(
        ws.ledger.get_sample(sid).attribution.trip_key == G203_KEY for sid in scn.mis_sample_ids
    )

    trace_ok = (
        corr is not None and len(corr.items) == 2
        and all(it.old_edge_id in {E_Q1Q2, E_Q2Q3} and it.new_edge_id == E_Q1Q3
                for it in corr.items)
        and all(len(ws.ledger.get_sample(it.sample_id).copies) >= 1 for it in corr.items)
    )

    passed = bool(
        ck_ok and scn.affected == affected_expected
        and unaffected_retained and affected_new_version
        and historical_not_current and not unexpected_delta
        and touched_delta_nonzero and snapshot_old_attr and current_new_attr and trace_ok
    )

    detail = (
        f"检查点 {ck.checkpoint_id} 逐步重放最大权重差 {step_max:.2e}、预测差 "
        f"{v['prediction_max_diff']:.2e}；更正 {corr.correction_id if corr else '-'} 触碰 "
        f"{sorted(touched)}，受影响站 {sorted(scn.affected)} 发布 v2；无影响站 "
        f"{sorted(unaffected)} 沿用 v1（eval_id 不变）；检查点历史预测与当前全量重训"
        f"最大差 {max(hist_vs_current.values()):.4f}，证明历史预测来自快照而非当前去重拼接"
    )
    metrics = {
        "checkpoint_step_max_diff": step_max,
        "checkpoint_pred_diff": v["prediction_max_diff"],
        "historical_vs_current_max_diff": max(hist_vs_current.values()),
        "affected_station_count": len(scn.affected),
        "unaffected_retained_count": len(unaffected),
    }
    return _check("检查点还原 + 更正追溯撤销 + 站点评估版本化", passed, detail, metrics) | {
        "ck_verify": v,
        "hist_vs_current_diffs": hist_vs_current,
        "weight_delta": scn.weight_delta,
        "version_table": version_rows,
        "correction": corr.to_dict() if corr else None,
        "snapshot_mis_old_attribution": snapshot_old_attr,
        "current_mis_new_attribution": current_new_attr,
        "ingest_stats": scn.publish_outcome.get("ingest_stats"),
    }


def run_checkpoint_correction_check(data_dir: str | Path | None = None) -> dict[str, Any]:
    owns_tmp = data_dir is None
    tmp = tempfile.TemporaryDirectory() if owns_tmp else None
    target = Path(data_dir) if data_dir is not None else Path(tmp.name)  # type: ignore[arg-type]
    try:
        scn = build_checkpoint_scenario(target)
        apply_correction_scenario(scn)
        return evaluate_checkpoint_scenario(scn)
    finally:
        if tmp is not None:
            tmp.cleanup()


# ---------------------------------------------------------------------------
# 总验收
# ---------------------------------------------------------------------------

def run_acceptance(include_perf: bool = True, perf_events: int = 500_000) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    checks.append(run_equivalence_check())
    checks.append(run_identity_fidelity_check())
    checks.append(run_order_swap_check())
    ck_report = run_checkpoint_correction_check()
    checks.append(ck_report)

    perf_report = None
    if include_perf:
        from .bench import run_performance_check

        perf = run_performance_check(n_events=perf_events)
        perf_report = perf.to_dict()
        checks.append(_check(
            "性能底线：50 万事件含 8% 重送，吞吐 ≥ 20000 events/s",
            perf.passed,
            f"核心管线 {perf.throughput_tps:,.0f} events/s（{perf.elapsed_sec:.2f}s，"
            f"去重 {perf.duplicate_count}/{perf.n_events * perf.resend_ratio:.0f}）"
            + (f"；双核分片 {perf.parallel_throughput_tps:,.0f} events/s"
               if perf.parallel_throughput_tps else ""),
            {"throughput_tps": perf.throughput_tps, "threshold_tps": perf.threshold_tps},
        ))

    ok = all(c["passed"] for c in checks)
    return {"ok": ok, "tolerance": EQUIV_TOL, "checks": checks, "performance": perf_report}
