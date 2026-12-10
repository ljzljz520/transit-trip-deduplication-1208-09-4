"""训练检查点：快照某一修订版本下的样本归属与权重轨迹。

历史预测只能由检查点内的“当时样本快照 + 初始权重 + 逐步权重”还原，
不能用当前全量去重结果拼接解释——更正后的当前账本与检查点快照允许
给出不同预测，这正是可追溯性的意义。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from .model import TrainRow, max_abs_diff
from .training import CentralizedTrainer, TrainConfig


@dataclass(slots=True)
class Checkpoint:
    checkpoint_id: str
    created_at: str
    steps: int
    lr: float
    revision: int
    edge_ids: list[str]
    base_weights: list[float]
    weight_history: list[list[float]]
    samples: list[dict[str, Any]]
    predictions: dict[str, float]
    station_edges: dict[str, list[str]]
    eval_ids: dict[str, str] = field(default_factory=dict)
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "checkpoint_id": self.checkpoint_id,
            "created_at": self.created_at,
            "steps": self.steps,
            "lr": self.lr,
            "revision": self.revision,
            "edge_ids": list(self.edge_ids),
            "base_weights": list(self.base_weights),
            "weight_history": [list(w) for w in self.weight_history],
            "samples": list(self.samples),
            "predictions": dict(self.predictions),
            "station_edges": {k: list(v) for k, v in self.station_edges.items()},
            "eval_ids": dict(self.eval_ids),
            "note": self.note,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Checkpoint":
        return cls(
            checkpoint_id=data["checkpoint_id"],
            created_at=data["created_at"],
            steps=int(data["steps"]),
            lr=float(data["lr"]),
            revision=int(data["revision"]),
            edge_ids=list(data["edge_ids"]),
            base_weights=[float(w) for w in data["base_weights"]],
            weight_history=[[float(w) for w in w] for w in data["weight_history"]],
            samples=list(data["samples"]),
            predictions={k: float(v) for k, v in data["predictions"].items()},
            station_edges={k: list(v) for k, v in data["station_edges"].items()},
            eval_ids={k: str(v) for k, v in data.get("eval_ids", {}).items()},
            note=data.get("note", ""),
        )


def save_checkpoint(ck: Checkpoint, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(ck.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def load_checkpoint(path: str | Path) -> Checkpoint:
    return Checkpoint.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def checkpoint_rows(ck: Checkpoint) -> list[TrainRow]:
    rows: list[TrainRow] = []
    for s in ck.samples:
        tk = tuple(s["trip_key"])
        rows.append(
            TrainRow(
                sample_id=s["sample_id"],
                trip_key=tk,
                edge_id=s["edge_id"],
                y=float(s["passengers"]),
                stop_index=int(s.get("stop_index", 0)),
                kind=s.get("kind", "board"),
            )
        )
    return rows


def replay_checkpoint(ck: Checkpoint) -> dict[str, Any]:
    """从检查点初始权重与当时样本快照，逐步重放集中式 3 步参考训练。"""
    config = TrainConfig(steps=ck.steps, lr=ck.lr)
    trainer = CentralizedTrainer(ck.edge_ids, ck.base_weights, config)
    result = trainer.fit(checkpoint_rows(ck))

    replayed_preds: dict[str, float] = {}
    model = trainer.model
    for station, edges in ck.station_edges.items():
        replayed_preds[station] = model.predict_station_mean(edges)

    step_diffs: list[float] = []
    for i, stored_w in enumerate(ck.weight_history):
        if i < len(result.weights_history):
            step_diffs.append(max_abs_diff(stored_w, result.weights_history[i]))
        else:
            step_diffs.append(float("inf"))

    pred_diff = max(
        (abs(ck.predictions[s] - replayed_preds.get(s, 0.0)) for s in ck.predictions),
        default=0.0,
    )
    return {
        "replayed_history": result.weights_history,
        "replayed_predictions": replayed_preds,
        "step_weight_max_diffs": step_diffs,
        "prediction_max_diff": pred_diff,
        "rows": result.rows,
    }


def verify_checkpoint(ck: Checkpoint, tol: float = 1e-9) -> dict[str, Any]:
    """逐步核对检查点记录与重放是否一致。"""
    replay = replay_checkpoint(ck)
    step_diffs = replay["step_weight_max_diffs"]
    pred_diff = replay["prediction_max_diff"]
    step_ok = all(d <= tol for d in step_diffs)
    pred_ok = pred_diff <= tol
    return {
        "checkpoint_id": ck.checkpoint_id,
        "revision": ck.revision,
        "steps": ck.steps,
        "step_weight_max_diffs": step_diffs,
        "prediction_max_diff": pred_diff,
        "step_ok": step_ok,
        "prediction_ok": pred_ok,
        "ok": step_ok and pred_ok,
        "replayed_predictions": replay["replayed_predictions"],
    }


def build_checkpoint(
    *,
    checkpoint_id: str,
    created_at: str,
    revision: int,
    edge_ids: Sequence[str],
    base_weights: Sequence[float],
    history: Sequence[Sequence[float]],
    samples_snapshot: Sequence[dict[str, Any]],
    predictions: dict[str, float],
    station_edges: dict[str, list[str]],
    eval_ids: dict[str, str] | None = None,
    steps: int = 3,
    lr: float = 0.1,
    note: str = "",
) -> Checkpoint:
    return Checkpoint(
        checkpoint_id=checkpoint_id,
        created_at=created_at,
        steps=steps,
        lr=lr,
        revision=revision,
        edge_ids=list(edge_ids),
        base_weights=list(base_weights),
        weight_history=[list(w) for w in history],
        samples=list(samples_snapshot),
        predictions=dict(predictions),
        station_edges={k: list(v) for k, v in station_edges.items()},
        eval_ids=dict(eval_ids or {}),
        note=note,
    )
