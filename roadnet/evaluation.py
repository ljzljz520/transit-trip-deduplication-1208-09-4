"""留出集与按实体站的版本化评估发布。

每个实体站对应一个留出预测（由该站关联边的模型权重聚合而成）。评估结果
按站发布、逐版本留存：更正后只重算并发布“依赖边被触碰”的受影响站，
无影响站的最新发布记录原样沿用（同一 eval_id、同一版本、同一预测值）。
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Sequence

from .training import EdgeModel


def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def weights_hash(weights: Sequence[float]) -> str:
    blob = json.dumps([round(float(w), 12) for w in weights], separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:12]


@dataclass(frozen=True, slots=True)
class HeldOutCase:
    case_id: str
    station_id: str
    edge_ids: tuple[str, ...]

    def predict(self, model: EdgeModel) -> float:
        return model.predict_station_mean(self.edge_ids)


class HeldOutSet:
    """留出集：每个实体站一条（或多条合并的）预测查询。"""

    def __init__(self, cases: Sequence[HeldOutCase]) -> None:
        self.cases = list(cases)
        self.by_station: dict[str, list[HeldOutCase]] = {}
        for c in self.cases:
            self.by_station.setdefault(c.station_id, []).append(c)

    @property
    def stations(self) -> list[str]:
        return sorted(self.by_station)

    def dep_edges(self, station_id: str) -> list[str]:
        edges: list[str] = []
        for c in self.by_station[station_id]:
            for e in c.edge_ids:
                if e not in edges:
                    edges.append(e)
        return edges

    def predict(self, model: EdgeModel) -> dict[str, float]:
        out: dict[str, float] = {}
        for sid, cases in self.by_station.items():
            vals = [c.predict(model) for c in cases]
            out[sid] = sum(vals) / len(vals)
        return out

    def affected_stations(self, touched_edges: set[str]) -> set[str]:
        """依赖边与被触碰边有交集的站点才需要重新发布评估。"""
        touched = set(touched_edges)
        return {sid for sid in self.stations if set(self.dep_edges(sid)) & touched}


@dataclass(slots=True)
class StationEval:
    eval_id: str
    station_id: str
    version: int
    prediction: float
    weights_hash: str
    revision: int
    created_at: str
    checkpoint_id: str | None = None
    basis: str = "published"  # published | restored

    def to_dict(self) -> dict[str, Any]:
        return {
            "eval_id": self.eval_id,
            "station_id": self.station_id,
            "version": self.version,
            "prediction": self.prediction,
            "weights_hash": self.weights_hash,
            "revision": self.revision,
            "created_at": self.created_at,
            "checkpoint_id": self.checkpoint_id,
            "basis": self.basis,
        }


class EvalRegistry:
    """站点评估发布台账：每站保留全部版本，latest 指向当前发布。"""

    def __init__(self) -> None:
        self.latest: dict[str, StationEval] = {}
        self.history: dict[str, list[StationEval]] = {}

    def publish(
        self,
        station_id: str,
        prediction: float,
        *,
        revision: int,
        weights_hash_value: str,
        checkpoint_id: str | None = None,
        at: str | None = None,
        basis: str = "published",
        force_new_version: bool = False,
    ) -> StationEval:
        at = at or now_iso()
        prev = self.latest.get(station_id)
        if prev is not None and not force_new_version:
            same_value = abs(prev.prediction - prediction) < 1e-12
            same_rev = prev.revision == revision
            same_hash = prev.weights_hash == weights_hash_value
            if same_value and same_rev and same_hash:
                return prev
        version = (prev.version + 1) if prev else 1
        ev = StationEval(
            eval_id=f"EVAL-{station_id}-v{version:02d}",
            station_id=station_id,
            version=version,
            prediction=float(prediction),
            weights_hash=weights_hash_value,
            revision=revision,
            created_at=at,
            checkpoint_id=checkpoint_id,
            basis=basis,
        )
        self.latest[station_id] = ev
        self.history.setdefault(station_id, []).append(ev)
        return ev

    def publish_predictions(
        self,
        predictions: dict[str, float],
        *,
        revision: int,
        weights_hash_value: str,
        stations: set[str] | None = None,
        checkpoint_id: str | None = None,
        at: str | None = None,
        basis: str = "published",
    ) -> dict[str, StationEval]:
        """只发布 ``stations`` 子集中的站；其余站沿用原发布结果。"""
        target = set(predictions) if stations is None else set(stations)
        out: dict[str, StationEval] = {}
        for sid in sorted(target):
            out[sid] = self.publish(
                sid,
                predictions[sid],
                revision=revision,
                weights_hash_value=weights_hash_value,
                checkpoint_id=checkpoint_id,
                at=at,
                basis=basis,
            )
        return out

    def get(self, station_id: str) -> StationEval | None:
        return self.latest.get(station_id)

    def all_latest(self) -> dict[str, StationEval]:
        return dict(self.latest)

    def version_table(self) -> list[dict[str, Any]]:
        return [self.latest[s].to_dict() for s in sorted(self.latest)]
