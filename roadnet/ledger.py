"""只追加事件账本、规范样本版本与车次归属更正。

更正不删除旧样本，而是为规范样本追加一条新的 ``AttributionRecord``：
旧归属（含旧边）保留在 ``attribution_history`` 与检查点快照中，训练时
只取当前版本的投影行，从而“撤销旧样本影响”可追溯、可重放。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Iterable

from .identity import DedupIndex
from .model import AttributionRecord, CanonicalSample, RawEvent, TrainRow
from .network import RoadNetwork


def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass(slots=True)
class CorrectionItem:
    sample_id: str
    fp: str
    old_trip_key: tuple[str, str, str, str]
    new_trip_key: tuple[str, str, str, str]
    old_edge_id: str
    new_edge_id: str
    old_version: int
    new_version: int
    station_id: str
    passengers: int


@dataclass(slots=True)
class Correction:
    correction_id: str
    revision: int
    at: str
    reason: str
    items: list[CorrectionItem] = field(default_factory=list)

    @property
    def touched_edges(self) -> set[str]:
        edges: set[str] = set()
        for it in self.items:
            edges.add(it.old_edge_id)
            edges.add(it.new_edge_id)
        return edges

    def to_dict(self) -> dict[str, Any]:
        return {
            "correction_id": self.correction_id,
            "revision": self.revision,
            "at": self.at,
            "reason": self.reason,
            "items": [
                {
                    "sample_id": i.sample_id,
                    "fp": i.fp,
                    "old_trip_key": list(i.old_trip_key),
                    "new_trip_key": list(i.new_trip_key),
                    "old_edge_id": i.old_edge_id,
                    "new_edge_id": i.new_edge_id,
                    "old_version": i.old_version,
                    "new_version": i.new_version,
                    "station_id": i.station_id,
                    "passengers": i.passengers,
                }
                for i in self.items
            ],
            "touched_edges": sorted(self.touched_edges),
        }


def assign_attributions(samples: list[CanonicalSample], network: RoadNetwork, at: str = "") -> None:
    """根据网络中的车次行程，为每个样本写入当前归属与训练边（首版）。"""
    stamped_at = at or now_iso()
    for s in samples:
        key = s.key
        trip_key = (key[0], key[1], key[2], key[3])
        trip = network.get_trip(trip_key)
        if trip is None:
            raise KeyError(f"样本 {s.sample_id} 的车次 {trip_key} 未在网络中建档")
        edge_id = trip.edge_for_event(s.station_id, s.stop_index, s.kind)
        record = AttributionRecord(
            version=1, trip_key=trip_key, edge_id=edge_id, at=stamped_at,
            reason="导入归属",
        )
        s.attribution = record
        s.attribution_history = [record]


def row_for_sample(s: CanonicalSample) -> TrainRow:
    assert s.attribution is not None
    return TrainRow(
        sample_id=s.sample_id,
        trip_key=s.attribution.trip_key,
        edge_id=s.attribution.edge_id,
        y=float(s.passengers),
        stop_index=s.stop_index,
        kind=s.kind,
    )


def canonical_row_order(rows: Iterable[TrainRow]) -> list[TrainRow]:
    """按真实车次簇集中排序：车次键 -> 停靠位 -> 类型 -> 样本号。

    集中式基准按此顺序累加梯度；分区侧各分片内部也使用同一规范顺序，
    使两场训练的求和结构尽可能一致。
    """
    return sorted(
        rows,
        key=lambda r: (r.trip_key, r.stop_index, r.kind, r.sample_id),
    )


class EventLedger:
    """原始事件 -> 规范样本 -> 版本/更正 的总账本。"""

    def __init__(self, network: RoadNetwork) -> None:
        self.network = network
        self.index = DedupIndex()
        self._by_id: dict[str, CanonicalSample] = {}
        self.corrections: list[Correction] = []
        self.revision = 0
        self._order = 0

    @property
    def raw_count(self) -> int:
        return self.index.raw_seen

    @property
    def duplicate_count(self) -> int:
        return self.index.duplicate_hits

    def samples(self) -> list[CanonicalSample]:
        return self.index.samples()

    def get_sample(self, sample_id: str) -> CanonicalSample:
        return self._by_id[sample_id]

    def ingest(self, records: Iterable[RawEvent], *, at: str = "") -> dict[str, int]:
        """导入一批事件：去重、事件驱动建图、写入首版归属。"""
        records = list(records)
        created_samples: list[CanonicalSample] = []
        for ev in records:
            self._order += 1
            sample, created = self.index.observe(ev, self._order)
            if created:
                self._by_id[sample.sample_id] = sample
                created_samples.append(sample)
                key = ev.trip_key()
                if self.network.get_trip(key) is None:
                    self.network.note_event_stop(
                        key, ev.stop_index, ev.station_id,
                        capacity=ev.train_capacity, status_hint=ev.train_status,
                    )
        self.network.finalize_discovered_trips()
        assign_attributions(created_samples, self.network, at=at)
        self.revision += 1
        return {
            "raw_count": len(records),
            "unique_count": len(self.index),
            "duplicate_count": self.index.duplicate_hits,
            "new_samples": len(created_samples),
            "revision": self.revision,
        }

    def rows(self, *, canonical_order: bool = True) -> list[TrainRow]:
        rows = [row_for_sample(s) for s in self.index.samples()]
        return canonical_row_order(rows) if canonical_order else rows

    def correct_attribution(
        self,
        sample_ids: list[str],
        new_trip_key: tuple[str, str, str, str],
        *,
        reason: str = "调度更正：车次归属修正",
        at: str | None = None,
        register_if_missing: bool = False,
    ) -> Correction:
        """把若干规范样本更正到另一车次，追加可追溯的新版本。"""
        at = at or now_iso()
        new_trip = self.network.get_trip(new_trip_key)
        if new_trip is None:
            if not register_if_missing:
                raise KeyError(f"更正目标车次 {new_trip_key} 不存在")
            # 目标车次由更正报文带入停靠信息时应已预先建档；这里不猜测。
            raise KeyError(f"更正目标车次 {new_trip_key} 不存在")

        self.revision += 1
        cid = f"CORR-{self.revision:04d}"
        items: list[CorrectionItem] = []
        for sid in sample_ids:
            s = self._by_id[sid]
            old = s.attribution
            assert old is not None
            # 更正到新车次后，停靠位按实体站在新行程中的序列重新定位，
            # 不能沿用旧车次的 stop_index（两班并行车停靠序列可能不同）。
            new_edge = new_trip.edge_for_station(s.station_id, s.kind)
            new_version = old.version + 1
            record = AttributionRecord(
                version=new_version,
                trip_key=new_trip_key,
                edge_id=new_edge,
                correction_id=cid,
                at=at,
                reason=reason,
            )
            s.attribution = record
            s.attribution_history.append(record)
            items.append(
                CorrectionItem(
                    sample_id=s.sample_id,
                    fp=s.fp,
                    old_trip_key=old.trip_key,
                    new_trip_key=new_trip_key,
                    old_edge_id=old.edge_id,
                    new_edge_id=new_edge,
                    old_version=old.version,
                    new_version=new_version,
                    station_id=s.station_id,
                    passengers=s.passengers,
                )
            )
        correction = Correction(
            correction_id=cid, revision=self.revision, at=at, reason=reason, items=items
        )
        self.corrections.append(correction)
        return correction

    def sample_snapshot_rows(self) -> list[dict[str, Any]]:
        """当前（含最新更正）训练行的可序列化快照。"""
        out = []
        for s in self.index.samples():
            a = s.attribution
            assert a is not None
            out.append(
                {
                    "sample_id": s.sample_id,
                    "fp": s.fp,
                    "version": a.version,
                    "trip_key": list(a.trip_key),
                    "edge_id": a.edge_id,
                    "station_id": s.station_id,
                    "stop_index": s.stop_index,
                    "kind": s.kind,
                    "passengers": s.passengers,
                }
            )
        return out
