"""路网拓扑：实体站、有向边、车次行程（一盘行程带）。

物理边 ``Edge`` 是线路上相邻实体站之间的有向区间（如 ``L1|S01>S02``）；
一趟车 ``Trip`` 按停靠顺序引用若干物理边。同一线路上时刻不同的两班真车
（G101 08:00 与 G103 08:14）拥有不同的 ``trip_key`` 与各自的行程详情，
不会被去重合并；新导入事件中出现的未知车次会被识别为新加开班次并自动建图。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable

from .model import fingerprint_of, trip_key_of


def edge_id(line_id: str, from_station: str, to_station: str) -> str:
    """物理/行程区间边的稳定编号：``线路|起点>终点``。"""
    return f"{line_id}|{from_station}>{to_station}"


@dataclass(slots=True)
class Station:
    station_id: str
    name: str = ""
    line_id: str = ""

    @property
    def display(self) -> str:
        return f"{self.station_id} {self.name}".strip() if self.name else self.station_id


@dataclass(frozen=True, slots=True)
class Edge:
    edge_id: str
    line_id: str
    from_station: str
    to_station: str

    @property
    def label(self) -> str:
        return f"{self.from_station} → {self.to_station}"


@dataclass(slots=True)
class Trip:
    """一班真实车次（含加班车）。"""

    line_id: str
    train_no: str
    depart_time: str
    stops: list[str]
    service_day: str = ""
    name: str = ""
    capacity: int = 0
    status: str = "scheduled"  # scheduled | extra（新加开） | discovered（事件发现）
    trip_id: str = ""
    content_fp: str = ""

    def __post_init__(self) -> None:
        if not self.trip_id:
            self.trip_id = f"{self.line_id}:{self.train_no}@{self.depart_time}"
        if not self.content_fp:
            self.content_fp = fingerprint_of(self.line_id, self.train_no, self.depart_time,
                                             self.service_day, *self.stops)

    @property
    def trip_key(self) -> tuple[str, str, str, str]:
        return trip_key_of(self.line_id, self.train_no, self.depart_time, self.service_day)

    @property
    def edge_ids(self) -> list[str]:
        return [edge_id(self.line_id, a, b) for a, b in zip(self.stops, self.stops[1:])]

    def edges(self) -> list[Edge]:
        return [Edge(edge_id(self.line_id, a, b), self.line_id, a, b)
                for a, b in zip(self.stops, self.stops[1:])]

    def edge_for_station(self, station_id: str, kind: str) -> str:
        """更正归属时按实体站在新车次停靠序列中的实际位置映射边。"""
        k = self.stop_index_of(station_id)
        return self.edge_for_event(station_id, k, kind)

    def stop_index_of(self, station_id: str) -> int:
        return self.stops.index(station_id)

    def edge_for_event(self, station_id: str, stop_index: int, kind: str) -> str:
        """把一次上下车事件映射到它所加载的物理边。

        * 上车（board）在停靠位 k：加载驶出区间 k（stop[k] → stop[k+1]）；
        * 下车（alight）在停靠位 k：加载驶入区间 k-1（stop[k-1] → stop[k]）。
        """
        if kind == "board":
            if not (0 <= stop_index < len(self.stops) - 1):
                raise ValueError(
                    f"上车事件站位越界: {self.train_no} {self.depart_time} "
                    f"station={station_id} k={stop_index} stops={self.stops}"
                )
            if self.stops[stop_index] != station_id:
                raise ValueError(
                    f"事件站与停靠序列不符: {self.train_no} {self.depart_time} "
                    f"station={station_id} k={stop_index} 实际={self.stops[stop_index]}"
                )
            return edge_id(self.line_id, self.stops[stop_index], self.stops[stop_index + 1])
        if kind == "alight":
            if not (1 <= stop_index < len(self.stops)):
                raise ValueError(
                    f"下车事件站位越界: {self.train_no} {self.depart_time} "
                    f"station={station_id} k={stop_index} stops={self.stops}"
                )
            if self.stops[stop_index] != station_id:
                raise ValueError(
                    f"事件站与停靠序列不符: {self.train_no} {self.depart_time} "
                    f"station={station_id} k={stop_index} 实际={self.stops[stop_index]}"
                )
            return edge_id(self.line_id, self.stops[stop_index - 1], self.stops[stop_index])
        raise ValueError(f"未知上下车类型: {kind!r}")


class RoadNetwork:
    """实体站 + 物理边 + 车次行程的注册表。"""

    def __init__(self) -> None:
        self.stations: dict[str, Station] = {}
        self.edges: dict[str, Edge] = {}
        self.trips: dict[tuple[str, str, str, str], Trip] = {}
        self._train_index: dict[tuple[str, str], list[tuple[tuple, Trip]]] = {}
        # 事件发现的未知车次：trip_key -> {stop_index: station_id}
        self._pending_stops: dict[tuple, dict[int, str]] = {}
        self._pending_meta: dict[tuple, dict[str, Any]] = {}

    @staticmethod
    def edge_id(line_id: str, from_station: str, to_station: str) -> str:
        return f"{line_id}|{from_station}>{to_station}"

    def add_station(self, station_id: str, name: str = "", line_id: str = "") -> Station:
        st = self.stations.get(station_id)
        if st is None:
            st = Station(station_id=station_id, name=name or station_id, line_id=line_id)
            self.stations[station_id] = st
        elif name and not st.name:
            st.name = name
        return st

    def add_edge(self, edge: Edge) -> Edge:
        self.edges[edge.edge_id] = edge
        self.add_station(edge.from_station, line_id=edge.line_id)
        self.add_station(edge.to_station, line_id=edge.line_id)
        return edge

    def register_trip(self, trip: Trip, *, rebuild_edges: bool = True) -> Trip:
        key = trip.trip_key
        self.trips[key] = trip
        for sid in trip.stops:
            self.add_station(sid, line_id=trip.line_id)
        if rebuild_edges:
            for e in trip.edges():
                self.add_edge(e)
        idx_key = (trip.train_no, trip.depart_time)
        bucket = self._train_index.setdefault(idx_key, [])
        if not any(k == key for k, _ in bucket):
            bucket.append((key, trip))
        return trip

    def get_trip(self, key: tuple[str, str, str, str]) -> Trip | None:
        return self.trips.get(key)

    def find_trips(self, train_no: str, depart_time: str | None = None) -> list[Trip]:
        """按车次号（可加时刻）反查；时刻不同的并行真车会分别返回。"""
        if depart_time is not None:
            out: list[Trip] = []
            for (tn, tm), bucket in self._train_index.items():
                if tn == train_no and tm == depart_time:
                    out.extend(t for _, t in bucket)
            return sorted(out, key=lambda t: t.line_id)
        out = [t for (tn, _), bucket in self._train_index.items() if tn == train_no
               for _, t in bucket]
        return sorted(out, key=lambda t: (t.depart_time, t.line_id))

    def all_trips(self) -> list[Trip]:
        return sorted(self.trips.values(), key=lambda t: (t.depart_time, t.line_id, t.train_no))

    def edge_ids(self) -> list[str]:
        return sorted(self.edges)

    def incident_edge_ids(self, station_id: str) -> list[str]:
        return sorted(
            e.edge_id for e in self.edges.values()
            if e.from_station == station_id or e.to_station == station_id
        )

    # ---- 事件驱动的新车次发现 ----
    def note_event_stop(self, key: tuple[str, str, str, str], stop_index: int,
                        station_id: str, *, capacity: int = 0, status_hint: str = "") -> None:
        self.add_station(station_id, line_id=key[0])
        slot = self._pending_stops.setdefault(key, {})
        old = slot.get(stop_index)
        if old is not None and old != station_id:
            raise ValueError(
                f"同一车次停靠位 {stop_index} 出现冲突站点: {old} != {station_id} (key={key})"
            )
        slot[stop_index] = station_id
        meta = self._pending_meta.setdefault(key, {"capacity": 0, "status": ""})
        if capacity:
            meta["capacity"] = max(meta["capacity"], int(capacity))
        if status_hint:
            meta["status"] = status_hint

    def finalize_discovered_trips(self, *, default_status: str = "discovered") -> list[Trip]:
        """把事件中收集到的停靠位落成完整车次与边。"""
        created: list[Trip] = []
        for key, slots in list(self._pending_stops.items()):
            if key in self.trips:
                continue
            if not slots:
                continue
            indices = sorted(slots)
            stops = [slots[i] for i in indices]
            line_id, train_no, depart_time, service_day = key
            meta = self._pending_meta.get(key, {})
            status = meta.get("status") or default_status
            trip = Trip(
                line_id=line_id,
                train_no=train_no,
                depart_time=depart_time,
                stops=stops,
                service_day=service_day,
                capacity=int(meta.get("capacity", 0) or 0),
                status=status,
                name=f"{'新加开' if status == 'extra' else '新发现'}车次 {train_no}",
            )
            self.register_trip(trip)
            created.append(trip)
        self._pending_stops.clear()
        self._pending_meta.clear()
        return created

    def capacity_total(self, *, include_status: Iterable[str] | None = None) -> int:
        """运力合计（座位/定员口径）；加班车与新发现班次照常计入。"""
        statuses = set(include_status) if include_status is not None else None
        return sum(t.capacity for t in self.trips.values()
                   if statuses is None or t.status in statuses)

    def capacity_by_trip(self) -> list[dict]:
        return [
            {
                "trip_id": t.trip_id,
                "line_id": t.line_id,
                "train_no": t.train_no,
                "depart_time": t.depart_time,
                "status": t.status,
                "capacity": t.capacity,
                "stops": list(t.stops),
                "edges": t.edge_ids,
            }
            for t in self.all_trips()
        ]
