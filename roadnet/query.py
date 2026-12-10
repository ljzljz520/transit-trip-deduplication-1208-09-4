"""按车次号 + 时刻反查行程边与训练贡献（含重送副本追溯）。"""

from __future__ import annotations

from typing import Any, Iterable

from .model import CanonicalSample
from .network import RoadNetwork


def trip_training_detail(
    network: RoadNetwork,
    samples: Iterable[CanonicalSample],
    train_no: str,
    depart_time: str | None = None,
) -> dict[str, Any]:
    """返回匹配车次的逐边训练明细。

    即使同一线路上有时刻相近的两班真车，也会按 ``(train_no, depart_time)``
    分别返回各自的行程、边、贡献样本与重送副本，供控制台逐个点开核对。
    """
    trips = network.find_trips(train_no, depart_time)
    sample_list = list(samples)
    result_trips: list[dict[str, Any]] = []

    for trip in trips:
        tk = trip.trip_key
        edges_out: list[dict[str, Any]] = []
        total_samples = 0
        total_copies = 0
        total_passengers = 0
        seen_regions: set[str] = set()

        for edge in trip.edges():
            contributors: list[dict[str, Any]] = []
            for s in sample_list:
                a = s.attribution
                if a is None or a.trip_key != tk or a.edge_id != edge.edge_id:
                    continue
                copies = [
                    {
                        "raw_id": c.raw_id,
                        "region": c.region,
                        "push_seq": c.push_seq,
                        "received_at": c.received_at,
                        "order_index": c.order_index,
                    }
                    for c in s.copies
                ]
                for c in s.copies:
                    seen_regions.add(c.region)
                total_copies += len(copies)
                total_samples += 1
                total_passengers += s.passengers
                contributors.append(
                    {
                        "sample_id": s.sample_id,
                        "fp": s.fp,
                        "event_uid": s.event_uid,
                        "station_id": s.station_id,
                        "stop_index": s.stop_index,
                        "kind": s.kind,
                        "passengers": s.passengers,
                        "attribution_version": a.version,
                        "correction_id": a.correction_id,
                        "copies": copies,
                        "copy_count": len(copies),
                    }
                )
            edges_out.append(
                {
                    "edge_id": edge.edge_id,
                    "from_station": edge.from_station,
                    "to_station": edge.to_station,
                    "label": edge.label,
                    "contributor_count": len(contributors),
                    "passenger_sum": sum(c["passengers"] for c in contributors),
                    "contributors": contributors,
                }
            )

        result_trips.append(
            {
                "trip_id": trip.trip_id,
                "line_id": trip.line_id,
                "train_no": trip.train_no,
                "depart_time": trip.depart_time,
                "service_day": trip.service_day,
                "status": trip.status,
                "name": trip.name,
                "capacity": trip.capacity,
                "stops": list(trip.stops),
                "edges": edges_out,
                "canonical_sample_count": total_samples,
                "push_copy_count": total_copies,
                "passenger_sum": total_passengers,
                "regions": sorted(r for r in seen_regions if r),
            }
        )

    return {
        "query": {"train_no": train_no, "depart_time": depart_time},
        "match_count": len(result_trips),
        "trips": result_trips,
    }
