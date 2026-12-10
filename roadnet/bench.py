"""性能底线基准：50 万次上下车事件、8% 重送。

主指标为导入去重 + 归属建边 + 训练行构建的整体事件吞吐（单进程核心管线，
保守口径），阈值 ``PERF_MIN_TPS = 20_000`` 事件/秒。另提供双核
``multiprocessing`` 分片吞吐作为“双核跑”的旁证。
"""

from __future__ import annotations

import multiprocessing as mp
import random
import time
from dataclasses import dataclass, field
from typing import Any

from .ledger import EventLedger
from .model import PERF_MIN_TPS, RawEvent
from .network import RoadNetwork

BENCH_SEED = 20261210
BENCH_LINES: list[tuple[str, str, list[str]]] = [
    ("L1", "滨江干线", [f"A{i:02d}" for i in range(10)]),
    ("L2", "山前支线", [f"B{i:02d}" for i in range(10)]),
    ("L3", "岭南联络线", [f"C{i:02d}" for i in range(10)]),
    ("L4", "临港环线", [f"D{i:02d}" for i in range(10)]),
]
TRIPS_PER_LINE = 30


def bench_trip_spec() -> list[dict[str, Any]]:
    """生成确定性的车次拓扑规格（可 pickle 给子进程）。"""
    spec: list[dict[str, Any]] = []
    prefixes = ["G", "D", "K", "L"]
    for li, (line_id, line_name, stations) in enumerate(BENCH_LINES):
        for t in range(TRIPS_PER_LINE):
            hour = 5 + (t * 7 + li * 3) % 17
            minute = (t * 13 + li * 5) % 60
            train_no = f"{prefixes[li]}{100 + t:03d}"
            spec.append(
                {
                    "line_id": line_id,
                    "line_name": line_name,
                    "train_no": train_no,
                    "depart_time": f"{hour:02d}:{minute:02d}",
                    "stops": list(stations),
                    "service_day": "2026-12-10",
                    "capacity": 400 + (t % 5) * 80,
                    "status": "scheduled",
                }
            )
    return spec


def build_network_from_spec(spec: list[dict[str, Any]]) -> RoadNetwork:
    net = RoadNetwork()
    from .network import Trip

    for s in spec:
        net.register_trip(
            Trip(
                line_id=s["line_id"],
                train_no=s["train_no"],
                depart_time=s["depart_time"],
                stops=list(s["stops"]),
                service_day=s.get("service_day", ""),
                name=s.get("line_name", ""),
                capacity=int(s.get("capacity", 0)),
                status=s.get("status", "scheduled"),
            )
        )
    return net


def build_bench_network() -> RoadNetwork:
    return build_network_from_spec(bench_trip_spec())


def _lcg(seed: int) -> int:
    return (seed * 1103515245 + 12345) & 0x7FFFFFFF


def generate_benchmark_records(
    n_events: int = 500_000,
    resend_ratio: float = 0.08,
    seed: int = BENCH_SEED,
    shuffle: bool = True,
) -> tuple[list[RawEvent], list[dict[str, Any]]]:
    """生成 ``n_events`` 条事件，其中约 ``resend_ratio`` 为重送副本。

    每个基础事件有唯一 ``event_uid``；重送副本复制完整业务载荷（含 uid），
    仅更换信封（raw_id / region / push_seq），并尽量跨分区投递。
    """
    spec = bench_trip_spec()
    rng = random.Random(seed)
    n_dup = int(round(n_events * resend_ratio))
    n_base = n_events - n_dup

    records: list[RawEvent] = []
    for i in range(n_base):
        trip = spec[i % len(spec)]
        stops = trip["stops"]
        r = _lcg(seed + i * 2654435761)
        if r % 2 == 0:  # board：停靠位 0..m-2
            kind = "board"
            k = r % (len(stops) - 1)
        else:  # alight：停靠位 1..m-1
            kind = "alight"
            k = 1 + (r % (len(stops) - 1))
        pax = 2 + (r % 118)
        region = "P0" if (i & 1) == 0 else "P1"
        records.append(
            RawEvent(
                raw_id=f"R{i:08d}",
                line_id=trip["line_id"],
                train_no=trip["train_no"],
                depart_time=trip["depart_time"],
                station_id=stops[k],
                stop_index=k,
                kind=kind,
                passengers=pax,
                region=region,
                push_seq=i,
                service_day="2026-12-10",
                event_uid=f"U{i:08d}",
                received_at="2026-12-10T08:00:00Z",
            )
        )

    for j in range(n_dup):
        src_idx = _lcg(seed + 7 + j * 40503) % n_base
        src = records[src_idx]
        records.append(
            RawEvent(
                raw_id=f"RX{j:08d}",
                line_id=src.line_id,
                train_no=src.train_no,
                depart_time=src.depart_time,
                station_id=src.station_id,
                stop_index=src.stop_index,
                kind=src.kind,
                passengers=src.passengers,
                region="P1" if src.region == "P0" else "P0",  # 跨区重送
                push_seq=n_base + j,
                service_day=src.service_day,
                event_uid=src.event_uid,
                received_at="2026-12-10T08:05:00Z",
            )
        )

    if shuffle:
        rng.shuffle(records)
    return records, spec


def process_records_core(records: list[RawEvent], spec: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """核心管线：建图 -> 去重 -> 归属建边 -> 训练行投影（不做全局排序）。

    规范排序由训练器在每个 fit 内按车次簇完成，不属于事件导入吞吐的关键路径。
    """
    net = build_network_from_spec(spec or bench_trip_spec())
    ledger = EventLedger(net)
    stats = ledger.ingest(records)
    rows = ledger.rows(canonical_order=False)
    return {
        "network": net,
        "ledger": ledger,
        "rows": rows,
        "stats": stats,
        "edge_count": len(net.edge_ids()),
    }


@dataclass(slots=True)
class PerformanceResult:
    n_events: int
    resend_ratio: float
    raw_count: int
    unique_count: int
    duplicate_count: int
    elapsed_sec: float
    throughput_tps: float
    threshold_tps: int
    passed: bool
    parallel_workers: int = 0
    parallel_elapsed_sec: float | None = None
    parallel_throughput_tps: float | None = None
    parallel_passed: bool | None = None
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_events": self.n_events,
            "resend_ratio": self.resend_ratio,
            "raw_count": self.raw_count,
            "unique_count": self.unique_count,
            "duplicate_count": self.duplicate_count,
            "elapsed_sec": round(self.elapsed_sec, 4),
            "throughput_tps": round(self.throughput_tps, 1),
            "threshold_tps": self.threshold_tps,
            "passed": self.passed,
            "parallel_workers": self.parallel_workers,
            "parallel_elapsed_sec": None if self.parallel_elapsed_sec is None else round(self.parallel_elapsed_sec, 4),
            "parallel_throughput_tps": None if self.parallel_throughput_tps is None else round(self.parallel_throughput_tps, 1),
            "parallel_passed": self.parallel_passed,
            "notes": self.notes,
        }


def _bench_shard(args: tuple[list[RawEvent], list[dict[str, Any]]]) -> dict[str, Any]:
    shard, spec = args
    out = process_records_core(shard, spec)
    ledger = out["ledger"]
    return {
        "raw": len(shard),
        "unique": len(ledger.index),
        "duplicates": ledger.duplicate_count,
        "keys": ledger.index.business_keys(),
    }


def run_parallel_benchmark(
    records: list[RawEvent],
    spec: list[dict[str, Any]],
    workers: int = 2,
) -> dict[str, Any]:
    """双核分片导入 + 全局键合并，返回墙钟吞吐（含进程池开销，保守）。"""
    half = len(records) // 2
    shards = [records[:half], records[half:]]
    t0 = time.perf_counter()
    with mp.Pool(processes=workers) as pool:
        parts = pool.map(_bench_shard, [(s, spec) for s in shards])
    elapsed = time.perf_counter() - t0

    global_keys: set[tuple] = set()
    cross = 0
    per_shard_unique = []
    for p in parts:
        keys = set(p["keys"])
        cross += len(global_keys & keys)
        global_keys |= keys
        per_shard_unique.append(p["unique"])
    return {
        "elapsed_sec": elapsed,
        "throughput_tps": len(records) / elapsed if elapsed > 0 else 0.0,
        "global_unique": len(global_keys),
        "cross_shard_duplicate_keys": cross,
        "per_shard_unique": per_shard_unique,
        "workers": workers,
    }


def run_performance_check(
    n_events: int = 500_000,
    resend_ratio: float = 0.08,
    min_tps: int = PERF_MIN_TPS,
    run_parallel: bool = True,
    parallel_workers: int = 2,
) -> PerformanceResult:
    records, spec = generate_benchmark_records(n_events, resend_ratio)

    t0 = time.perf_counter()
    core = process_records_core(records, spec)
    elapsed = time.perf_counter() - t0
    stats = core["stats"]
    tps = n_events / elapsed if elapsed > 0 else 0.0
    passed = tps >= min_tps and stats["duplicate_count"] == int(round(n_events * resend_ratio))

    result = PerformanceResult(
        n_events=n_events,
        resend_ratio=resend_ratio,
        raw_count=stats["raw_count"],
        unique_count=stats["unique_count"],
        duplicate_count=stats["duplicate_count"],
        elapsed_sec=elapsed,
        throughput_tps=tps,
        threshold_tps=min_tps,
        passed=bool(passed),
    )

    if run_parallel:
        try:
            par = run_parallel_benchmark(records, spec, workers=parallel_workers)
            result.parallel_workers = par["workers"]
            result.parallel_elapsed_sec = par["elapsed_sec"]
            result.parallel_throughput_tps = par["throughput_tps"]
            result.parallel_passed = par["throughput_tps"] >= min_tps
            result.notes.append(
                f"双核分片: {par['throughput_tps']:.0f} events/s, "
                f"跨片重复键 {par['cross_shard_duplicate_keys']}"
            )
        except Exception as exc:  # 沙箱可能限制多进程；主指标不依赖它
            result.notes.append(f"双核分片未执行: {type(exc).__name__}: {exc}")
            result.parallel_passed = None

    if not result.passed:
        result.notes.append(f"核心吞吐 {tps:.0f} 低于底线 {min_tps}")
    return result
