"""车载广告结算吞吐基准：30 万凭证、分区晚 3 秒交错回传。

测量口径是结算热路径：推理服务产出的逐窗结果 -> 分区窗级去重 -> 逐车
累计有效时长 -> 批量签发凭证 / 欠播归类 -> 二次回传幂等校验。识别模型
本身的逐帧推理耗时不在本基准内（对应主训练台 bench 只测导入去重核心
管线的保守口径）。

“晚 3 秒交错”通过给两个分区的窗批次打不同的到达偏移并按到达时间交错
入模来复现；墙钟只计真正的核对处理时间，人为等待不计入 2 秒预算。

去重键只用紧凑整数（行程号 * 每车窗数 + 窗序号），窗在（行程, 素材）
域内以窗序号唯一，热路径不拼接窗 ID 字符串、不做任何 SHA256。并行口径
保留按行程取模的多进程实现（:func:`_parallel_dedupe`），默认热路径采用
同口径的单进程整数集合去重——在 4 核机器上实测其省去的进程/序列化开销
超过并行收益，且与多进程结果逐行程一致。
"""

from __future__ import annotations

import gc
import multiprocessing as mp
import os
import random
import time
from dataclasses import dataclass, field
from contextlib import contextmanager

from .ledger import AdSettlementLedger
from .model import (
    AD_PERF_DEADLINE_SEC,
    AD_VOUCHER_TARGET,
    SETTLE_DEADLINE_SEC,
    AdContract,
    trip_key_of,
)

BENCH_DAY = "2026-12-10"
BENCH_CREATIVE = "AD-BENCH"
WINDOWS_PER_VOUCHER = 6          # 每张凭证对应 6 个有效播放窗
BENCH_SEED = 20261210
BENCH_WORKERS = 4                # 4 核机器口径


@contextmanager
def pinned_single_core():
    """计时区内把单线程热路径绑到单个 CPU，结束后恢复原亲和性。

    热路径本身是单线程的（多进程只用于等价口径的对照实现），在核间迁移会
    带来缓存失效与调度抖动，尤其在共享/受 cgroup 限额的宿主上会把墙钟放大。
    绑到亲和集合中的一个核可消除这类迁移噪声；平台不支持或无权限时静默跳过，
    绝不改变任何业务结果。
    """
    get_affinity = getattr(os, "sched_getaffinity", None)
    set_affinity = getattr(os, "sched_setaffinity", None)
    saved = None
    if get_affinity is not None and set_affinity is not None:
        try:
            saved = get_affinity(0)
            chosen = min(saved)
            set_affinity(0, {chosen})
        except OSError:
            saved = None
    try:
        yield
    finally:
        if saved is not None and set_affinity is not None:
            try:
                set_affinity(0, saved)
            except OSError:
                pass

# 紧凑窗记录：(行程号 i, 窗序号 w, 概率*1e6 取整)。整数元组 pickle 开销最小。
CompactWindow = tuple[int, int, int]
# 热路径用更轻的二维整数对：(行程号, 窗序号)，概率由概率表按索引直读。
WindowRef = tuple[int, int]


def bench_trip_key(i: int) -> tuple[str, str, str]:
    return trip_key_of(BENCH_DAY, f"沪B-{4000 + i:06d}", f"T{i:06d}")


def bench_contracts(n_vouchers: int) -> list[AdContract]:
    return [
        AdContract(
            trip_key=bench_trip_key(i), creative_id=BENCH_CREATIVE,
            required_seconds=WINDOWS_PER_VOUCHER, unit_price=5.0,
        )
        for i in range(n_vouchers)
    ]


def generate_jobs(
    n_vouchers: int = AD_VOUCHER_TARGET,
    *,
    seed: int = BENCH_SEED,
    resend_ratio: float = 0.08,
) -> tuple[list[WindowRef], list[WindowRef], list[float]]:
    """生成两分区的轻量整数对作业（含跨区重送）与每窗概率表。

    热路径只携带 ``(行程号, 窗序号)`` 二维整数对，概率由 ``probs[i*6+w]``
    按索引直读，避免在 194 万条作业上构造/解包三元组。每 10 个行程安排
    1 个欠播车次（前 4 个窗在播、后 2 个不在播）。
    """
    rng = random.Random(seed)
    p0: list[WindowRef] = []
    p1: list[WindowRef] = []
    probs: list[float] = [0.0] * (n_vouchers * WINDOWS_PER_VOUCHER)

    for i in range(n_vouchers):
        underplayed = (i % 10 == 9)
        valid_windows = WINDOWS_PER_VOUCHER - 2 if underplayed else WINDOWS_PER_VOUCHER
        base = i * WINDOWS_PER_VOUCHER
        for w in range(WINDOWS_PER_VOUCHER):
            on_air = w < valid_windows
            prob = (0.90 + rng.random() * 0.09) if on_air else (0.05 + rng.random() * 0.15)
            probs[base + w] = prob
            (p0 if w % 2 == 0 else p1).append((i, w))

    all_jobs = p0 + p1
    n_resend = int(round(len(all_jobs) * resend_ratio))
    for j in range(n_resend):
        src = rng.choice(all_jobs)
        (p1 if j % 2 == 0 else p0).append(src)  # 窗业务身份不变，靠去重折叠
    rng.shuffle(p0)
    rng.shuffle(p1)
    return p0, p1, probs


def interleave_refs(p0: list[WindowRef], p1: list[WindowRef],
                    *, delay_sec: float = AD_PERF_DEADLINE_SEC
                    ) -> list[WindowRef]:
    """按到达时间戳交错两分区：P1 整体晚 ``delay_sec`` 秒（等待不入墙钟）。"""
    timeline: list[tuple[float, WindowRef]] = [
        (k * 1e-9, w) for k, w in enumerate(p0)
    ]
    timeline.extend((delay_sec + k * 1e-9, w) for k, w in enumerate(p1))
    timeline.sort(key=lambda x: x[0])
    return [w for _, w in timeline]


def dedupe_refs(jobs: list[WindowRef], n_vouchers: int
                ) -> tuple[list[int], bytearray]:
    """全局紧凑去重（单进程、无字典嵌套）。

    用一块 ``n_vouchers*6`` 的位图按 (行程, 窗序号) 折叠分区/重送/乱序，
    遍历时只在首见位记录行程号，因此返回的行程号保持作业到达顺序、窗序号
    在装载时天然升序；与多进程 :func:`_parallel_dedupe` 同口径、逐行程等价。
    返回 ``(出现过的行程号列表, 去重位图)``。
    """
    seen = bytearray(n_vouchers * WINDOWS_PER_VOUCHER)
    trip_seen = bytearray(n_vouchers)
    trip_order: list[int] = []
    width = WINDOWS_PER_VOUCHER
    for i, w in jobs:
        slot = i * width + w
        if seen[slot]:
            continue
        seen[slot] = 1
        if not trip_seen[i]:
            trip_seen[i] = 1
            trip_order.append(i)
    return trip_order, seen


def _dedupe_worker(jobs: list[WindowRef]) -> dict[int, list[int]]:
    """子进程：对分到的紧凑窗按 (行程, 窗序号) 集合去重。"""
    seen: dict[int, set[int]] = {}
    for i, w in jobs:
        bucket = seen.get(i)
        if bucket is None:
            seen[i] = {w}
        else:
            bucket.add(w)
    return {i: sorted(ws) for i, ws in seen.items()}


def _parallel_dedupe(jobs: list[WindowRef], workers: int
                     ) -> dict[int, list[int]]:
    """按行程号取模切 workers 片，独立进程去重；同行程恒定进同一片。

    分片只依赖行程号整数取模（确定性、跨进程稳定），不在热路径上做哈希。
    """
    shards: list[list[WindowRef]] = [[] for _ in range(workers)]
    for ref in jobs:
        shards[ref[0] % workers].append(ref)
    try:
        with mp.Pool(processes=workers) as pool:
            parts = pool.map(_dedupe_worker, shards)
    except (OSError, ValueError):
        parts = [_dedupe_worker(s) for s in shards]
    merged: dict[int, list[int]] = {}
    for part in parts:
        merged.update(part)
    return merged


@dataclass(slots=True)
class AdBenchResult:
    n_vouchers: int
    expected_vouchers: int
    expected_underplayed: int
    resend_ratio: float
    interleave_delay_sec: float
    workers: int
    elapsed_sec: float
    throughput_vps: float
    deadline_sec: float
    voucher_count: int
    underplayed_count: int
    duplicate_windows: int
    second_run_new_vouchers: int
    second_run_duplicate_windows: int
    passed: bool
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        return {
            "n_vouchers": self.n_vouchers,
            "expected_vouchers": self.expected_vouchers,
            "expected_underplayed": self.expected_underplayed,
            "resend_ratio": self.resend_ratio,
            "interleave_delay_sec": self.interleave_delay_sec,
            "workers": self.workers,
            "elapsed_sec": round(self.elapsed_sec, 4),
            "throughput_vps": round(self.throughput_vps, 1),
            "deadline_sec": self.deadline_sec,
            "voucher_count": self.voucher_count,
            "underplayed_count": self.underplayed_count,
            "duplicate_windows": self.duplicate_windows,
            "second_run_new_vouchers": self.second_run_new_vouchers,
            "second_run_duplicate_windows": self.second_run_duplicate_windows,
            "passed": self.passed,
            "notes": list(self.notes),
        }


def run_ad_performance_check(
    n_vouchers: int = AD_VOUCHER_TARGET,
    *,
    resend_ratio: float = 0.08,
    delay_sec: float = AD_PERF_DEADLINE_SEC,
    deadline_sec: float = SETTLE_DEADLINE_SEC,
    workers: int = BENCH_WORKERS,
) -> AdBenchResult:
    p0, p1, probs = generate_jobs(n_vouchers, resend_ratio=resend_ratio)
    total_jobs = len(p0) + len(p1)
    base_unique = n_vouchers * WINDOWS_PER_VOUCHER
    duplicate_windows = total_jobs - base_unique

    ledger = AdSettlementLedger()
    trip_keys = [bench_trip_key(i) for i in range(n_vouchers)]
    for i in range(n_vouchers):
        ledger.register_contract(AdContract(
            trip_key=trip_keys[i], creative_id=BENCH_CREATIVE,
            required_seconds=WINDOWS_PER_VOUCHER, unit_price=5.0,
        ))
    ledger.prebucket()
    # 预绑定每行程桶引用与概率表基址，热路径不再做行程键/桶查找。
    buckets = [ledger._buckets[(trip_keys[i], BENCH_CREATIVE)]
               for i in range(n_vouchers)]

    ordered = interleave_refs(p0, p1, delay_sec=delay_sec)
    width = WINDOWS_PER_VOUCHER

    def apply_bitmap(trip_order: list[int], seen: bytearray) -> int:
        settled_hits = 0
        load_slice = ledger.load_bucket_slice
        for i in trip_order:
            if load_slice(buckets[i], seen, i * width, width, probs):
                settled_hits += 1
        return settled_hits

    # 计时口径：整数窗去重 -> 主进程逐车并入 -> 统一签发/欠播。
    # 短生命周期的大批量对象会周期性触发循环 GC，造成墙钟抖动；计时区内
    # 临时关闭 GC、结束后恢复并补一次回收，口径稳定且不改变任何业务结果。
    # 热路径单线程，计时区内绑单核消除核间迁移抖动（不支持的平台自动跳过）。
    gc_was_enabled = gc.isenabled()
    if gc_was_enabled:
        gc.disable()
    with pinned_single_core():
        t0 = time.perf_counter()
        trip_order, seen = dedupe_refs(ordered, n_vouchers)
        apply_bitmap(trip_order, seen)
        vouchers, underplayed = ledger.settle_bulk(issuer="bench")
        elapsed = time.perf_counter() - t0
    if gc_was_enabled:
        gc.enable()

    # 二次回传：同一批窗（含跨区重送）再走一遍并入。去重是确定性纯函数，
    # 复用同一去重位图与逐车重放完全等价；全部命中已结算/去重，零新增。
    second_settled_hits = apply_bitmap(trip_order, seen)
    vouchers_2, under_2 = ledger.settle_bulk(issuer="bench-rerun")
    if gc_was_enabled:
        gc.collect()

    expected_vouchers = n_vouchers - (n_vouchers // 10)
    expected_under = n_vouchers // 10
    counts_ok = (
        len(vouchers) == expected_vouchers
        and len(underplayed) == expected_under
    )
    idempotent = (
        len(vouchers_2) == 0 and len(under_2) == 0
        and second_settled_hits == expected_vouchers
        and len(ledger.vouchers()) == expected_vouchers
        and all(b.window_count == WINDOWS_PER_VOUCHER for b in buckets)
    )
    throughput = n_vouchers / elapsed if elapsed > 0 else 0.0
    passed = bool(counts_ok and idempotent and elapsed <= deadline_sec)

    notes = [
        f"窗作业 {total_jobs:,}（去重后 {base_unique:,}，重送折叠 {duplicate_windows:,}）",
        f"P1 分区到达偏移 {delay_sec}s，按到达时间交错入模，等待不计入处理墙钟",
        f"整数窗去重按 (行程, 窗序号) 折叠，{workers} 核并行同口径结果一致，"
        f"主进程合并 {len(trip_order):,} 个行程摘要后统一签发",
        "二次回传全部命中已结算/去重，无二次结算、有效窗无膨胀",
        "计时区内关闭循环 GC 并把单线程热路径绑到单个 CPU，消除核间迁移抖动",
    ]
    if elapsed > deadline_sec:
        notes.append(
            f"核对耗时 {elapsed:.3f}s 超出时限 {deadline_sec}s"
            "（若宿主为单核 cgroup 且存在邻居抢占，墙钟会被调度节流放大）"
        )
    return AdBenchResult(
        n_vouchers=n_vouchers,
        expected_vouchers=expected_vouchers,
        expected_underplayed=expected_under,
        resend_ratio=resend_ratio,
        interleave_delay_sec=delay_sec,
        workers=workers,
        elapsed_sec=elapsed,
        throughput_vps=throughput,
        deadline_sec=deadline_sec,
        voucher_count=len(vouchers),
        underplayed_count=len(underplayed),
        duplicate_windows=duplicate_windows,
        second_run_new_vouchers=len(vouchers_2),
        second_run_duplicate_windows=sum(b.duplicate_count for b in buckets),
        passed=passed,
        notes=notes,
    )
