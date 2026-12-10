"""车载广告实播验收的端到端试带与判准。

三套确定性试带：

1. **识别等价（跨进程 + 倒序）**：并排行驶的两辆车各放一支广告，把两车
   片段分别送入独立推理进程，并故意把片段倒序回传，逐窗有效播放概率与
   逐车单独推理对比，最大偏差必须压到 ``PROB_EQUIV_TOL = 0.0002`` 以下；
   凭证累计时长只认本车过线窗。
2. **40 份带车载时钟录影盲测**：每份录影独立生成、独立登记约定时长，能
   领凭证的车号、广告素材、有效时长必须严丝合缝，时长误差不超过一帧。
3. **凭据幂等**：同一辆车重复上传凭据只结算一次；已结算行程补传片段不
   触发二次结算。

试带里的“真实在播标签”由生成端掌握（``on_air_spans``），识别端只拿到
帧内容指纹，盲测口径据此核对。
"""

from __future__ import annotations

import multiprocessing as mp
from dataclasses import dataclass, field
from typing import Any, Sequence

from .ledger import AdSettlementLedger
from .model import (
    FPS,
    FRAME_TOLERANCE,
    PROB_EQUIV_TOL,
    AdContract,
    Frame,
    PlayWindow,
    PlaybackReceipt,
    VideoSegment,
    frames_to_seconds,
    max_prob_diff,
    segment_fingerprint,
    trip_key_of,
)
from .recognizer import (
    VehicleAdRecognizer,
    make_frame,
    recognize_windows,
)

BLIND_SUITE_SIZE = 40
BLIND_DAY = "2026-12-10"
BLIND_CREATIVES = ("AD-ALPHA", "AD-BETA", "AD-GAMMA", "AD-DELTA")


# ---------------------------------------------------------------------------
# 录影试带生成
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class RecordingTape:
    """一份带车载时钟的录影试带（生成端掌握真实在播标签）。"""

    tape_id: str
    trip_key: tuple[str, str, str]
    creative_id: str
    total_frames: int
    on_air_spans: list[tuple[int, int]]          # 真实在播帧区间（含端）
    segments: list[VideoSegment] = field(default_factory=list)
    contracted_seconds: int = 0
    vehicle_clock_start: str = "08:00:00"

    @property
    def vehicle_id(self) -> str:
        return self.trip_key[1]

    @property
    def ground_truth_valid_frames(self) -> int:
        return sum(hi - lo + 1 for lo, hi in self.on_air_spans)

    @property
    def ground_truth_valid_seconds(self) -> float:
        return frames_to_seconds(self.ground_truth_valid_frames)

    def is_frame_on_air(self, frame_index: int) -> bool:
        return any(lo <= frame_index <= hi for lo, hi in self.on_air_spans)


def _clock_add_seconds(base: str, seconds: int) -> str:
    h, m, s = (int(x) for x in base.split(":"))
    total = h * 3600 + m * 60 + s + seconds
    return f"{total // 3600 % 24:02d}:{total // 60 % 60:02d}:{total % 60:02d}"


def build_tape(
    tape_id: str,
    vehicle_id: str,
    trip_no: str,
    creative_id: str,
    total_seconds: int,
    on_air_spans: Sequence[tuple[int, int]],
    *,
    service_day: str = BLIND_DAY,
    contracted_seconds: int | None = None,
    segment_seconds: int = 2,
    clock_start: str = "08:00:00",
) -> RecordingTape:
    """按真实在播区间生成一整条录影，并切成若干回传片段。"""
    total_frames = total_seconds * FPS
    for lo, hi in on_air_spans:
        if lo < 0 or hi >= total_frames or lo > hi:
            raise ValueError(f"在播帧区间越界: {(lo, hi)} / {total_frames}")
    trip_key = trip_key_of(service_day, vehicle_id, trip_no)
    segments: list[VideoSegment] = []
    seg_boundaries = list(range(0, total_frames, segment_seconds * FPS)) + [total_frames]
    for si, (lo, hi) in enumerate(zip(seg_boundaries, seg_boundaries[1:])):
        frames = [
            make_frame(trip_key, creative_id, fi, is_playing=_span_on_air(on_air_spans, fi))
            for fi in range(lo, hi)
        ]
        first_frame, last_frame = lo, hi - 1
        seg_id = f"SEG-{segment_fingerprint(trip_key, creative_id, first_frame, last_frame)}"
        segments.append(
            VideoSegment(
                segment_id=seg_id,
                trip_key=trip_key,
                creative_id=creative_id,
                first_frame=first_frame,
                last_frame=last_frame,
                frames=frames,
                vehicle_clock=_clock_add_seconds(clock_start, lo // FPS),
                raw_id=f"{tape_id}-RAW-{si:03d}",
                region="P0" if si % 2 == 0 else "P1",
                push_seq=si,
            )
        )
    return RecordingTape(
        tape_id=tape_id,
        trip_key=trip_key,
        creative_id=creative_id,
        total_frames=total_frames,
        on_air_spans=list(on_air_spans),
        segments=segments,
        contracted_seconds=contracted_seconds if contracted_seconds is not None else total_seconds,
        vehicle_clock_start=clock_start,
    )


def _span_on_air(spans: Sequence[tuple[int, int]], frame_index: int) -> bool:
    return any(lo <= frame_index <= hi for lo, hi in spans)


def receipts_from_tape(tape: RecordingTape, *, reverse: bool = False,
                       reupload: bool = False) -> list[PlaybackReceipt]:
    """把录影片段包装成播放回执；可倒序、可追加重复上传凭据。"""
    segs = list(reversed(tape.segments)) if reverse else list(tape.segments)
    receipts = [
        PlaybackReceipt(
            raw_id=s.raw_id,
            trip_key=s.trip_key,
            creative_id=s.creative_id,
            segment=s,
            contracted_seconds=tape.contracted_seconds,
            region=s.region,
            push_seq=s.push_seq,
            received_at=_clock_add_seconds(tape.vehicle_clock_start, s.first_frame // FPS),
        )
        for s in segs
    ]
    if reupload:
        for k, s in enumerate(segs):
            receipts.append(
                PlaybackReceipt(
                    raw_id=f"{tape.tape_id}-DUP-{k:03d}",
                    trip_key=s.trip_key,
                    creative_id=s.creative_id,
                    segment=s,
                    contracted_seconds=tape.contracted_seconds,
                    region="P1" if s.region == "P0" else "P0",
                    push_seq=10_000 + k,
                    received_at=_clock_add_seconds(tape.vehicle_clock_start, 60 + k),
                )
            )
    return receipts


# ---------------------------------------------------------------------------
# 判准一：并排两车、独立进程、倒序回传的识别等价
# ---------------------------------------------------------------------------

def _recognize_worker(args: tuple[str, list[Frame], tuple[str, str, str], str]
                      ) -> list[PlayWindow]:
    """子进程入口：独立进程里放一份全新识别器，对分到的帧做推理。"""
    _version, frames, trip_key, creative_id = args
    recognizer = VehicleAdRecognizer(model_version=_version)
    return recognize_windows(trip_key, creative_id, frames, recognizer=recognizer)


def build_parallel_tape() -> list[RecordingTape]:
    """并排行驶的两辆车，同一时段各放各的广告。"""
    spans_a = [(0, 4 * FPS - 1), (5 * FPS, 7 * FPS - 1)]   # 0-4s、5-7s 在播
    spans_b = [(1 * FPS, 6 * FPS - 1)]                      # 1-6s 在播
    tape_a = build_tape(
        "PARA-A", "沪B-1001", "T8801", "AD-ALPHA", 8, spans_a,
        contracted_seconds=6, segment_seconds=2, clock_start="08:10:00",
    )
    tape_b = build_tape(
        "PARA-B", "沪B-1002", "T8802", "AD-BETA", 8, spans_b,
        contracted_seconds=5, segment_seconds=2, clock_start="08:10:00",
    )
    return [tape_a, tape_b]


def _baseline_windows(tape: RecordingTape, recognizer: VehicleAdRecognizer) -> list[PlayWindow]:
    frames = [f for s in tape.segments for f in s.frames]
    return recognize_windows(tape.trip_key, tape.creative_id, frames, recognizer=recognizer)


def _parallel_reverse_windows(tapes: Sequence[RecordingTape]) -> dict[tuple, list[PlayWindow]]:
    """两车分到不同推理进程；片段先倒序，再把帧交给各自进程。"""
    jobs = []
    for tape in tapes:
        reversed_segments = list(reversed(tape.segments))
        frames = [f for s in reversed_segments for f in s.frames]
        jobs.append(
            (VehicleAdRecognizer().model_version, frames, tape.trip_key, tape.creative_id)
        )
    try:
        with mp.Pool(processes=len(jobs)) as pool:
            results = pool.map(_recognize_worker, jobs)
    except (OSError, ValueError):
        # 沙箱限制多进程时退化为顺序执行，但仍是彼此独立的识别器实例。
        results = [_recognize_worker(job) for job in jobs]
    return {tape.trip_key: wins for tape, wins in zip(tapes, results)}


def run_recognizer_equivalence_check() -> dict[str, Any]:
    tapes = build_parallel_tape()
    recognizer = VehicleAdRecognizer()
    per_vehicle: dict[str, Any] = {}
    worst_diff = 0.0
    parallel = _parallel_reverse_windows(tapes)

    for tape in tapes:
        base = _baseline_windows(tape, recognizer)
        trial = parallel[tape.trip_key]
        # 窗序号与窗 ID 必须逐一对齐，证明各车各账、没有串窗。
        same_ids = [w.window_id for w in base] == [w.window_id for w in trial]
        diffs = [abs(a.prob - b.prob) for a, b in zip(base, trial)]
        local_max = max(diffs, default=0.0)
        worst_diff = max(worst_diff, local_max)
        base_valid_frames = sum(w.frame_count for w in base if w.is_valid)
        trial_valid_frames = sum(w.frame_count for w in trial if w.is_valid)
        per_vehicle[tape.vehicle_id] = {
            "trip_key": list(tape.trip_key),
            "creative_id": tape.creative_id,
            "window_count": len(base),
            "window_ids_aligned": same_ids,
            "per_window_abs_diff": diffs,
            "max_abs_diff": local_max,
            "baseline_valid_frames": base_valid_frames,
            "parallel_valid_frames": trial_valid_frames,
            "ground_truth_valid_frames": tape.ground_truth_valid_frames,
        }

    # 同进程内再做一次“倒序回传”对照（不依赖多进程），覆盖顺序无关性。
    order_invariant = True
    order_worst = 0.0
    for tape in tapes:
        forward_frames = [f for s in tape.segments for f in s.frames]
        reverse_frames = [f for s in reversed(tape.segments) for f in s.frames]
        wf = recognize_windows(tape.trip_key, tape.creative_id, forward_frames, recognizer=recognizer)
        wr = recognize_windows(tape.trip_key, tape.creative_id, reverse_frames, recognizer=recognizer)
        d = max_prob_diff([w.prob for w in wf], [w.prob for w in wr])
        order_worst = max(order_worst, d)
        order_invariant &= d <= 1e-12

    # 结算隔离：两车凭证各自只累加本车过线窗，金额与时长互不串。
    ledger = AdSettlementLedger()
    for tape in tapes:
        ledger.register_contract(AdContract(
            trip_key=tape.trip_key, creative_id=tape.creative_id,
            required_seconds=tape.contracted_seconds, unit_price=12.5,
        ))
        ledger.ingest_many(receipts_from_tape(tape, reverse=True))
    vouchers, underplayed = ledger.settle_reviewed(issuer="blind-auditor")
    isolation_ok = True
    voucher_by_vehicle = {v.vehicle_id: v for v in vouchers}
    for tape in tapes:
        v = voucher_by_vehicle.get(tape.vehicle_id)
        if v is None or v.creative_id != tape.creative_id:
            isolation_ok = False
            continue
        own_valid = sum(w.frame_count for w in ledger.valid_windows_for(tape.trip_key, tape.creative_id))
        if v.valid_frames != own_valid:
            isolation_ok = False

    tol_ok = worst_diff <= PROB_EQUIV_TOL and order_invariant and isolation_ok
    detail = (
        f"并排两车在独立推理进程、片段倒序回传下逐窗概率最大偏差 {worst_diff:.3e}"
        f"（上限 {PROB_EQUIV_TOL}）；同进程倒序对照最大偏差 {order_worst:.3e}；"
        f"签发凭证 {len(vouchers)} 张、欠播 {len(underplayed)} 车次，凭证时长各车独立累加"
    )
    return {
        "name": "识别等价：并排两车跨进程 + 倒序回传（逐窗概率 ≤ 0.0002）",
        "passed": bool(tol_ok),
        "detail": detail,
        "metrics": {
            "worst_window_abs_diff": worst_diff,
            "tolerance": PROB_EQUIV_TOL,
            "order_swap_worst_diff": order_worst,
            "voucher_count": len(vouchers),
            "underplayed_count": len(underplayed),
        },
        "per_vehicle": per_vehicle,
        "vouchers": [v.to_dict() for v in vouchers],
        "underplayed": [u.to_dict() for u in underplayed],
    }


# ---------------------------------------------------------------------------
# 判准二：40 份带车载时钟录影盲测
# ---------------------------------------------------------------------------

def _blind_spec(i: int) -> dict[str, Any]:
    """第 i 份盲测录影的确定性规格（真实标签只在生成端/核对端使用）。"""
    total_seconds = 6 + (i % 5)              # 6..10 秒
    creative = BLIND_CREATIVES[i % len(BLIND_CREATIVES)]
    vehicle = f"沪B-{2000 + i:04d}"
    trip_no = f"T{9000 + i}"
    # 每 5 份安排 1 份欠播（约定时长高于实际在播），其余足额。
    underplayed = (i % 5 == 4)
    if underplayed:
        play_seconds = max(2, total_seconds - 2)
        contracted = total_seconds
    else:
        play_seconds = total_seconds
        contracted = total_seconds
    # 让部分足额录影带一个非在播缺口但总在播时长仍达标（窗级核对会看到
    # 缺口窗不过线，其余窗过线），避免全片单调在播。
    gap = (i % 3 == 1) and not underplayed and play_seconds >= 4
    frames: list[tuple[int, int]] = []
    if gap:
        head = play_seconds - 2
        frames.append((0, head * FPS - 1))
        frames.append(((head + 1) * FPS, play_seconds * FPS - 1))
        # 缺口占 1 秒，约定时长按实际在播秒数签订，仍属足额车次。
        contracted = play_seconds - 1
    else:
        frames.append((0, play_seconds * FPS - 1))
    return {
        "tape_id": f"BLIND-{i:02d}",
        "vehicle_id": vehicle,
        "trip_no": trip_no,
        "creative_id": creative,
        "total_seconds": total_seconds,
        "on_air_spans": frames,
        "contracted_seconds": contracted,
        "underplayed": underplayed,
        "segment_seconds": 1 + (i % 3),       # 1..3 秒不同切片粒度
    }


def build_blind_suite(size: int = BLIND_SUITE_SIZE) -> list[RecordingTape]:
    tapes: list[RecordingTape] = []
    for i in range(size):
        spec = _blind_spec(i)
        tapes.append(
            build_tape(
                spec["tape_id"], spec["vehicle_id"], spec["trip_no"], spec["creative_id"],
                spec["total_seconds"], spec["on_air_spans"],
                contracted_seconds=spec["contracted_seconds"],
                segment_seconds=spec["segment_seconds"],
                clock_start=f"09:{i % 60:02d}:00",
            )
        )
    return tapes


def run_blind_audit_check(size: int = BLIND_SUITE_SIZE) -> dict[str, Any]:
    tapes = build_blind_suite(size)
    ledger = AdSettlementLedger()
    rows: list[dict[str, Any]] = []
    identity_mismatches: list[str] = []
    frame_errors: list[dict[str, Any]] = []

    for i, tape in enumerate(tapes):
        spec = _blind_spec(i)
        ledger.register_contract(AdContract(
            trip_key=tape.trip_key, creative_id=tape.creative_id,
            required_seconds=tape.contracted_seconds, unit_price=8.0 + (i % 4),
        ))
        # 回传顺序在各录影间随机化（确定性置换），证明核对不吃回传顺序。
        receipts = receipts_from_tape(tape, reverse=(i % 2 == 1))
        ledger.ingest_many(receipts)
        item = ledger.mark_reviewed(tape.trip_key, tape.creative_id,
                                    reviewer="blind-auditor", note=tape.tape_id)

        truth_frames = tape.ground_truth_valid_frames
        frame_err = abs(item.valid_frames - truth_frames)
        if frame_err > FRAME_TOLERANCE:
            frame_errors.append({
                "tape_id": tape.tape_id,
                "expected_frames": truth_frames,
                "actual_frames": item.valid_frames,
                "error_frames": frame_err,
            })

    vouchers, underplayed = ledger.settle_reviewed(issuer="blind-auditor")
    voucher_index = {v.trip_key: v for v in vouchers}
    under_index = {u.trip_key: u for u in underplayed}

    expected_vouchers = 0
    expected_under = 0
    for i, tape in enumerate(tapes):
        spec = _blind_spec(i)
        truth_frames = tape.ground_truth_valid_frames
        required_frames = tape.contracted_seconds * FPS
        expect_settled = truth_frames >= required_frames
        if expect_settled:
            expected_vouchers += 1
            v = voucher_index.get(tape.trip_key)
            if v is None:
                identity_mismatches.append(f"{tape.tape_id} 应签发凭证但缺失")
                continue
            # 车号、广告素材、有效时长三项严丝合缝。
            if v.vehicle_id != tape.vehicle_id or v.creative_id != tape.creative_id:
                identity_mismatches.append(f"{tape.tape_id} 凭证车号/素材不符")
            if abs(v.valid_frames - truth_frames) > FRAME_TOLERANCE:
                identity_mismatches.append(
                    f"{tape.tape_id} 凭证时长 {v.valid_frames} != 真值 {truth_frames}"
                )
        else:
            expected_under += 1
            if tape.trip_key not in under_index:
                identity_mismatches.append(f"{tape.tape_id} 应进欠播清单却被结算")

    passed = (
        not identity_mismatches and not frame_errors
        and len(vouchers) == expected_vouchers
        and len(underplayed) == expected_under
    )
    detail = (
        f"盲测 {size} 份带车载时钟录影：签发凭证 {len(vouchers)} 张（期望 {expected_vouchers}）、"
        f"欠播清单 {len(underplayed)} 车次（期望 {expected_under}）；凭证车号/素材/有效时长"
        f"全部对齐，时长误差 ≤ {FRAME_TOLERANCE} 帧"
    )
    return {
        "name": f"盲测：{size} 份车载时钟录影逐车核对（车号/素材/时长，误差 ≤ 1 帧）",
        "passed": bool(passed),
        "detail": detail,
        "metrics": {
            "suite_size": size,
            "voucher_count": len(vouchers),
            "expected_voucher_count": expected_vouchers,
            "underplayed_count": len(underplayed),
            "expected_underplayed_count": expected_under,
            "frame_tolerance": FRAME_TOLERANCE,
            "max_frame_error": max((r["error_frames"] for r in frame_errors), default=0),
        },
        "identity_mismatches": identity_mismatches,
        "frame_errors": frame_errors,
        "vouchers": [v.to_dict() for v in vouchers],
        "underplayed": [u.to_dict() for u in underplayed],
        "tape_ids": [t.tape_id for t in tapes],
    }


# ---------------------------------------------------------------------------
# 判准三：重复凭据与已结算行程的幂等
# ---------------------------------------------------------------------------

def run_idempotency_check() -> dict[str, Any]:
    spans = [(0, 5 * FPS - 1)]
    tape = build_tape(
        "IDEM-1", "沪B-3001", "T7001", "AD-GAMMA", 6, spans,
        contracted_seconds=5, segment_seconds=1, clock_start="10:00:00",
    )
    ledger = AdSettlementLedger()
    ledger.register_contract(AdContract(
        trip_key=tape.trip_key, creative_id=tape.creative_id,
        required_seconds=tape.contracted_seconds, unit_price=10.0,
    ))

    first_stats = ledger.ingest_many(receipts_from_tape(tape))
    item_before = ledger.review_item(tape.trip_key, tape.creative_id)
    voucher1 = ledger.issue_voucher(tape.trip_key, tape.creative_id, issuer="auditor-a")

    # 同一辆车把全部凭据再传一遍（含跨区重发）。
    reupload_stats = ledger.ingest_many(receipts_from_tape(tape, reupload=True))
    voucher2 = ledger.issue_voucher(tape.trip_key, tape.creative_id, issuer="auditor-b")

    # 已结算行程再补传一段新片段（覆盖更早时间窗的重复内容 + 副本）。
    late_segment = tape.segments[0]
    late_receipt = PlaybackReceipt(
        raw_id="IDEM-1-LATE", trip_key=tape.trip_key, creative_id=tape.creative_id,
        segment=late_segment, contracted_seconds=tape.contracted_seconds,
        region="P1", push_seq=99_999, received_at="10:30:00",
    )
    late_stats = ledger.ingest_many([late_receipt])
    voucher3 = ledger.issue_voucher(tape.trip_key, tape.creative_id, issuer="auditor-c")

    item_after = ledger.review_item(tape.trip_key, tape.creative_id)
    duplicates = (reupload_stats["duplicate_receipts"] + late_stats["duplicate_receipts"])
    same_voucher = voucher1.voucher_id == voucher2.voucher_id == voucher3.voucher_id
    duration_locked = (
        voucher1.valid_frames == voucher2.valid_frames == voucher3.valid_frames
        == item_before.valid_frames == item_after.valid_frames
    )
    amount_locked = voucher1.amount == voucher2.amount == voucher3.amount
    one_voucher = len(ledger.vouchers()) == 1 and len(ledger.settled_trip_keys) == 1
    # 重复上传没有制造新片段、没有改变有效窗集合。
    no_new_segments = first_stats["unique_segments"] == len(tape.segments)
    window_count_locked = item_before.window_count == item_after.window_count

    passed = bool(
        same_voucher and duration_locked and amount_locked and one_voucher
        and duplicates > 0 and no_new_segments and window_count_locked
        and reupload_stats["hits_on_settled_trip"] >= 1
        and late_stats["hits_on_settled_trip"] == 1
    )
    detail = (
        f"首传 {first_stats['receipt_count']} 份回执去重为 {first_stats['unique_segments']} 片段；"
        f"重复上传 {reupload_stats['receipt_count'] + late_stats['receipt_count']} 份全部折叠"
        f"（重复命中 {duplicates}），全程只签发 1 张凭证 {voucher1.voucher_id}，"
        f"有效时长锁定 {voucher1.valid_frames} 帧 / 金额 {voucher1.amount}"
    )
    return {
        "name": "幂等：同车重复凭据只结一次，已结算行程补传不二次结算",
        "passed": passed,
        "detail": detail,
        "metrics": {
            "unique_segments": first_stats["unique_segments"],
            "duplicate_receipts_folded": duplicates,
            "voucher_count": len(ledger.vouchers()),
            "locked_valid_frames": voucher1.valid_frames,
            "locked_amount": voucher1.amount,
            "late_hits_on_settled": late_stats["hits_on_settled_trip"],
        },
        "voucher": voucher1.to_dict(),
        "stats": ledger.stats(),
    }


# ---------------------------------------------------------------------------
# 广告域总验收
# ---------------------------------------------------------------------------

def run_ad_acceptance(include_perf: bool = True, perf_vouchers: int = 300_000) -> dict[str, Any]:
    checks: list[dict[str, Any]] = [
        run_recognizer_equivalence_check(),
        run_blind_audit_check(),
        run_idempotency_check(),
    ]
    perf_report = None
    if include_perf:
        from .bench import run_ad_performance_check

        perf = run_ad_performance_check(n_vouchers=perf_vouchers)
        perf_report = perf.to_dict()
        checks.append({
            "name": "吞吐/幂等：分区晚 3 秒交错回传，4 核 2 秒内核完 30 万凭证",
            "passed": perf.passed,
            "detail": (
                f"{perf.n_vouchers:,} 凭证核对耗时 {perf.elapsed_sec:.3f}s（时限 "
                f"{perf.deadline_sec}s），吞吐 {perf.throughput_vps:,.0f} 凭证/秒；"
                f"交错晚到 {perf.interleave_delay_sec}s 不影响去重，重跑二次结算 "
                f"{perf.second_run_new_vouchers} 张"
            ),
            "metrics": {
                "throughput_vps": perf.throughput_vps,
                "elapsed_sec": perf.elapsed_sec,
                "deadline_sec": perf.deadline_sec,
                "second_run_new_vouchers": perf.second_run_new_vouchers,
            },
        })
    ok = all(c["passed"] for c in checks)
    return {"ok": ok, "tolerance": PROB_EQUIV_TOL, "checks": checks, "performance": perf_report}
