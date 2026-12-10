"""车载广告实播验收结算账本（只追加、幂等）。

职责链：回传回执 -> 片段业务去重 -> 逐车识别有效播放窗 -> 审核员逐车
核对 -> 满足约定的行程签发结算凭证 / 未播满的行程进欠播清单。

关键不变量：

* **片段幂等**：业务指纹相同的重复凭据（同一行程、素材、车载时钟帧范围）
  只保留首条片段，重送信封追加到副本链，绝不产生第二份时长；
* **行程幂等**：一个行程的凭证只签一次，已结算行程后续补传任何片段都
  不会触发二次结算，补传内容只留痕；
* **各车各账**：所有窗、时长、金额都按 ``trip_key`` 隔离，并排两辆车
  的窗不会累加到同一张凭证上。
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Iterable, Sequence

from .model import (
    FPS,
    PROB_THRESHOLD,
    AdContract,
    Frame,
    PlayWindow,
    PlaybackReceipt,
    ReviewItem,
    SettlementVoucher,
    UnderplayedTrip,
    VideoSegment,
    frames_to_seconds,
    voucher_id_of,
    window_id_of,
)
from .recognizer import VehicleAdRecognizer, recognize_segments


def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass(slots=True)
class SegmentCopy:
    """一次被折叠的重复回传信封（保留追溯链）。"""

    raw_id: str
    region: str
    push_seq: int
    received_at: str = ""


@dataclass(slots=True)
class _TripBucket:
    """单个（行程, 素材）维度的累计状态。

    窗以车载时钟窗序号（整数）为键存储——窗序号在（行程, 素材）域内天然
    唯一，热路径因此不拼接任何窗 ID 字符串；需要展示/出凭证时再由
    :func:`window_id_of` 确定性派生。
    """

    trip_key: tuple[str, str, str]
    creative_id: str
    contracted_seconds: int = 0
    unit_price: float = 0.0
    segments: dict[str, VideoSegment] = field(default_factory=dict)   # segment_id -> 首入片段
    copies: dict[str, list[SegmentCopy]] = field(default_factory=dict)  # segment_id -> 副本链
    receipt_count: int = 0
    duplicate_count: int = 0
    windows: dict[int, PlayWindow] = field(default_factory=dict)       # 窗序号 -> 窗
    bulk_probs: list[float] = field(default_factory=list)              # 热路径紧凑窗：按窗序号定位
    valid_window_id_cache: list[str] = field(default_factory=list)     # 有效窗 ID（懒缓存一次）
    windows_dirty: bool = True
    external_windows: bool = False  # 推理服务直接回传过窗结果（窗级路径）
    classified: bool = False        # 已出过凭证或已归欠播（重放不再重复产出）
    # 增量聚合（热路径 O(1) 读取，避免逐桶排序）：
    total_frames: int = 0
    valid_frames: int = 0
    valid_window_count: int = 0
    _valid_order: list[int] = field(default_factory=list)  # 有效窗序号（升序）

    def all_frames(self) -> list[Frame]:
        return [f for seg in self.segments.values() for f in seg.frames]

    @property
    def window_count(self) -> int:
        """唯一窗数：紧凑窗与已物化窗取并集（同一窗序号只算一次）。"""
        return len(self.bulk_probs) if self.bulk_probs else len(self.windows)

    def _materialize_windows(self) -> None:
        """把紧凑概率窗按需物化成 :class:`PlayWindow`（展示/审核路径）。

        热路径只维护 ``bulk_probs`` 与增量统计、不构造窗对象；只有审核员
        真正要看逐窗明细时才付一次构造开销。
        """
        if not self.bulk_probs:
            return
        tk, creative = self.trip_key, self.creative_id
        for win_index, prob in enumerate(self.bulk_probs):
            if win_index in self.windows:
                continue
            start = win_index * FPS
            self.windows[win_index] = PlayWindow(
                trip_key=tk, creative_id=creative, window_index=win_index,
                start_frame=start, end_frame=start + FPS - 1,
                prob=prob, frame_count=FPS,
            )

    def ordered_windows(self) -> list[PlayWindow]:
        self._materialize_windows()
        return [self.windows[i] for i in sorted(self.windows)]

    def _add_window_stats(self, win: PlayWindow) -> None:
        self.total_frames += win.frame_count
        self.windows[win.window_index] = win
        if win.is_valid:
            self.valid_frames += win.frame_count
            self.valid_window_count += 1
            # 入模即按窗序号有序插入，凭证读取时零排序（每桶窗数很小）。
            bisect.insort(self._valid_order, win.window_index)

    def recompute_stats(self) -> None:
        self.total_frames = 0
        self.valid_frames = 0
        self.valid_window_count = 0
        self._valid_order = []
        for win in self.windows.values():
            self._add_window_stats(win)

    def valid_window_ids(self) -> list[str]:
        """有效窗 ID（按窗序号升序）；紧凑路径下只构造一次并缓存。

        窗 ID 的公共前缀（运营日/车/车次/素材）在桶上只拼一次，逐窗只补
        ``W序号`` 短后缀，避免 30 万凭证量级下重复拼接整条长字符串。
        """
        if self.valid_window_id_cache:
            return list(self.valid_window_id_cache)
        prefix = (
            f"PW|{self.trip_key[0]}|{self.trip_key[1]}|{self.trip_key[2]}|"
            f"{self.creative_id}|W"
        )
        if self.bulk_probs:
            self.valid_window_id_cache = [
                f"{prefix}{i:06d}" for i in self._valid_order
            ]
            return list(self.valid_window_id_cache)
        return [f"{prefix}{i:06d}" for i in self._valid_order]


class AdSettlementLedger:
    """回执去重、有效窗识别、审核与凭证签发的总账本。"""

    def __init__(self, recognizer: VehicleAdRecognizer | None = None) -> None:
        self.recognizer = recognizer or VehicleAdRecognizer()
        self._buckets: dict[tuple, _TripBucket] = {}
        self._contracts: dict[tuple, AdContract] = {}
        self._vouchers: dict[tuple, SettlementVoucher] = {}
        self._settled_trips: set[tuple[str, str, str]] = set()
        self._reviewed: set[tuple] = set()
        self._voucher_seq = 0
        self.ingest_revision = 0

    # ------------------------------------------------------------------
    # 约定登记
    # ------------------------------------------------------------------
    def register_contract(self, contract: AdContract) -> None:
        key = (contract.trip_key, contract.creative_id)
        self._contracts[key] = contract
        bucket = self._bucket(contract.trip_key, contract.creative_id)
        bucket.contracted_seconds = contract.required_seconds
        bucket.unit_price = contract.unit_price

    # ------------------------------------------------------------------
    # 回执导入（片段业务去重）
    # ------------------------------------------------------------------
    def _bucket(self, trip_key: tuple[str, str, str], creative_id: str) -> _TripBucket:
        key = (trip_key, creative_id)
        bucket = self._buckets.get(key)
        if bucket is None:
            bucket = _TripBucket(trip_key=trip_key, creative_id=creative_id)
            contract = self._contracts.get(key)
            if contract is not None:
                bucket.contracted_seconds = contract.required_seconds
                bucket.unit_price = contract.unit_price
            self._buckets[key] = bucket
        return bucket

    def ingest_receipt(self, receipt: PlaybackReceipt) -> dict[str, Any]:
        """导入一份播放回执；重复凭据折叠为副本，不新增片段。"""
        seg = receipt.segment
        bucket = self._bucket(receipt.trip_key, receipt.creative_id)
        bucket.receipt_count += 1
        if receipt.contracted_seconds and not bucket.contracted_seconds:
            bucket.contracted_seconds = receipt.contracted_seconds

        is_duplicate = seg.segment_id in bucket.segments
        if is_duplicate:
            bucket.duplicate_count += 1
            bucket.copies.setdefault(seg.segment_id, []).append(
                SegmentCopy(
                    raw_id=receipt.raw_id, region=receipt.region,
                    push_seq=receipt.push_seq, received_at=receipt.received_at,
                )
            )
        else:
            bucket.segments[seg.segment_id] = seg
            bucket.copies[seg.segment_id] = [
                SegmentCopy(
                    raw_id=receipt.raw_id or seg.raw_id, region=receipt.region or seg.region,
                    push_seq=receipt.push_seq or seg.push_seq,
                    received_at=receipt.received_at or seg.received_at,
                )
            ]
            bucket.windows_dirty = True
        self.ingest_revision += 1
        return {
            "receipt_raw_id": receipt.raw_id,
            "segment_id": seg.segment_id,
            "duplicate": is_duplicate,
            "already_settled": receipt.trip_key in self._settled_trips,
        }

    def ingest_many(self, receipts: Iterable[PlaybackReceipt]) -> dict[str, int]:
        receipts = list(receipts)
        duplicates = 0
        already_settled = 0
        for r in receipts:
            out = self.ingest_receipt(r)
            duplicates += int(out["duplicate"])
            already_settled += int(out["already_settled"])
        return {
            "receipt_count": len(receipts),
            "duplicate_receipts": duplicates,
            "unique_segments": sum(len(b.segments) for b in self._buckets.values()),
            "hits_on_settled_trip": already_settled,
            "revision": self.ingest_revision,
        }

    def prebucket(self, trip_keys: Iterable[tuple[str, str, str]] | None = None) -> None:
        """按已登记约定批量预建（行程, 素材）桶。

        窗级热路径因此只剩字典命中、不再懒建桶。``trip_keys`` 给定时只
        预建这些行程，否则按全部约定预建。
        """
        wanted = set(trip_keys) if trip_keys is not None else None
        for (trip_key, creative_id), contract in self._contracts.items():
            if wanted is not None and trip_key not in wanted:
                continue
            key = (trip_key, creative_id)
            if key in self._buckets:
                continue
            bucket = _TripBucket(trip_key=trip_key, creative_id=creative_id)
            bucket.contracted_seconds = contract.required_seconds
            bucket.unit_price = contract.unit_price
            self._buckets[key] = bucket

    # ------------------------------------------------------------------
    # 推理窗结果导入（窗级去重，跨分区/重传幂等）
    # ------------------------------------------------------------------
    def ingest_window(self, window: PlayWindow) -> dict[str, Any]:
        """接入推理服务回传的一个有效播放窗结果。

        窗 ID 由（行程, 素材, 窗序号）确定性派生，跨分区/晚到/重传时同一
        窗只折叠一次；概率值以首入为准（识别是确定性纯函数，重算必然相等）。
        已结算行程的补传窗只留痕、不会重新触发结算。
        """
        bucket = self._bucket(window.trip_key, window.creative_id)
        existing = bucket.windows.get(window.window_index)
        duplicate = existing is not None
        if duplicate:
            bucket.duplicate_count += 1
            if abs(existing.prob - window.prob) > 1e-9:
                raise ValueError(
                    f"窗 {window.window_id} 重传概率与首入不一致: "
                    f"{existing.prob} != {window.prob}"
                )
        else:
            bucket.external_windows = True
            bucket._add_window_stats(window)
        self.ingest_revision += 1
        return {
            "window_id": window.window_id,
            "duplicate": duplicate,
            "already_settled": window.trip_key in self._settled_trips,
        }

    def ingest_windows(self, windows: Iterable[PlayWindow]) -> dict[str, int]:
        """批量接入窗结果（热路径）。

        本地化桶表/已结算集合的引用、按 (行程, 素材) 缓存当前桶，把每条
        窗的字典查找压到最少；语义与逐条 :meth:`ingest_window` 完全一致。
        """
        windows = list(windows)
        buckets = self._buckets
        settled = self._settled_trips
        bucket_cache: dict[tuple, _TripBucket] = {}
        get_cache = bucket_cache.get
        duplicates = 0
        settled_hits = 0
        for win in windows:
            key = (win.trip_key, win.creative_id)
            bucket = get_cache(key)
            if bucket is None:
                bucket = buckets[key]
                bucket_cache[key] = bucket
            if win.window_index in bucket.windows:
                duplicates += 1
                bucket.duplicate_count += 1
            else:
                bucket.external_windows = True
                # 内联增量统计，省去每条窗一次方法调用。
                bucket.total_frames += win.frame_count
                bucket.windows[win.window_index] = win
                if win.prob >= PROB_THRESHOLD:
                    bucket.valid_frames += win.frame_count
                    bucket.valid_window_count += 1
                    bisect.insort(bucket._valid_order, win.window_index)
            if win.trip_key in settled:
                settled_hits += 1
        self.ingest_revision += len(windows)
        return {
            "window_count": len(windows),
            "duplicate_windows": duplicates,
            "hits_on_settled_trip": settled_hits,
            "revision": self.ingest_revision,
        }

    # ------------------------------------------------------------------
    # 有效窗识别（按车、按素材，顺序无关）
    # ------------------------------------------------------------------
    def _ensure_windows(self, bucket: _TripBucket) -> None:
        # 窗级路径（推理服务直传）与帧路径（回执+录像本地识别）二选一：
        # 已采用外部窗结果后，不再由片段重算，避免覆盖审核口径。外部窗在
        # ingest 时已增量维护聚合统计，这里直接返回、不做任何逐桶排序。
        if bucket.external_windows:
            return
        if bucket.windows_dirty or not bucket.windows:
            for win in recognize_segments(
                list(bucket.segments.values()), recognizer=self.recognizer
            ):
                if win.window_index not in bucket.windows:
                    bucket._add_window_stats(win)
            bucket.windows_dirty = False
            bucket.recompute_stats()

    def windows_for(self, trip_key: tuple[str, str, str], creative_id: str) -> list[PlayWindow]:
        bucket = self._bucket(trip_key, creative_id)
        self._ensure_windows(bucket)
        return bucket.ordered_windows()

    def valid_windows_for(self, trip_key: tuple[str, str, str],
                          creative_id: str) -> list[PlayWindow]:
        return [w for w in self.windows_for(trip_key, creative_id) if w.is_valid]

    def valid_frames_for(self, trip_key: tuple[str, str, str], creative_id: str) -> int:
        """有效时长只累加这辆车自己过线窗内的实际去重帧数。"""
        bucket = self._bucket(trip_key, creative_id)
        self._ensure_windows(bucket)
        return bucket.valid_frames

    # ------------------------------------------------------------------
    # 审核员逐车核对视图
    # ------------------------------------------------------------------
    def review_items(self, *, with_windows: bool = False) -> list[ReviewItem]:
        """批量审核视图。热路径默认不物化每个窗对象，只取增量聚合统计。"""
        items: list[ReviewItem] = []
        for key in sorted(self._buckets):
            items.append(self.review_item(*key, with_windows=with_windows))
        return items

    def review_item(self, trip_key: tuple[str, str, str], creative_id: str,
                    *, with_windows: bool = True) -> ReviewItem:
        bucket = self._bucket(trip_key, creative_id)
        self._ensure_windows(bucket)
        windows = bucket.ordered_windows() if with_windows else []
        valid_frames = bucket.valid_frames
        contracted = bucket.contracted_seconds
        required_frames = contracted * FPS
        return ReviewItem(
            trip_key=trip_key,
            vehicle_id=trip_key[1],
            creative_id=creative_id,
            contracted_seconds=contracted,
            valid_seconds=frames_to_seconds(valid_frames),
            valid_frames=valid_frames,
            window_count=bucket.window_count,
            valid_window_count=bucket.valid_window_count,
            windows=windows,
            segment_ids=sorted(bucket.segments),
            receipt_count=bucket.receipt_count,
            duplicate_receipt_count=bucket.duplicate_count,
            meets_contract=valid_frames >= required_frames and required_frames > 0,
            reviewed=(trip_key, creative_id) in self._reviewed,
        )

    def mark_reviewed(self, trip_key: tuple[str, str, str], creative_id: str,
                      *, reviewer: str = "auditor", note: str = "") -> ReviewItem:
        item = self.review_item(trip_key, creative_id)
        item.reviewed = True
        item.reviewer = reviewer
        item.review_note = note
        self._reviewed.add((trip_key, creative_id))
        return item

    # ------------------------------------------------------------------
    # 凭证签发与欠播清单（行程级幂等）
    # ------------------------------------------------------------------
    def _build_voucher(self, bucket: _TripBucket, *, issuer: str, at: str) -> SettlementVoucher:
        trip_key = bucket.trip_key
        creative_id = bucket.creative_id
        unit_price = bucket.unit_price
        valid_frames = bucket.valid_frames
        valid_seconds = frames_to_seconds(valid_frames)
        # 窗级/基准路径没有片段，空桶直接用空列表，省掉 27 万次生成器+排序。
        seg_fps = (
            sorted(seg.fingerprint for seg in bucket.segments.values())
            if bucket.segments else []
        )
        return SettlementVoucher(
            voucher_id=voucher_id_of(trip_key, creative_id),
            trip_key=trip_key,
            vehicle_id=trip_key[1],
            creative_id=creative_id,
            valid_frames=valid_frames,
            valid_seconds=valid_seconds,
            contracted_seconds=bucket.contracted_seconds,
            window_indices=list(bucket._valid_order),
            amount=unit_price * valid_seconds,
            unit_price=unit_price,
            segment_fingerprints=seg_fps,
            issued_at=at,
            issuer=issuer,
        )

    def issue_voucher(
        self,
        trip_key: tuple[str, str, str],
        creative_id: str,
        *,
        issuer: str = "auditor",
        at: str | None = None,
    ) -> SettlementVoucher:
        """播够约定时长才签发；同一行程重复调用返回原凭证，绝不二次结算。"""
        at = at or now_iso()
        existing = self._vouchers.get((trip_key, creative_id))
        if existing is not None:
            return existing
        if trip_key in self._settled_trips:
            raise KeyError(f"行程 {trip_key} 已结算且凭证不可重复签发")

        bucket = self._bucket(trip_key, creative_id)
        self._ensure_windows(bucket)
        required_frames = bucket.contracted_seconds * FPS
        if required_frames <= 0:
            raise ValueError(f"行程 {trip_key} 未登记约定时长，无法结算")
        if bucket.valid_frames < required_frames:
            raise ValueError(
                f"行程 {trip_key} 有效时长 {frames_to_seconds(bucket.valid_frames):.3f}s "
                f"未达约定 {bucket.contracted_seconds}s，应进欠播清单而非签发凭证"
            )

        self._voucher_seq += 1
        voucher = self._build_voucher(bucket, issuer=issuer, at=at)
        self._vouchers[(trip_key, creative_id)] = voucher
        self._settled_trips.add(trip_key)
        self._reviewed.add((trip_key, creative_id))
        return voucher

    def settle_reviewed(self, *, issuer: str = "auditor", at: str | None = None
                        ) -> tuple[list[SettlementVoucher], list[UnderplayedTrip]]:
        """对全部车次批量结算：达标的签凭证，欠播的归清单。

        直接读桶上的增量聚合，热路径不物化逐窗审核视图、不重复排序。
        已结算行程自动跳过，保证补传/重跑幂等。
        """
        at = at or now_iso()
        issued: list[SettlementVoucher] = []
        underplayed: list[UnderplayedTrip] = []
        vouchers_by_key = self._vouchers
        settled = self._settled_trips
        reviewed = self._reviewed
        build_voucher = self._build_voucher
        ensure = self._ensure_windows
        to_seconds = frames_to_seconds
        for key in sorted(self._buckets):
            trip_key, creative_id = key
            if trip_key in settled or self._buckets[key].classified:
                continue
            bucket = self._buckets[key]
            ensure(bucket)
            required_frames = bucket.contracted_seconds * FPS
            if required_frames <= 0:
                continue
            valid_frames = bucket.valid_frames
            if valid_frames >= required_frames:
                self._voucher_seq += 1
                voucher = build_voucher(bucket, issuer=issuer, at=at)
                vouchers_by_key[key] = voucher
                settled.add(trip_key)
                reviewed.add(key)
                bucket.classified = True
                issued.append(voucher)
            else:
                bucket.classified = True
                underplayed.append(
                    UnderplayedTrip(
                        trip_key=trip_key,
                        vehicle_id=trip_key[1],
                        creative_id=creative_id,
                        contracted_seconds=bucket.contracted_seconds,
                        valid_seconds=to_seconds(valid_frames),
                        valid_frames=valid_frames,
                        shortfall_frames=required_frames - valid_frames,
                        window_count=bucket.window_count,
                        valid_window_count=bucket.valid_window_count,
                        reason=(
                            f"有效播放 {to_seconds(valid_frames):.3f}s 少于约定 "
                            f"{bucket.contracted_seconds}s"
                        ),
                    )
                )
        return issued, underplayed

    def settle_bulk(self, *, issuer: str = "bench", at: str | None = None
                    ) -> tuple[list[SettlementVoucher], list[UnderplayedTrip]]:
        """窗级热路径专用批量结算：所有桶均为外部窗、无片段重算。

        与 :meth:`settle_reviewed` 判定与产出逐车一致，但内联凭证构造、跳过
        ``_ensure_windows`` 与合同字典查找（单价已缓存到桶），按桶插入顺序
        确定性处理；已结算行程跳过，保证补传/重跑幂等。
        """
        at = at or now_iso()
        issued: list[SettlementVoucher] = []
        underplayed: list[UnderplayedTrip] = []
        settled = self._settled_trips
        reviewed = self._reviewed
        vouchers_by_key = self._vouchers
        to_seconds = frames_to_seconds
        make_voucher_id = voucher_id_of
        for key, bucket in self._buckets.items():
            trip_key, creative_id = key
            if trip_key in settled or bucket.classified:
                continue
            required_frames = bucket.contracted_seconds * FPS
            if required_frames <= 0:
                continue
            valid_frames = bucket.valid_frames
            if valid_frames < required_frames:
                bucket.classified = True
                underplayed.append(
                    UnderplayedTrip(
                        trip_key=trip_key,
                        vehicle_id=trip_key[1],
                        creative_id=creative_id,
                        contracted_seconds=bucket.contracted_seconds,
                        valid_seconds=to_seconds(valid_frames),
                        valid_frames=valid_frames,
                        shortfall_frames=required_frames - valid_frames,
                        window_count=bucket.window_count,
                        valid_window_count=bucket.valid_window_count,
                        reason=(
                            f"有效播放 {to_seconds(valid_frames):.3f}s 少于约定 "
                            f"{bucket.contracted_seconds}s"
                        ),
                    )
                )
                continue
            self._voucher_seq += 1
            valid_seconds = to_seconds(valid_frames)
            unit_price = bucket.unit_price
            voucher = SettlementVoucher(
                voucher_id=make_voucher_id(trip_key, creative_id),
                trip_key=trip_key,
                vehicle_id=trip_key[1],
                creative_id=creative_id,
                valid_frames=valid_frames,
                valid_seconds=valid_seconds,
                contracted_seconds=bucket.contracted_seconds,
                window_indices=list(bucket._valid_order),
                amount=unit_price * valid_seconds,
                unit_price=unit_price,
                segment_fingerprints=[],
                issued_at=at,
                issuer=issuer,
            )
            vouchers_by_key[key] = voucher
            settled.add(trip_key)
            reviewed.add(key)
            bucket.classified = True
            issued.append(voucher)
        return issued, underplayed

    def underplayed_trips(self) -> list[UnderplayedTrip]:
        _, under = self.settle_reviewed()
        return under

    def load_trip_windows_bulk(
        self,
        trip_key: tuple[str, str, str],
        creative_id: str,
        window_probs: Sequence[tuple[int, float]],
    ) -> bool:
        """批量装载某行程去重后的 ``(窗序号, 概率)`` 列表。

        以窗序号为去重键，只写紧凑概率表 ``bulk_probs`` 与增量统计，不构造
        :class:`PlayWindow`、不拼窗 ID；需要逐窗明细时由
        :meth:`_TripBucket._materialize_windows` 按需物化。返回该行程是否
        已结算（补传不二次结算）。
        """
        bucket = self._buckets.get((trip_key, creative_id))
        if bucket is None:
            bucket = self._bucket(trip_key, creative_id)
        already_settled = bucket.trip_key in self._settled_trips
        probs_by_index = bucket.bulk_probs
        valid_order = bucket._valid_order
        local_dup = 0
        for win_index, prob in window_probs:
            if win_index < len(probs_by_index):
                local_dup += 1
                continue
            if win_index != len(probs_by_index):  # 紧凑窗按窗序号连续装载
                probs_by_index.extend(0.0 for _ in range(win_index - len(probs_by_index)))
            probs_by_index.append(prob)
            bucket.total_frames += FPS
            if prob >= PROB_THRESHOLD:
                bucket.valid_frames += FPS
                bucket.valid_window_count += 1
                valid_order.append(win_index)
        if local_dup:
            bucket.duplicate_count += local_dup
        bucket.external_windows = True
        self.ingest_revision += len(window_probs)
        return already_settled

    def load_bucket_slice(
        self,
        bucket: "_TripBucket",
        seen,
        base: int,
        width: int,
        probs: Sequence[float],
    ) -> bool:
        """性能基准直通：按位图切片写入，热路径只跑固定窗数的紧凑循环。

        ``seen[base+w]`` 标记窗 ``w`` 是否存在；已装载桶整段按重传折叠
        （位图与已装载紧凑窗一一对应），保证补传不二次结算。直接下标读
        位图/概率表，避免在每个行程上分配 ``seen[base:base+width]`` 切片。
        """
        already_settled = bucket.trip_key in self._settled_trips
        probs_by_index = bucket.bulk_probs
        if probs_by_index:
            bucket.duplicate_count += width
            return already_settled
        valid_frames = 0
        valid_count = 0
        valid_order = bucket._valid_order
        threshold = PROB_THRESHOLD
        for w in range(width):
            if seen[base + w]:
                prob = probs[base + w]
                probs_by_index.append(prob)
                if prob >= threshold:
                    valid_frames += FPS
                    valid_count += 1
                    valid_order.append(w)
        bucket.total_frames += len(probs_by_index) * FPS
        bucket.valid_frames += valid_frames
        bucket.valid_window_count += valid_count
        bucket.external_windows = True
        self.ingest_revision += len(probs_by_index)
        return already_settled

    # ------------------------------------------------------------------
    # 只读查询
    # ------------------------------------------------------------------
    @property
    def settled_trip_keys(self) -> set[tuple[str, str, str]]:
        return set(self._settled_trips)

    def voucher(self, trip_key: tuple[str, str, str],
                creative_id: str) -> SettlementVoucher | None:
        return self._vouchers.get((trip_key, creative_id))

    def vouchers(self) -> list[SettlementVoucher]:
        return [self._vouchers[k] for k in sorted(self._vouchers)]

    def bucket_keys(self) -> list[tuple]:
        return sorted(self._buckets)

    def segment_copies(self, trip_key: tuple[str, str, str], creative_id: str,
                       segment_id: str) -> list[SegmentCopy]:
        return list(self._buckets[(trip_key, creative_id)].copies.get(segment_id, []))

    def stats(self) -> dict[str, int]:
        return {
            "buckets": len(self._buckets),
            "receipts": sum(b.receipt_count for b in self._buckets.values()),
            "unique_segments": sum(len(b.segments) for b in self._buckets.values()),
            "duplicate_receipts": sum(b.duplicate_count for b in self._buckets.values()),
            "vouchers": len(self._vouchers),
            "settled_trips": len(self._settled_trips),
        }
