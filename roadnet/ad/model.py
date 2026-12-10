"""车载广告实播域的数据模型与纯函数工具。

时间口径全部以车载时钟帧号为准（``FPS = 25`` 帧/秒），不受回传到达时间、
分区延迟或片段拼接顺序影响，这样“倒序回传 + 跨进程推理”才能与逐车单独
推理得到完全一致的有效播放概率。

身份分层：

* ``PlaybackReceipt`` 是回传信封：``raw_id`` / ``region`` / ``push_seq`` /
  ``received_at`` 每次重送都可能变化，不参与业务去重；
* 片段业务指纹 ``segment_fingerprint`` 由行程、广告素材与片段覆盖的车载
  时钟帧范围决定，重复上传的同一凭据指纹相同，只折叠不二次结算；
* 帧业务键 ``frame_business_key`` 进一步纳入帧内容指纹，同一片段重发时
  逐帧也能精确去重。
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Sequence

#: 车载录像帧率（帧/秒）。
FPS = 25

#: 一个有效播放窗的时长（秒），窗按车载时钟整秒对齐。
WINDOW_SEC = 1

#: 窗被判为“有效播放”的概率门槛。
PROB_THRESHOLD = 0.5

#: 判准：跨进程 / 倒序回传与逐车单独推理的逐窗概率最大允许偏差。
PROB_EQUIV_TOL = 0.0002

#: 盲测判准：有效时长误差最多允许的帧数（一帧）。
FRAME_TOLERANCE = 1

#: 吞吐判准：30 万凭证核对的墙钟时限（秒，4 核机器口径）。
SETTLE_DEADLINE_SEC = 2.0

#: 吞吐基准的凭证规模。
AD_VOUCHER_TARGET = 300_000

#: 吞吐判准里各分区回执的人为交错延迟（秒）。
AD_PERF_DEADLINE_SEC = 3


def stable_hash(*parts: Any) -> str:
    """跨进程稳定的 SHA-256（不依赖 PYTHONHASHSEED）。"""
    h = hashlib.sha256()
    for part in parts:
        h.update(str(part).encode("utf-8"))
        h.update(b"\x1f")
    return h.hexdigest()


def fingerprint_of(*parts: Any) -> str:
    """16 位稳定指纹，用于片段/凭证的可追溯编号。"""
    blob = "\x1f".join(str(p) for p in parts)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def trip_key_of(service_day: str, vehicle_id: str, trip_no: str) -> tuple[str, str, str]:
    """行程身份：运营日 + 车辆编号 + 车次号。并排两辆车天然是两个键。"""
    return (str(service_day), str(vehicle_id), str(trip_no))


@dataclass(frozen=True, slots=True)
class Frame:
    """车载录像中的一帧（时钟帧号 + 该帧画面的内容指纹）。"""

    frame_index: int          # 车载时钟帧号，从 0 起、全车系统一
    content_fp: str           # 帧画面内容指纹（识别特征的稳定摘要）

    def __post_init__(self) -> None:
        if self.frame_index < 0:
            raise ValueError(f"帧号不能为负: {self.frame_index}")
        if not self.content_fp:
            raise ValueError("帧内容指纹不能为空")


def frame_business_key(trip_key: tuple[str, str, str], creative_id: str, frame: Frame) -> tuple:
    """逐帧业务键：行程 + 素材 + 时钟帧号 + 帧内容指纹。"""
    return (*trip_key, creative_id, frame.frame_index, frame.content_fp)


def segment_fingerprint(
    trip_key: tuple[str, str, str],
    creative_id: str,
    first_frame: int,
    last_frame: int,
) -> str:
    """片段业务指纹：同一辆车重复上传同一段凭据时指纹相同。"""
    return fingerprint_of("SEG", *trip_key, creative_id, first_frame, last_frame)


def window_id_of(trip_key: tuple[str, str, str], creative_id: str,
                 window_index: int) -> str:
    """播放窗确定性 ID。

    只需在（行程, 素材）域内唯一且跨进程/重传稳定，用结构化字符串即可，
    避免在百万级热路径上做 SHA256；凭证/片段级指纹仍使用 :func:`fingerprint_of`。
    """
    return f"PW|{trip_key[0]}|{trip_key[1]}|{trip_key[2]}|{creative_id}|W{window_index:06d}"


def voucher_id_of(trip_key: tuple[str, str, str], creative_id: str) -> str:
    """结算凭证确定性编号：同一行程+素材重传/重跑得到完全相同的凭证号。

    凭证只要求在域内唯一且可追溯，结构化拼接即可，避免在 30 万张凭证的
    结算热路径上逐张做 SHA256；片段内容级指纹仍使用 :func:`fingerprint_of`。
    """
    return f"STL|{trip_key[0]}|{trip_key[1]}|{trip_key[2]}|{creative_id}"


@dataclass(slots=True)
class VideoSegment:
    """一段车载录像片段（覆盖车载时钟上连续的若干帧）。"""

    segment_id: str
    trip_key: tuple[str, str, str]
    creative_id: str
    first_frame: int
    last_frame: int
    frames: list[Frame] = field(default_factory=list)
    vehicle_clock: str = ""        # 片段首帧对应的车载时钟读数，如 08:00:12
    raw_id: str = ""               # 信封：本次回传记录号（重送会变）
    region: str = "P0"             # 信封：回传分区
    push_seq: int = 0              # 信封：回传顺序号
    received_at: str = ""          # 信封：平台到达时间

    def __post_init__(self) -> None:
        if self.last_frame < self.first_frame:
            raise ValueError(
                f"片段帧范围倒置: {self.first_frame} > {self.last_frame}"
            )
        if self.frames:
            idxs = [f.frame_index for f in self.frames]
            if min(idxs) != self.first_frame or max(idxs) != self.last_frame:
                raise ValueError("片段帧范围与其实际帧号不一致")
            if len(set(idxs)) != len(idxs):
                raise ValueError("片段内存在重复帧号")

    @property
    def fingerprint(self) -> str:
        return segment_fingerprint(self.trip_key, self.creative_id,
                                   self.first_frame, self.last_frame)

    def business_key(self) -> tuple:
        """片段去重键（不含任何信封字段）。"""
        return (*self.trip_key, self.creative_id, self.first_frame, self.last_frame)

    def envelope(self) -> dict[str, Any]:
        return {
            "raw_id": self.raw_id,
            "region": self.region,
            "push_seq": self.push_seq,
            "received_at": self.received_at,
        }


@dataclass(slots=True)
class PlaybackReceipt:
    """一份播放回执：某行程某素材的一个片段回传信封（可重复上传）。"""

    raw_id: str
    trip_key: tuple[str, str, str]
    creative_id: str
    segment: VideoSegment
    contracted_seconds: int = 0    # 该行程约定播放时长（秒）
    region: str = "P0"
    push_seq: int = 0
    received_at: str = ""

    @property
    def vehicle_id(self) -> str:
        return self.trip_key[1]


@dataclass(slots=True)
class PlayWindow:
    """一个 1 秒有效播放窗（按车载时钟整秒对齐）。

    ``window_id`` 不在构造时拼接（百万级热路径上字符串开销显著），需要时
    由 :func:`window_id_of` 依据行程/素材/窗序号确定性懒派生，跨进程与
    重传逐位一致。
    """

    trip_key: tuple[str, str, str]
    creative_id: str
    window_index: int             # 第几秒（start_frame = window_index * FPS）
    start_frame: int
    end_frame: int                # 含端
    prob: float                   # 车载识别模型给出的有效播放概率
    frame_count: int = 0
    source_segment_ids: list[str] | None = None

    @property
    def window_id(self) -> str:
        return window_id_of(self.trip_key, self.creative_id, self.window_index)

    @property
    def is_valid(self) -> bool:
        return self.prob >= PROB_THRESHOLD

    @property
    def duration_frames(self) -> int:
        return self.end_frame - self.start_frame + 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "window_id": self.window_id,
            "trip_key": list(self.trip_key),
            "creative_id": self.creative_id,
            "window_index": self.window_index,
            "start_frame": self.start_frame,
            "end_frame": self.end_frame,
            "prob": round(self.prob, 10),
            "valid": self.is_valid,
            "frame_count": self.frame_count,
            "source_segment_ids": list(self.source_segment_ids or ()),
        }


@dataclass(slots=True)
class AdContract:
    """一份广告投放约定：某行程某素材需播够的秒数与单价。"""

    trip_key: tuple[str, str, str]
    creative_id: str
    required_seconds: int
    unit_price: float = 0.0       # 每有效播放秒的结算单价

    @property
    def required_frames(self) -> int:
        return self.required_seconds * FPS


@dataclass(slots=True)
class ReviewItem:
    """审核员逐车核对的一行：播放回执与车载录像对齐后的审核视图。"""

    trip_key: tuple[str, str, str]
    vehicle_id: str
    creative_id: str
    contracted_seconds: int
    valid_seconds: float
    valid_frames: int
    window_count: int
    valid_window_count: int
    windows: list[PlayWindow]
    segment_ids: list[str]
    receipt_count: int
    duplicate_receipt_count: int
    meets_contract: bool
    reviewed: bool = False
    reviewer: str = ""
    review_note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "trip_key": list(self.trip_key),
            "vehicle_id": self.vehicle_id,
            "creative_id": self.creative_id,
            "contracted_seconds": self.contracted_seconds,
            "valid_seconds": round(self.valid_seconds, 6),
            "valid_frames": self.valid_frames,
            "window_count": self.window_count,
            "valid_window_count": self.valid_window_count,
            "windows": [w.to_dict() for w in self.windows],
            "segment_ids": list(self.segment_ids),
            "receipt_count": self.receipt_count,
            "duplicate_receipt_count": self.duplicate_receipt_count,
            "meets_contract": self.meets_contract,
            "reviewed": self.reviewed,
            "reviewer": self.reviewer,
            "review_note": self.review_note,
        }


@dataclass(slots=True)
class SettlementVoucher:
    """一张结算凭证：只对播够约定时长且尚未结算的行程签发一次。"""

    voucher_id: str
    trip_key: tuple[str, str, str]
    vehicle_id: str
    creative_id: str
    valid_frames: int
    valid_seconds: float
    contracted_seconds: int
    window_indices: list[int]          # 本车过线窗序号（紧凑整数，时长只认这些窗）
    amount: float
    unit_price: float
    segment_fingerprints: list[str]
    issued_at: str
    issuer: str

    @property
    def window_ids(self) -> list[str]:
        """过线窗的确定性 ID，需要展示时才由窗序号懒派生。"""
        return [window_id_of(self.trip_key, self.creative_id, i)
                for i in self.window_indices]

    def to_dict(self) -> dict[str, Any]:
        return {
            "voucher_id": self.voucher_id,
            "trip_key": list(self.trip_key),
            "vehicle_id": self.vehicle_id,
            "creative_id": self.creative_id,
            "valid_frames": self.valid_frames,
            "valid_seconds": round(self.valid_seconds, 6),
            "contracted_seconds": self.contracted_seconds,
            "window_indices": list(self.window_indices),
            "window_ids": self.window_ids,
            "amount": round(self.amount, 6),
            "unit_price": self.unit_price,
            "segment_fingerprints": list(self.segment_fingerprints),
            "issued_at": self.issued_at,
            "issuer": self.issuer,
        }


@dataclass(slots=True)
class UnderplayedTrip:
    """欠播清单项：有效时长没达到约定，不予签发凭证。"""

    trip_key: tuple[str, str, str]
    vehicle_id: str
    creative_id: str
    contracted_seconds: int
    valid_seconds: float
    valid_frames: int
    shortfall_frames: int
    window_count: int
    valid_window_count: int
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "trip_key": list(self.trip_key),
            "vehicle_id": self.vehicle_id,
            "creative_id": self.creative_id,
            "contracted_seconds": self.contracted_seconds,
            "valid_seconds": round(self.valid_seconds, 6),
            "valid_frames": self.valid_frames,
            "shortfall_frames": self.shortfall_frames,
            "window_count": self.window_count,
            "valid_window_count": self.valid_window_count,
            "reason": self.reason,
        }


def frames_to_seconds(n_frames: int) -> float:
    return n_frames / FPS


def max_prob_diff(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b):
        raise ValueError(f"窗序列长度不一致: {len(a)} != {len(b)}")
    return max((abs(x - y) for x, y in zip(a, b)), default=0.0)
