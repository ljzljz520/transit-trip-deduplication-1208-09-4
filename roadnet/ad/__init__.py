"""车载广告实播验收与结算域。

围绕“有效播放窗”组织：车载识别模型对每个 1 秒窗给出有效播放概率，
过线（``>= PROB_THRESHOLD``）的窗才计入有效时长；审核员逐车把播放回执
与车载录像对齐核对，播够约定时长的车次签发结算凭证，没播满的车次进
欠播清单。

身份分层与主训练台一致：

* 回传信封（``raw_id`` / 分区 / 推送序号 / 到达时间）每次重送都可能变，
  不参与业务去重；
* 片段业务指纹由（车次行程、广告素材、车载时钟帧范围、帧内容指纹）决定，
  同一辆车重复上传同一凭据只会折叠为一条片段，绝不产生第二次结算；
* 行程身份 ``trip_key``（运营日 + 车次号 + 发车时刻）隔离并排行驶的两
  辆车，各算各的账、各累各的窗。
"""

from .model import (
    FPS,
    FRAME_TOLERANCE,
    PROB_EQUIV_TOL,
    PROB_THRESHOLD,
    SETTLE_DEADLINE_SEC,
    WINDOW_SEC,
    Frame,
    VideoSegment,
    PlaybackReceipt,
    PlayWindow,
    ReviewItem,
    SettlementVoucher,
    UnderplayedTrip,
    AdContract,
    frame_business_key,
    segment_fingerprint,
    trip_key_of,
)
from .recognizer import VehicleAdRecognizer, recognize_windows
from .ledger import AdSettlementLedger
from .scenario import (
    build_blind_suite,
    run_recognizer_equivalence_check,
    run_blind_audit_check,
    run_idempotency_check,
    run_ad_acceptance,
)
from .bench import (
    AD_VOUCHER_TARGET,
    AD_PERF_DEADLINE_SEC,
    AdBenchResult,
    run_ad_performance_check,
)
from .web import AdConsole

__all__ = [
    "FPS",
    "FRAME_TOLERANCE",
    "PROB_EQUIV_TOL",
    "PROB_THRESHOLD",
    "SETTLE_DEADLINE_SEC",
    "WINDOW_SEC",
    "Frame",
    "VideoSegment",
    "PlaybackReceipt",
    "PlayWindow",
    "ReviewItem",
    "SettlementVoucher",
    "UnderplayedTrip",
    "AdContract",
    "frame_business_key",
    "segment_fingerprint",
    "trip_key_of",
    "VehicleAdRecognizer",
    "recognize_windows",
    "AdSettlementLedger",
    "build_blind_suite",
    "run_recognizer_equivalence_check",
    "run_blind_audit_check",
    "run_idempotency_check",
    "run_ad_acceptance",
    "AD_VOUCHER_TARGET",
    "AD_PERF_DEADLINE_SEC",
    "AdBenchResult",
    "run_ad_performance_check",
    "AdConsole",
]
