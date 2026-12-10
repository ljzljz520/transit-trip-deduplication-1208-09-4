"""车载广告实播验收结算的 Web 控制台后端（stdlib，无第三方依赖）。

状态常驻一份 40 份录影的盲测试带：审核员可以逐车把播放回执与车载录像
对齐核对、逐车签发结算凭证或一键批量结算（达标出凭证、欠播进单独清单），
并随时触发识别等价（跨进程 + 倒序）、盲测、幂等与吞吐判准。所有写操作
加锁、按行程幂等，重复签发/补传不会产生第二次结算。
"""

from __future__ import annotations

import threading
from typing import Any

from .ledger import AdSettlementLedger
from .model import FPS, AdContract
from .scenario import (
    build_blind_suite,
    receipts_from_tape,
    run_blind_audit_check,
    run_idempotency_check,
    run_recognizer_equivalence_check,
)


class AdConsole:
    """广告验收控制台：常驻盲测账本 + 只读判准场景。"""

    def __init__(self, *, reviewer: str = "web-auditor") -> None:
        # 可重入锁：reset/settle 等公开动作内部会复用只读视图方法。
        self._lock = threading.RLock()
        self.default_reviewer = reviewer
        self.reset()

    # ------------------------------------------------------------------
    # 试带装配 / 重置
    # ------------------------------------------------------------------
    def reset(self) -> dict[str, Any]:
        """重新装配一份全新的 40 份录影盲测账本（清空审核与结算状态）。"""
        with self._lock:
            self.tapes = build_blind_suite()
            self.ledger = AdSettlementLedger()
            for i, tape in enumerate(self.tapes):
                self.ledger.register_contract(AdContract(
                    trip_key=tape.trip_key, creative_id=tape.creative_id,
                    required_seconds=tape.contracted_seconds,
                    unit_price=8.0 + (i % 4),
                ))
                # 奇偶录影倒序回传，证明逐车核对不吃回传顺序。
                self.ledger.ingest_many(receipts_from_tape(tape, reverse=(i % 2 == 1)))
            return self.overview()

    # ------------------------------------------------------------------
    # 逐车审核视图
    # ------------------------------------------------------------------
    def overview(self) -> dict[str, Any]:
        with self._lock:
            items = self.ledger.review_items()
            settled = self.ledger.settled_trip_keys
            rows = [item.to_dict() for item in items]
            underplayed_pending = sum(
                1 for item in items
                if not item.meets_contract and item.trip_key not in settled
            )
            return {
                "suite_size": len(self.tapes),
                "review_items": rows,
                "voucher_count": len(self.ledger.vouchers()),
                "settled_trip_count": len(settled),
                "underplayed_pending_count": underplayed_pending,
                "stats": self.ledger.stats(),
            }

    def review_detail(self, trip_key: tuple[str, str, str], creative_id: str) -> dict[str, Any]:
        with self._lock:
            item = self.ledger.review_item(trip_key, creative_id)
            payload = item.to_dict()
            voucher = self.ledger.voucher(trip_key, creative_id)
            payload["voucher"] = voucher.to_dict() if voucher is not None else None
            payload["settled"] = trip_key in self.ledger.settled_trip_keys
            return payload

    # ------------------------------------------------------------------
    # 审核 / 结算动作（全部幂等）
    # ------------------------------------------------------------------
    def mark_reviewed(self, trip_key: tuple[str, str, str], creative_id: str,
                      reviewer: str = "", note: str = "") -> dict[str, Any]:
        with self._lock:
            item = self.ledger.mark_reviewed(
                trip_key, creative_id,
                reviewer=reviewer or self.default_reviewer, note=note,
            )
            return item.to_dict()

    def issue_voucher(self, trip_key: tuple[str, str, str], creative_id: str,
                      issuer: str = "") -> dict[str, Any]:
        """播够约定才签发；同一行程重复调用返回原凭证，绝不二次结算。"""
        with self._lock:
            voucher = self.ledger.issue_voucher(
                trip_key, creative_id, issuer=issuer or self.default_reviewer
            )
            return voucher.to_dict()

    def settle_all(self, issuer: str = "") -> dict[str, Any]:
        """批量结算：达标行程签凭证，欠播行程归单独清单（整体幂等）。"""
        with self._lock:
            vouchers, underplayed = self.ledger.settle_reviewed(
                issuer=issuer or self.default_reviewer
            )
            return {
                "issued": [v.to_dict() for v in vouchers],
                "underplayed": [u.to_dict() for u in underplayed],
                "voucher_count": len(self.ledger.vouchers()),
                "settled_trip_count": len(self.ledger.settled_trip_keys),
            }

    def vouchers(self) -> dict[str, Any]:
        with self._lock:
            return {"vouchers": [v.to_dict() for v in self.ledger.vouchers()]}

    def underplayed(self) -> dict[str, Any]:
        """欠播清单：对全部未达标且未结算车次实时归类（不改变结算状态）。"""
        with self._lock:
            rows = []
            for item in self.ledger.review_items():
                if item.meets_contract or item.trip_key in self.ledger.settled_trip_keys:
                    continue
                required_frames = item.contracted_seconds * FPS
                rows.append({
                    "trip_key": list(item.trip_key),
                    "vehicle_id": item.vehicle_id,
                    "creative_id": item.creative_id,
                    "contracted_seconds": item.contracted_seconds,
                    "valid_seconds": item.valid_seconds,
                    "valid_frames": item.valid_frames,
                    "shortfall_frames": required_frames - item.valid_frames,
                    "valid_window_count": item.valid_window_count,
                    "window_count": item.window_count,
                })
            return {"underplayed": rows}

    # ------------------------------------------------------------------
    # 只读判准场景
    # ------------------------------------------------------------------
    def equivalence_check(self) -> dict[str, Any]:
        return run_recognizer_equivalence_check()

    def blind_check(self) -> dict[str, Any]:
        return run_blind_audit_check()

    def idempotency_check(self) -> dict[str, Any]:
        return run_idempotency_check()

    def performance_check(self, n_vouchers: int) -> dict[str, Any]:
        from .bench import run_ad_performance_check

        return run_ad_performance_check(n_vouchers).to_dict()
