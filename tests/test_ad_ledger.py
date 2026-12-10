"""广告结算账本：片段/窗去重、逐车隔离、凭证幂等与欠播归类。"""

import unittest

from roadnet.ad.ledger import AdSettlementLedger
from roadnet.ad.model import (
    FPS,
    AdContract,
    PlayWindow,
    SettlementVoucher,
    UnderplayedTrip,
    trip_key_of,
    voucher_id_of,
    window_id_of,
)
from roadnet.ad.scenario import (
    build_tape,
    receipts_from_tape,
)

DAY = "2026-12-10"


def _ledger_with(tape, *, unit_price: float = 10.0) -> AdSettlementLedger:
    ledger = AdSettlementLedger()
    ledger.register_contract(AdContract(
        trip_key=tape.trip_key, creative_id=tape.creative_id,
        required_seconds=tape.contracted_seconds, unit_price=unit_price,
    ))
    return ledger


class ReceiptDedupTests(unittest.TestCase):
    def setUp(self):
        self.tape = build_tape(
            "LED-1", "沪B-4001", "T6001", "AD-ALPHA", 4,
            [(0, 4 * FPS - 1)], contracted_seconds=4, segment_seconds=1,
        )

    def test_repeated_credentials_fold_to_one_segment_set(self):
        ledger = _ledger_with(self.tape)
        first = ledger.ingest_many(receipts_from_tape(self.tape))
        self.assertEqual(first["receipt_count"], 4)
        self.assertEqual(first["duplicate_receipts"], 0)
        self.assertEqual(first["unique_segments"], 4)

        again = ledger.ingest_many(receipts_from_tape(self.tape, reupload=True))
        # 原始 4 份 + 重传 4 份全部命中既有片段，不产生新片段、不膨胀窗集合。
        self.assertEqual(again["receipt_count"], 8)
        self.assertEqual(again["duplicate_receipts"], 8)
        item = ledger.review_item(self.tape.trip_key, self.tape.creative_id)
        self.assertEqual(item.window_count, 4)
        self.assertEqual(item.duplicate_receipt_count, 8)

    def test_envelope_copies_keep_traceability_chain(self):
        ledger = _ledger_with(self.tape)
        ledger.ingest_many(receipts_from_tape(self.tape))
        seg_id = self.tape.segments[0].segment_id
        # 首入信封即作为副本链的第一条留痕（raw_id 为原始回传号）。
        first_chain = ledger.segment_copies(
            self.tape.trip_key, self.tape.creative_id, seg_id)
        self.assertEqual(len(first_chain), 1)
        self.assertEqual(first_chain[0].raw_id, self.tape.segments[0].raw_id)
        ledger.ingest_many(receipts_from_tape(self.tape, reupload=True))
        copies = ledger.segment_copies(
            self.tape.trip_key, self.tape.creative_id, seg_id)
        # 重传批次（原件再来一次 + DUP 副本）都追加到同一条链，片段仍只有一份。
        self.assertGreater(len(copies), len(first_chain))
        self.assertTrue(any(c.raw_id.startswith("LED-1-DUP-") for c in copies))


class ReviewAndSettlementTests(unittest.TestCase):
    def test_meeting_contract_issues_voucher_with_own_windows_only(self):
        tape = build_tape(
            "LED-2", "沪B-4002", "T6002", "AD-BETA", 5,
            [(0, 5 * FPS - 1)], contracted_seconds=5,
        )
        ledger = _ledger_with(tape, unit_price=12.0)
        ledger.ingest_many(receipts_from_tape(tape))
        item = ledger.mark_reviewed(tape.trip_key, tape.creative_id, reviewer="r")
        self.assertTrue(item.meets_contract)
        self.assertTrue(item.reviewed)

        vouchers, under = ledger.settle_reviewed(issuer="auditor")
        self.assertEqual(len(vouchers), 1)
        self.assertEqual(under, [])
        voucher = vouchers[0]
        self.assertEqual(voucher.voucher_id, voucher_id_of(tape.trip_key, tape.creative_id))
        self.assertEqual(voucher.valid_frames, 5 * FPS)
        self.assertEqual(voucher.window_indices, [0, 1, 2, 3, 4])
        self.assertEqual(
            voucher.window_ids,
            [window_id_of(tape.trip_key, tape.creative_id, w) for w in range(5)],
        )
        # 金额 = 单价 * 有效秒，不做额外舍入。
        self.assertEqual(voucher.amount, 12.0 * 5.0)
        self.assertEqual(voucher.issuer, "auditor")

    def test_underplayed_trip_goes_to_separate_list(self):
        tape = build_tape(
            "LED-3", "沪B-4003", "T6003", "AD-GAMMA", 5,
            [(0, 3 * FPS - 1)], contracted_seconds=5,
        )
        ledger = _ledger_with(tape)
        ledger.ingest_many(receipts_from_tape(tape))
        vouchers, under = ledger.settle_reviewed(issuer="auditor")
        self.assertEqual(vouchers, [])
        self.assertEqual(len(under), 1)
        row = under[0]
        self.assertIsInstance(row, UnderplayedTrip)
        self.assertEqual(row.valid_frames, 3 * FPS)
        self.assertEqual(row.shortfall_frames, 2 * FPS)
        self.assertIn("少于约定", row.reason)
        # 欠播与已结算都锁定分类，重跑不再重复产出。
        vouchers_2, under_2 = ledger.settle_reviewed(issuer="auditor-2")
        self.assertEqual(vouchers_2, [])
        self.assertEqual(under_2, [])

    def test_issue_voucher_underpaid_trip_raises(self):
        tape = build_tape(
            "LED-4", "沪B-4004", "T6004", "AD-DELTA", 4,
            [(0, FPS - 1)], contracted_seconds=4,
        )
        ledger = _ledger_with(tape)
        ledger.ingest_many(receipts_from_tape(tape))
        with self.assertRaises(ValueError):
            ledger.issue_voucher(tape.trip_key, tape.creative_id)

    def test_issue_voucher_without_contract_raises(self):
        ledger = AdSettlementLedger()
        tk = trip_key_of(DAY, "沪B-4099", "T6999")
        with self.assertRaises(ValueError):
            ledger.issue_voucher(tk, "AD-ALPHA")


class SideBySideIsolationTests(unittest.TestCase):
    def test_two_vehicles_keep_separate_ledgers_and_vouchers(self):
        spans = [(0, 4 * FPS - 1)]
        tape_a = build_tape(
            "ISO-A", "沪B-5001", "T7001", "AD-ALPHA", 5, spans,
            contracted_seconds=4,
        )
        tape_b = build_tape(
            "ISO-B", "沪B-5002", "T7002", "AD-BETA", 5, spans,
            contracted_seconds=4,
        )
        ledger = AdSettlementLedger()
        for tape in (tape_a, tape_b):
            ledger.register_contract(AdContract(
                trip_key=tape.trip_key, creative_id=tape.creative_id,
                required_seconds=tape.contracted_seconds, unit_price=7.5,
            ))
            ledger.ingest_many(receipts_from_tape(tape, reverse=True))
        vouchers, under = ledger.settle_reviewed(issuer="auditor")
        self.assertEqual(len(vouchers), 2)
        self.assertEqual(under, [])
        by_vehicle = {v.vehicle_id: v for v in vouchers}
        self.assertEqual(set(by_vehicle), {"沪B-5001", "沪B-5002"})
        for tape in (tape_a, tape_b):
            voucher = by_vehicle[tape.vehicle_id]
            self.assertEqual(voucher.creative_id, tape.creative_id)
            own_frames = ledger.valid_frames_for(tape.trip_key, tape.creative_id)
            # 凭证时长只认本车自己过线窗，没有串到另一辆车。
            self.assertEqual(voucher.valid_frames, own_frames)
        self.assertEqual(ledger.settled_trip_keys, {tape_a.trip_key, tape_b.trip_key})


class VoucherIdempotencyTests(unittest.TestCase):
    def _tape(self):
        return build_tape(
            "IDEM-U", "沪B-6001", "T8001", "AD-ALPHA", 5,
            [(0, 5 * FPS - 1)], contracted_seconds=5, segment_seconds=1,
        )

    def test_repeated_issue_returns_same_voucher(self):
        tape = self._tape()
        ledger = _ledger_with(tape)
        ledger.ingest_many(receipts_from_tape(tape))
        v1 = ledger.issue_voucher(tape.trip_key, tape.creative_id, issuer="a")
        v2 = ledger.issue_voucher(tape.trip_key, tape.creative_id, issuer="b")
        self.assertIs(v1, v2)
        self.assertEqual(len(ledger.vouchers()), 1)
        self.assertEqual(ledger.voucher(tape.trip_key, tape.creative_id), v1)

    def test_late_reupload_after_settlement_never_re_settles(self):
        tape = self._tape()
        ledger = _ledger_with(tape)
        ledger.ingest_many(receipts_from_tape(tape))
        voucher = ledger.issue_voucher(tape.trip_key, tape.creative_id)
        locked_frames = voucher.valid_frames

        stats = ledger.ingest_many(receipts_from_tape(tape, reupload=True))
        self.assertGreaterEqual(stats["hits_on_settled_trip"], 1)
        vouchers, under = ledger.settle_reviewed(issuer="late")
        self.assertEqual(vouchers, [])
        self.assertEqual(under, [])
        self.assertEqual(len(ledger.vouchers()), 1)
        self.assertEqual(
            ledger.voucher(tape.trip_key, tape.creative_id).valid_frames,
            locked_frames,
        )


class WindowIngestTests(unittest.TestCase):
    def _win(self, trip, creative, index, prob):
        return PlayWindow(
            trip_key=trip, creative_id=creative, window_index=index,
            start_frame=index * FPS, end_frame=(index + 1) * FPS - 1,
            prob=prob, frame_count=FPS,
        )

    def test_window_level_dedup_and_valid_aggregation(self):
        tk = trip_key_of(DAY, "沪B-7001", "T9001")
        creative = "AD-BETA"
        ledger = AdSettlementLedger()
        ledger.register_contract(AdContract(trip_key=tk, creative_id=creative,
                                            required_seconds=3, unit_price=2.0))
        probs = [0.9, 0.1, 0.8, 0.7]
        wins = [self._win(tk, creative, i, p) for i, p in enumerate(probs)]
        stats = ledger.ingest_windows(wins)
        self.assertEqual(stats["window_count"], 4)
        self.assertEqual(stats["duplicate_windows"], 0)
        # 同窗乱序/跨分区重传：折叠且概率必须与首入一致。
        dup_stats = ledger.ingest_windows([self._win(tk, creative, i, p)
                                           for i, p in enumerate(probs)])
        self.assertEqual(dup_stats["duplicate_windows"], 4)
        item = ledger.review_item(tk, creative, with_windows=False)
        self.assertEqual(item.window_count, 4)
        self.assertEqual(item.valid_window_count, 3)
        self.assertEqual(item.valid_frames, 3 * FPS)

    def test_inconsistent_probability_on_same_window_raises(self):
        tk = trip_key_of(DAY, "沪B-7002", "T9002")
        ledger = AdSettlementLedger()
        ledger.ingest_window(self._win(tk, "AD-ALPHA", 0, 0.9))
        with self.assertRaises(ValueError):
            ledger.ingest_window(self._win(tk, "AD-ALPHA", 0, 0.8))

    def test_settled_window_reuploads_are_counted_but_not_re_settled(self):
        tk = trip_key_of(DAY, "沪B-7003", "T9003")
        creative = "AD-GAMMA"
        ledger = AdSettlementLedger()
        ledger.register_contract(AdContract(trip_key=tk, creative_id=creative,
                                            required_seconds=2, unit_price=1.0))
        ledger.ingest_windows([self._win(tk, creative, 0, 0.95),
                               self._win(tk, creative, 1, 0.95)])
        vouchers, under = ledger.settle_bulk(issuer="bench")
        self.assertEqual(len(vouchers), 1)
        self.assertEqual(under, [])
        stats = ledger.ingest_windows([self._win(tk, creative, 0, 0.95)])
        self.assertEqual(stats["hits_on_settled_trip"], 1)
        again, under_again = ledger.settle_bulk(issuer="bench-rerun")
        self.assertEqual(again, [])
        self.assertEqual(under_again, [])


class BulkLoadTests(unittest.TestCase):
    def test_load_trip_windows_bulk_matches_review_aggregation(self):
        tk = trip_key_of(DAY, "沪B-8001", "T10001")
        creative = "AD-DELTA"
        ledger = AdSettlementLedger()
        ledger.register_contract(AdContract(trip_key=tk, creative_id=creative,
                                            required_seconds=3, unit_price=4.0))
        loaded = [(w, 0.9 if w != 1 else 0.1) for w in range(4)]
        already = ledger.load_trip_windows_bulk(tk, creative, loaded)
        self.assertFalse(already)
        # 重放同批窗：全部按窗序号折叠，不新增有效时长。
        ledger.load_trip_windows_bulk(tk, creative, loaded)
        item = ledger.review_item(tk, creative)
        self.assertEqual(item.window_count, 4)
        self.assertEqual(item.valid_window_count, 3)
        self.assertEqual(item.valid_frames, 3 * FPS)
        # 物化后的逐窗明细与紧凑概率一致，且窗 ID 可懒派生。
        windows = ledger.windows_for(tk, creative)
        self.assertEqual([w.window_index for w in windows], [0, 1, 2, 3])
        self.assertFalse(windows[1].is_valid)
        self.assertTrue(all(w.is_valid for i, w in enumerate(windows) if i != 1))

    def test_bulk_underplayed_and_voucher_split(self):
        ledger = AdSettlementLedger()
        specs = [
            ("沪B-8101", "T11001", [0.9, 0.9, 0.9], True),
            ("沪B-8102", "T11002", [0.9, 0.1, 0.9], False),
        ]
        for vehicle, trip_no, probs, _ in specs:
            tk = trip_key_of(DAY, vehicle, trip_no)
            ledger.register_contract(AdContract(trip_key=tk, creative_id="AD-ALPHA",
                                                required_seconds=3, unit_price=5.0))
            ledger.load_trip_windows_bulk(tk, "AD-ALPHA",
                                          list(enumerate(probs)))
        vouchers, under = ledger.settle_bulk(issuer="bench")
        self.assertEqual(len(vouchers), 1)
        self.assertEqual(len(under), 1)
        self.assertEqual(vouchers[0].vehicle_id, "沪B-8101")
        self.assertEqual(under[0].vehicle_id, "沪B-8102")
        self.assertIsInstance(vouchers[0], SettlementVoucher)
        # 二次批量结算对凭证/欠播两类都幂等。
        self.assertEqual(ledger.settle_bulk(issuer="bench-2"), ([], []))


if __name__ == "__main__":
    unittest.main()
