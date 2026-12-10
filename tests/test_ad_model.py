"""车载广告域数据模型：身份分层、确定性 ID 与窗/凭证结构不变量。"""

import unittest

from roadnet.ad.model import (
    FPS,
    PROB_THRESHOLD,
    AdContract,
    Frame,
    PlayWindow,
    PlaybackReceipt,
    SettlementVoucher,
    VideoSegment,
    frames_to_seconds,
    max_prob_diff,
    segment_fingerprint,
    trip_key_of,
    voucher_id_of,
    window_id_of,
)

TRIP = trip_key_of("2026-12-10", "沪B-1001", "T8801")
CREATIVE = "AD-ALPHA"


class IdentityTests(unittest.TestCase):
    def test_trip_key_isolates_side_by_side_vehicles(self):
        a = trip_key_of("2026-12-10", "沪B-1001", "T8801")
        b = trip_key_of("2026-12-10", "沪B-1002", "T8802")
        self.assertNotEqual(a, b)
        self.assertEqual(a, ("2026-12-10", "沪B-1001", "T8801"))

    def test_window_id_deterministic_and_domain_unique(self):
        wid = window_id_of(TRIP, CREATIVE, 7)
        self.assertEqual(wid, "PW|2026-12-10|沪B-1001|T8801|AD-ALPHA|W000007")
        # 同行程同窗序号重算逐位一致；不同窗序号互不撞号。
        self.assertEqual(window_id_of(TRIP, CREATIVE, 7), wid)
        self.assertNotEqual(window_id_of(TRIP, CREATIVE, 8), wid)

    def test_voucher_id_deterministic_per_trip_creative(self):
        vid = voucher_id_of(TRIP, CREATIVE)
        self.assertEqual(vid, "STL|2026-12-10|沪B-1001|T8801|AD-ALPHA")
        # 重传/重跑派生同号；并排另一辆车各是各的凭证号。
        other = voucher_id_of(trip_key_of("2026-12-10", "沪B-1002", "T8802"), CREATIVE)
        self.assertEqual(voucher_id_of(TRIP, CREATIVE), vid)
        self.assertNotEqual(other, vid)

    def test_segment_fingerprint_ignores_envelope_fields(self):
        frames_a = [Frame(0, "fp-0"), Frame(1, "fp-1")]
        seg_a = VideoSegment(
            segment_id="S1", trip_key=TRIP, creative_id=CREATIVE,
            first_frame=0, last_frame=1, frames=frames_a,
            raw_id="RAW-1", region="P0", push_seq=1, received_at="08:00:00",
        )
        seg_b = VideoSegment(
            segment_id="S2", trip_key=TRIP, creative_id=CREATIVE,
            first_frame=0, last_frame=1, frames=list(frames_a),
            raw_id="RAW-2", region="P1", push_seq=99, received_at="09:00:00",
        )
        # 业务指纹只认行程/素材/时钟帧范围，信封字段全部不参与。
        self.assertEqual(seg_a.fingerprint, seg_b.fingerprint)
        self.assertEqual(seg_a.business_key(), seg_b.business_key())
        self.assertEqual(seg_a.fingerprint, segment_fingerprint(TRIP, CREATIVE, 0, 1))
        self.assertNotEqual(seg_a.envelope(), seg_b.envelope())


class FrameAndSegmentTests(unittest.TestCase):
    def test_frame_rejects_negative_index_and_empty_fp(self):
        with self.assertRaises(ValueError):
            Frame(-1, "fp")
        with self.assertRaises(ValueError):
            Frame(0, "")

    def test_segment_rejects_inverted_range_and_duplicate_frames(self):
        with self.assertRaises(ValueError):
            VideoSegment(
                segment_id="S", trip_key=TRIP, creative_id=CREATIVE,
                first_frame=10, last_frame=9,
            )
        with self.assertRaises(ValueError):
            VideoSegment(
                segment_id="S", trip_key=TRIP, creative_id=CREATIVE,
                first_frame=0, last_frame=2,
                frames=[Frame(0, "a"), Frame(0, "b"), Frame(2, "c")],
            )
        with self.assertRaises(ValueError):
            VideoSegment(
                segment_id="S", trip_key=TRIP, creative_id=CREATIVE,
                first_frame=0, last_frame=2,
                frames=[Frame(0, "a"), Frame(1, "b")],
            )

    def test_receipt_vehicle_id_reads_trip_key(self):
        seg = VideoSegment(
            segment_id="S", trip_key=TRIP, creative_id=CREATIVE,
            first_frame=0, last_frame=0, frames=[Frame(0, "a")],
        )
        receipt = PlaybackReceipt(raw_id="R1", trip_key=TRIP, creative_id=CREATIVE, segment=seg)
        self.assertEqual(receipt.vehicle_id, "沪B-1001")


class PlayWindowTests(unittest.TestCase):
    def _window(self, prob: float) -> PlayWindow:
        return PlayWindow(
            trip_key=TRIP, creative_id=CREATIVE, window_index=3,
            start_frame=75, end_frame=99, prob=prob, frame_count=FPS,
        )

    def test_lazy_window_id_matches_structured_id(self):
        win = self._window(0.9)
        self.assertEqual(win.window_id, window_id_of(TRIP, CREATIVE, 3))

    def test_valid_threshold_boundary(self):
        self.assertTrue(self._window(PROB_THRESHOLD).is_valid)
        self.assertFalse(self._window(PROB_THRESHOLD - 1e-9).is_valid)

    def test_duration_and_dict_shape(self):
        win = self._window(0.9)
        win.source_segment_ids = ["S1", "S2"]
        self.assertEqual(win.duration_frames, FPS)
        payload = win.to_dict()
        self.assertEqual(payload["window_id"], win.window_id)
        self.assertEqual(payload["window_index"], 3)
        self.assertTrue(payload["valid"])
        self.assertEqual(payload["source_segment_ids"], ["S1", "S2"])
        # to_dict 返回副本，调用方改不到窗内部状态。
        payload["source_segment_ids"].append("S3")
        self.assertEqual(win.source_segment_ids, ["S1", "S2"])


class VoucherAndHelpersTests(unittest.TestCase):
    def test_voucher_window_ids_derived_lazily_from_indices(self):
        voucher = SettlementVoucher(
            voucher_id=voucher_id_of(TRIP, CREATIVE),
            trip_key=TRIP, vehicle_id=TRIP[1], creative_id=CREATIVE,
            valid_frames=50, valid_seconds=2.0, contracted_seconds=2,
            window_indices=[0, 1], amount=10.0, unit_price=5.0,
            segment_fingerprints=[], issued_at="2026-12-10T00:00:00Z", issuer="auditor",
        )
        self.assertEqual(
            voucher.window_ids,
            [window_id_of(TRIP, CREATIVE, 0), window_id_of(TRIP, CREATIVE, 1)],
        )
        payload = voucher.to_dict()
        self.assertEqual(payload["window_indices"], [0, 1])
        self.assertEqual(len(payload["window_ids"]), 2)
        self.assertEqual(payload["amount"], 10.0)

    def test_contract_required_frames_and_time_helpers(self):
        contract = AdContract(trip_key=TRIP, creative_id=CREATIVE,
                              required_seconds=3, unit_price=5.0)
        self.assertEqual(contract.required_frames, 3 * FPS)
        self.assertEqual(frames_to_seconds(FPS), 1.0)

    def test_max_prob_diff(self):
        self.assertEqual(max_prob_diff([0.1, 0.2], [0.1, 0.2]), 0.0)
        self.assertAlmostEqual(max_prob_diff([0.1], [0.35]), 0.25)
        self.assertEqual(max_prob_diff([], []), 0.0)
        with self.assertRaises(ValueError):
            max_prob_diff([0.1], [0.1, 0.2])


if __name__ == "__main__":
    unittest.main()
