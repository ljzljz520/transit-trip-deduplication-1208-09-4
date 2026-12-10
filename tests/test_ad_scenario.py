"""广告域端到端判准：跨进程/倒序等价、40 份盲测、凭据幂等。"""

import unittest

from roadnet.ad.model import FRAME_TOLERANCE, FPS, PROB_EQUIV_TOL, trip_key_of
from roadnet.ad.scenario import (
    BLIND_SUITE_SIZE,
    build_blind_suite,
    build_parallel_tape,
    receipts_from_tape,
    run_ad_acceptance,
    run_blind_audit_check,
    run_idempotency_check,
    run_recognizer_equivalence_check,
)
from roadnet.ad.recognizer import VehicleAdRecognizer, recognize_windows


class RecognizerEquivalenceTests(unittest.TestCase):
    def test_acceptance_report_passes_tolerance(self):
        report = run_recognizer_equivalence_check()
        self.assertTrue(report["passed"], report["detail"])
        metrics = report["metrics"]
        self.assertLessEqual(metrics["worst_window_abs_diff"], PROB_EQUIV_TOL)
        self.assertLessEqual(metrics["order_swap_worst_diff"], 1e-12)

    def test_observed_diff_is_exact_zero(self):
        # 无状态确定性模型：跨进程 + 倒序与基准逐位相等，不只是压线达标。
        report = run_recognizer_equivalence_check()
        self.assertEqual(report["metrics"]["worst_window_abs_diff"], 0.0)
        for vehicle, detail in report["per_vehicle"].items():
            self.assertTrue(detail["window_ids_aligned"], vehicle)
            self.assertEqual(detail["max_abs_diff"], 0.0)
            self.assertEqual(detail["baseline_valid_frames"],
                             detail["parallel_valid_frames"])
            self.assertEqual(detail["baseline_valid_frames"],
                             detail["ground_truth_valid_frames"])

    def test_each_side_by_side_vehicle_reported_separately(self):
        report = run_recognizer_equivalence_check()
        self.assertEqual(set(report["per_vehicle"]), {"沪B-1001", "沪B-1002"})
        tapes = {t.vehicle_id: t for t in build_parallel_tape()}
        for vehicle, detail in report["per_vehicle"].items():
            tape = tapes[vehicle]
            self.assertEqual(detail["trip_key"], list(tape.trip_key))
            self.assertEqual(detail["creative_id"], tape.creative_id)
            self.assertEqual(detail["window_count"], tape.total_frames // FPS)

    def test_voucher_duration_sums_only_own_vehicle_windows(self):
        report = run_recognizer_equivalence_check()
        self.assertEqual(len(report["vouchers"]), 2)
        by_vehicle = {v["vehicle_id"]: v for v in report["vouchers"]}
        tapes = {t.vehicle_id: t for t in build_parallel_tape()}
        for vehicle, voucher in by_vehicle.items():
            tape = tapes[vehicle]
            truth_frames = tape.ground_truth_valid_frames
            self.assertEqual(voucher["valid_frames"], truth_frames)
            # 窗 ID 全部带本车行程键，没有混入并排另一辆车的窗。
            prefix = f"PW|{tape.trip_key[0]}|{vehicle}|{tape.trip_key[2]}|"
            self.assertTrue(all(wid.startswith(prefix)
                                for wid in voucher["window_ids"]))
            self.assertEqual(voucher["window_indices"],
                             [int(wid.rsplit("W", 1)[1]) for wid in voucher["window_ids"]])

    def test_reverse_receipts_recognize_identically_in_process(self):
        recognizer = VehicleAdRecognizer()
        for tape in build_parallel_tape():
            forward = [f for s in tape.segments for f in s.frames]
            reverse = [f for s in reversed(tape.segments) for f in s.frames]
            wf = recognize_windows(tape.trip_key, tape.creative_id, forward,
                                   recognizer=recognizer)
            wr = recognize_windows(tape.trip_key, tape.creative_id, reverse,
                                   recognizer=recognizer)
            self.assertEqual([w.window_id for w in wf], [w.window_id for w in wr])
            self.assertEqual([w.prob for w in wf], [w.prob for w in wr])


class BlindAuditTests(unittest.TestCase):
    def test_blind_suite_has_forty_independent_tapes(self):
        tapes = build_blind_suite()
        self.assertEqual(len(tapes), BLIND_SUITE_SIZE)
        trip_keys = [t.trip_key for t in tapes]
        self.assertEqual(len(set(trip_keys)), BLIND_SUITE_SIZE)
        for tape in tapes:
            self.assertTrue(tape.segments)
            self.assertEqual(
                tape.ground_truth_valid_frames,
                sum(hi - lo + 1 for lo, hi in tape.on_air_spans),
            )

    def test_acceptance_report_matches_ground_truth(self):
        report = run_blind_audit_check()
        self.assertTrue(report["passed"], report["identity_mismatches"])
        metrics = report["metrics"]
        self.assertEqual(metrics["suite_size"], BLIND_SUITE_SIZE)
        self.assertEqual(metrics["voucher_count"], metrics["expected_voucher_count"])
        self.assertEqual(metrics["underplayed_count"],
                         metrics["expected_underplayed_count"])
        self.assertEqual(metrics["voucher_count"] + metrics["underplayed_count"],
                         BLIND_SUITE_SIZE)
        self.assertLessEqual(metrics["max_frame_error"], FRAME_TOLERANCE)
        # 确定性替身的实际误差为 0，一帧是判准容忍上限而非实际偏差。
        self.assertEqual(metrics["max_frame_error"], 0)

    def test_every_voucher_identity_and_duration_align_to_tape(self):
        report = run_blind_audit_check()
        tapes = {t.trip_key: t for t in build_blind_suite()}
        under_keys = {tuple(u["trip_key"]) for u in report["underplayed"]}
        for payload in report["vouchers"]:
            tk = tuple(payload["trip_key"])
            tape = tapes[tk]
            self.assertEqual(payload["vehicle_id"], tape.vehicle_id)
            self.assertEqual(payload["creative_id"], tape.creative_id)
            self.assertLessEqual(
                abs(payload["valid_frames"] - tape.ground_truth_valid_frames),
                FRAME_TOLERANCE,
            )
            self.assertNotIn(tk, under_keys)
            self.assertEqual(payload["valid_seconds"],
                             payload["valid_frames"] / FPS)

    def test_underplayed_list_contains_exactly_the_short_tapes(self):
        report = run_blind_audit_check()
        tapes = {t.trip_key: t for t in build_blind_suite()}
        for row in report["underplayed"]:
            tape = tapes[tuple(row["trip_key"])]
            self.assertLess(row["valid_frames"], row["contracted_seconds"] * FPS)
            self.assertEqual(
                row["shortfall_frames"],
                row["contracted_seconds"] * FPS - row["valid_frames"],
            )
            self.assertEqual(row["valid_frames"], tape.ground_truth_valid_frames)


class IdempotencyTests(unittest.TestCase):
    def test_acceptance_report_locks_single_voucher(self):
        report = run_idempotency_check()
        self.assertTrue(report["passed"], report["detail"])
        metrics = report["metrics"]
        self.assertEqual(metrics["voucher_count"], 1)
        self.assertGreater(metrics["duplicate_receipts_folded"], 0)
        self.assertEqual(metrics["late_hits_on_settled"], 1)

    def test_reuploaded_receipts_preserve_window_set_and_amount(self):
        report = run_idempotency_check()
        voucher = report["voucher"]
        self.assertEqual(voucher["valid_frames"], report["metrics"]["locked_valid_frames"])
        self.assertEqual(voucher["amount"], report["metrics"]["locked_amount"])
        # 凭证号是结构化确定性编号，三次签发（首签/重传/补传）逐位一致。
        tape_key = trip_key_of("2026-12-10", "沪B-3001", "T7001")
        self.assertEqual(
            voucher["voucher_id"],
            f"STL|{tape_key[0]}|{tape_key[1]}|{tape_key[2]}|AD-GAMMA",
        )

    def test_receipt_reverse_and_reupload_keep_segment_count(self):
        # 倒序回传与重复上传都不改变去重后的片段集合。
        tape = build_blind_suite(1)[0]
        forward = receipts_from_tape(tape)
        reverse = receipts_from_tape(tape, reverse=True)
        self.assertEqual(len(forward), len(reverse))
        reupload = receipts_from_tape(tape, reupload=True)
        self.assertEqual(len(reupload), 2 * len(tape.segments))
        seg_ids = {r.segment.segment_id for r in reupload}
        self.assertEqual(seg_ids, {s.segment_id for s in tape.segments})


class AggregateAcceptanceTests(unittest.TestCase):
    def test_full_acceptance_without_perf_is_green(self):
        report = run_ad_acceptance(include_perf=False)
        self.assertTrue(report["ok"])
        self.assertEqual(len(report["checks"]), 3)
        self.assertTrue(all(c["passed"] for c in report["checks"]))
        self.assertIsNone(report["performance"])
        self.assertEqual(report["tolerance"], PROB_EQUIV_TOL)


if __name__ == "__main__":
    unittest.main()
