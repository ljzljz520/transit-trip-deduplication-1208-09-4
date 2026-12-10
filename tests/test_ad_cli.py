"""车载广告 CLI：ad 子命令的作用域、JSON 输出与退出码。"""

import contextlib
import io
import json
import unittest

from roadnet.cli import main


class AdCliTests(unittest.TestCase):
    def _run_json(self, *argv):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = main(list(argv))
        return code, json.loads(buf.getvalue())

    def test_blind_scope_passes_and_reports_forty_tapes(self):
        code, payload = self._run_json("ad", "--scope", "blind", "--json")
        self.assertEqual(code, 0)
        self.assertTrue(payload["ok"])
        check = payload["checks"][0]
        self.assertTrue(check["passed"])
        self.assertEqual(check["metrics"]["suite_size"], 40)
        self.assertEqual(check["metrics"]["max_frame_error"], 0)

    def test_equiv_scope_reports_zero_probability_diff(self):
        code, payload = self._run_json("ad", "--scope", "equiv", "--json")
        self.assertEqual(code, 0)
        metrics = payload["checks"][0]["metrics"]
        self.assertEqual(metrics["worst_window_abs_diff"], 0.0)
        self.assertEqual(metrics["voucher_count"], 2)

    def test_idempotent_scope_locks_one_voucher(self):
        code, payload = self._run_json("ad", "--scope", "idempotent", "--json")
        self.assertEqual(code, 0)
        metrics = payload["checks"][0]["metrics"]
        self.assertEqual(metrics["voucher_count"], 1)

    def test_all_scope_without_perf_has_three_checks(self):
        code, payload = self._run_json("ad", "--no-perf", "--json")
        self.assertEqual(code, 0)
        self.assertTrue(payload["ok"])
        self.assertEqual(len(payload["checks"]), 3)
        self.assertIsNone(payload["performance"])

    def test_perf_scope_emits_benchmark_payload(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = main(["ad", "--scope", "perf", "--vouchers", "5000", "--json"])
        self.assertEqual(code, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["n_vouchers"], 5000)
        self.assertEqual(payload["second_run_new_vouchers"], 0)
        self.assertIn("elapsed_sec", payload)

    def test_text_report_prints_chinese_verdict(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = main(["ad", "--scope", "blind"])
        self.assertEqual(code, 0)
        text = buf.getvalue()
        self.assertIn("车载广告实播验收与结算", text)
        self.assertIn("PASS", text)


if __name__ == "__main__":
    unittest.main()
