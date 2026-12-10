import contextlib
import io
import json
import unittest

from roadnet.cli import main


class CliTests(unittest.TestCase):
    def test_query_json_returns_parallel_trips_detail(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = main(["query", "--train", "G101", "--time", "08:00", "--json"])
        self.assertEqual(code, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["match_count"], 1)
        trip = payload["trips"][0]
        self.assertEqual(trip["train_no"], "G101")
        self.assertEqual(len(trip["edges"]), 5)
        self.assertTrue(all(e["contributor_count"] > 0 for e in trip["edges"]))

    def test_query_without_time_lists_parallel_services(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = main(["query", "--train", "G103", "--json"])
        self.assertEqual(code, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["match_count"], 1)
        self.assertEqual(payload["trips"][0]["depart_time"], "08:14")

    def test_verify_no_perf_json_passes(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = main(["verify", "--no-perf", "--json"])
        self.assertEqual(code, 0)
        report = json.loads(buf.getvalue())
        self.assertTrue(report["ok"])
        self.assertEqual(len(report["checks"]), 4)
        self.assertTrue(all(c["passed"] for c in report["checks"]))

    def test_bench_json_small(self):
        # 直接验证 CLI 参数链路（用小事件数，阈值仍由函数默认断言）
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = main(["bench", "--events", "20000", "--ratio", "0.08",
                         "--no-parallel", "--json"])
        self.assertEqual(code, 0)
        payload = json.loads(buf.getvalue())
        self.assertTrue(payload["passed"])
        self.assertEqual(payload["duplicate_count"], 1600)


if __name__ == "__main__":
    unittest.main()
