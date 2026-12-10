"""车载广告 Web 控制台：逐车审核、签发/批量结算幂等、欠播清单与判准触发。"""

import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.parse
import urllib.request
from http.server import ThreadingHTTPServer

from roadnet.web import WebConsole, make_handler


class AdWebConsoleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.console = WebConsole(data_dir=cls.tmp.name)
        cls.httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(cls.console))
        cls.port = cls.httpd.server_address[1]
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()

    def setUp(self):
        # 每个用例从一份干净的盲测账本开始，避免用例间结算状态串扰。
        self.console.ad.reset()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls.thread.join(timeout=5)
        cls.tmp.cleanup()

    def get(self, path):
        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}{path}", timeout=120) as resp:
            return resp.status, json.loads(resp.read())

    def post(self, path, body=None, raw=None):
        data = raw if raw is not None else json.dumps(body or {}).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}", data=data, method="POST",
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            return resp.status, json.loads(resp.read())

    def _first_item(self):
        _, overview = self.get("/api/ad/overview")
        self.assertEqual(overview["suite_size"], 40)
        return overview["review_items"][0]

    def test_overview_lists_forty_tapes_with_eight_underplayed(self):
        _, data = self.get("/api/ad/overview")
        self.assertEqual(len(data["review_items"]), 40)
        meets = sum(1 for it in data["review_items"] if it["meets_contract"])
        self.assertEqual(meets, 32)
        self.assertEqual(data["underplayed_pending_count"], 8)
        self.assertEqual(data["voucher_count"], 0)

    def test_review_detail_returns_windows_and_unsettled_state(self):
        item = self._first_item()
        q = urllib.parse.urlencode({
            "day": item["trip_key"][0], "vehicle": item["trip_key"][1],
            "trip": item["trip_key"][2], "creative": item["creative_id"],
        })
        _, detail = self.get("/api/ad/review?" + q)
        self.assertEqual(detail["creative_id"], item["creative_id"])
        self.assertGreater(detail["window_count"], 0)
        self.assertEqual(len(detail["windows"]), detail["window_count"])
        self.assertFalse(detail["settled"])
        self.assertIsNone(detail["voucher"])

    def test_review_requires_all_key_params(self):
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self.get("/api/ad/review?day=2026-12-10")
        self.assertEqual(ctx.exception.code, 400)

    def test_issue_voucher_is_idempotent_per_trip(self):
        item = self._first_item()
        body = {"trip_key": item["trip_key"], "creative_id": item["creative_id"],
                "issuer": "web-test"}
        _, v1 = self.post("/api/ad/issue", body)
        _, v2 = self.post("/api/ad/issue", body)
        self.assertEqual(v1["voucher_id"], v2["voucher_id"])
        self.assertEqual(v1["valid_frames"], v2["valid_frames"])
        _, vouchers = self.get("/api/ad/vouchers")
        self.assertTrue(any(v["voucher_id"] == v1["voucher_id"] for v in vouchers["vouchers"]))

    def test_issue_underplayed_trip_returns_structured_400(self):
        _, overview = self.get("/api/ad/overview")
        under = next(it for it in overview["review_items"] if not it["meets_contract"])
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self.post("/api/ad/issue", {
                "trip_key": under["trip_key"], "creative_id": under["creative_id"],
            })
        # 业务规则拒绝（欠播不可签发）按客户端错误 400 结构化返回。
        self.assertEqual(ctx.exception.code, 400)
        payload = json.loads(ctx.exception.read())
        self.assertIn("error", payload)

    def test_bulk_settle_splits_vouchers_and_underplayed_once(self):
        _, first = self.post("/api/ad/settle", {"issuer": "web-test"})
        self.assertEqual(len(first["issued"]), 32)
        self.assertEqual(len(first["underplayed"]), 8)
        self.assertEqual(first["voucher_count"], 32)
        # 二次批量结算：凭证与欠播两类都不再重复产出。
        _, second = self.post("/api/ad/settle", {"issuer": "web-test-2"})
        self.assertEqual(second["issued"], [])
        self.assertEqual(second["underplayed"], [])
        _, under = self.get("/api/ad/underplayed")
        self.assertEqual(len(under["underplayed"]), 8)
        row = under["underplayed"][0]
        self.assertGreater(row["shortfall_frames"], 0)
        _, overview = self.get("/api/ad/overview")
        self.assertEqual(overview["voucher_count"], 32)
        self.assertEqual(overview["settled_trip_count"], 32)
        # 欠播车次未结算，仍实时列在欠播清单（待人工跟进），不会被二次归类。
        self.assertEqual(overview["underplayed_pending_count"], 8)

    def test_mark_reviewed_post_flags_item(self):
        item = self._first_item()
        _, reviewed = self.post("/api/ad/review", {
            "trip_key": item["trip_key"], "creative_id": item["creative_id"],
            "reviewer": "r", "note": "核对通过",
        })
        self.assertTrue(reviewed["reviewed"])
        self.assertEqual(reviewed["reviewer"], "r")
        self.assertEqual(reviewed["review_note"], "核对通过")

    def test_post_validates_body(self):
        item = self._first_item()
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self.post("/api/ad/issue", raw=b"not-json")
        self.assertEqual(ctx.exception.code, 400)
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self.post("/api/ad/issue", {"trip_key": item["trip_key"][:2]})
        self.assertEqual(ctx.exception.code, 400)

    def test_acceptance_check_endpoints_pass(self):
        _, equiv = self.get("/api/ad/equiv")
        self.assertTrue(equiv["passed"])
        self.assertEqual(equiv["metrics"]["worst_window_abs_diff"], 0.0)
        _, blind = self.get("/api/ad/blind")
        self.assertTrue(blind["passed"])
        self.assertEqual(blind["metrics"]["suite_size"], 40)
        _, idem = self.get("/api/ad/idempotent")
        self.assertTrue(idem["passed"])

    def test_perf_endpoint_small_scale_passes(self):
        _, perf = self.get("/api/ad/perf?vouchers=5000")
        self.assertTrue(perf["passed"])
        self.assertEqual(perf["n_vouchers"], 5000)
        self.assertEqual(perf["second_run_new_vouchers"], 0)

    def test_reset_clears_settlement_state(self):
        self.post("/api/ad/settle", {})
        _, before = self.get("/api/ad/overview")
        self.assertEqual(before["voucher_count"], 32)
        _, after = self.post("/api/ad/reset", {})
        self.assertEqual(after["voucher_count"], 0)
        self.assertEqual(after["settled_trip_count"], 0)
        self.assertEqual(after["underplayed_pending_count"], 8)


if __name__ == "__main__":
    unittest.main()
