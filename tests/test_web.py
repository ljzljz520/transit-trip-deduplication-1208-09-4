import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

from roadnet.web import WebConsole, make_handler


class WebConsoleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.console = WebConsole(data_dir=cls.tmp.name)
        cls.httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(cls.console))
        cls.port = cls.httpd.server_address[1]
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls.thread.join(timeout=5)
        cls.tmp.cleanup()

    def get(self, path):
        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}{path}", timeout=60) as resp:
            return resp.status, resp.read()

    def post(self, path):
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", method="POST")
        with urllib.request.urlopen(req, timeout=120) as resp:
            return resp.status, resp.read()

    def test_index_and_static_assets_served(self):
        status, body = self.get("/")
        self.assertEqual(status, 200)
        self.assertIn("路网训练台".encode("utf-8"), body)
        for asset in ("/app.js", "/styles.css"):
            status, body = self.get(asset)
            self.assertEqual(status, 200)
            self.assertGreater(len(body), 500)

    def test_overview_lists_three_trains_and_capacity(self):
        status, body = self.get("/api/overview")
        self.assertEqual(status, 200)
        data = json.loads(body)
        self.assertEqual(len(data["trips"]), 3)
        self.assertEqual(data["capacity_total"], 1600)
        self.assertEqual(data["duplicate_count"], 12)
        numbers = {(t["train_no"], t["depart_time"]): t for t in data["trips"]}
        self.assertEqual(numbers[("G101", "08:00")]["edge_count"], 5)
        self.assertEqual(numbers[("G9991", "09:30")]["status"], "extra")
        self.assertEqual(numbers[("G9991", "09:30")]["capacity"], 480)

    def test_trip_api_returns_traceable_edges(self):
        status, body = self.get("/api/trip?train=G101&time=08:00")
        self.assertEqual(status, 200)
        data = json.loads(body)
        self.assertEqual(data["match_count"], 1)
        trip = data["trips"][0]
        self.assertEqual(len(trip["edges"]), 5)
        self.assertTrue(all(e["contributor_count"] > 0 for e in trip["edges"]))
        copies = [c for e in trip["edges"] for ct in e["contributors"] for c in ct["copies"]]
        self.assertGreaterEqual(len(copies), 10)

    def test_trip_api_requires_train(self):
        try:
            self.get("/api/trip")
        except urllib.error.HTTPError as exc:
            self.assertEqual(exc.code, 400)
        else:
            self.fail("缺少 train 参数应返回 400")

    def test_equivalence_api_passes_tolerance(self):
        _, body = self.get("/api/equivalence")
        data = json.loads(body)
        self.assertTrue(data["passed"])
        self.assertLessEqual(data["metrics"]["max_abs_diff"], 0.0004)
        self.assertEqual(len(data["station_diffs"]), 6)

    def test_order_rerun_api_is_exact(self):
        _, body = self.get("/api/order?mode=reverse")
        data = json.loads(body)
        self.assertEqual(data["mode"], "reverse")
        self.assertEqual(data["max_diff_vs_reference"], 0.0)

    def test_checkpoint_apply_and_reset_via_http(self):
        _, body = self.get("/api/checkpoint/state")
        state = json.loads(body)
        self.assertTrue(state["ck_verify"]["ok"])
        self.assertFalse(state["applied"])

        _, body = self.post("/api/checkpoint/apply")
        applied = json.loads(body)
        self.assertTrue(applied["applied"])
        self.assertTrue(applied["evaluation_passed"])
        self.assertEqual(applied["correction"]["correction_id"], "CORR-0003")
        self.assertEqual(set(applied["affected"]), {"Q1", "Q2", "Q3"})
        versions = {r["station_id"]: r["version"] for r in applied["version_table"]}
        self.assertEqual(versions, {"Q1": 2, "Q2": 2, "Q3": 2, "R1": 1, "R2": 1})

        _, body = self.post("/api/checkpoint/reset")
        reset = json.loads(body)
        self.assertFalse(reset["applied"])
        self.assertTrue(reset["ck_verify"]["ok"])

    def test_unknown_route_404(self):
        try:
            self.get("/api/does-not-exist")
        except urllib.error.HTTPError as exc:
            self.assertEqual(exc.code, 404)
        else:
            self.fail("未知路由应 404")


if __name__ == "__main__":
    unittest.main()
