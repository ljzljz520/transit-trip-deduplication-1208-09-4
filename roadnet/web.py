"""路网训练台 Web 控制台（stdlib http.server，无第三方依赖）。

提供车次列表与点击详情、车次+时刻反查边、等价性对比、回传顺序试训、
检查点/更正/版本发布的交互式接口，以及性能基准触发。前端为
``roadnet/webapp`` 下的原生 HTML/JS/CSS。
"""

from __future__ import annotations

import json
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from .bench import run_performance_check
from .evaluation import EdgeModel
from .ledger import EventLedger
from .model import EQUIV_TOL
from .query import trip_training_detail
from .scenario import (
    CFG,
    apply_correction_scenario,
    build_checkpoint_scenario,
    build_equivalence_tape,
    evaluate_checkpoint_scenario,
    run_equivalence_check,
    run_order_swap_check,
    _shuffled,
)
from .training import CentralizedTrainer

WEBAPP_DIR = Path(__file__).resolve().parent / "webapp"


class WebConsole:
    """控制台后端状态：等价试带常驻 + 检查点试带可重置/应用更正。"""

    def __init__(self, data_dir: str | Path | None = None) -> None:
        self._lock = threading.Lock()
        self.tape = build_equivalence_tape()
        self.eq_network = self.tape.make_network()
        self.eq_ledger = EventLedger(self.eq_network)
        self.eq_stats = self.eq_ledger.ingest(self.tape.mixed_records)
        self.eq_heldout = self.tape.heldout
        self._equivalence_cache: dict[str, Any] | None = None
        self._order_cache: dict[str, Any] | None = None
        if data_dir is None:
            Path(".roadnet").mkdir(exist_ok=True)
            self._ck_dir = tempfile.mkdtemp(prefix="web-ck-", dir=".roadnet")
        else:
            self._ck_dir = str(data_dir)
            Path(self._ck_dir).mkdir(parents=True, exist_ok=True)
        self.ck_scenario = build_checkpoint_scenario(self._ck_dir)
        self.ck_applied = False
        self.ck_evaluation: dict[str, Any] | None = None
        from .ad.web import AdConsole

        self.ad = AdConsole()

    # ---- 总览 / 反查 ----
    def overview(self) -> dict[str, Any]:
        trips = []
        for t in self.eq_network.all_trips():
            rows = [r for r in self.eq_ledger.rows(canonical_order=False) if r.trip_key == t.trip_key]
            copies = sum(len(s.copies) for s in self.eq_ledger.samples()
                          if s.attribution and s.attribution.trip_key == t.trip_key)
            trips.append({
                "trip_id": t.trip_id,
                "line_id": t.line_id,
                "train_no": t.train_no,
                "depart_time": t.depart_time,
                "status": t.status,
                "name": t.name,
                "capacity": t.capacity,
                "stops": t.stops,
                "edge_count": len(t.edge_ids),
                "sample_count": len(rows),
                "push_copy_count": copies,
            })
        return {
            "stations": [{"station_id": s.station_id, "name": s.name, "line_id": s.line_id}
                         for s in sorted(self.eq_network.stations.values(),
                                         key=lambda s: s.station_id)],
            "trips": trips,
            "capacity_total": self.eq_network.capacity_total(),
            "raw_count": self.eq_stats["raw_count"],
            "unique_count": self.eq_stats["unique_count"],
            "duplicate_count": self.eq_stats["duplicate_count"],
            "tolerance": EQUIV_TOL,
        }

    def trip_detail(self, train_no: str, depart_time: str | None) -> dict[str, Any]:
        return trip_training_detail(self.eq_network, self.eq_ledger.samples(), train_no, depart_time)

    # ---- 等价性 ----
    def equivalence(self) -> dict[str, Any]:
        if self._equivalence_cache is None:
            rep = run_equivalence_check()
            self._equivalence_cache = {
                "passed": rep["passed"],
                "detail": rep["detail"],
                "metrics": rep["metrics"],
                "station_diffs": rep["station_diffs"],
                "preds_base": rep["preds_base"],
                "preds_part": rep["preds_part"],
                "partition_stats": rep["partition_stats"],
                "tolerance": EQUIV_TOL,
            }
        return self._equivalence_cache

    # ---- 顺序试训 ----
    def order_overview(self) -> dict[str, Any]:
        if self._order_cache is None:
            rep = run_order_swap_check()
            self._order_cache = {
                "passed": rep["passed"],
                "detail": rep["detail"],
                "per_order_max_diff": rep["per_order_max_diff"],
            }
        return self._order_cache

    def order_rerun(self, mode: str) -> dict[str, Any]:
        records = self.tape.canonical_records
        if mode == "reverse":
            recs = list(reversed(records))
            label = "完全逆序"
        elif mode == "shuffle7":
            recs = _shuffled(records, 7)
            label = "固定打乱 seed=7"
        elif mode == "shuffle42":
            recs = _shuffled(records, 42)
            label = "固定打乱 seed=42"
        else:
            recs = list(records)
            label = "原始回传顺序"
        net = self.tape.make_network()
        ledger = EventLedger(net)
        ledger.ingest(recs)
        result = CentralizedTrainer(net.edge_ids(), [0.0] * len(net.edge_ids()), CFG).fit(ledger.rows())
        preds = self.tape.heldout.predict(EdgeModel(net.edge_ids(), result.final_weights))
        ref = self.equivalence()["preds_base"]
        diffs = {s: abs(preds[s] - ref[s]) for s in preds}
        return {"mode": mode, "label": label, "predictions": preds,
                "max_diff_vs_reference": max(diffs.values()), "station_diffs": diffs}

    # ---- 检查点 / 更正 ----
    def checkpoint_state(self) -> dict[str, Any]:
        scn = self.ck_scenario
        ck_verify = scn.ck_verify or None
        if not ck_verify:
            from .checkpoint import verify_checkpoint

            ck_verify = verify_checkpoint(scn.ck0, tol=1e-9)
        state: dict[str, Any] = {
            "checkpoint_id": scn.ck0.checkpoint_id,
            "revision": scn.ck0.revision,
            "steps": scn.ck0.steps,
            "ck_verify": ck_verify,
            "initial_predictions": scn.ck0.predictions,
            "eval_ids": scn.ck0.eval_ids,
            "applied": self.ck_applied,
            "version_table": self._version_table(),
        }
        if self.ck_applied and self.ck_evaluation is not None:
            ev = self.ck_evaluation
            state.update({
                "correction": ev["correction"],
                "hist_vs_current_diffs": ev["hist_vs_current_diffs"],
                "weight_delta": ev["weight_delta"],
                "affected": sorted(scn.affected),
                "evaluation_passed": ev["passed"],
                "evaluation_detail": ev["detail"],
                "ingest_stats": scn.publish_outcome.get("ingest_stats"),
            })
        return state

    def _version_table(self) -> list[dict[str, Any]]:
        return self.ck_scenario.ws.registry.version_table()

    def apply_checkpoint_correction(self) -> dict[str, Any]:
        with self._lock:
            if not self.ck_applied:
                apply_correction_scenario(self.ck_scenario)
                self.ck_evaluation = evaluate_checkpoint_scenario(self.ck_scenario)
                self.ck_applied = True
            return self.checkpoint_state()

    def reset_checkpoint(self) -> dict[str, Any]:
        with self._lock:
            self.ck_scenario = build_checkpoint_scenario(self._ck_dir)
            self.ck_applied = False
            self.ck_evaluation = None
            return self.checkpoint_state()

    # ---- 性能 ----
    def benchmark(self) -> dict[str, Any]:
        result = run_performance_check(n_events=500_000, resend_ratio=0.08, run_parallel=False)
        return result.to_dict()


def make_handler(console: WebConsole) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        server_version = "RoadNetBench/1.0"

        def log_message(self, fmt: str, *args: Any) -> None:  # 静默访问日志
            return

        def _send_json(self, payload: Any, status: int = 200) -> None:
            body = json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_file(self, rel: str, content_type: str) -> None:
            path = (WEBAPP_DIR / rel).resolve()
            if not str(path).startswith(str(WEBAPP_DIR.resolve())) or not path.is_file():
                self.send_error(404, "Not found")
                return
            body = path.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path
            qs = parse_qs(parsed.query)
            try:
                if path in ("/", "/index.html"):
                    self._send_file("index.html", "text/html; charset=utf-8")
                elif path == "/app.js":
                    self._send_file("app.js", "application/javascript; charset=utf-8")
                elif path == "/styles.css":
                    self._send_file("styles.css", "text/css; charset=utf-8")
                elif path == "/api/overview":
                    self._send_json(console.overview())
                elif path == "/api/trip":
                    train = qs.get("train", [""])[0]
                    tm = qs.get("time", [None])[0]
                    if not train:
                        self._send_json({"error": "缺少 train 参数"}, 400)
                    else:
                        self._send_json(console.trip_detail(train, tm or None))
                elif path == "/api/equivalence":
                    self._send_json(console.equivalence())
                elif path == "/api/order":
                    mode = qs.get("mode", ["overview"])[0]
                    if mode == "overview":
                        self._send_json(console.order_overview())
                    else:
                        self._send_json(console.order_rerun(mode))
                elif path == "/api/checkpoint/state":
                    self._send_json(console.checkpoint_state())
                elif path == "/api/bench":
                    self._send_json(console.benchmark())
                elif path == "/api/ad/overview":
                    self._send_json(console.ad.overview())
                elif path == "/api/ad/review":
                    trip_key, creative, err = self._ad_key(qs)
                    if err:
                        self._send_json({"error": err}, 400)
                    else:
                        self._send_json(console.ad.review_detail(trip_key, creative))
                elif path == "/api/ad/vouchers":
                    self._send_json(console.ad.vouchers())
                elif path == "/api/ad/underplayed":
                    self._send_json(console.ad.underplayed())
                elif path == "/api/ad/equiv":
                    self._send_json(console.ad.equivalence_check())
                elif path == "/api/ad/blind":
                    self._send_json(console.ad.blind_check())
                elif path == "/api/ad/idempotent":
                    self._send_json(console.ad.idempotency_check())
                elif path == "/api/ad/perf":
                    n_vouchers = int(qs.get("vouchers", ["300000"])[0])
                    self._send_json(console.ad.performance_check(n_vouchers))
                else:
                    self.send_error(404, "Not found")
            except Exception as exc:  # 控制台接口把错误结构化返回
                self._send_json({"error": f"{type(exc).__name__}: {exc}"}, 500)

        @staticmethod
        def _ad_key(qs: dict[str, list[str]]) -> tuple[tuple[str, str, str] | None, str, str]:
            day = qs.get("day", [""])[0]
            vehicle = qs.get("vehicle", [""])[0]
            trip_no = qs.get("trip", [""])[0]
            creative = qs.get("creative", [""])[0]
            if not (day and vehicle and trip_no and creative):
                return None, "", "缺少 day/vehicle/trip/creative 参数"
            return (day, vehicle, trip_no), creative, ""

        def _read_json_body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", 0) or 0)
            if length <= 0:
                return {}
            raw = self.rfile.read(length)
            try:
                payload = json.loads(raw.decode("utf-8"))
            except json.JSONDecodeError as exc:
                raise ValueError(f"请求体不是合法 JSON: {exc}") from exc
            if not isinstance(payload, dict):
                raise ValueError("请求体必须是 JSON 对象")
            return payload

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            try:
                if parsed.path == "/api/checkpoint/apply":
                    self._send_json(console.apply_checkpoint_correction())
                elif parsed.path == "/api/checkpoint/reset":
                    self._send_json(console.reset_checkpoint())
                elif parsed.path == "/api/ad/reset":
                    self._send_json(console.ad.reset())
                elif parsed.path == "/api/ad/settle":
                    body = self._read_json_body()
                    issuer = str(body.get("issuer", "") or body.get("reviewer", ""))
                    self._send_json(console.ad.settle_all(issuer))
                elif parsed.path in ("/api/ad/review", "/api/ad/issue"):
                    body = self._read_json_body()
                    trip_key = body.get("trip_key")
                    creative = str(body.get("creative_id", ""))
                    if not (isinstance(trip_key, list) and len(trip_key) == 3 and creative):
                        self._send_json(
                            {"error": "需要 trip_key（三元数组）与 creative_id"}, 400
                        )
                        return
                    tk = (str(trip_key[0]), str(trip_key[1]), str(trip_key[2]))
                    reviewer = str(body.get("reviewer", "") or body.get("issuer", ""))
                    note = str(body.get("note", ""))
                    if parsed.path == "/api/ad/review":
                        self._send_json(
                            console.ad.mark_reviewed(tk, creative, reviewer, note)
                        )
                    else:
                        self._send_json(console.ad.issue_voucher(tk, creative, reviewer))
                else:
                    self.send_error(404, "Not found")
            except ValueError as exc:
                self._send_json({"error": str(exc)}, 400)
            except Exception as exc:
                self._send_json({"error": f"{type(exc).__name__}: {exc}"}, 500)

    return Handler


def serve(host: str = "127.0.0.1", port: int = 8765, *, console: WebConsole | None = None) -> int:
    console = console or WebConsole()
    handler = make_handler(console)
    httpd = ThreadingHTTPServer((host, port), handler)
    print(f"路网训练台已启动: http://{host}:{port}  (Ctrl+C 停止)")
    print("接口: /api/overview /api/trip?train=G101&time=08:00 /api/equivalence "
          "/api/order /api/checkpoint/state /api/bench")
    print("广告: /api/ad/overview /api/ad/review /api/ad/vouchers /api/ad/underplayed "
          "/api/ad/equiv /api/ad/blind /api/ad/idempotent /api/ad/perf")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止")
    finally:
        httpd.server_close()
    return 0
