import json
import tempfile
import unittest
from pathlib import Path

from roadnet.checkpoint import load_checkpoint, verify_checkpoint
from roadnet.scenario import (
    G201_KEY,
    G203_KEY,
    MIS_UIDS,
    apply_correction_scenario,
    build_checkpoint_scenario,
    evaluate_checkpoint_scenario,
    run_checkpoint_correction_check,
)


class CheckpointCorrectionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.data_dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def _build_applied(self):
        scn = build_checkpoint_scenario(self.data_dir)
        apply_correction_scenario(scn)
        return scn

    def test_full_scenario_report_passes(self):
        report = run_checkpoint_correction_check()  # 内部自建临时目录
        self.assertTrue(report["passed"], report["detail"])
        self.assertLessEqual(report["ck_verify"]["step_weight_max_diffs"][-1], 1e-9)

    def test_checkpoint_file_roundtrip_and_stepwise_replay(self):
        scn = self._build_applied()
        self.assertTrue(scn.ck0_path.exists())
        ck = load_checkpoint(scn.ck0_path)
        verify = verify_checkpoint(ck, tol=1e-12)
        self.assertTrue(verify["ok"], verify)
        # w0..w3 每一步都与重放一致
        for d in verify["step_weight_max_diffs"]:
            self.assertLess(d, 1e-12)
        self.assertLess(verify["prediction_max_diff"], 1e-12)
        # 检查点文件是合法 JSON 且带样本快照
        data = json.loads(scn.ck0_path.read_text(encoding="utf-8"))
        self.assertEqual(data["checkpoint_id"], "CK-TRIAL-0001")
        self.assertEqual(len(data["weight_history"]), 4)
        self.assertEqual(len(data["samples"]), 10)

    def test_affected_stations_get_v2_unaffected_keep_v1(self):
        scn = self._build_applied()
        ws = scn.ws
        self.assertEqual(scn.affected, {"Q1", "Q2", "Q3"})
        for sid in ("Q1", "Q2", "Q3"):
            ev = ws.registry.get(sid)
            self.assertEqual(ev.version, 2)
            self.assertNotEqual(ev.eval_id, f"EVAL-{sid}-v01")
            self.assertEqual(ev.revision, 3)
        for sid in ("R1", "R2"):
            ev = ws.registry.get(sid)
            self.assertEqual(ev.version, 1)
            self.assertEqual(ev.eval_id, f"EVAL-{sid}-v01")
            self.assertEqual(ev.revision, 1)
            self.assertAlmostEqual(ev.prediction, scn.ck0.predictions[sid], places=12)
        # 历史版本仍保留在台账中
        self.assertEqual(len(ws.registry.history["Q2"]), 2)
        self.assertEqual(len(ws.registry.history["R1"]), 1)

    def test_historical_prediction_differs_from_current_dedup_replay(self):
        scn = self._build_applied()
        diffs = scn and evaluate_checkpoint_scenario(scn)["hist_vs_current_diffs"]
        self.assertGreater(diffs["Q2"], 1.0)
        self.assertEqual(diffs["R1"], 0.0)
        self.assertEqual(diffs["R2"], 0.0)
        # 检查点快照里两条 MIS 样本仍是旧归属 G201
        mis_ids = set(scn.mis_sample_ids)
        snap = [s for s in scn.ck0.samples if s["sample_id"] in mis_ids]
        self.assertEqual(len(snap), 2)
        self.assertTrue(all(tuple(s["trip_key"]) == G201_KEY for s in snap))
        # 当前账本已更正到 G203，且历史可追溯
        for sid in scn.mis_sample_ids:
            sample = scn.ws.ledger.get_sample(sid)
            self.assertEqual(sample.attribution.trip_key, G203_KEY)
            self.assertEqual(len(sample.attribution_history), 2)
            self.assertEqual(sample.attribution_history[0].trip_key, G201_KEY)

    def test_weight_delta_only_on_touched_edges(self):
        scn = self._build_applied()
        touched = scn.correction.touched_edges
        self.assertEqual(touched, {"L2|Q1>Q2", "L2|Q2>Q3", "L2|Q1>Q3"})
        for eid, delta in scn.weight_delta.items():
            if eid in touched:
                self.assertNotAlmostEqual(delta, 0.0, places=9, msg=eid)
            else:
                self.assertAlmostEqual(delta, 0.0, places=12, msg=eid)
        # 更正方向：旧边失去样本影响（权重下降），新直达边获得样本（权重上升）
        self.assertLess(scn.weight_delta["L2|Q1>Q2"], 0)
        self.assertLess(scn.weight_delta["L2|Q2>Q3"], 0)
        self.assertGreater(scn.weight_delta["L2|Q1>Q3"], 0)
        self.assertAlmostEqual(scn.weight_delta["L3|R1>R2"], 0.0, places=12)

    def test_correction_is_traceable_to_resend_copies(self):
        scn = self._build_applied()
        corr = scn.correction
        self.assertEqual(len(corr.items), 2)
        for item in corr.items:
            sample = scn.ws.ledger.get_sample(item.sample_id)
            # 每条被更正样本都带着跨区重送副本链（MIX-RS-* 中包含其重发）
            regions = {c.region for c in sample.copies}
            self.assertIn("P1", regions)
            self.assertTrue(any(c.raw_id.startswith("MIX-RS") for c in sample.copies))
        # 混合批次的跨区重送没有新增规范样本
        self.assertEqual(scn.publish_outcome["ingest_stats"]["new_samples"], 0)
        self.assertEqual(scn.ws.ledger.index.raw_seen, 18)  # 10 初始 + 8 重送

    def test_evaluate_report_passes(self):
        scn = self._build_applied()
        report = evaluate_checkpoint_scenario(scn)
        self.assertTrue(report["passed"], report["detail"])


if __name__ == "__main__":
    unittest.main()
