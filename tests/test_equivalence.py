import unittest

from roadnet.model import EQUIV_TOL
from roadnet.scenario import (
    build_equivalence_tape,
    run_equivalence_check,
    run_order_swap_check,
)
from roadnet.training import TrainConfig, CentralizedTrainer, EdgeModel
from roadnet.ledger import EventLedger
from roadnet.identity import split_by_region
from roadnet.training import build_partitioned_run


class EquivalenceTests(unittest.TestCase):
    def test_acceptance_equivalence_report_passes_tolerance(self):
        report = run_equivalence_check()
        self.assertTrue(report["passed"], report["detail"])
        self.assertLessEqual(report["metrics"]["max_abs_diff"], EQUIV_TOL)
        # 本实现的求和结构几乎一致，实际偏差远小于判准上限。
        self.assertLess(report["metrics"]["max_abs_diff"], 1e-8)

    def test_every_entity_station_compared(self):
        report = run_equivalence_check()
        self.assertEqual(set(report["station_diffs"]),
                         {"S01", "S02", "S03", "S04", "S05", "S06"})
        for s, d in report["station_diffs"].items():
            self.assertGreaterEqual(d, 0.0)
            self.assertLessEqual(d, EQUIV_TOL)

    def test_partitioned_and_centralized_use_same_canonical_set(self):
        report = run_equivalence_check()
        self.assertEqual(report["metrics"]["canonical_base"],
                         report["metrics"]["canonical_partition"])
        self.assertEqual(report["partition_stats"]["canonical_total"], 26)
        self.assertEqual(report["partition_stats"]["cross_partition_duplicate_keys"], 9)
        # 两个分片的属主行合计恰好等于规范样本数（重送不重复计训练）。
        self.assertEqual(sum(report["partition_stats"]["shard_row_counts"].values()), 26)

    def test_order_swap_is_invariant(self):
        report = run_order_swap_check()
        self.assertTrue(report["passed"], report["detail"])
        self.assertLessEqual(report["metrics"]["worst_max_abs_diff"], 1e-12)
        for name, d in report["per_order_max_diff"].items():
            self.assertEqual(d, 0.0, name)

    def test_same_initial_weights_object_values(self):
        tape = build_equivalence_tape()
        init = [0.0] * len(tape.edge_universe)
        net_a = tape.make_network()
        led_a = EventLedger(net_a)
        led_a.ingest(tape.canonical_records)
        r_a = CentralizedTrainer(net_a.edge_ids(), list(init), TrainConfig(3, 0.1)).fit(led_a.rows())

        net_b = tape.make_network()
        streams = split_by_region(tape.canonical_records)
        r_b, stats = build_partitioned_run(streams, net_b, list(init), TrainConfig(3, 0.1))
        self.assertEqual(r_a.weights_history[0], r_b.weights_history[0])
        self.assertLess(
            max(abs(x - y) for x, y in zip(r_a.final_weights, r_b.final_weights)),
            1e-8,
        )
        self.assertEqual(stats["canonical_total"], 26)

    def test_three_steps_recorded(self):
        tape = build_equivalence_tape()
        net = tape.make_network()
        ledger = EventLedger(net)
        ledger.ingest(tape.canonical_records)
        result = CentralizedTrainer(net.edge_ids(), [0.0] * len(net.edge_ids()),
                                   TrainConfig(steps=3)).fit(ledger.rows())
        self.assertEqual(len(result.weights_history), 4)  # w0 + w1..w3
        self.assertEqual(len(result.step_records), 3)


if __name__ == "__main__":
    unittest.main()
