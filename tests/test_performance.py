import unittest

from roadnet.bench import generate_benchmark_records, run_performance_check
from roadnet.model import PERF_MIN_TPS


class PerformanceTests(unittest.TestCase):
    def test_generator_ratio_and_identity_space(self):
        records, spec = generate_benchmark_records(50_000, 0.08, shuffle=False)
        self.assertEqual(len(records), 50_000)
        uids = {r.event_uid for r in records}
        # 46000 个基础事件 uid 唯一；4000 条重送复用已有 uid
        self.assertEqual(len(uids), 46_000)
        self.assertEqual(len(spec), 120)

    def test_500k_with_8pct_resends_above_floor(self):
        result = run_performance_check(
            n_events=500_000, resend_ratio=0.08,
            min_tps=PERF_MIN_TPS, run_parallel=False,
        )
        self.assertEqual(result.raw_count, 500_000)
        self.assertEqual(result.duplicate_count, 40_000)
        self.assertEqual(result.unique_count, 460_000)
        self.assertTrue(
            result.passed,
            f"吞吐 {result.throughput_tps:.0f} 低于底线 {PERF_MIN_TPS}: {result.notes}",
        )
        self.assertGreaterEqual(result.throughput_tps, PERF_MIN_TPS)


if __name__ == "__main__":
    unittest.main()
