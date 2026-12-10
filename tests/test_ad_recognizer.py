"""车载识别模型：无状态确定性、顺序/倒序无关与跨哈希种子稳定。"""

import os
import subprocess
import sys
import unittest

from roadnet.ad.model import (
    FPS,
    Frame,
    PROB_EQUIV_TOL,
    PROB_THRESHOLD,
    max_prob_diff,
    trip_key_of,
)
from roadnet.ad.recognizer import (
    VehicleAdRecognizer,
    ad_frame_fingerprint,
    make_frame,
    offair_frame_fingerprint,
    recognize_segments,
    recognize_windows,
)

TRIP = trip_key_of("2026-12-10", "沪B-1001", "T8801")
CREATIVE = "AD-ALPHA"


def _frames(n_seconds: int, *, on_air_predicate):
    return [
        make_frame(TRIP, CREATIVE, fi, is_playing=on_air_predicate(fi))
        for fi in range(n_seconds * FPS)
    ]


class RecognizerScoreTests(unittest.TestCase):
    def test_on_air_and_off_air_frames_split_around_threshold(self):
        recognizer = VehicleAdRecognizer()
        on_frame = make_frame(TRIP, CREATIVE, 0, is_playing=True)
        off_frame = make_frame(TRIP, CREATIVE, 1, is_playing=False)
        self.assertEqual(on_frame.content_fp, ad_frame_fingerprint(CREATIVE, 0))
        self.assertEqual(off_frame.content_fp, offair_frame_fingerprint(TRIP, 1))
        self.assertGreaterEqual(
            recognizer.frame_score(TRIP, CREATIVE, on_frame), PROB_THRESHOLD
        )
        self.assertLess(
            recognizer.frame_score(TRIP, CREATIVE, off_frame), PROB_THRESHOLD
        )

    def test_frame_score_is_pure_across_recognizer_instances(self):
        frame = make_frame(TRIP, CREATIVE, 5, is_playing=True)
        a = VehicleAdRecognizer().frame_score(TRIP, CREATIVE, frame)
        b = VehicleAdRecognizer(model_version="vad-recognizer-1").frame_score(
            TRIP, CREATIVE, frame
        )
        self.assertEqual(a, b)
        # 模型版本是打分盐值，换版本结果可追溯地不同。
        other = VehicleAdRecognizer(model_version="vad-recognizer-2").frame_score(
            TRIP, CREATIVE, frame
        )
        self.assertNotEqual(a, other)

    def test_duplicate_frames_fold_once(self):
        frame = make_frame(TRIP, CREATIVE, 0, is_playing=True)
        windows = recognize_windows(TRIP, CREATIVE, [frame, frame, frame])
        self.assertEqual(len(windows), 1)
        self.assertEqual(windows[0].frame_count, 1)

    def test_conflicting_content_on_same_clock_frame_raises(self):
        good = make_frame(TRIP, CREATIVE, 0, is_playing=True)
        bad = Frame(0, offair_frame_fingerprint(TRIP, 0))
        with self.assertRaises(ValueError):
            recognize_windows(TRIP, CREATIVE, [good, bad])


class WindowAggregationTests(unittest.TestCase):
    def test_windows_align_to_vehicle_clock_seconds(self):
        frames = _frames(3, on_air_predicate=lambda fi: True)
        windows = recognize_windows(TRIP, CREATIVE, frames)
        self.assertEqual([w.window_index for w in windows], [0, 1, 2])
        self.assertEqual([w.start_frame for w in windows], [0, FPS, 2 * FPS])
        self.assertTrue(all(w.frame_count == FPS for w in windows))

    def test_reverse_delivery_is_probability_invariant(self):
        frames = _frames(4, on_air_predicate=lambda fi: fi // FPS != 1)
        forward = recognize_windows(TRIP, CREATIVE, frames)
        reverse = recognize_windows(TRIP, CREATIVE, list(reversed(frames)))
        self.assertEqual(
            [w.window_id for w in forward], [w.window_id for w in reverse]
        )
        diff = max_prob_diff([w.prob for w in forward], [w.prob for w in reverse])
        self.assertLessEqual(diff, 1e-12)
        self.assertLessEqual(diff, PROB_EQUIV_TOL)
        # 缺口窗（第 1 秒）不过线，其余窗过线。
        self.assertFalse(forward[1].is_valid)
        self.assertTrue(all(w.is_valid for i, w in enumerate(forward) if i != 1))

    def test_separate_vehicles_score_independently(self):
        trip_b = trip_key_of("2026-12-10", "沪B-1002", "T8802")
        frames_a = _frames(2, on_air_predicate=lambda fi: True)
        frames_b = [
            make_frame(trip_b, CREATIVE, fi, is_playing=True)
            for fi in range(2 * FPS)
        ]
        wins_a = recognize_windows(TRIP, CREATIVE, frames_a)
        wins_b = recognize_windows(trip_b, CREATIVE, frames_b)
        self.assertTrue(all(w.trip_key == TRIP for w in wins_a))
        self.assertTrue(all(w.trip_key == trip_b for w in wins_b))
        # 行程键参与打分盐值：两车各算各的概率，且窗 ID 因行程键不同而隔离；
        # 同一辆车重算则逐位复现，证明每辆车的账都是独立且确定的。
        wins_a_again = recognize_windows(TRIP, CREATIVE, list(frames_a))
        for wa, wb, wa2 in zip(wins_a, wins_b, wins_a_again):
            self.assertNotEqual(wa.window_id, wb.window_id)
            self.assertEqual(wa.prob, wa2.prob)
            self.assertGreaterEqual(wa.prob, PROB_THRESHOLD)
            self.assertGreaterEqual(wb.prob, PROB_THRESHOLD)

    def test_recognize_segments_rejects_mixed_trips(self):
        from roadnet.ad.model import VideoSegment

        seg_a = VideoSegment(
            segment_id="A", trip_key=TRIP, creative_id=CREATIVE,
            first_frame=0, last_frame=FPS - 1,
            frames=_frames(1, on_air_predicate=lambda fi: True),
        )
        trip_b = trip_key_of("2026-12-10", "沪B-1002", "T8802")
        seg_b = VideoSegment(
            segment_id="B", trip_key=trip_b, creative_id=CREATIVE,
            first_frame=0, last_frame=FPS - 1,
            frames=[make_frame(trip_b, CREATIVE, fi, is_playing=True)
                    for fi in range(FPS)],
        )
        with self.assertRaises(ValueError):
            recognize_segments([seg_a, seg_b])

    def test_recognize_segments_records_sources_for_overlapping_parts(self):
        from roadnet.ad.model import VideoSegment

        frames = _frames(4, on_air_predicate=lambda fi: True)
        seg1 = VideoSegment(
            segment_id="SEG-1", trip_key=TRIP, creative_id=CREATIVE,
            first_frame=0, last_frame=2 * FPS - 1, frames=frames[:2 * FPS],
        )
        seg2 = VideoSegment(
            segment_id="SEG-2", trip_key=TRIP, creative_id=CREATIVE,
            first_frame=2 * FPS, last_frame=4 * FPS - 1, frames=frames[2 * FPS:],
        )
        windows = recognize_segments([seg2, seg1])  # 故意乱序传入
        self.assertEqual([w.window_index for w in windows], [0, 1, 2, 3])
        self.assertEqual(windows[0].source_segment_ids, ["SEG-1"])
        self.assertEqual(windows[3].source_segment_ids, ["SEG-2"])


class HashSeedDeterminismTests(unittest.TestCase):
    def test_scores_identical_under_opposite_pythonhashseed(self):
        # 识别打分依赖 SHA-256 而非内置哈希，换 PYTHONHASHSEED 必须逐位不变。
        workspace = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        code = (
            "import sys; sys.path.insert(0, %r);"
            "from roadnet.ad.recognizer import VehicleAdRecognizer;"
            "from roadnet.ad.recognizer import make_frame;"
            "from roadnet.ad.model import trip_key_of;"
            "tk = trip_key_of('2026-12-10', '沪B-1001', 'T8801');"
            "r = VehicleAdRecognizer();"
            "out = [r.frame_score(tk, 'AD-ALPHA', make_frame(tk, 'AD-ALPHA', i, is_playing=(i %% 2 == 0)))"
            " for i in range(50)];"
            "print(repr(out))" % workspace
        )
        env_base = dict(os.environ)
        results = []
        for seed in ("0", "1", "12345"):
            env = dict(env_base, PYTHONHASHSEED=seed)
            proc = subprocess.run(
                [sys.executable, "-I", "-c", code],
                capture_output=True, text=True, env=env, check=True,
            )
            results.append(proc.stdout.strip())
        self.assertEqual(len(set(results)), 1)


if __name__ == "__main__":
    unittest.main()
