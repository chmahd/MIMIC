"""Focused tests for reliable two-wrist clap detection."""

import sys
import unittest
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from gestures.gesture_detection import ClapDetector, GestureClassifier  # noqa: E402


class ClapTests(unittest.TestCase):
    @staticmethod
    def wrists(distance, y=0.5):
        return (0.5 - distance / 2, y), (0.5 + distance / 2, y)

    def feed(self, samples):
        detector = ClapDetector()
        return [
            detector.update(*self.wrists(distance, y), timestamp)
            for timestamp, distance, y in samples
        ]

    def test_clear_clap_detected(self):
        results = self.feed([
            (0.0, 0.30, 0.5), (0.2, 0.21, 0.5),
            (0.4, 0.10, 0.5), (0.6, 0.30, 0.5),
        ])
        self.assertTrue(results[-1])

    def test_slow_intentional_clap_within_window_detected(self):
        results = self.feed([
            (0.0, 0.32, 0.5), (0.25, 0.28, 0.5),
            (0.50, 0.23, 0.5), (0.75, 0.16, 0.5),
            (0.90, 0.09, 0.5), (1.20, 0.30, 0.5),
        ])
        self.assertTrue(results[-1])

    def test_chest_and_lower_claps_detected(self):
        for y in (0.60, 0.78):
            with self.subTest(y=y):
                results = self.feed([
                    (0.0, 0.30, y), (0.2, 0.20, y),
                    (0.4, 0.10, y), (0.6, 0.30, y),
                ])
                self.assertTrue(results[-1])

    def test_hands_already_together_or_praying_do_not_detect(self):
        results = self.feed([(index * 0.1, 0.08, 0.5) for index in range(12)])
        self.assertFalse(any(results))

    def test_one_hand_only_does_not_detect(self):
        detector = ClapDetector()
        self.assertFalse(detector.update((0.3, 0.5), None, 0.0))
        self.assertFalse(detector.update((0.45, 0.5), None, 0.2))

    def test_moving_apart_only_does_not_detect(self):
        results = self.feed([
            (0.0, 0.25, 0.5), (0.1, 0.30, 0.5), (0.2, 0.36, 0.5)
        ])
        self.assertFalse(any(results))

    def test_crossed_arm_path_does_not_detect(self):
        detector = ClapDetector()
        samples = (
            (0.0, (0.30, 0.5), (0.70, 0.5)),
            (0.2, (0.40, 0.5), (0.60, 0.5)),
            (0.4, (0.45, 0.5), (0.55, 0.5)),
            (0.6, (0.70, 0.5), (0.30, 0.5)),
        )
        results = [
            detector.update(left, right, timestamp)
            for timestamp, left, right in samples
        ]
        self.assertFalse(any(results))

    def test_open_close_jitter_does_not_detect(self):
        results = self.feed([
            (0.0, 0.30, 0.5), (0.1, 0.296, 0.5),
            (0.2, 0.302, 0.5), (0.3, 0.297, 0.5),
            (0.4, 0.301, 0.5),
        ])
        self.assertFalse(any(results))

    def test_wave_motion_is_not_clap(self):
        classifier = GestureClassifier()
        results = [
            classifier.update((x, 0.5), (0.80, 0.5), index * 0.1)[0]
            for index, x in enumerate((0.40, 0.46, 0.40, 0.46))
        ]
        self.assertNotIn("clap", results)

    def test_static_thumbs_up_wrist_positions_are_not_clap(self):
        detector = ClapDetector()
        results = [
            detector.update((0.30, 0.5), (0.60, 0.5), index * 0.1)
            for index in range(10)
        ]
        self.assertFalse(any(results))

    def test_cooldown_prevents_duplicate(self):
        detector = ClapDetector()
        first = [
            detector.update(*self.wrists(distance), timestamp)
            for timestamp, distance in (
                (0.0, 0.30), (0.2, 0.20), (0.4, 0.10), (0.6, 0.30)
            )
        ]
        second = [
            detector.update(*self.wrists(distance), timestamp)
            for timestamp, distance in (
                (0.7, 0.20), (0.8, 0.10), (0.9, 0.30)
            )
        ]
        self.assertEqual(first.count(True), 1)
        self.assertFalse(any(second))


if __name__ == "__main__":
    unittest.main()
