"""Non-camera tests for reusable wave-detection logic."""

import sys
import unittest
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from gestures.gesture_detection import ArmPoints, WaveDetector  # noqa: E402


def arm(wrist_x, wrist_y=0.30):
    return ArmPoints(shoulder=(0.5, 0.5), elbow=(0.5, 0.4), wrist=(wrist_x, wrist_y))


class WaveDetectorTests(unittest.TestCase):
    def setUp(self):
        self.detector = WaveDetector()

    def feed(self, xs, start=0.0, step=0.2, wrist_y=0.30):
        return [
            self.detector.update("left", arm(x, wrist_y), start + index * step)
            for index, x in enumerate(xs)
        ]

    def test_valid_wave_sequence_triggers(self):
        results = self.feed([0.40, 0.50, 0.40, 0.50, 0.40])
        self.assertEqual(results.count(True), 1)
        self.assertTrue(results[-1])

    def test_insufficient_movement_does_not_trigger(self):
        results = self.feed([0.40, 0.44, 0.39, 0.45, 0.40, 0.44])
        self.assertFalse(any(results))

    def test_movement_below_shoulder_does_not_trigger(self):
        results = self.feed([0.40, 0.50, 0.40, 0.50, 0.40], wrist_y=0.65)
        self.assertFalse(any(results))

    def test_cooldown_prevents_immediate_repeat(self):
        first = self.feed([0.40, 0.50, 0.40, 0.50, 0.40])
        second = self.feed([0.50, 0.40, 0.50, 0.40, 0.50], start=1.0)
        self.assertTrue(any(first))
        self.assertFalse(any(second))


if __name__ == "__main__":
    unittest.main()
