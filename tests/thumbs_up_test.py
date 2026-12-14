"""Non-camera tests for THUMBS UP hand-shape and temporal detection."""

import sys
import types
import unittest
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from gestures.thumbs_up import DetectedHand, ThumbsUpDetector, thumbs_up_shape  # noqa: E402
from gestures.gesture_detection import GestureClassifier  # noqa: E402


def point(x, y):
    return types.SimpleNamespace(x=x, y=y, z=0.0)


def thumbs_up_landmarks():
    values = [point(0.5, 0.8) for _ in range(21)]
    values[1], values[2], values[3], values[4] = (
        point(0.44, 0.72), point(0.42, 0.65), point(0.43, 0.45), point(0.44, 0.25)
    )
    for mcp, pip, dip, tip, x in (
        (5, 6, 7, 8, 0.40), (9, 10, 11, 12, 0.48),
        (13, 14, 15, 16, 0.56), (17, 18, 19, 20, 0.64),
    ):
        values[mcp] = point(x, 0.56)
        values[pip] = point(x, 0.55)
        values[dip] = point(x, 0.62)
        values[tip] = point(x, 0.70)
    return values


class ThumbsUpTests(unittest.TestCase):
    def hand(self, side="right", values=None):
        return DetectedHand(side, values or thumbs_up_landmarks())

    def test_right_and_left_genuine_shape(self):
        self.assertTrue(thumbs_up_shape(self.hand("right").landmarks)["valid"])
        self.assertTrue(thumbs_up_shape(self.hand("left").landmarks)["valid"])

    def test_open_palm_is_rejected(self):
        values = thumbs_up_landmarks()
        for tip in (8, 12, 16, 20):
            values[tip] = point(values[tip].x, 0.20)
        self.assertFalse(thumbs_up_shape(values)["valid"])

    def test_closed_fist_is_rejected(self):
        values = thumbs_up_landmarks()
        values[3], values[4] = point(0.48, 0.65), point(0.52, 0.68)
        self.assertFalse(thumbs_up_shape(values)["valid"])

    def test_pointing_index_is_rejected(self):
        values = thumbs_up_landmarks()
        values[8] = point(0.40, 0.20)
        self.assertFalse(thumbs_up_shape(values)["valid"])

    def test_sideways_thumb_is_rejected(self):
        values = thumbs_up_landmarks()
        values[3], values[4] = point(0.30, 0.64), point(0.16, 0.62)
        self.assertFalse(thumbs_up_shape(values)["valid"])

    def test_wrist_alone_is_rejected(self):
        self.assertFalse(thumbs_up_shape([point(0.5, 0.5)])["valid"])

    def test_one_frame_does_not_emit_but_sustained_shape_does(self):
        detector = ThumbsUpDetector()
        hand = self.hand()
        self.assertIsNone(detector.update([hand], 0.0))
        self.assertIsNone(detector.update([hand], 0.1))
        self.assertEqual(detector.update([hand], 0.25), "right")

    def test_stable_left_hand_pose_emits(self):
        detector = ThumbsUpDetector()
        hand = self.hand("left")
        self.assertIsNone(detector.update([hand], 0.0))
        self.assertEqual(detector.update([hand], 0.25), "left")

    def test_low_confidence_hand_is_rejected(self):
        detector = ThumbsUpDetector()
        hand = DetectedHand("right", thumbs_up_landmarks(), confidence=0.49)
        self.assertIsNone(detector.update([hand], 0.0))
        self.assertIsNone(detector.update([hand], 0.5))
        self.assertFalse(detector.is_confirming)

    def test_brief_noisy_pose_does_not_emit(self):
        detector = ThumbsUpDetector()
        hand = self.hand()
        self.assertIsNone(detector.update([hand], 0.0))
        self.assertIsNone(detector.update([], 0.1))
        self.assertIsNone(detector.update([hand], 0.2))
        self.assertIsNone(detector.update([hand], 0.3))

    def test_wave_motion_with_open_hand_is_not_thumbs_up(self):
        detector = ThumbsUpDetector()
        values = thumbs_up_landmarks()
        for tip in (8, 12, 16, 20):
            values[tip] = point(values[tip].x, 0.20)
        results = []
        for index, wrist_x in enumerate((0.40, 0.46, 0.40, 0.46)):
            moving = [point(p.x + wrist_x - 0.40, p.y) for p in values]
            results.append(
                detector.update([self.hand("right", moving)], index * 0.1)
            )
        self.assertTrue(all(result is None for result in results))

    def test_holding_does_not_repeat_and_release_allows_new_gesture(self):
        detector = ThumbsUpDetector()
        hand = self.hand("left")
        detector.update([hand], 0.0)
        self.assertEqual(detector.update([hand], 0.25), "left")
        self.assertIsNone(detector.update([hand], 2.0))
        detector.update([], 2.1)
        detector.update([hand], 2.2)
        self.assertEqual(detector.update([hand], 2.5), "left")

    def test_candidate_and_release_clear_wave_then_rearm_fresh(self):
        detector = ThumbsUpDetector()
        classifier = GestureClassifier()
        hand = self.hand("right")

        detector.update([hand], 0.0)
        self.assertEqual(
            classifier.update((0.30, 0.5), (0.40, 0.5), 0.0,
                              detector.confirming_sides),
            (None, None),
        )
        detector.update([hand], 0.25)
        classifier.update((0.30, 0.5), (0.48, 0.5), 0.25,
                          detector.confirming_sides)

        detector.update([], 0.35)
        self.assertEqual(detector.released_sides, {"right"})
        self.assertEqual(
            classifier.update((0.30, 0.5), (0.40, 0.5), 0.35,
                              detector.released_sides),
            (None, None),
        )

        results = [
            classifier.update((0.30, 0.5), (x, 0.5), timestamp)[0]
            for timestamp, x in (
                (0.45, 0.40), (0.55, 0.46), (0.65, 0.40), (0.75, 0.46)
            )
        ]
        self.assertEqual(results[-1], "wave")

    def test_static_thumbs_up_cannot_trigger_wave(self):
        detector = ThumbsUpDetector()
        classifier = GestureClassifier()
        hand = self.hand("right")
        results = []
        for index, wrist_x in enumerate((0.40, 0.445, 0.40, 0.445)):
            timestamp = index * 0.1
            detector.update([hand], timestamp)
            results.append(
                classifier.update(
                    (0.30, 0.5),
                    (wrist_x, 0.5),
                    timestamp,
                    detector.confirming_sides | detector.released_sides,
                )[0]
            )
        self.assertNotIn("wave", results)

    def test_failed_candidate_discards_stale_wave_history(self):
        detector = ThumbsUpDetector()
        classifier = GestureClassifier()
        hand = self.hand("left")
        detector.update([hand], 0.0)
        classifier.update((0.40, 0.5), (0.70, 0.5), 0.0,
                          detector.confirming_sides)
        detector.update([], 0.1)
        result = classifier.update(
            (0.46, 0.5), (0.70, 0.5), 0.1, detector.released_sides
        )
        self.assertEqual(result, (None, None))

    def test_visible_non_thumbs_hand_does_not_disable_wave(self):
        detector = ThumbsUpDetector()
        classifier = GestureClassifier()
        open_palm = thumbs_up_landmarks()
        for tip in (8, 12, 16, 20):
            open_palm[tip] = point(open_palm[tip].x, 0.20)
        hand = self.hand("right", open_palm)
        results = []
        for index, x in enumerate((0.40, 0.46, 0.40, 0.46)):
            detector.update([hand], index * 0.1)
            results.append(classifier.update(
                (0.30, 0.5), (x, 0.5), index * 0.1,
                detector.confirming_sides | detector.released_sides,
            )[0])
        self.assertEqual(results[-1], "wave")

    def test_clap_ownership_cancels_and_blocks_thumb_confirmation(self):
        detector = ThumbsUpDetector()
        hand = self.hand("left")
        detector.update([hand], 0.0)
        self.assertTrue(detector.is_confirming)
        detector.cancel_all("CLAP owns classifier")
        self.assertFalse(detector.is_confirming)
        self.assertEqual(detector.confirming_sides, set())

    def test_clap_rearm_priority_keeps_thumb_transitions_out_of_wave_state(self):
        detector = ThumbsUpDetector()
        classifier = GestureClassifier()
        hand = self.hand("right")
        classifier._clap_rearm_pending = True
        classifier._clap_rearm_previous = ((0.35, 0.5), (0.65, 0.5))

        # App-level priority cancels rather than advances the visible hand shape.
        detector.update([hand], 0.0)
        if classifier.clap_owns_classifier:
            detector.cancel_all("CLAP owns classifier")
        self.assertFalse(detector.is_confirming)
        self.assertEqual(
            classifier.update((0.30, 0.5), (0.70, 0.5), 0.1),
            (None, None),
        )


if __name__ == "__main__":
    unittest.main()
