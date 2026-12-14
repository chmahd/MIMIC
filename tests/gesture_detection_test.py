"""Non-camera tests for reusable gesture-detection logic."""

import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from gestures.gesture_detection import (  # noqa: E402
    LEFT_ARM,
    RIGHT_ARM,
    ArmPoints,
    ClapDetector,
    GestureClassifier,
    WaveDetector,
    reliable_wrist_point,
)


def arm(wrist_x, wrist_y=0.50):
    return ArmPoints(shoulder=(0.5, 0.5), elbow=(0.5, 0.4), wrist=(wrist_x, wrist_y))


def wrist_from_visibility(wrist_x, wrist_y, shoulder_visibility, elbow_visibility):
    landmarks = [types.SimpleNamespace(visibility=1.0, presence=1.0) for _ in range(17)]
    landmarks[LEFT_ARM[0]].visibility = shoulder_visibility
    landmarks[LEFT_ARM[1]].visibility = elbow_visibility
    landmarks[LEFT_ARM[2]].x = wrist_x
    landmarks[LEFT_ARM[2]].y = wrist_y
    smoothed = {LEFT_ARM[2]: (0.5, 0.5)}
    pose_tracking = types.ModuleType("tracking.pose_tracking")
    pose_tracking.landmark_is_reliable = lambda landmark: (
        landmark.visibility >= 0.5 and landmark.presence >= 0.5
    )
    with patch.dict(sys.modules, {"tracking.pose_tracking": pose_tracking}):
        return reliable_wrist_point(landmarks, smoothed, LEFT_ARM)


class WaveDetectorTests(unittest.TestCase):
    def setUp(self):
        self.detector = WaveDetector()

    def feed(self, xs, start=0.0, step=0.2, wrist_y=0.50, side="left"):
        return [
            self.detector.update(side, arm(x, wrist_y), start + index * step)
            for index, x in enumerate(xs)
        ]

    def assert_wave_at_height(self, wrist_y):
        results = self.feed([0.40, 0.46, 0.40, 0.46], wrist_y=wrist_y)
        self.assertEqual(results.count(True), 1)
        self.assertTrue(results[-1])

    def test_wave_above_shoulder_triggers(self):
        self.assert_wave_at_height(0.30)

    def test_wave_at_shoulder_height_triggers(self):
        self.assert_wave_at_height(0.50)

    def test_wave_below_shoulder_triggers(self):
        self.assert_wave_at_height(0.65)

    def test_chest_level_wave_triggers(self):
        self.assert_wave_at_height(0.60)

    def test_waist_level_wave_triggers(self):
        self.assert_wave_at_height(0.85)

    def test_small_relaxed_wave_triggers(self):
        results = self.feed(
            [
                0.400, 0.406, 0.412, 0.418, 0.424, 0.430, 0.436, 0.442,
                0.436, 0.430, 0.424, 0.418, 0.412, 0.406, 0.400,
                0.406, 0.412, 0.418, 0.424, 0.430, 0.436, 0.442,
            ],
            step=0.15,
        )
        self.assertTrue(results[-1])

    def test_medium_relaxed_wave_triggers(self):
        results = self.feed([0.40, 0.46, 0.40, 0.46])
        self.assertTrue(results[-1])

    def test_slow_relaxed_wave_triggers(self):
        results = self.feed([0.40, 0.441, 0.40, 0.441], step=1.0)
        self.assertTrue(results[-1])

    def test_below_chest_relaxed_wave_triggers(self):
        results = self.feed([0.40, 0.441, 0.40, 0.441], wrist_y=0.80)
        self.assertTrue(results[-1])

    def test_detection_uses_raw_wrist_instead_of_smoothed_position(self):
        wrist = wrist_from_visibility(
            0.41, 0.80, shoulder_visibility=1.0, elbow_visibility=1.0
        )
        self.assertEqual(wrist, (0.41, 0.80))

    def test_low_wave_with_weak_elbow_visibility_triggers(self):
        wrists = [
            wrist_from_visibility(x, 0.85, shoulder_visibility=1.0, elbow_visibility=0.1)
            for x in (0.40, 0.46, 0.40, 0.46)
        ]
        results = [
            self.detector.update("left", wrist, index * 0.2)
            for index, wrist in enumerate(wrists)
        ]
        self.assertTrue(results[-1])

    def test_low_wave_with_weak_shoulder_visibility_triggers(self):
        wrists = [
            wrist_from_visibility(x, 0.85, shoulder_visibility=0.1, elbow_visibility=1.0)
            for x in (0.40, 0.46, 0.40, 0.46)
        ]
        results = [
            self.detector.update("left", wrist, index * 0.2)
            for index, wrist in enumerate(wrists)
        ]
        self.assertTrue(results[-1])

    def test_relaxed_slower_oscillation_triggers(self):
        results = self.feed([0.40, 0.46, 0.40, 0.46], step=1.0)
        self.assertTrue(results[-1])

    def test_alternating_motion_outside_time_window_is_not_a_wave(self):
        samples = [(0.0, 0.40), (0.2, 0.46), (3.3, 0.40)]
        results = [
            self.detector.update("left", arm(wrist_x), timestamp)
            for timestamp, wrist_x in samples
        ]
        self.assertFalse(any(results))

    def test_left_hand_wave_triggers(self):
        self.assertTrue(self.feed([0.40, 0.46, 0.40, 0.46], side="left")[-1])

    def test_right_hand_wave_triggers(self):
        self.assertTrue(self.feed([0.60, 0.54, 0.60, 0.54], side="right")[-1])

    def test_static_thumbs_up_like_wrist_position_is_not_a_wave(self):
        self.assertFalse(any(self.feed([0.52] * 12, step=0.1)))

    def test_movement_into_thumbs_up_pose_then_hold_is_not_a_wave(self):
        results = self.feed([0.40, 0.46, 0.46, 0.46, 0.46, 0.46, 0.46, 0.46], step=0.1)
        self.assertFalse(any(results))

    def test_one_horizontal_move_then_hold_is_not_a_wave(self):
        results = self.feed([0.40, 0.46, 0.46, 0.46, 0.46, 0.46, 0.46, 0.46], step=0.1)
        self.assertFalse(any(results))

    def test_left_then_right_without_continued_oscillation_is_not_a_wave(self):
        results = self.feed([0.40, 0.46, 0.40])
        self.assertFalse(any(results))

    def test_stillness_clears_incomplete_wave_evidence(self):
        first = self.feed(
            [0.40, 0.46, 0.46, 0.46, 0.46, 0.46, 0.46, 0.46, 0.46],
            step=0.1,
        )
        later = self.feed([0.40, 0.46], start=1.0)
        self.assertFalse(any(first + later))

    def test_held_still_is_not_a_wave(self):
        self.assertFalse(any(self.feed([0.40, 0.40, 0.40, 0.40, 0.40])))

    def test_one_way_horizontal_movement_is_not_a_wave(self):
        results = self.feed([0.30, 0.36, 0.42, 0.48, 0.54])
        self.assertFalse(any(results))

    def test_small_jitter_does_not_trigger(self):
        results = self.feed([0.400, 0.405, 0.397, 0.404, 0.398, 0.402])
        self.assertFalse(any(results))

    def test_normal_idle_drift_does_not_trigger(self):
        results = self.feed([0.400, 0.407, 0.414, 0.421, 0.428, 0.435])
        self.assertFalse(any(results))

    def test_vertical_arm_movement_only_is_not_a_wave(self):
        results = [
            self.detector.update("left", arm(0.40, wrist_y), index * 0.2)
            for index, wrist_y in enumerate([0.30, 0.40, 0.50, 0.60, 0.50, 0.40])
        ]
        self.assertFalse(any(results))

    def test_brief_tracking_dropout_does_not_discard_wave(self):
        samples = [
            (0.00, arm(0.40)),
            (0.20, arm(0.46)),
            (0.30, None),
            (0.40, arm(0.40)),
            (0.60, arm(0.46)),
        ]
        results = [
            self.detector.update("left", points, timestamp)
            for timestamp, points in samples
        ]
        self.assertTrue(results[-1])

    def test_long_tracking_dropout_resets_wave(self):
        self.detector.update("left", arm(0.40), 0.0)
        self.detector.update("left", arm(0.46), 0.2)
        self.detector.update("left", None, 0.6)
        results = self.feed([0.40, 0.46], start=0.8)
        self.assertFalse(any(results))

    def test_cooldown_prevents_immediate_repeat(self):
        first = self.feed([0.40, 0.46, 0.40, 0.46])
        second = self.feed([0.40, 0.46, 0.40, 0.46], start=1.0)
        self.assertTrue(any(first))
        self.assertFalse(any(second))


class ClapDetectorTests(unittest.TestCase):
    def setUp(self):
        self.detector = ClapDetector()

    @staticmethod
    def wrists(distance):
        return (0.5 - distance / 2, 0.5), (0.5 + distance / 2, 0.5)

    def update(self, distance, timestamp):
        left, right = self.wrists(distance)
        return self.detector.update(left, right, timestamp)

    def test_far_close_far_triggers_one_clap(self):
        results = [
            self.update(distance, timestamp)
            for timestamp, distance in ((0.0, 0.30), (0.3, 0.08), (0.6, 0.30))
        ]
        self.assertEqual(results, [False, False, True])

    def test_wrists_staying_close_do_not_trigger(self):
        self.assertFalse(any(self.update(0.06, index * 0.1) for index in range(10)))

    def test_too_slow_far_close_far_does_not_trigger(self):
        results = [
            self.update(distance, timestamp)
            for timestamp, distance in ((0.0, 0.30), (0.5, 0.08), (1.3, 0.30))
        ]
        self.assertFalse(any(results))

    def test_cooldown_blocks_repeated_frame_sequence(self):
        first = [self.update(distance, timestamp) for timestamp, distance in (
            (0.0, 0.30), (0.2, 0.08), (0.4, 0.30)
        )]
        repeated = [self.update(distance, timestamp) for timestamp, distance in (
            (0.5, 0.08), (0.6, 0.30), (0.7, 0.08), (0.8, 0.30)
        )]
        self.assertEqual(first.count(True), 1)
        self.assertFalse(any(repeated))

    def test_natural_wrist_close_distances_trigger(self):
        for minimum in (0.14, 0.12, 0.149):
            with self.subTest(minimum=minimum):
                detector = ClapDetector()
                left, right = self.wrists(0.30)
                self.assertFalse(detector.update(left, right, 0.0))
                left, right = self.wrists(0.22)
                self.assertFalse(detector.update(left, right, 0.2))
                left, right = self.wrists(minimum)
                self.assertFalse(detector.update(left, right, 0.4))
                left, right = self.wrists(0.30)
                self.assertTrue(detector.update(left, right, 0.6))

    def test_approach_outside_new_close_threshold_does_not_clap(self):
        results = [
            self.update(distance, timestamp)
            for timestamp, distance in (
                (0.0, 0.30), (0.2, 0.23), (0.4, 0.151), (0.6, 0.30)
            )
        ]
        self.assertFalse(any(results))

    def test_close_without_return_to_far_does_not_clap(self):
        results = [
            self.update(distance, timestamp)
            for timestamp, distance in (
                (0.0, 0.30), (0.2, 0.22), (0.4, 0.14),
                (0.6, 0.16), (0.8, 0.20),
            )
        ]
        self.assertFalse(any(results))

    def test_brief_tracking_loss_preserves_active_candidate(self):
        self.update(0.30, 0.0)
        self.update(0.23, 0.1)
        self.update(0.19, 0.2)
        self.assertTrue(self.detector.is_candidate)
        self.assertFalse(self.detector.update(None, None, 0.28))
        self.assertTrue(self.detector.is_candidate)

    def test_brief_tracking_loss_around_close_can_complete(self):
        self.update(0.30, 0.0)
        self.update(0.23, 0.1)
        self.update(0.18, 0.2)
        self.assertFalse(self.detector.update(None, None, 0.27))
        self.assertFalse(self.update(0.14, 0.30))
        self.assertTrue(self.update(0.30, 0.50))

    def test_extended_tracking_loss_cancels_candidate(self):
        self.update(0.30, 0.0)
        self.update(0.23, 0.1)
        self.update(0.18, 0.2)
        self.assertTrue(self.detector.is_candidate)
        self.assertFalse(self.detector.update(None, None, 0.28))
        self.assertFalse(self.detector.update(None, None, 0.33))
        self.assertFalse(self.detector.is_candidate)

    def test_both_wrists_must_be_reliable(self):
        landmarks = [
            types.SimpleNamespace(x=0.0, y=0.0, visibility=1.0, presence=1.0)
            for _ in range(17)
        ]
        landmarks[LEFT_ARM[2]].x = 0.35
        landmarks[RIGHT_ARM[2]].x = 0.65
        landmarks[RIGHT_ARM[2]].visibility = 0.49
        pose_tracking = types.ModuleType("tracking.pose_tracking")
        pose_tracking.landmark_is_reliable = lambda landmark: (
            landmark.visibility >= 0.5 and landmark.presence >= 0.5
        )
        with patch.dict(sys.modules, {"tracking.pose_tracking": pose_tracking}):
            left = reliable_wrist_point(landmarks, {}, LEFT_ARM)
            right = reliable_wrist_point(landmarks, {}, RIGHT_ARM)
        self.assertIsNotNone(left)
        self.assertIsNone(right)
        self.assertFalse(self.detector.update(left, right, 0.0))


class GestureClassifierTests(unittest.TestCase):
    @staticmethod
    def wrists(distance, center=0.5, y=0.5):
        return (center - distance / 2, y), (center + distance / 2, y)

    def test_clap_emits_clap_without_premature_wave(self):
        classifier = GestureClassifier()
        results = []
        for timestamp, distance in (
            (0.0, 0.30), (0.1, 0.24), (0.2, 0.16),
            (0.3, 0.08), (0.4, 0.16), (0.5, 0.24), (0.6, 0.30),
        ):
            results.append(classifier.update(*self.wrists(distance), timestamp)[0])
        self.assertEqual(results[-1], "clap")
        self.assertNotIn("wave", results)

    def test_coordinated_inward_motion_suppresses_wave(self):
        classifier = GestureClassifier()
        results = []
        for timestamp, distance in ((0.0, 0.30), (0.1, 0.24), (0.2, 0.16)):
            results.append(classifier.update(*self.wrists(distance), timestamp)[0])
        self.assertNotIn("wave", results)
        self.assertTrue(classifier.clap_detector.is_candidate)

    def test_fast_bilateral_convergence_owns_before_wave_reversal(self):
        classifier = GestureClassifier()
        samples = (
            (0.0, (0.30, 0.5), (0.70, 0.5)),
            (0.1, (0.25, 0.5), (0.75, 0.5)),
            (0.2, (0.36, 0.5), (0.71, 0.5)),
        )
        results = [
            classifier.update(left, right, timestamp)[0]
            for timestamp, left, right in samples
        ]
        self.assertNotIn("wave", results)
        self.assertTrue(classifier.clap_detector.is_candidate)
        self.assertTrue(classifier.clap_owns_classifier)

    def test_one_hand_convergence_does_not_take_clap_ownership(self):
        classifier = GestureClassifier()
        classifier.update((0.30, 0.5), (0.70, 0.5), 0.0)
        classifier.update((0.35, 0.5), (0.70, 0.5), 0.1)
        classifier.update((0.40, 0.5), (0.70, 0.5), 0.2)
        self.assertFalse(classifier.clap_detector.is_candidate)
        self.assertFalse(classifier.clap_owns_classifier)

    def test_large_one_hand_drop_does_not_take_clap_ownership(self):
        classifier = GestureClassifier()
        classifier.update((0.25, 0.5), (0.75, 0.5), 0.0)
        classifier.update((0.43, 0.5), (0.75, 0.5), 0.1)
        self.assertFalse(classifier.clap_detector.is_candidate)
        self.assertFalse(classifier.clap_owns_classifier)

    def test_asymmetric_bilateral_contributions_take_ownership(self):
        classifier = GestureClassifier()
        classifier.update((0.30, 0.5), (0.70, 0.5), 0.0)
        classifier.update((0.33, 0.5), (0.688, 0.5), 0.1)
        self.assertTrue(classifier.clap_detector.is_candidate)

    def test_negligible_second_hand_contribution_does_not_take_ownership(self):
        classifier = GestureClassifier()
        classifier.update((0.30, 0.5), (0.70, 0.5), 0.0)
        classifier.update((0.34, 0.5), (0.699, 0.5), 0.1)
        self.assertFalse(classifier.clap_detector.is_candidate)

    def test_hands_translating_together_do_not_take_clap_ownership(self):
        classifier = GestureClassifier()
        classifier.update((0.25, 0.5), (0.65, 0.5), 0.0)
        classifier.update((0.30, 0.5), (0.70, 0.5), 0.1)
        self.assertFalse(classifier.clap_detector.is_candidate)

    def test_weak_bilateral_jitter_does_not_take_clap_ownership(self):
        classifier = GestureClassifier()
        classifier.update((0.30, 0.5), (0.70, 0.5), 0.0)
        classifier.update((0.304, 0.5), (0.696, 0.5), 0.1)
        self.assertFalse(classifier.clap_detector.is_candidate)

    def test_failed_weak_clap_motion_does_not_suppress_wave(self):
        classifier = GestureClassifier()
        results = [
            classifier.update((left_x, 0.5), (0.80, 0.5), timestamp)[0]
            for timestamp, left_x in (
                (0.0, 0.40),
                (0.1, 0.46),
                (0.2, 0.40),
                (0.3, 0.46),
            )
        ]
        self.assertEqual(results[-1], "wave")
        self.assertFalse(classifier.clap_owns_classifier)

    def test_wave_with_other_visible_stationary_still_triggers(self):
        classifier = GestureClassifier()
        results = [
            classifier.update((left_x, 0.5), (0.80, 0.5), index * 0.2)[0]
            for index, left_x in enumerate((0.40, 0.46, 0.40, 0.46))
        ]
        self.assertEqual(results[-1], "wave")
        self.assertFalse(classifier.clap_detector.is_candidate)

    def test_raising_one_arm_emits_neither_gesture(self):
        classifier = GestureClassifier()
        results = [
            classifier.update((0.35, y), None, index * 0.1)[0]
            for index, y in enumerate((0.8, 0.7, 0.6, 0.5, 0.4))
        ]
        self.assertTrue(all(result is None for result in results))

    def test_raising_both_arms_emits_neither_gesture(self):
        classifier = GestureClassifier()
        results = [
            classifier.update((0.35, y), (0.65, y), index * 0.1)[0]
            for index, y in enumerate((0.8, 0.7, 0.6, 0.5, 0.4))
        ]
        self.assertTrue(all(result is None for result in results))

    def test_failed_clap_candidate_releases_wave_detection(self):
        classifier = GestureClassifier()
        classifier.update(*self.wrists(0.30), 0.0)
        classifier.update(*self.wrists(0.24), 0.1)
        classifier.update(*self.wrists(0.20), 0.2)
        self.assertTrue(classifier.clap_detector.is_candidate)

        # The candidate times out into neutral re-arm, not directly into WAVE.
        self.assertEqual(classifier.update(*self.wrists(0.20), 1.5), (None, None))
        self.assertTrue(classifier.clap_owns_classifier)
        for timestamp in (1.6, 1.7, 1.8, 1.9):
            self.assertEqual(
                classifier.update((0.40, 0.5), (0.80, 0.5), timestamp),
                (None, None),
            )
        results = [
            classifier.update((left_x, 0.5), None, timestamp)[0]
            for timestamp, left_x in (
                (2.0, 0.40), (2.1, 0.46), (2.2, 0.40), (2.3, 0.46)
            )
        ]
        self.assertEqual(results[-1], "wave")

    def test_close_then_timeout_rearms_without_wave(self):
        classifier = GestureClassifier()
        classifier.update(*self.wrists(0.30), 0.0)
        classifier.update(*self.wrists(0.22), 0.1)
        classifier.update(*self.wrists(0.14), 0.2)
        self.assertTrue(classifier.clap_detector.is_candidate)
        self.assertEqual(classifier.update(*self.wrists(0.14), 1.3), (None, None))
        self.assertTrue(classifier.clap_owns_classifier)
        for timestamp, distance in ((1.4, 0.20), (1.5, 0.26), (1.6, 0.31)):
            self.assertEqual(classifier.update(*self.wrists(distance), timestamp), (None, None))

    def test_close_then_extended_tracking_loss_rearms_without_wave(self):
        classifier = GestureClassifier()
        classifier.update(*self.wrists(0.30), 0.0)
        classifier.update(*self.wrists(0.22), 0.1)
        classifier.update(*self.wrists(0.14), 0.2)
        self.assertEqual(classifier.update(None, None, 0.28), (None, None))
        self.assertEqual(classifier.update(None, None, 0.35), (None, None))
        self.assertTrue(classifier.clap_owns_classifier)

    def test_owned_candidate_separation_failure_rearms_without_wave(self):
        classifier = GestureClassifier()
        classifier.update(*self.wrists(0.30), 0.0)
        classifier.update(*self.wrists(0.23), 0.1)
        classifier.update(*self.wrists(0.18), 0.2)
        self.assertTrue(classifier.clap_detector.is_candidate)
        self.assertEqual(classifier.update(*self.wrists(0.22), 0.3), (None, None))
        self.assertTrue(classifier.clap_owns_classifier)

    def test_failed_early_bilateral_candidate_enters_existing_rearm(self):
        classifier = GestureClassifier()
        classifier.update((0.30, 0.5), (0.70, 0.5), 0.0)
        classifier.update((0.36, 0.5), (0.69, 0.5), 0.1)
        self.assertTrue(classifier.clap_detector.is_candidate)

        self.assertEqual(
            classifier.update((0.32, 0.5), (0.69, 0.5), 0.2),
            (None, None),
        )
        self.assertFalse(classifier.clap_detector.is_candidate)
        self.assertTrue(classifier.clap_owns_classifier)

    def test_asymmetric_left_dominant_clap_triggers(self):
        classifier = GestureClassifier()
        samples = (
            (0.0, (0.30, 0.5), (0.65, 0.5)),
            (0.1, (0.40, 0.5), (0.64, 0.5)),
            (0.2, (0.48, 0.5), (0.63, 0.5)),
            (0.3, (0.54, 0.5), (0.62, 0.5)),
            (0.5, (0.30, 0.5), (0.65, 0.5)),
        )
        results = [classifier.update(left, right, time)[0] for time, left, right in samples]
        self.assertEqual(results[-1], "clap")
        self.assertNotIn("wave", results)

    def test_asymmetric_right_dominant_clap_triggers(self):
        classifier = GestureClassifier()
        samples = (
            (0.0, (0.35, 0.5), (0.70, 0.5)),
            (0.1, (0.36, 0.5), (0.60, 0.5)),
            (0.2, (0.37, 0.5), (0.52, 0.5)),
            (0.3, (0.38, 0.5), (0.46, 0.5)),
            (0.5, (0.35, 0.5), (0.70, 0.5)),
        )
        results = [classifier.update(left, right, time)[0] for time, left, right in samples]
        self.assertEqual(results[-1], "clap")
        self.assertNotIn("wave", results)

    def test_fast_asymmetric_clap_triggers(self):
        classifier = GestureClassifier()
        samples = (
            (0.00, (0.30, 0.5), (0.65, 0.5)),
            (0.04, (0.53, 0.5), (0.62, 0.5)),
            (0.10, (0.30, 0.5), (0.65, 0.5)),
        )
        results = [classifier.update(left, right, time)[0] for time, left, right in samples]
        self.assertEqual(results[-1], "clap")

    def test_slower_valid_clap_within_window_triggers(self):
        classifier = GestureClassifier()
        results = []
        for timestamp, distance in (
            (0.0, 0.32), (0.25, 0.28), (0.50, 0.23),
            (0.75, 0.16), (0.90, 0.09), (1.05, 0.18), (1.20, 0.30),
        ):
            results.append(classifier.update(*self.wrists(distance), timestamp)[0])
        self.assertEqual(results[-1], "clap")
        self.assertNotIn("wave", results)

    def test_approach_and_stop_emits_no_gesture(self):
        classifier = GestureClassifier()
        results = []
        for timestamp, distance in (
            (0.0, 0.32), (0.1, 0.28), (0.2, 0.23),
            (0.3, 0.18), (0.4, 0.18), (0.5, 0.18),
        ):
            results.append(classifier.update(*self.wrists(distance), timestamp)[0])
        self.assertTrue(all(result is None for result in results))

    def test_approach_then_separate_without_close_emits_no_gesture(self):
        classifier = GestureClassifier()
        results = []
        for timestamp, distance in (
            (0.0, 0.32), (0.1, 0.27), (0.2, 0.21),
            (0.3, 0.16), (0.4, 0.22), (0.5, 0.30),
        ):
            results.append(classifier.update(*self.wrists(distance), timestamp)[0])
        self.assertTrue(all(result is None for result in results))

    def test_wave_cannot_emit_during_candidate_tracking_grace(self):
        classifier = GestureClassifier()
        classifier.update(*self.wrists(0.30), 0.0)
        classifier.update(*self.wrists(0.23), 0.1)
        classifier.update(*self.wrists(0.18), 0.2)
        self.assertTrue(classifier.clap_detector.is_candidate)
        self.assertEqual(classifier.update((0.46, 0.5), None, 0.28), (None, None))
        self.assertTrue(classifier.clap_detector.is_candidate)

    def test_clap_release_is_discarded_then_wave_rearms_fresh(self):
        classifier = GestureClassifier()
        results = []
        for timestamp, distance in (
            (0.0, 0.30), (0.1, 0.22), (0.2, 0.14), (0.3, 0.22), (0.4, 0.30)
        ):
            results.append(classifier.update(*self.wrists(distance), timestamp)[0])
        self.assertEqual(results[-1], "clap")

        # Multi-frame outward/repositioning movement never reaches WAVE.
        for timestamp, left, right in (
            (0.5, 0.30, 0.70), (0.6, 0.25, 0.75), (0.7, 0.22, 0.78)
        ):
            self.assertEqual(
                classifier.update((left, 0.5), (right, 0.5), timestamp),
                (None, None),
            )

        # Three neutral frames establish fresh baselines without emitting.
        for timestamp in (0.8, 0.9, 1.0, 1.1):
            self.assertEqual(
                classifier.update((0.22, 0.5), (0.78, 0.5), timestamp),
                (None, None),
            )
        wave_results = [
            classifier.update((x, 0.5), None, timestamp)[0]
            for timestamp, x in (
                (1.2, 0.40), (1.3, 0.46), (1.4, 0.40), (1.5, 0.46)
            )
        ]
        self.assertEqual(wave_results[-1], "wave")


if __name__ == "__main__":
    unittest.main()
