"""Non-camera tests for wave landmark recording and replay rendering."""

import sys
import types
import unittest
from pathlib import Path

import numpy as np


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from gestures.gesture_detection import ArmPoints, ClapDetector, WaveDetector  # noqa: E402
from gestures.hand_replay import (  # noqa: E402
    HAND_COLUMNS,
    HandLandmarkRecorder,
    HandReplay,
    deserialize_hand_sequence,
    hand_display_points,
    render_hand_frame,
    serialize_hand_sequence,
)
from gestures.thumbs_up import DetectedHand  # noqa: E402
from gestures.gesture_replay import (  # noqa: E402
    LANDMARK_COLUMNS,
    MAX_RECORDING_FRAMES,
    WaveLandmarkRecorder,
    WaveReplay,
    deserialize_landmark_sequence,
    group_replay_frames,
    render_replay_frame,
    scale_landmarks,
    serialize_landmark_sequence,
)


def points(offset=0.0):
    return ArmPoints(
        shoulder=(0.4 + offset, 0.5),
        elbow=(0.5 + offset, 0.35),
        wrist=(0.6 + offset, 0.2),
    )


class GestureReplayTests(unittest.TestCase):
    def sample_sequence(self):
        return np.asarray(
            [
                [0.0, 0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7],
                [0.1, 0.0, 0.3, 0.3, 0.5, 0.5, 0.7, 0.7],
            ],
            dtype=np.float32,
        )

    def test_serialization_round_trip_preserves_shape_and_data(self):
        sequence = self.sample_sequence()
        restored = deserialize_landmark_sequence(serialize_landmark_sequence(sequence))
        self.assertIsNotNone(restored)
        self.assertEqual(restored.shape, (2, LANDMARK_COLUMNS))
        self.assertEqual(restored.dtype, np.float32)
        np.testing.assert_array_equal(restored, sequence)

    def test_malformed_and_empty_data_are_unavailable(self):
        self.assertIsNone(deserialize_landmark_sequence(None))
        self.assertIsNone(deserialize_landmark_sequence(b""))
        self.assertIsNone(deserialize_landmark_sequence(b"not NumPy data"))
        malformed_shape = np.ones((2, 3), dtype=np.float32)
        output = __import__("io").BytesIO()
        np.save(output, malformed_shape, allow_pickle=False)
        self.assertIsNone(deserialize_landmark_sequence(output.getvalue()))

    def test_recorder_keeps_pre_and_post_roll_with_a_fixed_cap(self):
        recorder = WaveLandmarkRecorder()
        recorder.set_owner(42)
        for index in range(25):
            recorder.observe("left", points(), index * 0.05)
        self.assertTrue(recorder.start("left", 42, 1.2))
        completed = None
        for index in range(25, 45):
            timestamp = index * 0.05
            recorder.observe("left", points(0.001 * (index - 25)), timestamp)
            completed = recorder.finish_if_ready(timestamp)
            if completed:
                break
        self.assertIsNotNone(completed)
        face_id, sequence = completed
        self.assertEqual(face_id, 42)
        self.assertEqual(sequence.shape[1], LANDMARK_COLUMNS)
        self.assertLessEqual(len(sequence), MAX_RECORDING_FRAMES)
        self.assertGreater(len(sequence), 1)
        self.assertAlmostEqual(float(sequence[0, 0]), 0.0)

    def test_detected_wave_reaches_serialized_recording(self):
        detector = WaveDetector()
        recorder = WaveLandmarkRecorder()
        recorder.set_owner(42)
        completed = None
        xs = [0.40, 0.50, None, 0.40, 0.50, 0.40]
        for index, wrist_x in enumerate(xs):
            timestamp = index * 0.10
            sample = None if wrist_x is None else points(wrist_x - 0.60)
            recorder.observe("left", sample, timestamp)
            if detector.update("left", sample, timestamp):
                self.assertTrue(recorder.start("left", 42, timestamp))

        for index in range(6, 12):
            timestamp = index * 0.10
            sample = points()
            recorder.observe("left", sample, timestamp)
            completed = recorder.finish_if_ready(timestamp)
            if completed is not None:
                break

        self.assertIsNotNone(completed)
        face_id, sequence = completed
        self.assertEqual(face_id, 42)
        restored = deserialize_landmark_sequence(serialize_landmark_sequence(sequence))
        self.assertIsNotNone(restored)
        self.assertGreater(len(restored), 1)

    def test_wrist_only_detection_safely_handles_missing_full_arm_recording(self):
        detector = WaveDetector()
        recorder = WaveLandmarkRecorder()
        recorder.set_owner(42)
        recorder.observe("left", points(), 0.0)

        detected = False
        for index, wrist_x in enumerate((0.40, 0.46, 0.40, 0.46), start=1):
            timestamp = index * 0.10
            recorder.observe("left", None, timestamp)
            if detector.update("left", (wrist_x, 0.85), timestamp):
                detected = True
                self.assertTrue(recorder.start("left", 42, timestamp))

        self.assertTrue(detected)
        self.assertTrue(recorder.is_recording)
        self.assertTrue(recorder.cancel_if_tracking_lost(0.66))
        self.assertFalse(recorder.is_recording)

    def test_clap_records_both_arms_and_replays_together(self):
        detector = ClapDetector()
        recorder = WaveLandmarkRecorder()
        recorder.set_owner(42)
        for timestamp, distance in (
            (0.0, 0.30), (0.2, 0.21), (0.4, 0.10), (0.6, 0.30)
        ):
            left = points(-0.10 - distance / 2)
            right = points(-0.10 + distance / 2)
            recorder.observe("left", left, timestamp)
            recorder.observe("right", right, timestamp)
            if detector.update(left.wrist, right.wrist, timestamp):
                self.assertTrue(
                    recorder.start(("left", "right"), 42, timestamp)
                )
        completed = recorder.finish_if_ready(1.11)
        self.assertIsNotNone(completed)
        _, sequence = completed
        self.assertEqual(set(sequence[:, 1]), {0.0, 1.0})
        frames = group_replay_frames(sequence)
        self.assertTrue(any(len(frame) == 2 for frame in frames))
        frame = render_replay_frame(
            sequence, 0, "Test Person", height=160, width=200,
            gesture_name="clap",
        )
        self.assertEqual(frame.shape, (160, 200, 3))

    def test_malformed_clap_replay_is_unavailable(self):
        replay = WaveReplay()
        self.assertFalse(
            replay.start_once((9, "bad"), b"bad", "Person", 0.0, "clap")
        )
        self.assertIsNone(replay.frame(0.1, 160))

    def test_recording_cancels_and_clears_preroll_when_owner_changes(self):
        recorder = WaveLandmarkRecorder()
        recorder.set_owner(42)
        recorder.observe("left", points(), 0.0)
        self.assertTrue(recorder.start("left", 42, 0.0))

        self.assertTrue(recorder.set_owner(None))
        self.assertFalse(recorder.is_recording)
        self.assertFalse(recorder.start("left", 42, 0.1))

        recorder.set_owner(99)
        recorder.observe("left", points(0.1), 0.2)
        self.assertTrue(recorder.start("left", 99, 0.2))
        completed = recorder.finish_if_ready(0.71)
        self.assertIsNotNone(completed)
        face_id, sequence = completed
        self.assertEqual(face_id, 99)
        self.assertEqual(len(sequence), 1)

    def test_unknown_or_ambiguous_owner_cannot_record(self):
        recorder = WaveLandmarkRecorder()
        recorder.observe("left", points(), 0.0)
        self.assertFalse(recorder.start("left", 42, 0.0))
        recorder.set_owner(42)
        recorder.observe("left", points(), 0.1)
        recorder.set_owner(None)
        self.assertFalse(recorder.start("left", 42, 0.2))

    def test_sustained_landmark_loss_cancels_but_brief_loss_does_not(self):
        recorder = WaveLandmarkRecorder()
        recorder.set_owner(42)
        recorder.observe("left", points(), 0.0)
        self.assertTrue(recorder.start("left", 42, 0.0))
        self.assertFalse(recorder.cancel_if_tracking_lost(0.2))
        self.assertTrue(recorder.cancel_if_tracking_lost(0.3))
        self.assertFalse(recorder.is_recording)

    def test_non_finite_or_unnormalized_samples_are_ignored(self):
        recorder = WaveLandmarkRecorder()
        recorder.set_owner(42)
        recorder.observe("left", points(float("nan")), 0.0)
        recorder.observe("left", points(0.7), 0.1)
        self.assertTrue(recorder.start("left", 42, 0.2))
        self.assertIsNone(recorder.finish_if_ready(0.7))

    def test_replay_does_not_restart_for_same_version(self):
        replay = WaveReplay()
        data = serialize_landmark_sequence(self.sample_sequence())
        self.assertTrue(replay.start_once((7, "v1"), data, "Alice", 10.0))
        self.assertTrue(replay.start_once((7, "v1"), data, "Alice", 12.0))
        self.assertEqual(replay.started_at, 10.0)
        self.assertTrue(replay.start_once((7, "v2"), data, "Alice", 12.0))
        self.assertEqual(replay.started_at, 12.0)

    def test_missing_or_malformed_replay_is_cached_as_unavailable(self):
        replay = WaveReplay()
        self.assertFalse(replay.start_once((7, "v1"), None, "Alice", 10.0))
        self.assertFalse(replay.start_once((7, "v1"), b"bad", "Alice", 12.0))
        self.assertEqual(replay.started_at, 10.0)
        self.assertIsNone(replay.frame(13.0, 100))

    def test_coordinate_scaling_and_frame_generation(self):
        sequence = self.sample_sequence()
        scaled = scale_landmarks(sequence[0], width=200, height=100, padding=10)
        self.assertEqual(scaled, [(46, 34), (82, 50), (118, 66)])
        frame = render_replay_frame(sequence, 1, "Test Person", width=200, height=100)
        self.assertEqual(frame.shape, (100, 200, 3))
        self.assertEqual(frame.dtype, np.uint8)
        self.assertGreater(int(frame.max()), 28)

    def test_hand_recording_round_trip_and_frame_generation(self):
        hand_points = [
            types.SimpleNamespace(x=0.25 + index * 0.01, y=0.30 + index * 0.01)
            for index in range(21)
        ]
        recorder = HandLandmarkRecorder()
        recorder.set_owner(42)
        hand = DetectedHand("right", hand_points)
        for timestamp in (0.0, 0.1, 0.2, 0.3):
            recorder.observe([hand], timestamp)
        self.assertTrue(recorder.start("right", 42, 0.3))
        recorder.observe([hand], 0.4)
        completed = recorder.finish_if_ready(0.61)
        self.assertIsNotNone(completed)
        face_id, sequence = completed
        self.assertEqual(face_id, 42)
        self.assertEqual(sequence.shape[1], HAND_COLUMNS)
        restored = deserialize_hand_sequence(serialize_hand_sequence(sequence))
        np.testing.assert_array_equal(restored, sequence)
        frame = render_hand_frame(restored, 0, "Test Person", height=160, width=200)
        self.assertEqual(frame.shape, (160, 200, 3))
        self.assertGreater(int(frame.max()), 28)

    def test_malformed_hand_replay_data_is_unavailable(self):
        self.assertIsNone(deserialize_hand_sequence(None))
        self.assertIsNone(deserialize_hand_sequence(b"not a numpy sequence"))
        replay = HandReplay()
        self.assertFalse(replay.start_once((1, "now"), b"bad", "Person", 0.0))
        self.assertIsNone(replay.frame(0.1, 160))

    def test_hand_display_is_centered_and_does_not_mutate_storage(self):
        first = np.zeros(HAND_COLUMNS, dtype=np.float32)
        second = np.zeros(HAND_COLUMNS, dtype=np.float32)
        first[1] = second[1] = 1.0
        for index in range(21):
            first[2 + index * 2] = 0.30 + index * 0.005
            first[3 + index * 2] = 0.35 + index * 0.01
            second[2 + index * 2] = first[2 + index * 2] + 0.02
            second[3 + index * 2] = first[3 + index * 2] + 0.01
        second[0] = 0.1
        sequence = np.stack((first, second))
        original = sequence.copy()
        points = hand_display_points(sequence, sequence[0], 240, 300)
        xs, ys = zip(*points)
        self.assertGreaterEqual(min(xs), 24)
        self.assertLessEqual(max(xs), 216)
        self.assertGreaterEqual(min(ys), 68)
        self.assertLessEqual(max(ys), 276)
        np.testing.assert_array_equal(sequence, original)

if __name__ == "__main__":
    unittest.main()
