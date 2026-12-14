"""Record, serialize, and render compact gesture landmark sequences."""

from __future__ import annotations

from collections import deque
from io import BytesIO

import cv2
import numpy as np

from gestures.gesture_detection import (
    ArmPoints,
    CLAP_TIME_WINDOW_SECONDS,
    TRACKING_GAP_GRACE_SECONDS,
)


MAX_RECORDING_FRAMES = 80
SAMPLE_INTERVAL_SECONDS = 0.05
PRE_ROLL_SECONDS = CLAP_TIME_WINDOW_SECONDS + SAMPLE_INTERVAL_SECONDS
FRAME_TIMESTAMP_TOLERANCE_SECONDS = 1e-4
POST_ROLL_SECONDS = 0.5
REPLAY_CANVAS_WIDTH = 320

# float32 row layout: relative time, arm side (0 left/1 right), then
# shoulder x/y, elbow x/y, and wrist x/y normalized coordinates.
LANDMARK_COLUMNS = 8
LEFT_SIDE_CODE = 0.0
RIGHT_SIDE_CODE = 1.0


def arm_sample(points: ArmPoints, timestamp: float, side: str) -> np.ndarray:
    """Convert one arm observation to the persistent row format."""
    if side not in ("left", "right"):
        raise ValueError(f"Unsupported arm side: {side}")
    return np.asarray(
        (
            timestamp,
            LEFT_SIDE_CODE if side == "left" else RIGHT_SIDE_CODE,
            *points.shoulder,
            *points.elbow,
            *points.wrist,
        ),
        dtype=np.float64,
    )


def serialize_landmark_sequence(sequence: np.ndarray) -> bytes:
    """Serialize a validated ``(frames, 8)`` float32 array as NumPy data."""
    normalized = _validate_sequence(sequence)
    output = BytesIO()
    np.save(output, normalized, allow_pickle=False)
    return output.getvalue()


def deserialize_landmark_sequence(data: bytes | None) -> np.ndarray | None:
    """Return a safe landmark array, or ``None`` for absent/malformed data."""
    if not data:
        return None
    try:
        value = np.load(BytesIO(data), allow_pickle=False)
        return _validate_sequence(value)
    except (ValueError, TypeError, OSError, EOFError):
        return None


def _validate_sequence(sequence: np.ndarray) -> np.ndarray:
    value = np.asarray(sequence)
    if value.ndim != 2 or value.shape[1] != LANDMARK_COLUMNS or not len(value):
        raise ValueError(f"Expected a non-empty (frames, {LANDMARK_COLUMNS}) array.")
    if len(value) > MAX_RECORDING_FRAMES or not np.issubdtype(value.dtype, np.number):
        raise ValueError("Gesture sequence has an unsupported size or data type.")
    value = np.asarray(value, dtype=np.float64)
    if not np.isfinite(value).all():
        raise ValueError("Gesture sequence contains non-finite values.")
    if not np.isin(value[:, 1], (LEFT_SIDE_CODE, RIGHT_SIDE_CODE)).all():
        raise ValueError("Gesture sequence contains an invalid arm side.")
    if ((value[:, 2:] < 0.0) | (value[:, 2:] > 1.0)).any():
        raise ValueError("Landmark coordinates must be normalized to [0, 1].")
    if (np.diff(value[:, 0]) < 0.0).any():
        raise ValueError("Gesture timestamps must be monotonic.")
    result = value.copy()
    result[:, 0] -= result[0, 0]
    return result.astype(np.float32)


class WaveLandmarkRecorder:
    """Keep short arm pre-rolls and complete one- or two-arm recordings."""

    def __init__(self) -> None:
        self._buffers = {"left": deque(), "right": deque()}
        self._last_sample = {"left": float("-inf"), "right": float("-inf")}
        self._active_sides: tuple[str, ...] = ()
        self._active_face_id: int | None = None
        self._detected_at = 0.0
        self._recording: list[np.ndarray] = []
        self._owner_face_id: int | None = None
        self._last_active_sample_at: float | None = None

    @property
    def is_recording(self) -> bool:
        return bool(self._active_sides)

    @property
    def face_id(self) -> int | None:
        return self._active_face_id

    def set_owner(self, face_id: int | None) -> bool:
        """Reset all pose history when ownership becomes invalid or changes."""
        if face_id == self._owner_face_id:
            return False
        was_recording = self.is_recording
        self.cancel()
        self._buffers = {"left": deque(), "right": deque()}
        self._last_sample = {"left": float("-inf"), "right": float("-inf")}
        self._owner_face_id = face_id
        return was_recording

    def observe(self, side: str, points: ArmPoints | None, timestamp: float) -> None:
        """Sample a reliable arm at no more than 20 Hz."""
        if side not in self._buffers:
            raise ValueError(f"Unsupported arm side: {side}")
        if self._owner_face_id is None or points is None:
            return
        if timestamp - self._last_sample[side] < SAMPLE_INTERVAL_SECONDS:
            return
        try:
            sample = arm_sample(points, timestamp, side)
            _validate_sequence(sample.reshape(1, -1))
        except (TypeError, ValueError, OverflowError):
            return
        self._last_sample[side] = timestamp
        buffer = self._buffers[side]
        buffer.append(sample)
        while buffer and timestamp - float(buffer[0][0]) > PRE_ROLL_SECONDS:
            buffer.popleft()
        if side in self._active_sides and len(self._recording) < MAX_RECORDING_FRAMES:
            self._recording.append(sample)
            self._last_active_sample_at = timestamp

    def start(self, sides: str | tuple[str, ...], face_id: int, timestamp: float) -> bool:
        """Start once, retaining pre-detection samples for the requested arms."""
        requested_sides = (sides,) if isinstance(sides, str) else tuple(sides)
        if (
            self.is_recording
            or not requested_sides
            or any(side not in self._buffers for side in requested_sides)
            or face_id is None
            or face_id != self._owner_face_id
        ):
            return False
        self._active_sides = requested_sides
        self._active_face_id = face_id
        self._detected_at = timestamp
        self._recording = sorted(
            (
                sample
                for side in requested_sides
                for sample in self._buffers[side]
            ),
            key=lambda sample: (float(sample[0]), float(sample[1])),
        )[-MAX_RECORDING_FRAMES:]
        self._last_active_sample_at = timestamp
        return True

    def cancel_if_tracking_lost(
        self,
        timestamp: float,
        grace: float = TRACKING_GAP_GRACE_SECONDS,
    ) -> bool:
        """Cancel an active recording after a sustained landmark dropout."""
        if not self.is_recording or self._last_active_sample_at is None:
            return False
        if timestamp - self._last_active_sample_at <= grace:
            return False
        self.cancel()
        return True

    def finish_if_ready(self, timestamp: float) -> tuple[int, np.ndarray] | None:
        """Finish after 0.5 seconds of post-roll or at the 30-frame cap."""
        if not self.is_recording:
            return None
        if (
            timestamp - self._detected_at < POST_ROLL_SECONDS
            and len(self._recording) < MAX_RECORDING_FRAMES
        ):
            return None
        face_id = self._active_face_id
        samples = self._recording[-MAX_RECORDING_FRAMES:]
        self.cancel()
        if face_id is None or not samples:
            return None
        sequence = np.stack(samples).astype(np.float32)
        sequence[:, 0] -= sequence[0, 0]
        return face_id, sequence

    def cancel(self) -> None:
        self._active_sides = ()
        self._active_face_id = None
        self._recording = []
        self._last_active_sample_at = None


def scale_landmarks(sequence_row: np.ndarray, width: int, height: int, padding: int = 35):
    """Scale normalized coordinates to a canvas without webcam-size coupling."""
    row = np.asarray(sequence_row, dtype=np.float32)
    if row.shape != (LANDMARK_COLUMNS,):
        raise ValueError(f"Expected one row with {LANDMARK_COLUMNS} values.")
    usable_width = max(width - 2 * padding, 1)
    usable_height = max(height - 2 * padding, 1)
    return [
        (
            int(round(padding + float(row[index]) * usable_width)),
            int(round(padding + float(row[index + 1]) * usable_height)),
        )
        for index in (2, 4, 6)
    ]


def group_replay_frames(sequence: np.ndarray) -> list[np.ndarray]:
    """Group arm rows captured in one camera frame despite tiny time skew."""
    sequence = _validate_sequence(sequence)
    frames: list[list[np.ndarray]] = []
    frame_started_at = None
    for row in sequence:
        timestamp = float(row[0])
        if (
            frame_started_at is None
            or timestamp - frame_started_at > FRAME_TIMESTAMP_TOLERANCE_SECONDS
        ):
            frames.append([])
            frame_started_at = timestamp
        frames[-1].append(row)
    return [np.stack(rows) for rows in frames]


def render_replay_frame(
    sequence: np.ndarray,
    frame_index: int,
    person_name: str,
    width: int = REPLAY_CANVAS_WIDTH,
    height: int = 480,
    gesture_name: str = "wave",
) -> np.ndarray:
    """Generate one GUI-independent stick-arm replay image."""
    sequence = _validate_sequence(sequence)
    frames = group_replay_frames(sequence)
    index = min(max(int(frame_index), 0), len(frames) - 1)
    rows = frames[index]
    canvas = np.full((height, width, 3), 28, dtype=np.uint8)
    for row in rows:
        shoulder, elbow, wrist = scale_landmarks(row, width, height)
        color = (80, 220, 255) if row[1] == LEFT_SIDE_CODE else (255, 180, 80)
        cv2.line(canvas, shoulder, elbow, color, 4, cv2.LINE_AA)
        cv2.line(canvas, elbow, wrist, color, 4, cv2.LINE_AA)
        for point in (shoulder, elbow, wrist):
            cv2.circle(canvas, point, 7, (0, 255, 180), -1, cv2.LINE_AA)
    cv2.putText(canvas, f"Replaying: {gesture_name}", (16, 28), cv2.FONT_HERSHEY_SIMPLEX,
                0.65, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(canvas, person_name, (16, 55), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (220, 220, 220), 2, cv2.LINE_AA)
    progress = f"{index + 1}/{len(frames)}"
    cv2.putText(canvas, progress, (16, height - 18), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (200, 200, 200), 1, cv2.LINE_AA)
    return canvas


def render_unavailable_frame(person_name: str, height: int, width: int = REPLAY_CANVAS_WIDTH):
    canvas = np.full((height, width, 3), 28, dtype=np.uint8)
    cv2.putText(canvas, "Saved Gesture: wave", (16, 32), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(canvas, person_name, (16, 62), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (220, 220, 220), 2, cv2.LINE_AA)
    cv2.putText(canvas, "Replay unavailable", (16, 105), cv2.FONT_HERSHEY_SIMPLEX,
                0.58, (0, 165, 255), 2, cv2.LINE_AA)
    return canvas


class WaveReplay:
    """Play a loaded sequence once, using its relative timestamps."""

    def __init__(self) -> None:
        self.sequence: np.ndarray | None = None
        self.person_name = ""
        self.gesture_name = "wave"
        self.started_at = 0.0
        self.token = None

    def clear(self) -> None:
        self.sequence = None
        self.person_name = ""
        self.gesture_name = "wave"
        self.started_at = 0.0
        self.token = None

    def start_once(
        self,
        token,
        data: bytes | None,
        person_name: str,
        now: float,
        gesture_name: str = "wave",
    ) -> bool:
        if token == self.token:
            return self.sequence is not None
        self.token = token
        self.sequence = deserialize_landmark_sequence(data)
        self.person_name = person_name
        self.gesture_name = gesture_name
        self.started_at = now
        return self.sequence is not None

    def frame(self, now: float, height: int) -> np.ndarray | None:
        if self.sequence is None:
            return None
        elapsed = max(now - self.started_at, 0.0)
        frames = group_replay_frames(self.sequence)
        timestamps = np.asarray([frame[0, 0] for frame in frames])
        index = min(int(np.searchsorted(timestamps, elapsed, side="right") - 1), len(timestamps) - 1)
        return render_replay_frame(
            self.sequence,
            max(index, 0),
            self.person_name,
            gesture_name=self.gesture_name,
            height=height,
        )
