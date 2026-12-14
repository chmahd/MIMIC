"""Record and replay real 21-point MediaPipe hand landmark sequences."""

from __future__ import annotations

from collections import deque
from io import BytesIO

import cv2
import numpy as np

from gestures.gesture_replay import REPLAY_CANVAS_WIDTH
from gestures.thumbs_up import DetectedHand


HAND_COLUMNS = 44  # time, side, then 21 x/y pairs
HAND_SAMPLE_INTERVAL = 0.05
HAND_PRE_ROLL_SECONDS = 0.4
HAND_POST_ROLL_SECONDS = 0.3
HAND_MAX_ROWS = 24
HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
)
THUMB_CONNECTIONS = {(0, 1), (1, 2), (2, 3), (3, 4)}
FINGERTIPS = {4, 8, 12, 16, 20}


def hand_sample(hand: DetectedHand, timestamp: float) -> np.ndarray:
    values = [timestamp, 0.0 if hand.side == "left" else 1.0]
    for landmark in hand.landmarks:
        values.extend((landmark.x, landmark.y))
    row = np.asarray(values, dtype=np.float32)
    if row.shape != (HAND_COLUMNS,) or not np.isfinite(row).all():
        raise ValueError("Invalid hand landmark sample")
    if ((row[2:] < 0.0) | (row[2:] > 1.0)).any():
        raise ValueError("Hand coordinates must be normalized")
    return row


def validate_hand_sequence(sequence) -> np.ndarray:
    value = np.asarray(sequence, dtype=np.float32)
    if value.ndim != 2 or value.shape[1] != HAND_COLUMNS or not len(value):
        raise ValueError("Expected a non-empty hand landmark sequence")
    if len(value) > HAND_MAX_ROWS or not np.isfinite(value).all():
        raise ValueError("Invalid hand landmark sequence")
    if ((value[:, 2:] < 0.0) | (value[:, 2:] > 1.0)).any():
        raise ValueError("Hand coordinates must be normalized")
    result = value.copy()
    result[:, 0] -= result[0, 0]
    return result


def serialize_hand_sequence(sequence: np.ndarray) -> bytes:
    output = BytesIO()
    np.save(output, validate_hand_sequence(sequence), allow_pickle=False)
    return output.getvalue()


def deserialize_hand_sequence(data: bytes | None) -> np.ndarray | None:
    if not data:
        return None
    try:
        return validate_hand_sequence(np.load(BytesIO(data), allow_pickle=False))
    except (ValueError, TypeError, OSError, EOFError):
        return None


class HandLandmarkRecorder:
    def __init__(self) -> None:
        self._buffers = {"left": deque(), "right": deque()}
        self._last_sample = {"left": float("-inf"), "right": float("-inf")}
        self._owner = None
        self._active_side = None
        self._active_face = None
        self._detected_at = 0.0
        self._recording = []

    @property
    def is_recording(self) -> bool:
        return self._active_side is not None

    def set_owner(self, face_id) -> bool:
        if face_id == self._owner:
            return False
        active = self.is_recording
        self.cancel()
        self._buffers = {"left": deque(), "right": deque()}
        self._owner = face_id
        return active

    def observe(self, hands: list[DetectedHand], timestamp: float) -> None:
        if self._owner is None:
            return
        for hand in hands:
            side = hand.side
            if (
                side not in self._buffers
                or timestamp - self._last_sample[side] < HAND_SAMPLE_INTERVAL
            ):
                continue
            try:
                sample = hand_sample(hand, timestamp)
            except ValueError:
                continue
            self._last_sample[side] = timestamp
            self._buffers[side].append(sample)
            while (
                self._buffers[side]
                and timestamp - self._buffers[side][0][0] > HAND_PRE_ROLL_SECONDS
            ):
                self._buffers[side].popleft()
            if self._active_side == side and len(self._recording) < HAND_MAX_ROWS:
                self._recording.append(sample)

    def start(self, side: str, face_id: int, timestamp: float) -> bool:
        if self.is_recording or side not in self._buffers or face_id != self._owner:
            return False
        self._active_side = side
        self._active_face = face_id
        self._detected_at = timestamp
        self._recording = list(self._buffers[side])
        return bool(self._recording)

    def finish_if_ready(self, timestamp: float):
        if not self.is_recording or timestamp - self._detected_at < HAND_POST_ROLL_SECONDS:
            return None
        face_id = self._active_face
        samples = self._recording[-HAND_MAX_ROWS:]
        self.cancel()
        if face_id is None or not samples:
            return None
        sequence = np.stack(samples)
        sequence[:, 0] -= sequence[0, 0]
        return face_id, sequence

    def cancel(self) -> None:
        self._active_side = None
        self._active_face = None
        self._recording = []


def hand_display_points(sequence, row, width, height, padding=24):
    """Fit a hand using one stable sequence-level box without changing storage."""
    sequence = validate_hand_sequence(sequence)
    all_x = sequence[:, 2::2]
    all_y = sequence[:, 3::2]
    min_x, max_x = float(all_x.min()), float(all_x.max())
    min_y, max_y = float(all_y.min()), float(all_y.max())
    span_x = max(max_x - min_x, 1e-6)
    span_y = max(max_y - min_y, 1e-6)
    top = 68
    bottom = height - 24
    available_width = max(width - 2 * padding, 1)
    available_height = max(bottom - top, 1)
    scale = min(available_width / span_x, available_height / span_y)
    drawn_width, drawn_height = span_x * scale, span_y * scale
    offset_x = (width - drawn_width) / 2.0
    offset_y = top + (available_height - drawn_height) / 2.0
    return [
        (
            int(round(offset_x + (row[2 + i * 2] - min_x) * scale)),
            int(round(offset_y + (row[3 + i * 2] - min_y) * scale)),
        )
        for i in range(21)
    ]


def render_hand_frame(sequence, index, person_name, height, width=REPLAY_CANVAS_WIDTH):
    sequence = validate_hand_sequence(sequence)
    row = sequence[min(max(index, 0), len(sequence) - 1)]
    canvas = np.full((height, width, 3), 28, dtype=np.uint8)
    points = hand_display_points(sequence, row, width, height)
    for start, end in HAND_CONNECTIONS:
        is_thumb = (start, end) in THUMB_CONNECTIONS
        color = (0, 210, 255) if is_thumb else (80, 220, 255)
        cv2.line(
            canvas, points[start], points[end], color,
            5 if is_thumb else 4, cv2.LINE_AA,
        )
    for point_index, point in enumerate(points):
        radius = 7 if point_index == 4 else 6 if point_index in FINGERTIPS else 4
        color = (0, 210, 255) if point_index <= 4 else (0, 255, 180)
        cv2.circle(canvas, point, radius, color, -1, cv2.LINE_AA)
    side = "LEFT" if row[1] == 0.0 else "RIGHT"
    cv2.putText(
        canvas, f"THUMBS UP - {side}", (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2,
    )
    cv2.putText(
        canvas, person_name, (12, 53),
        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 2,
    )
    return canvas


class HandReplay:
    def __init__(self) -> None:
        self.sequence = None
        self.token = None
        self.started_at = 0.0
        self.person_name = ""

    def clear(self) -> None:
        self.sequence = None
        self.token = None

    def start_once(self, token, data, person_name, now) -> bool:
        if token == self.token:
            return self.sequence is not None
        self.token = token
        self.sequence = deserialize_hand_sequence(data)
        self.person_name = person_name
        self.started_at = now
        return self.sequence is not None

    def frame(self, now, height):
        if self.sequence is None:
            return None
        elapsed = max(now - self.started_at, 0.0)
        index = min(
            max(int(np.searchsorted(self.sequence[:, 0], elapsed, side="right") - 1), 0),
            len(self.sequence) - 1,
        )
        return render_hand_frame(self.sequence, index, self.person_name, height)
