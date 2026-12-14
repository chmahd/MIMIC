"""MediaPipe hand-landmark based THUMBS UP detection."""

from __future__ import annotations

from dataclasses import dataclass
from math import hypot
from pathlib import Path

MODEL_PATH = Path(__file__).resolve().parents[1] / "data" / "models" / "hand_landmarker.task"
THUMBS_UP_HOLD_SECONDS = 0.25
THUMBS_UP_COOLDOWN_SECONDS = 1.5
THUMBS_UP_MIN_CONFIDENCE = 0.5

WRIST = 0
THUMB_MCP, THUMB_IP, THUMB_TIP = 2, 3, 4
FINGER_PIPS = (6, 10, 14, 18)
FINGER_TIPS = (8, 12, 16, 20)


def _distance(a, b) -> float:
    return hypot(a.x - b.x, a.y - b.y)


def thumbs_up_shape(landmarks) -> dict[str, bool]:
    """Classify an approximately upright, palm-facing natural thumbs-up shape."""
    if landmarks is None or len(landmarks) < 21:
        return {"valid": False}
    wrist = landmarks[WRIST]
    palm_scale = max(_distance(wrist, landmarks[9]), 1e-6)
    thumb_tip = landmarks[THUMB_TIP]
    thumb_ip = landmarks[THUMB_IP]
    thumb_mcp = landmarks[THUMB_MCP]
    thumb_extended = (
        _distance(wrist, thumb_tip) > 1.15 * _distance(wrist, thumb_ip)
        and _distance(thumb_mcp, thumb_tip) > 0.65 * palm_scale
    )
    thumb_upward = (
        thumb_tip.y < thumb_ip.y < thumb_mcp.y
        and (thumb_mcp.y - thumb_tip.y) > 0.55 * palm_scale
        and abs(thumb_tip.x - thumb_mcp.x) < 0.85 * palm_scale
    )
    folded = tuple(
        _distance(wrist, landmarks[tip]) < 1.12 * _distance(wrist, landmarks[pip])
        for pip, tip in zip(FINGER_PIPS, FINGER_TIPS)
    )
    return {
        "thumb_extended": thumb_extended,
        "thumb_upward": thumb_upward,
        "index_folded": folded[0],
        "middle_folded": folded[1],
        "ring_folded": folded[2],
        "pinky_folded": folded[3],
        "valid": thumb_extended and thumb_upward and all(folded),
    }


@dataclass(frozen=True)
class DetectedHand:
    side: str
    landmarks: object
    confidence: float = 1.0


class ThumbsUpDetector:
    def __init__(
        self,
        hold_seconds: float = THUMBS_UP_HOLD_SECONDS,
        cooldown: float = THUMBS_UP_COOLDOWN_SECONDS,
        min_confidence: float = THUMBS_UP_MIN_CONFIDENCE,
        debug: bool = False,
    ) -> None:
        self.hold_seconds = hold_seconds
        self.cooldown = cooldown
        self.min_confidence = min_confidence
        self.debug = debug
        self._valid_since = {"left": None, "right": None}
        self._latched = {"left": False, "right": False}
        self._last_emitted = float("-inf")
        self.confirming_sides: set[str] = set()
        self.released_sides: set[str] = set()

    @property
    def is_confirming(self) -> bool:
        return any(value is not None for value in self._valid_since.values())

    def update(self, hands: list[DetectedHand], timestamp: float) -> str | None:
        previously_confirming = {
            side for side, value in self._valid_since.items() if value is not None
        }
        seen = set()
        emitted = None
        for hand in hands:
            side = hand.side.lower()
            if side not in self._valid_since:
                continue
            seen.add(side)
            if hand.confidence < self.min_confidence:
                self._valid_since[side] = None
                self._latched[side] = False
                continue
            state = thumbs_up_shape(hand.landmarks)
            if not state["valid"]:
                self._valid_since[side] = None
                self._latched[side] = False
                continue
            if self._valid_since[side] is None:
                self._valid_since[side] = timestamp
                if self.debug:
                    print(f"THUMBS UP candidate started: side={side}")
            held = timestamp - self._valid_since[side]
            if (
                not self._latched[side]
                and held >= self.hold_seconds
                and timestamp - self._last_emitted >= self.cooldown
            ):
                self._latched[side] = True
                self._last_emitted = timestamp
                emitted = side
                if self.debug:
                    print(f"GESTURE emitted: THUMBS UP side={side}; held={held:.2f}s")
        for side in self._valid_since.keys() - seen:
            self._valid_since[side] = None
            self._latched[side] = False
        self.confirming_sides = {
            side for side, value in self._valid_since.items() if value is not None
        }
        self.released_sides = previously_confirming - self.confirming_sides
        if self.debug:
            for side in sorted(self.released_sides):
                print(f"THUMBS UP released: resetting WAVE baseline side={side}")
        return emitted

    def cancel_all(self, reason: str = "higher-priority gesture") -> None:
        active = [side for side, value in self._valid_since.items() if value is not None]
        self._valid_since = {"left": None, "right": None}
        self._latched = {"left": False, "right": False}
        self.confirming_sides = set()
        self.released_sides = set()
        if self.debug:
            for side in active:
                print(f"THUMBS UP candidate cancelled: {reason}; side={side}")


def hands_from_result(result) -> list[DetectedHand]:
    hands = []
    for index, landmarks in enumerate(result.hand_landmarks):
        category = result.handedness[index][0]
        confidence = getattr(category, "score", 1.0)
        hands.append(
            DetectedHand(category.category_name.lower(), landmarks, confidence)
        )
    return hands


def create_hand_landmarker():
    import mediapipe as mp

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Hand Landmarker model not found: {MODEL_PATH}")
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return mp.tasks.vision.HandLandmarker.create_from_options(options)
