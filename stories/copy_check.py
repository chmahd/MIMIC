"""Camera check for the gesture a child is invited to copy during a story."""

from __future__ import annotations

from gestures.gesture_detection import (
    LEFT_ARM,
    RIGHT_ARM,
    GestureClassifier,
    reliable_wrist_point,
)
from gestures.thumbs_up import ThumbsUpDetector


class CopyGestureWatcher:
    """Classify live landmarks only; nothing is identified, recorded, or saved."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        """Forget earlier movement so each invitation starts fresh."""
        self._classifier = GestureClassifier()
        self._thumbs = ThumbsUpDetector()

    def update(self, pose_landmarks, hands, now: float) -> str | None:
        """Consume one frame of landmarks and return a newly seen gesture."""
        thumbs_side = self._thumbs.update(hands, now)
        left = right = None
        if pose_landmarks is not None:
            left = reliable_wrist_point(pose_landmarks, None, LEFT_ARM)
            right = reliable_wrist_point(pose_landmarks, None, RIGHT_ARM)
        gesture, _side = self._classifier.update(
            left, right, now,
            self._thumbs.confirming_sides | self._thumbs.released_sides,
        )
        if self._classifier.clap_owns_classifier or gesture == "clap":
            self._thumbs.cancel_all("CLAP owns classifier")
        elif thumbs_side is not None:
            self._classifier.reset_wave_sides({thumbs_side})
            return "thumbs_up"
        return gesture
