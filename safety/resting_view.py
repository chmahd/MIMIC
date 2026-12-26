"""Child-facing screen used whenever MIMIC is not looking through the camera."""

from __future__ import annotations

import cv2
import numpy as np


def render_resting_view(character: np.ndarray, title: str, detail: str) -> np.ndarray:
    """Show MIMIC with a short notice; no camera image is involved."""
    canvas = np.full((660, 640, 3), (28, 18, 35), np.uint8)
    canvas[70:470, 160:480] = cv2.resize(character, (320, 400), interpolation=cv2.INTER_AREA)
    for text, y, scale, thickness in ((title, 45, 0.9, 2), (detail, 510, 0.6, 1)):
        width = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)[0][0]
        cv2.putText(canvas, text, ((640 - width) // 2, y), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, (246, 244, 249), thickness, cv2.LINE_AA)
    return canvas


def draw_camera_sign(frame: np.ndarray, enabled: bool) -> None:
    """Always say on the camera picture whether MIMIC can see."""
    text, color = ("CAMERA ON", (80, 200, 80)) if enabled else ("CAMERA OFF", (90, 90, 230))
    right = frame.shape[1]
    cv2.rectangle(frame, (right - 158, 8), (right - 8, 38), (28, 18, 35), -1)
    cv2.circle(frame, (right - 143, 23), 6, color, -1, cv2.LINE_AA)
    cv2.putText(frame, text, (right - 130, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.52,
                (246, 244, 249), 1, cv2.LINE_AA)
