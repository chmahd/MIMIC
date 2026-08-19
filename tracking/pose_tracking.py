"""Track and draw one person's body pose from the default webcam."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import mediapipe as mp


WINDOW_NAME = "MIMIC Body Tracking"
MODEL_PATH = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "models"
    / "pose_landmarker_full.task"
)
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
MIN_CONFIDENCE = 0.5
SMOOTHING_ALPHA = 0.35

# MediaPipe Pose landmark indices for the requested upper body, torso, and legs.
TRACKED_LANDMARKS = {11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28}
BODY_CONNECTIONS = (
    (11, 12),  # shoulders
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
    (11, 23),
    (12, 24),
    (23, 24),  # hips
    (23, 25),
    (25, 27),
    (24, 26),
    (26, 28),
)


class LandmarkSmoother:
    """Reduce frame-to-frame jitter with an exponential moving average."""

    def __init__(self, alpha: float = SMOOTHING_ALPHA) -> None:
        self.alpha = alpha
        self._points: dict[int, tuple[float, float]] = {}

    def update(
        self, landmarks, reliable: set[int]
    ) -> dict[int, tuple[float, float]]:
        smoothed: dict[int, tuple[float, float]] = {}
        for index in reliable:
            landmark = landmarks[index]
            current = (landmark.x, landmark.y)
            previous = self._points.get(index, current)
            point = (
                self.alpha * current[0] + (1.0 - self.alpha) * previous[0],
                self.alpha * current[1] + (1.0 - self.alpha) * previous[1],
            )
            self._points[index] = point
            smoothed[index] = point
        return smoothed

    def reset(self) -> None:
        self._points.clear()


def landmark_is_reliable(landmark) -> bool:
    """Return whether MediaPipe considers a landmark visible and present."""
    visibility = getattr(landmark, "visibility", 1.0) or 0.0
    presence = getattr(landmark, "presence", 1.0) or 0.0
    return visibility >= MIN_CONFIDENCE and presence >= MIN_CONFIDENCE


def draw_pose(frame, landmarks, smoother: LandmarkSmoother) -> None:
    height, width = frame.shape[:2]
    reliable = {
        index for index in TRACKED_LANDMARKS if landmark_is_reliable(landmarks[index])
    }
    smoothed = smoother.update(landmarks, reliable)
    pixels = {
        index: (
            int(min(max(point[0], 0.0), 1.0) * (width - 1)),
            int(min(max(point[1], 0.0), 1.0) * (height - 1)),
        )
        for index, point in smoothed.items()
    }

    for start, end in BODY_CONNECTIONS:
        if start in reliable and end in reliable:
            cv2.line(frame, pixels[start], pixels[end], (0, 255, 0), 3, cv2.LINE_AA)

    for index in reliable:
        cv2.circle(frame, pixels[index], 5, (0, 165, 255), -1, cv2.LINE_AA)


def open_default_camera():
    """Open the default Windows webcam at approximately 640x480."""
    camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    return camera


def create_pose_landmarker():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Pose model not found: {MODEL_PATH}")

    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=MIN_CONFIDENCE,
        min_pose_presence_confidence=MIN_CONFIDENCE,
        min_tracking_confidence=MIN_CONFIDENCE,
        output_segmentation_masks=False,
    )
    return mp.tasks.vision.PoseLandmarker.create_from_options(options)


def draw_status(frame, body_detected: bool, fps: float) -> None:
    status = "Body Detected" if body_detected else "No Body Detected"
    color = (0, 255, 0) if body_detected else (0, 0, 255)
    cv2.putText(frame, status, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)
    cv2.putText(
        frame,
        f"FPS: {fps:.1f}",
        (15, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
    )


def main() -> int:
    camera = None
    try:
        with create_pose_landmarker() as landmarker:
            camera = open_default_camera()
            if not camera.isOpened():
                raise RuntimeError(
                    "Could not open the default webcam. Check that it is connected, "
                    "enabled, and not in use by another app."
                )

            smoother = LandmarkSmoother()
            previous_time = time.perf_counter()
            fps = 0.0
            start_time = time.monotonic()
            print(
                "Body tracking started. Press Q or ESC in the preview window to close."
            )

            while True:
                success, frame = camera.read()
                if not success:
                    raise RuntimeError("Could not read a frame from the webcam.")

                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
                timestamp_ms = int((time.monotonic() - start_time) * 1000)
                result = landmarker.detect_for_video(mp_image, timestamp_ms)
                body_detected = bool(result.pose_landmarks)

                if body_detected:
                    draw_pose(frame, result.pose_landmarks[0], smoother)
                else:
                    smoother.reset()

                current_time = time.perf_counter()
                instantaneous_fps = 1.0 / max(current_time - previous_time, 1e-6)
                fps = instantaneous_fps if fps == 0.0 else 0.9 * fps + 0.1 * instantaneous_fps
                previous_time = current_time

                draw_status(frame, body_detected, fps)
                cv2.imshow(WINDOW_NAME, frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    break

        return 0
    except (FileNotFoundError, RuntimeError, OSError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    finally:
        if camera is not None:
            camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    raise SystemExit(main())
