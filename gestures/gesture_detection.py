"""Detect left- or right-handed waves using the existing pose tracker."""

from __future__ import annotations

import sys
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))


WINDOW_NAME = "MIMIC Gesture Detection"

# All distances are normalized to the image width/height. A reversal is only
# counted after the wrist has travelled this far from its latest turning point.
MIN_HORIZONTAL_MOVEMENT = 0.08
REQUIRED_DIRECTION_CHANGES = 3
WAVE_TIME_WINDOW_SECONDS = 3.0
WAVE_COOLDOWN_SECONDS = 2.0
WRIST_ABOVE_SHOULDER_MARGIN = 0.02
TRACKING_GAP_GRACE_SECONDS = 0.25
DETECTION_MESSAGE_SECONDS = 1.0

LEFT_ARM = (11, 13, 15)  # shoulder, elbow, wrist
RIGHT_ARM = (12, 14, 16)


@dataclass(frozen=True)
class ArmPoints:
    """Normalized shoulder, elbow, and wrist coordinates for one arm."""

    shoulder: tuple[float, float]
    elbow: tuple[float, float]
    wrist: tuple[float, float]


class WaveDetector:
    """Time-based wave state machine independent of camera and MediaPipe."""

    def __init__(
        self,
        min_horizontal_movement: float = MIN_HORIZONTAL_MOVEMENT,
        required_direction_changes: int = REQUIRED_DIRECTION_CHANGES,
        time_window: float = WAVE_TIME_WINDOW_SECONDS,
        cooldown: float = WAVE_COOLDOWN_SECONDS,
        raised_margin: float = WRIST_ABOVE_SHOULDER_MARGIN,
        tracking_gap_grace: float = TRACKING_GAP_GRACE_SECONDS,
    ) -> None:
        self.min_horizontal_movement = min_horizontal_movement
        self.required_direction_changes = required_direction_changes
        self.time_window = time_window
        self.cooldown = cooldown
        self.raised_margin = raised_margin
        self.tracking_gap_grace = tracking_gap_grace
        self._arms = {"left": self._new_arm_state(), "right": self._new_arm_state()}
        self._last_detection = float("-inf")

    @staticmethod
    def _new_arm_state() -> dict:
        return {
            "turning_x": None,
            "direction": 0,
            "changes": deque(),
            "last_raised_at": None,
        }

    def reset_arm(self, side: str) -> None:
        self._arms[side] = self._new_arm_state()

    def update(self, side: str, points: ArmPoints | None, timestamp: float) -> bool:
        """Consume one reliable arm sample and return True for a new wave."""
        if side not in self._arms:
            raise ValueError(f"Unsupported arm side: {side}")
        state = self._arms[side]
        if points is None:
            last_raised_at = state["last_raised_at"]
            if last_raised_at is None or timestamp - last_raised_at > self.tracking_gap_grace:
                self.reset_arm(side)
            return False
        if points.wrist[1] > points.shoulder[1] - self.raised_margin:
            self.reset_arm(side)
            return False

        state["last_raised_at"] = timestamp
        changes = state["changes"]
        while changes and timestamp - changes[0] > self.time_window:
            changes.popleft()

        wrist_x = points.wrist[0]
        if state["turning_x"] is None:
            state["turning_x"] = wrist_x
            return False

        displacement = wrist_x - state["turning_x"]
        if abs(displacement) < self.min_horizontal_movement:
            return False

        new_direction = 1 if displacement > 0 else -1
        if state["direction"] == 0:
            state["direction"] = new_direction
            state["turning_x"] = wrist_x
            return False

        if new_direction == state["direction"]:
            # Keep the furthest point as the origin for the next reversal.
            state["turning_x"] = wrist_x
            return False

        state["direction"] = new_direction
        state["turning_x"] = wrist_x
        changes.append(timestamp)
        while changes and timestamp - changes[0] > self.time_window:
            changes.popleft()

        if (
            len(changes) >= self.required_direction_changes
            and timestamp - self._last_detection >= self.cooldown
        ):
            self._last_detection = timestamp
            self.reset_arm(side)
            return True
        return False

    def state_label(self, side: str, points: ArmPoints | None) -> str:
        if points is None:
            return "low confidence"
        if points.wrist[1] > points.shoulder[1] - self.raised_margin:
            return "lowered"
        changes = len(self._arms[side]["changes"])
        return f"raised, reversals {changes}/{self.required_direction_changes}"


def reliable_arm_points(landmarks, smoothed, indices) -> ArmPoints | None:
    """Return one arm only when all three required landmarks are reliable."""
    from tracking.pose_tracking import landmark_is_reliable

    shoulder, elbow, wrist = indices
    required = (shoulder, elbow, wrist)
    if not all(landmark_is_reliable(landmarks[index]) for index in required):
        return None
    if not all(index in smoothed for index in required):
        return None
    return ArmPoints(smoothed[shoulder], smoothed[elbow], smoothed[wrist])


def draw_arm(frame, points: ArmPoints | None, color) -> None:
    import cv2

    if points is None:
        return
    height, width = frame.shape[:2]

    def pixel(point):
        return (int(point[0] * (width - 1)), int(point[1] * (height - 1)))

    cv2.line(frame, pixel(points.shoulder), pixel(points.elbow), color, 3, cv2.LINE_AA)
    cv2.line(frame, pixel(points.elbow), pixel(points.wrist), color, 3, cv2.LINE_AA)
    for point in (points.shoulder, points.elbow, points.wrist):
        cv2.circle(frame, pixel(point), 5, color, -1, cv2.LINE_AA)


def draw_status(frame, tracking: bool, detector, arms, detected_until, now, fps):
    import cv2

    color = (0, 255, 0) if tracking else (0, 0, 255)
    cv2.putText(frame, "Tracking" if tracking else "No body", (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)
    cv2.putText(frame, f"Left: {detector.state_label('left', arms['left'])}",
                (15, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    cv2.putText(frame, f"Right: {detector.state_label('right', arms['right'])}",
                (15, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    cv2.putText(frame, f"FPS: {fps:.1f}", (15, 110),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    if now < detected_until:
        cv2.putText(frame, "WAVE DETECTED", (110, 180),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.25, (0, 255, 255), 4)


def main() -> int:
    try:
        import cv2
        import mediapipe as mp
        from tracking.pose_tracking import (
            LandmarkSmoother,
            create_pose_landmarker,
            landmark_is_reliable,
            open_default_camera,
        )
    except ModuleNotFoundError as error:
        print(f"Error: Missing dependency: {error.name}", file=sys.stderr)
        return 1

    camera = None
    try:
        with create_pose_landmarker() as landmarker:
            camera = open_default_camera()
            if not camera.isOpened():
                raise RuntimeError("Could not open the default webcam.")

            smoother = LandmarkSmoother()
            detector = WaveDetector()
            start_time = time.monotonic()
            previous_time = time.perf_counter()
            detected_until = 0.0
            fps = 0.0
            print("Gesture detection started. Press Q or ESC to close.")

            while True:
                success, frame = camera.read()
                if not success:
                    raise RuntimeError("Could not read a frame from the webcam.")

                now = time.monotonic()
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                result = landmarker.detect_for_video(
                    image, int((now - start_time) * 1000)
                )
                tracking = bool(result.pose_landmarks)
                arms = {"left": None, "right": None}

                if tracking:
                    landmarks = result.pose_landmarks[0]
                    reliable = {
                        index for index in (*LEFT_ARM, *RIGHT_ARM)
                        if landmark_is_reliable(landmarks[index])
                    }
                    smoothed = smoother.update(landmarks, reliable)
                    arms["left"] = reliable_arm_points(landmarks, smoothed, LEFT_ARM)
                    arms["right"] = reliable_arm_points(landmarks, smoothed, RIGHT_ARM)
                    for side in ("left", "right"):
                        if detector.update(side, arms[side], now):
                            detected_until = now + DETECTION_MESSAGE_SECONDS
                    draw_arm(frame, arms["left"], (0, 255, 0))
                    draw_arm(frame, arms["right"], (255, 180, 0))
                else:
                    smoother.reset()
                    detector.reset_arm("left")
                    detector.reset_arm("right")

                current_time = time.perf_counter()
                instant_fps = 1.0 / max(current_time - previous_time, 1e-6)
                fps = instant_fps if fps == 0.0 else 0.9 * fps + 0.1 * instant_fps
                previous_time = current_time
                draw_status(frame, tracking, detector, arms, detected_until, now, fps)
                cv2.imshow(WINDOW_NAME, frame)
                if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q"), 27):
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
