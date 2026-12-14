"""Detect waves and claps using the existing pose tracker."""

from __future__ import annotations

import sys
import time
from math import hypot
from collections import deque
from dataclasses import dataclass
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))


WINDOW_NAME = "MIMIC Gesture Detection"

# All distances are normalized to the image width/height. A horizontal leg is
# only counted after the wrist has travelled this far from its latest turning point.
MIN_HORIZONTAL_MOVEMENT = 0.04
WRIST_JITTER_DEADBAND = 0.01
# The history includes the initial meaningful leg, so three entries represent
# two genuine reversals: left-right-left-right or right-left-right-left.
REQUIRED_DIRECTION_CHANGES = 3
WAVE_TIME_WINDOW_SECONDS = 3.0
WAVE_COOLDOWN_SECONDS = 2.0
WAVE_STILLNESS_RESET_SECONDS = 0.6
# Kept for constructor compatibility; vertical wrist position no longer gates waves.
WRIST_ABOVE_SHOULDER_MARGIN = 0.02
TRACKING_GAP_GRACE_SECONDS = 0.25
DETECTION_MESSAGE_SECONDS = 1.0

# A clap is a deliberate far -> close -> far wrist-distance sequence. Separate
# close/far thresholds add hysteresis so small landmark jitter cannot complete it.
CLAP_CLOSE_DISTANCE = 0.15
CLAP_FAR_DISTANCE = 0.25
CLAP_TIME_WINDOW_SECONDS = 1.25
CLAP_COOLDOWN_SECONDS = 1.5
CLAP_TRACKING_LOSS_GRACE_SECONDS = 0.12
CLAP_CANDIDATE_DISTANCE_DECREASE = 0.04
CLAP_CONVERGENCE_MIN_STEP = 0.005
CLAP_CONVERGENCE_STEPS = 2
CLAP_FAST_CONVERGENCE_DECREASE = 0.08
CLAP_FAILED_CANDIDATE_SEPARATION = 0.03
POST_CLAP_STABLE_FRAMES = 3
POST_CLAP_STABLE_MOVEMENT = WRIST_JITTER_DEADBAND

LEFT_ARM = (11, 13, 15)  # shoulder, elbow, wrist
RIGHT_ARM = (12, 14, 16)
WristPoint = tuple[float, float]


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
        jitter_deadband: float = WRIST_JITTER_DEADBAND,
        stillness_reset: float = WAVE_STILLNESS_RESET_SECONDS,
    ) -> None:
        self.min_horizontal_movement = min_horizontal_movement
        self.required_direction_changes = required_direction_changes
        self.time_window = time_window
        self.cooldown = cooldown
        self.raised_margin = raised_margin
        self.tracking_gap_grace = tracking_gap_grace
        self.jitter_deadband = jitter_deadband
        self.stillness_reset = stillness_reset
        self._arms = {"left": self._new_arm_state(), "right": self._new_arm_state()}
        self._last_detection = float("-inf")
        self._last_detection_counts = {"left": 0, "right": 0}

    @staticmethod
    def _new_arm_state() -> dict:
        return {
            "turning_x": None,
            "last_wrist_x": None,
            "direction": 0,
            "changes": deque(),
            "last_seen_at": None,
            "stationary_since": None,
        }

    def reset_arm(self, side: str) -> None:
        self._arms[side] = self._new_arm_state()

    def update(
        self, side: str, points: ArmPoints | WristPoint | None, timestamp: float
    ) -> bool:
        """Consume one reliable wrist sample and return True for a new wave."""
        if side not in self._arms:
            raise ValueError(f"Unsupported arm side: {side}")
        state = self._arms[side]
        if points is None:
            last_seen_at = state["last_seen_at"]
            if last_seen_at is None or timestamp - last_seen_at > self.tracking_gap_grace:
                self.reset_arm(side)
            return False

        state["last_seen_at"] = timestamp
        changes = state["changes"]
        while changes and timestamp - changes[0] > self.time_window:
            changes.popleft()

        wrist = points.wrist if isinstance(points, ArmPoints) else points
        wrist_x = wrist[0]
        if state["turning_x"] is None:
            state["turning_x"] = wrist_x
            state["last_wrist_x"] = wrist_x
            return False

        frame_movement = abs(wrist_x - state["last_wrist_x"])
        if frame_movement < self.jitter_deadband:
            if state["stationary_since"] is None:
                state["stationary_since"] = timestamp
            elif (
                state["changes"]
                and timestamp - state["stationary_since"] >= self.stillness_reset
            ):
                self.reset_arm(side)
                reset_state = self._arms[side]
                reset_state["turning_x"] = wrist_x
                reset_state["last_wrist_x"] = wrist_x
                reset_state["last_seen_at"] = timestamp
                return False
        else:
            state["stationary_since"] = None

        displacement = wrist_x - state["turning_x"]
        if abs(displacement) < self.min_horizontal_movement:
            # Ignore tiny frame-to-frame noise without losing cumulative travel
            # from the turning point used by the meaningful-motion check above.
            if abs(wrist_x - state["last_wrist_x"]) >= self.jitter_deadband:
                state["last_wrist_x"] = wrist_x
            return False
        state["last_wrist_x"] = wrist_x

        new_direction = 1 if displacement > 0 else -1
        if state["direction"] == 0:
            state["direction"] = new_direction
            state["turning_x"] = wrist_x
            changes.append(timestamp)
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
            self._last_detection_counts[side] = len(changes)
            self.reset_arm(side)
            return True
        return False

    def state_label(
        self, side: str, points: ArmPoints | WristPoint | None
    ) -> str:
        if points is None:
            return "low confidence"
        changes = len(self._arms[side]["changes"])
        return f"tracking, directions {changes}/{self.required_direction_changes}"

    def direction_change_count(self, side: str) -> int:
        """Return the current meaningful horizontal-direction count."""
        return len(self._arms[side]["changes"])

    def last_detection_direction_count(self, side: str) -> int:
        """Return the count that most recently emitted WAVE for one side."""
        return self._last_detection_counts[side]


class ClapDetector:
    """Detect a far -> close -> far sequence between two reliable wrists."""

    def __init__(
        self,
        close_distance: float = CLAP_CLOSE_DISTANCE,
        far_distance: float = CLAP_FAR_DISTANCE,
        time_window: float = CLAP_TIME_WINDOW_SECONDS,
        cooldown: float = CLAP_COOLDOWN_SECONDS,
        candidate_distance_decrease: float = CLAP_CANDIDATE_DISTANCE_DECREASE,
        convergence_min_step: float = CLAP_CONVERGENCE_MIN_STEP,
        convergence_steps: int = CLAP_CONVERGENCE_STEPS,
        fast_convergence_decrease: float = CLAP_FAST_CONVERGENCE_DECREASE,
        failed_candidate_separation: float = CLAP_FAILED_CANDIDATE_SEPARATION,
        tracking_loss_grace: float = CLAP_TRACKING_LOSS_GRACE_SECONDS,
        debug: bool = False,
    ) -> None:
        if close_distance >= far_distance:
            raise ValueError("close_distance must be smaller than far_distance")
        self.close_distance = close_distance
        self.far_distance = far_distance
        self.time_window = time_window
        self.cooldown = cooldown
        self.candidate_distance_decrease = candidate_distance_decrease
        self.convergence_min_step = convergence_min_step
        self.convergence_steps = convergence_steps
        self.fast_convergence_decrease = fast_convergence_decrease
        self.failed_candidate_separation = failed_candidate_separation
        self.tracking_loss_grace = tracking_loss_grace
        self.debug = debug
        self._phase = "waiting_far"
        self._started_at: float | None = None
        self._last_detection = float("-inf")
        self._initial_distance: float | None = None
        self._initial_left_wrist: WristPoint | None = None
        self._initial_right_wrist: WristPoint | None = None
        self._previous_distance: float | None = None
        self._previous_left_wrist: WristPoint | None = None
        self._previous_right_wrist: WristPoint | None = None
        self._minimum_distance: float | None = None
        self._convergence_steps = 0
        self._candidate = False
        self._last_reliable_at: float | None = None
        self._tracking_loss_logged = False
        self.owned_failure_reason: str | None = None

    @property
    def phase(self) -> str:
        return self._phase

    @property
    def is_candidate(self) -> bool:
        return self._candidate

    def _log(self, message: str) -> None:
        if self.debug:
            print(message)

    def reset(self, reason: str | None = None, timestamp: float | None = None) -> None:
        if reason and self._candidate:
            self.owned_failure_reason = reason
        if reason and self._started_at is not None:
            elapsed = 0.0 if timestamp is None else timestamp - self._started_at
            minimum = self._minimum_distance
            minimum_text = "unknown" if minimum is None else f"{minimum:.3f}"
            self._log(
                f"CLAP candidate cancelled: {reason}; minimum={minimum_text}; "
                f"elapsed={elapsed:.2f}s"
            )
        self._phase = "waiting_far"
        self._started_at = None
        self._initial_distance = None
        self._initial_left_wrist = None
        self._initial_right_wrist = None
        self._previous_distance = None
        self._previous_left_wrist = None
        self._previous_right_wrist = None
        self._minimum_distance = None
        self._convergence_steps = 0
        self._candidate = False
        self._last_reliable_at = None
        self._tracking_loss_logged = False

    def _update_convergence(
        self,
        left_wrist: WristPoint,
        right_wrist: WristPoint,
        distance: float,
        timestamp: float,
    ) -> None:
        """Activate a candidate from a sustained wrist-separation decrease."""
        if self._initial_distance is None or self._previous_distance is None:
            return
        delta = self._previous_distance - distance
        if delta >= self.convergence_min_step:
            self._convergence_steps += 1
        elif delta < -self.convergence_min_step:
            self._convergence_steps = 0
        total_decrease = self._initial_distance - distance
        if not self._candidate and total_decrease >= self.candidate_distance_decrease:
            frame_bilateral = False
            if (
                self._previous_left_wrist is not None
                and self._previous_right_wrist is not None
                and self._previous_distance > 0.0
            ):
                axis_x = (
                    self._previous_right_wrist[0] - self._previous_left_wrist[0]
                ) / self._previous_distance
                axis_y = (
                    self._previous_right_wrist[1] - self._previous_left_wrist[1]
                ) / self._previous_distance
                left_inward = (
                    (left_wrist[0] - self._previous_left_wrist[0]) * axis_x
                    + (left_wrist[1] - self._previous_left_wrist[1]) * axis_y
                )
                right_inward = -(
                    (right_wrist[0] - self._previous_right_wrist[0]) * axis_x
                    + (right_wrist[1] - self._previous_right_wrist[1]) * axis_y
                )
                frame_bilateral = (
                    left_inward >= WRIST_JITTER_DEADBAND
                    and right_inward >= WRIST_JITTER_DEADBAND
                )

            baseline_bilateral = False
            if (
                self._initial_left_wrist is not None
                and self._initial_right_wrist is not None
                and self._initial_distance > 0.0
            ):
                initial_axis_x = (
                    self._initial_right_wrist[0] - self._initial_left_wrist[0]
                ) / self._initial_distance
                initial_axis_y = (
                    self._initial_right_wrist[1] - self._initial_left_wrist[1]
                ) / self._initial_distance
                left_net_inward = (
                    (left_wrist[0] - self._initial_left_wrist[0]) * initial_axis_x
                    + (left_wrist[1] - self._initial_left_wrist[1]) * initial_axis_y
                )
                right_net_inward = -(
                    (right_wrist[0] - self._initial_right_wrist[0]) * initial_axis_x
                    + (right_wrist[1] - self._initial_right_wrist[1]) * initial_axis_y
                )
                baseline_bilateral = (
                    left_net_inward >= WRIST_JITTER_DEADBAND
                    and right_net_inward >= WRIST_JITTER_DEADBAND
                )

            fast_bilateral = (
                delta >= self.candidate_distance_decrease and frame_bilateral
            )
            sustained_bilateral = (
                self._convergence_steps >= self.convergence_steps
                and baseline_bilateral
            )
            large_drop_bilateral = (
                total_decrease >= self.fast_convergence_decrease
                and baseline_bilateral
            )
            if fast_bilateral or sustained_bilateral or large_drop_bilateral:
                self._candidate = True
                self._phase = "converging"
                self._log(
                    "CLAP candidate started: "
                    f"left=({left_wrist[0]:.3f},{left_wrist[1]:.3f}) "
                    f"right=({right_wrist[0]:.3f},{right_wrist[1]:.3f}) "
                    f"distance={self._initial_distance:.3f}->{distance:.3f} "
                    f"delta={delta:.3f} steps={self._convergence_steps} "
                    f"fast_bilateral={fast_bilateral} "
                    f"sustained_bilateral={sustained_bilateral} "
                    f"large_drop_bilateral={large_drop_bilateral}"
                )
        self._previous_distance = distance
        self._previous_left_wrist = left_wrist
        self._previous_right_wrist = right_wrist
        self._minimum_distance = min(self._minimum_distance or distance, distance)

    def update(
        self,
        left_wrist: WristPoint | None,
        right_wrist: WristPoint | None,
        timestamp: float,
    ) -> bool:
        """Consume one two-wrist sample and return True for a new clap."""
        self.owned_failure_reason = None
        if left_wrist is None or right_wrist is None:
            if (
                self._candidate
                and self._last_reliable_at is not None
                and timestamp - self._last_reliable_at <= self.tracking_loss_grace
                and self._started_at is not None
                and timestamp - self._started_at <= self.time_window
            ):
                if not self._tracking_loss_logged:
                    self._log(
                        "CLAP tracking temporarily lost: preserving candidate for "
                        f"up to {self.tracking_loss_grace:.2f}s"
                    )
                    self._tracking_loss_logged = True
                return False
            self.reset("tracking lost", timestamp)
            return False

        self._last_reliable_at = timestamp
        self._tracking_loss_logged = False

        distance = hypot(
            left_wrist[0] - right_wrist[0],
            left_wrist[1] - right_wrist[1],
        )
        if (
            self._started_at is not None
            and timestamp - self._started_at > self.time_window
        ):
            self.reset("timeout", timestamp)

        if self._phase == "waiting_far":
            if distance >= self.far_distance:
                self._phase = "watching_convergence"
                self._started_at = timestamp
                self._initial_distance = distance
                self._initial_left_wrist = left_wrist
                self._initial_right_wrist = right_wrist
                self._previous_distance = distance
                self._previous_left_wrist = left_wrist
                self._previous_right_wrist = right_wrist
                self._minimum_distance = distance
                self._convergence_steps = 0
                self._last_reliable_at = timestamp
            return False

        if self._phase in ("watching_convergence", "converging"):
            self._update_convergence(left_wrist, right_wrist, distance, timestamp)
            if self._candidate and distance <= self.close_distance:
                self._phase = "waiting_far_again"
                self._log(
                    f"CLAP CLOSE reached: distance={distance:.3f}; "
                    f"elapsed={timestamp - self._started_at:.2f}s"
                )
            elif (
                self._candidate
                and self._minimum_distance is not None
                and distance - self._minimum_distance >= self.failed_candidate_separation
            ):
                minimum = self._minimum_distance
                self.reset(
                    f"separated before CLOSE (minimum {minimum:.3f} > "
                    f"{self.close_distance:.3f})",
                    timestamp,
                )
            return False

        if distance < self.far_distance:
            return False

        if (
            self._initial_left_wrist is not None
            and self._initial_right_wrist is not None
        ):
            initial_axis = (
                self._initial_right_wrist[0] - self._initial_left_wrist[0],
                self._initial_right_wrist[1] - self._initial_left_wrist[1],
            )
            current_axis = (
                right_wrist[0] - left_wrist[0],
                right_wrist[1] - left_wrist[1],
            )
            if (
                initial_axis[0] * current_axis[0]
                + initial_axis[1] * current_axis[1]
                <= 0.0
            ):
                self.reset("hands crossed before separation", timestamp)
                return False

        within_cooldown = timestamp - self._last_detection < self.cooldown
        elapsed = timestamp - self._started_at if self._started_at is not None else 0.0
        minimum = self._minimum_distance
        self.reset()
        if within_cooldown:
            self._log("CLAP suppressed: cooldown active")
            return False
        self._last_detection = timestamp
        minimum_text = "unknown" if minimum is None else f"{minimum:.3f}"
        self._log(
            f"CLAP emitted: distance={distance:.3f}; minimum={minimum_text}; "
            f"elapsed={elapsed:.2f}s"
        )
        return True


class GestureClassifier:
    """Resolve WAVE and CLAP without allowing clap motion to emit WAVE."""

    def __init__(self, debug: bool = False) -> None:
        self.wave_detector = WaveDetector()
        self.clap_detector = ClapDetector(debug=debug)
        self.debug = debug
        self._candidate_was_active = False
        self._clap_rearm_pending = False
        self._clap_rearm_previous = None
        self._clap_rearm_stable_frames = 0
        self._clap_rearm_motion_logged = False
        self._clap_rearm_after_failure = False

    @property
    def clap_owns_classifier(self) -> bool:
        return self.clap_detector.is_candidate or self._clap_rearm_pending

    def _begin_clap_rearm(
        self,
        left_wrist: WristPoint | None,
        right_wrist: WristPoint | None,
        after_failure: bool,
    ) -> None:
        self.wave_detector.reset_arm("left")
        self.wave_detector.reset_arm("right")
        self._clap_rearm_pending = True
        self._clap_rearm_previous = (left_wrist, right_wrist)
        self._clap_rearm_stable_frames = 0
        self._clap_rearm_motion_logged = False
        self._clap_rearm_after_failure = after_failure

    def reset_wave_sides(self, sides: set[str]) -> None:
        for side in sides:
            if side in ("left", "right"):
                self.wave_detector.reset_arm(side)

    def update(
        self,
        left_wrist: WristPoint | None,
        right_wrist: WristPoint | None,
        timestamp: float,
        suppressed_wave_sides: set[str] | None = None,
    ) -> tuple[str | None, str | None]:
        """Return ``(gesture_name, wave_side)`` for at most one gesture."""
        clap_detected = self.clap_detector.update(
            left_wrist, right_wrist, timestamp
        )
        if clap_detected:
            self._candidate_was_active = False
            self._begin_clap_rearm(left_wrist, right_wrist, after_failure=False)
            if self.debug:
                print("GESTURE emitted: CLAP")
                print("CLAP finished: waiting for neutral WAVE baseline")
            return "clap", None

        if self.clap_detector.owned_failure_reason is not None:
            self._candidate_was_active = False
            self._begin_clap_rearm(left_wrist, right_wrist, after_failure=True)
            if self.debug:
                print("CLAP failed after ownership: waiting for neutral WAVE baseline")
            return None, None

        if self.clap_detector.is_candidate:
            if not self._candidate_was_active:
                self.wave_detector.reset_arm("left")
                self.wave_detector.reset_arm("right")
            self._candidate_was_active = True
            return None, None

        if self._candidate_was_active:
            self._candidate_was_active = False
            self.wave_detector.reset_arm("left")
            self.wave_detector.reset_arm("right")

        if self._clap_rearm_pending:
            self.wave_detector.reset_arm("left")
            self.wave_detector.reset_arm("right")
            if left_wrist is None or right_wrist is None:
                self._clap_rearm_stable_frames = 0
                self._clap_rearm_previous = None
                return None, None

            previous = self._clap_rearm_previous
            if previous is None or previous[0] is None or previous[1] is None:
                stable = False
            else:
                stable = max(
                    hypot(left_wrist[0] - previous[0][0], left_wrist[1] - previous[0][1]),
                    hypot(right_wrist[0] - previous[1][0], right_wrist[1] - previous[1][1]),
                ) <= POST_CLAP_STABLE_MOVEMENT
            self._clap_rearm_previous = (left_wrist, right_wrist)
            self._clap_rearm_stable_frames = (
                self._clap_rearm_stable_frames + 1 if stable else 0
            )
            if not stable and self.debug and not self._clap_rearm_motion_logged:
                print("WAVE re-arm waiting: post-CLAP movement still active")
                self._clap_rearm_motion_logged = True
            if self._clap_rearm_stable_frames >= POST_CLAP_STABLE_FRAMES:
                self._clap_rearm_pending = False
                self.wave_detector.update("left", left_wrist, timestamp)
                self.wave_detector.update("right", right_wrist, timestamp)
                if self.debug:
                    source = "failed CLAP" if self._clap_rearm_after_failure else "CLAP"
                    print(
                        f"WAVE re-armed after {source}: fresh baseline established"
                    )
                self._clap_rearm_after_failure = False
            return None, None

        suppressed_wave_sides = suppressed_wave_sides or set()
        wave_side = None
        for side, wrist in (("left", left_wrist), ("right", right_wrist)):
            if side in suppressed_wave_sides:
                self.wave_detector.reset_arm(side)
                continue
            if self.wave_detector.update(side, wrist, timestamp):
                wave_side = side

        if wave_side is not None:
            if self.debug:
                changes = self.wave_detector.last_detection_direction_count(wave_side)
                print(
                    f"GESTURE emitted: WAVE side={wave_side}; "
                    f"directions={changes}"
                )
            return "wave", wave_side
        return None, None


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


def reliable_wrist_point(landmarks, smoothed, indices) -> WristPoint | None:
    """Return a reliable raw wrist for responsive motion detection."""
    from tracking.pose_tracking import landmark_is_reliable

    wrist = indices[2]
    if not landmark_is_reliable(landmarks[wrist]):
        return None
    landmark = landmarks[wrist]
    return landmark.x, landmark.y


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


def draw_status(frame, tracking: bool, detector, wrists, detected_until, now, fps):
    import cv2

    color = (0, 255, 0) if tracking else (0, 0, 255)
    cv2.putText(frame, "Tracking" if tracking else "No body", (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)
    cv2.putText(frame, f"Left: {detector.state_label('left', wrists['left'])}",
                (15, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    cv2.putText(frame, f"Right: {detector.state_label('right', wrists['right'])}",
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
                wrists = {"left": None, "right": None}

                if tracking:
                    landmarks = result.pose_landmarks[0]
                    reliable = {
                        index for index in (*LEFT_ARM, *RIGHT_ARM)
                        if landmark_is_reliable(landmarks[index])
                    }
                    smoothed = smoother.update(landmarks, reliable)
                    arms["left"] = reliable_arm_points(landmarks, smoothed, LEFT_ARM)
                    arms["right"] = reliable_arm_points(landmarks, smoothed, RIGHT_ARM)
                    wrists["left"] = reliable_wrist_point(landmarks, smoothed, LEFT_ARM)
                    wrists["right"] = reliable_wrist_point(landmarks, smoothed, RIGHT_ARM)
                    for side in ("left", "right"):
                        if detector.update(side, wrists[side], now):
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
                draw_status(frame, tracking, detector, wrists, detected_until, now, fps)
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
