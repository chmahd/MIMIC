"""OpenCV-only presentation layer for MIMIC and its window layout."""

import math
import time
from typing import Optional, Tuple

import cv2
import numpy as np

from .emotion_state import EmotionState
from .reactions import Reaction, ReactionKind

Point = Tuple[int, int]

# Shared presentation palette (OpenCV uses BGR ordering).
NAVY = (28, 18, 35)
NAVY_RAISED = (43, 29, 53)
TEAL = (211, 213, 55)
TEAL_SOFT = (182, 189, 73)
WHITE = (246, 244, 249)
MUTED = (184, 178, 195)
BORDER = (91, 66, 105)
MAX_DISPLAY_HEIGHT = 660  # Fits a 1366x768 laptop with its title bar and taskbar
BUBBLE_LINGER_SECONDS = 4.0

# Presentation-only lifetime tracking. This follows existing voice state/message
# signals and does not publish or alter any voice or personality events.
_bubble_message = ""
_bubble_was_speaking = False
_bubble_finished_at: Optional[float] = None


def _rounded_rectangle(image: np.ndarray, top_left: Point, bottom_right: Point,
                       radius: int, color, thickness: int = -1) -> None:
    """Draw a lightweight rounded card without extra UI dependencies."""
    x1, y1 = top_left
    x2, y2 = bottom_right
    radius = max(1, min(radius, (x2 - x1) // 2, (y2 - y1) // 2))
    if thickness < 0:
        cv2.rectangle(image, (x1 + radius, y1), (x2 - radius, y2), color, -1)
        cv2.rectangle(image, (x1, y1 + radius), (x2, y2 - radius), color, -1)
        for center in ((x1 + radius, y1 + radius), (x2 - radius, y1 + radius),
                       (x1 + radius, y2 - radius), (x2 - radius, y2 - radius)):
            cv2.circle(image, center, radius, color, -1, cv2.LINE_AA)
        return
    cv2.line(image, (x1 + radius, y1), (x2 - radius, y1), color, thickness, cv2.LINE_AA)
    cv2.line(image, (x1 + radius, y2), (x2 - radius, y2), color, thickness, cv2.LINE_AA)
    cv2.line(image, (x1, y1 + radius), (x1, y2 - radius), color, thickness, cv2.LINE_AA)
    cv2.line(image, (x2, y1 + radius), (x2, y2 - radius), color, thickness, cv2.LINE_AA)
    cv2.ellipse(image, (x1 + radius, y1 + radius), (radius, radius), 0, 180, 270, color, thickness, cv2.LINE_AA)
    cv2.ellipse(image, (x2 - radius, y1 + radius), (radius, radius), 0, 270, 360, color, thickness, cv2.LINE_AA)
    cv2.ellipse(image, (x1 + radius, y2 - radius), (radius, radius), 0, 90, 180, color, thickness, cv2.LINE_AA)
    cv2.ellipse(image, (x2 - radius, y2 - radius), (radius, radius), 0, 0, 90, color, thickness, cv2.LINE_AA)


class CharacterRenderer:
    """Draw a scalable, friendly character and procedural reactions."""

    BACKGROUND = (71, 39, 82)
    SLEEPY_BACKGROUND = (44, 31, 55)
    BODY = (224, 190, 54)  # aqua/sky blue in BGR
    BODY_LIGHT = (247, 221, 105)
    FACE = (196, 224, 255)  # warm peach in BGR
    OUTLINE = (82, 70, 80)
    ACCENT = (236, 126, 77)
    INK = (61, 50, 65)

    def render(self, emotion: EmotionState, width: int = 400, height: int = 480,
               reaction: Optional[Reaction] = None, progress: float = 0.0,
               speaking: bool = False, speaking_phase: float = 0.0) -> np.ndarray:
        if width < 180 or height < 220:
            raise ValueError("Character canvas must be at least 180x220")
        background = self.SLEEPY_BACKGROUND if emotion == EmotionState.SLEEPY else self.BACKGROUND
        canvas = np.full((height, width, 3), background, dtype=np.uint8)
        self._draw_background_gradient(canvas, emotion)
        scale = min(width / 400.0, height / 480.0)
        bounce = self._bounce_offset(reaction, progress, scale)
        cx = width // 2
        head_y = int(height * 0.34) - bounce
        radius = int(104 * scale)

        self._draw_background_bubbles(canvas, scale)
        self._draw_emotion_atmosphere(canvas, emotion, scale)
        self._draw_celebration(canvas, reaction, progress, scale)
        self._draw_body(canvas, cx, head_y, radius, scale, reaction, progress)
        self._draw_head(canvas, (cx, head_y), radius, scale)
        self._draw_expression(
            canvas, emotion, (cx, head_y), scale, speaking, speaking_phase,
            reaction, progress,
        )
        cv2.putText(canvas, f"MIMIC  {emotion.value.upper()}",
                    (max(12, cx - int(105 * scale)), height - 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55 * scale, (246, 240, 250),
                    max(1, int(2 * scale)), cv2.LINE_AA)
        return canvas

    def _draw_background_gradient(self, canvas: np.ndarray, emotion: EmotionState) -> None:
        """Add depth with a cheap row gradient that does not affect camera analysis."""
        height = canvas.shape[0]
        palettes = {
            EmotionState.HAPPY: ((92, 54, 88), (55, 31, 72)),
            EmotionState.EXCITED: ((101, 47, 102), (57, 28, 79)),
            EmotionState.SLEEPY: ((51, 38, 66), (31, 24, 43)),
            EmotionState.CURIOUS: ((83, 47, 91), (48, 29, 68)),
        }
        top, bottom = palettes.get(emotion, (self.BACKGROUND, (49, 29, 65)))
        for y in range(height):
            mix = y / max(height - 1, 1)
            canvas[y, :] = tuple(int(top[i] * (1 - mix) + bottom[i] * mix) for i in range(3))

    def _draw_emotion_atmosphere(self, canvas: np.ndarray,
                                 emotion: EmotionState, scale: float) -> None:
        height, width = canvas.shape[:2]
        if emotion == EmotionState.HAPPY:
            for x, y in ((.14, .28), (.82, .25), (.88, .52), (.20, .60)):
                point = (int(width * x), int(height * y))
                size = max(3, int(7 * scale))
                cv2.line(canvas, (point[0] - size, point[1]), (point[0] + size, point[1]), (202, 244, 157), 2, cv2.LINE_AA)
                cv2.line(canvas, (point[0], point[1] - size), (point[0], point[1] + size), (202, 244, 157), 2, cv2.LINE_AA)
        elif emotion == EmotionState.CURIOUS:
            for x, y, radius in ((.13, .35, 18), (.86, .28, 11), (.82, .60, 7)):
                cv2.circle(canvas, (int(width * x), int(height * y)), max(3, int(radius * scale)), (134, 82, 143), 2, cv2.LINE_AA)
        elif emotion == EmotionState.SLEEPY:
            for index, (x, y) in enumerate(((.78, .22), (.84, .16), (.90, .10))):
                cv2.putText(canvas, "Z", (int(width * x), int(height * y)), cv2.FONT_HERSHEY_SIMPLEX, (0.38 + index * .09) * scale, (198, 187, 218), max(1, int(2 * scale)), cv2.LINE_AA)
        elif emotion == EmotionState.EXCITED:
            colors = ((91, 235, 255), (236, 156, 92), (179, 112, 248), (106, 229, 164))
            for index in range(12):
                x = int(width * (.08 + (index * .081) % .84))
                y = int(height * (.18 + (index % 4) * .12))
                cv2.circle(canvas, (x, y), max(2, int((3 + index % 3) * scale)), colors[index % len(colors)], -1, cv2.LINE_AA)

    @staticmethod
    def _smoothstep(value: float) -> float:
        value = min(max(value, 0.0), 1.0)
        return value * value * (3.0 - 2.0 * value)

    def _bounce_offset(self, reaction: Optional[Reaction], progress: float,
                       scale: float) -> int:
        if not reaction:
            return 0
        if reaction.kind == ReactionKind.WAKE_UP:
            wake_progress = min(max((progress - 0.55) / 0.45, 0.0), 1.0)
            return int(abs(math.sin(wake_progress * math.pi * 2)) * 12 * scale)
        if reaction.kind not in (ReactionKind.BOUNCE, ReactionKind.CELEBRATE):
            return 0
        envelope = math.sin(math.pi * min(progress, 1.0)) ** 0.65
        hops = abs(math.sin(progress * math.pi * 2.5))
        return int(envelope * hops * 27 * scale)

    def _draw_background_bubbles(self, canvas, scale: float) -> None:
        height, width = canvas.shape[:2]
        for x, y, radius in ((0.10, 0.18, 13), (0.88, 0.15, 9),
                             (0.08, 0.72, 7), (0.91, 0.63, 14)):
            cv2.circle(canvas, (int(width * x), int(height * y)),
                       max(3, int(radius * scale)), (126, 79, 101), -1, cv2.LINE_AA)

    def _draw_head(self, canvas, center: Point, radius: int, scale: float) -> None:
        cx, cy = center
        ear = int(27 * scale)
        cv2.circle(canvas, (cx - radius, cy), ear, self.FACE, -1, cv2.LINE_AA)
        cv2.circle(canvas, (cx + radius, cy), ear, self.FACE, -1, cv2.LINE_AA)
        cv2.circle(canvas, center, radius, self.OUTLINE, -1, cv2.LINE_AA)
        cv2.circle(canvas, center, radius - max(3, int(6 * scale)), self.FACE, -1, cv2.LINE_AA)
        cv2.ellipse(canvas, center, (radius - 5, radius - 7), 0, 190, 350,
                    self.ACCENT, -1, cv2.LINE_AA)
        tuft_y = cy - radius + int(7 * scale)
        cv2.ellipse(canvas, (cx - int(13 * scale), tuft_y),
                    (int(20 * scale), int(10 * scale)), -25, 185, 350,
                    self.ACCENT, max(2, int(5 * scale)), cv2.LINE_AA)

    def _draw_body(self, canvas, cx: int, head_y: int, radius: int, scale: float,
                   reaction: Optional[Reaction], progress: float) -> None:
        shoulder_y = head_y + radius + int(24 * scale)
        cv2.ellipse(canvas, (cx, shoulder_y + int(75 * scale)),
                    (int(94 * scale), int(93 * scale)), 0, 180, 360,
                    self.BODY, -1, cv2.LINE_AA)
        cv2.ellipse(canvas, (cx, shoulder_y + int(66 * scale)),
                    (int(54 * scale), int(57 * scale)), 0, 180, 360,
                    self.BODY_LIGHT, -1, cv2.LINE_AA)

        left_shoulder = (cx - int(68 * scale), shoulder_y + int(22 * scale))
        right_shoulder = (cx + int(68 * scale), shoulder_y + int(22 * scale))
        left_elbow = (cx - int(98 * scale), shoulder_y + int(52 * scale))
        right_elbow = (cx + int(98 * scale), shoulder_y + int(52 * scale))
        left_hand = (cx - int(116 * scale), shoulder_y + int(84 * scale))
        right_hand = (cx + int(116 * scale), shoulder_y + int(84 * scale))

        if reaction and reaction.kind == ReactionKind.WAKE_UP:
            stretch = math.sin(math.pi * min(max((progress - 0.10) / 0.65, 0.0), 1.0))
            left_elbow = (cx - int(92 * scale),
                          shoulder_y + int(30 * scale) - int(65 * scale * stretch))
            right_elbow = (cx + int(92 * scale),
                           shoulder_y + int(30 * scale) - int(65 * scale * stretch))
            left_hand = (cx - int(120 * scale),
                         shoulder_y + int(65 * scale) - int(150 * scale * stretch))
            right_hand = (cx + int(120 * scale),
                          shoulder_y + int(65 * scale) - int(150 * scale * stretch))
        elif reaction and reaction.kind == ReactionKind.WAVE_BACK:
            if progress < 0.24:
                lift = self._smoothstep(progress / 0.24)
            elif progress < 0.80:
                lift = 1.0
            else:
                lift = 1.0 - self._smoothstep((progress - 0.80) / 0.20)
            phase = max(0.0, min((progress - 0.18) / 0.67, 1.0))
            wag = math.sin(phase * math.pi * 6.0) * int(15 * scale) * lift
            right_elbow = (cx + int(91 * scale),
                           shoulder_y + int(45 * scale) - int(70 * scale * lift))
            right_hand = (cx + int(104 * scale) + int(wag),
                          shoulder_y + int(84 * scale) - int(170 * scale * lift))
        elif reaction and reaction.kind == ReactionKind.CELEBRATE:
            lift = math.sin(math.pi * min(progress, 1.0)) ** 0.5
            left_elbow = (cx - int(91 * scale), shoulder_y - int(5 * scale * lift))
            right_elbow = (cx + int(91 * scale), shoulder_y - int(5 * scale * lift))
            left_hand = (cx - int(122 * scale), shoulder_y + int(70 * scale) - int(132 * scale * lift))
            right_hand = (cx + int(122 * scale), shoulder_y + int(70 * scale) - int(132 * scale * lift))

        elif reaction and reaction.kind == ReactionKind.SHOW_CLAP:
            # Both hands meet in front of the body and part again, four times.
            apart = abs(math.cos(progress * math.pi * 4))
            hand_y = shoulder_y + int(38 * scale)
            left_elbow = (cx - int(98 * scale), shoulder_y + int(64 * scale))
            right_elbow = (cx + int(98 * scale), shoulder_y + int(64 * scale))
            left_hand = (cx - int((13 + 62 * apart) * scale), hand_y)
            right_hand = (cx + int((13 + 62 * apart) * scale), hand_y)
        elif reaction and reaction.kind == ReactionKind.SHOW_THUMBS_UP:
            lift = self._smoothstep(min(progress, 1.0 - progress) / 0.18)
            right_elbow = (cx + int(112 * scale), shoulder_y + int(62 * scale))
            right_hand = (cx + int(126 * scale),
                          shoulder_y + int(84 * scale) - int(80 * scale * lift))

        thickness = max(5, int(15 * scale))
        for shoulder, elbow, hand in ((left_shoulder, left_elbow, left_hand),
                                      (right_shoulder, right_elbow, right_hand)):
            cv2.line(canvas, shoulder, elbow, self.BODY, thickness, cv2.LINE_AA)
            cv2.line(canvas, elbow, hand, self.BODY, thickness, cv2.LINE_AA)
            cv2.circle(canvas, hand, max(6, int(12 * scale)), self.FACE, -1, cv2.LINE_AA)
        if reaction and reaction.kind == ReactionKind.SHOW_THUMBS_UP:
            self._draw_thumbs_up(canvas, right_hand, scale)
        elif reaction and reaction.kind == ReactionKind.SHOW_CLAP:
            for hand in (left_hand, right_hand):
                cv2.ellipse(canvas, hand, (int(13 * scale), int(24 * scale)), 0, 0, 360,
                            self.OUTLINE, -1, cv2.LINE_AA)
                cv2.ellipse(canvas, hand, (int(10 * scale), int(21 * scale)), 0, 0, 360,
                            self.FACE, -1, cv2.LINE_AA)

    def _draw_thumbs_up(self, canvas, hand: Point, scale: float) -> None:
        """Draw a large fist with its thumb pointing up."""
        x, y = hand
        thumb_top = (x - int(7 * scale), y - int(44 * scale))
        for color, extra in ((self.OUTLINE, 3), (self.FACE, 0)):
            grow = int(extra * scale)
            cv2.line(canvas, (x - int(7 * scale), y - int(8 * scale)), thumb_top, color,
                     max(6, int(17 * scale) + 2 * grow), cv2.LINE_AA)
            _rounded_rectangle(
                canvas, (x - int(21 * scale) - grow, y - int(15 * scale) - grow),
                (x + int(23 * scale) + grow, y + int(24 * scale) + grow),
                max(3, int(10 * scale)), color,
            )
        for row in (-3, 6, 15):
            cv2.line(canvas, (x + int(4 * scale), y + int(row * scale)),
                     (x + int(20 * scale), y + int(row * scale)), self.OUTLINE,
                     max(1, int(2 * scale)), cv2.LINE_AA)

    def _draw_expression(self, canvas, emotion: EmotionState, center: Point,
                         scale: float, speaking: bool = False,
                         speaking_phase: float = 0.0,
                         reaction: Optional[Reaction] = None,
                         progress: float = 0.0) -> None:
        cx, cy = center
        eye_y = cy - int(12 * scale)
        eye_dx = int(39 * scale)
        line = max(2, int(4 * scale))

        if reaction and reaction.kind == ReactionKind.WAKE_UP and progress < 0.38:
            openness = self._smoothstep(progress / 0.38)
            for eye_x in (cx - eye_dx, cx + eye_dx):
                eye_height = max(2, int(15 * scale * openness))
                cv2.ellipse(canvas, (eye_x, eye_y),
                            (int(16 * scale), eye_height), 0, 0, 360,
                            (255, 255, 255), -1, cv2.LINE_AA)
                if openness > 0.35:
                    cv2.circle(canvas, (eye_x, eye_y), max(2, int(7 * scale)),
                               self.INK, -1, cv2.LINE_AA)
        elif emotion == EmotionState.HAPPY:
            for eye_x in (cx - eye_dx, cx + eye_dx):
                cv2.ellipse(canvas, (eye_x, eye_y), (int(17 * scale), int(13 * scale)),
                            0, 195, 345, self.INK, line, cv2.LINE_AA)
                cv2.circle(canvas, (eye_x, eye_y - int(4 * scale)),
                           max(1, int(2 * scale)), (255, 255, 255), -1, cv2.LINE_AA)
            self._draw_blush(canvas, cx, cy, scale)
        elif emotion == EmotionState.SLEEPY:
            for eye_x in (cx - eye_dx, cx + eye_dx):
                cv2.ellipse(canvas, (eye_x, eye_y), (int(15 * scale), int(7 * scale)),
                            0, 10, 170, (88, 76, 91), line, cv2.LINE_AA)
            cv2.putText(canvas, "z", (cx + int(79 * scale), cy - int(50 * scale)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55 * scale, (210, 200, 225),
                        max(1, int(2 * scale)), cv2.LINE_AA)
        elif emotion == EmotionState.EXCITED:
            for eye_x in (cx - eye_dx, cx + eye_dx):
                cv2.circle(canvas, (eye_x, eye_y), int(16 * scale), (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(canvas, (eye_x, eye_y), int(8 * scale), self.INK, -1, cv2.LINE_AA)
                cv2.circle(canvas, (eye_x - int(3 * scale), eye_y - int(4 * scale)),
                           max(2, int(4 * scale)), (255, 255, 255), -1, cv2.LINE_AA)
            self._draw_blush(canvas, cx, cy, scale)
        else:
            curious = emotion == EmotionState.CURIOUS
            for index, eye_x in enumerate((cx - eye_dx, cx + eye_dx)):
                eye_radius = int((12 if curious and index == 1 else 10) * scale)
                cv2.circle(canvas, (eye_x, eye_y), eye_radius, self.INK, -1, cv2.LINE_AA)
                cv2.circle(canvas, (eye_x - int(2 * scale), eye_y - int(3 * scale)),
                           max(1, int(3 * scale)), (255, 255, 255), -1, cv2.LINE_AA)
            if curious:
                cv2.line(canvas, (cx - eye_dx - int(14 * scale), eye_y - int(19 * scale)),
                         (cx - eye_dx + int(13 * scale), eye_y - int(24 * scale)),
                         self.INK, line, cv2.LINE_AA)
                cv2.line(canvas, (cx + eye_dx - int(13 * scale), eye_y - int(27 * scale)),
                         (cx + eye_dx + int(14 * scale), eye_y - int(18 * scale)),
                         self.INK, line, cv2.LINE_AA)

        mouth_y = cy + int(43 * scale)
        if speaking:
            openness = 10 + int(10 * abs(math.sin(speaking_phase * math.pi * 2)))
            cv2.ellipse(canvas, (cx, mouth_y),
                        (int(18 * scale), max(3, int(openness * scale))),
                        0, 0, 360, self.INK, -1, cv2.LINE_AA)
        elif emotion == EmotionState.EXCITED:
            cv2.ellipse(canvas, (cx, mouth_y), (int(23 * scale), int(28 * scale)),
                        0, 0, 360, self.INK, -1, cv2.LINE_AA)
            cv2.ellipse(canvas, (cx, mouth_y + int(11 * scale)),
                        (int(12 * scale), int(7 * scale)), 0, 180, 360,
                        (135, 115, 245), -1, cv2.LINE_AA)
        elif emotion == EmotionState.SLEEPY:
            cv2.ellipse(canvas, (cx, mouth_y), (int(10 * scale), int(7 * scale)),
                        0, 0, 360, self.INK, line, cv2.LINE_AA)
        elif emotion == EmotionState.CURIOUS:
            cv2.circle(canvas, (cx + int(5 * scale), mouth_y),
                       max(4, int(7 * scale)), self.INK, line, cv2.LINE_AA)
        else:
            width = 34 if emotion == EmotionState.HAPPY else 22
            cv2.ellipse(canvas, (cx, mouth_y - int(8 * scale)),
                        (int(width * scale), int(25 * scale)), 0, 15, 165,
                        self.INK, line, cv2.LINE_AA)

    def _draw_blush(self, canvas, cx: int, cy: int, scale: float) -> None:
        for cheek_x in (cx - int(70 * scale), cx + int(70 * scale)):
            cv2.ellipse(canvas, (cheek_x, cy + int(26 * scale)),
                        (int(15 * scale), int(7 * scale)), 0, 0, 360,
                        (150, 164, 248), -1, cv2.LINE_AA)

    def _draw_celebration(self, canvas, reaction: Optional[Reaction],
                          progress: float, scale: float) -> None:
        if not reaction or reaction.kind not in (ReactionKind.BOUNCE, ReactionKind.CELEBRATE):
            return
        height, width = canvas.shape[:2]
        colors = ((90, 235, 255), (238, 157, 90), (170, 105, 245), (116, 232, 148))
        count = 5 if reaction.kind == ReactionKind.BOUNCE else 10
        for index in range(count):
            x = int(width * (0.08 + (index * 0.091) % 0.84))
            drift = int(math.sin(progress * math.pi * 4 + index) * 8 * scale)
            y = int(height * (0.10 + (index % 4) * 0.10) + drift)
            size = max(3, int((4 + index % 3) * scale))
            color = colors[index % len(colors)]
            if index % 2:
                cv2.circle(canvas, (x, y), size, color, -1, cv2.LINE_AA)
            else:
                cv2.line(canvas, (x - size, y), (x + size, y), color, 2, cv2.LINE_AA)
                cv2.line(canvas, (x, y - size), (x, y + size), color, 2, cv2.LINE_AA)


def replay_animation_active(sequence: Optional[np.ndarray], started_at: float,
                            now: float, linger: float = 0.20) -> bool:
    """Check replay visibility without mutating or restarting replay state."""
    if sequence is None or len(sequence) == 0:
        return False
    duration = float(np.max(sequence[:, 0]))
    return 0.0 <= now - started_at <= duration + linger


def render_replay_placeholder(width: int, height: int,
                              message: str = "Waiting for gesture...") -> np.ndarray:
    """Draw the dedicated replay panel's clean non-playing state."""
    panel = np.full((height, width, 3), NAVY, dtype=np.uint8)
    margin = 7
    _rounded_rectangle(panel, (margin, margin), (width - margin - 1, height - margin - 1), 16, NAVY_RAISED, -1)
    _rounded_rectangle(panel, (margin, margin), (width - margin - 1, height - margin - 1), 16, BORDER, 1)
    cv2.circle(panel, (25, 29), 6, TEAL, -1, cv2.LINE_AA)
    cv2.putText(panel, "Gesture Replay", (39, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.56, WHITE, 2, cv2.LINE_AA)
    cv2.putText(panel, "CURRENT", (18, 67), cv2.FONT_HERSHEY_SIMPLEX, 0.38, TEAL_SOFT, 1, cv2.LINE_AA)
    (text_width, _), _ = cv2.getTextSize(message, cv2.FONT_HERSHEY_SIMPLEX, 0.58, 2)
    cv2.putText(panel, message, (max(12, (width - text_width) // 2), height // 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.58, MUTED, 2, cv2.LINE_AA)
    return panel


def _visible_voice_bubble(voice_status: Optional[str], voice_message: str,
                          now: Optional[float] = None) -> str:
    """Return the existing spoken response only for its visual display lifetime."""
    global _bubble_message, _bubble_was_speaking, _bubble_finished_at
    timestamp = time.monotonic() if now is None else now
    speaking = bool(voice_status and voice_status.startswith("Speaking"))

    if voice_message and voice_message != _bubble_message:
        _bubble_message = voice_message
        _bubble_finished_at = None
    if speaking:
        _bubble_was_speaking = True
        _bubble_finished_at = None
        return voice_message or _bubble_message
    if _bubble_was_speaking:
        _bubble_was_speaking = False
        _bubble_finished_at = timestamp
    if (
        _bubble_message
        and _bubble_finished_at is not None
        and timestamp - _bubble_finished_at <= BUBBLE_LINGER_SECONDS
    ):
        return _bubble_message
    return ""


def _draw_voice_bubble(panel: np.ndarray, message: str) -> None:
    """Overlay a compact, wrapping speech bubble without moving the character."""
    height, width = panel.shape[:2]
    margin = max(7, width // 28)
    bubble_height = max(48, min(70, height // 4))
    bottom = margin + bubble_height
    _rounded_rectangle(panel, (margin, margin), (width - margin, bottom),
                       max(9, width // 24), (250, 247, 252), -1)
    tail_x = width // 2
    cv2.fillConvexPoly(
        panel,
        np.asarray(((tail_x - 9, bottom - 2), (tail_x + 5, bottom - 2),
                    (tail_x, bottom + 10)), dtype=np.int32),
        (250, 247, 252),
        cv2.LINE_AA,
    )
    words = message.split()
    midpoint = len(words)
    if len(words) > 5:
        midpoint = min(range(2, len(words)), key=lambda index: abs(
            len(" ".join(words[:index])) - len(" ".join(words[index:]))
        ))
    lines = [message] if midpoint == len(words) else [
        " ".join(words[:midpoint]), " ".join(words[midpoint:])
    ]
    text_scale = max(.32, min(.43, width / 520.0))
    line_height = 18
    first_y = margin + (bubble_height - line_height * (len(lines) - 1)) // 2 + 5
    for index, line in enumerate(lines):
        text_width = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX,
                                     text_scale, 1)[0][0]
        cv2.putText(panel, line, (max(margin + 6, (width - text_width) // 2),
                                  first_y + index * line_height),
                    cv2.FONT_HERSHEY_SIMPLEX, text_scale, (54, 39, 66), 1,
                    cv2.LINE_AA)


def compose_display(camera_frame: np.ndarray, character_frame: np.ndarray,
                    replay_frame: Optional[np.ndarray] = None,
                    replay_status: str = "idle",
                    replay_gesture: Optional[str] = None,
                    voice_status: Optional[str] = None,
                    voice_message: str = "") -> np.ndarray:
    """Compose a polished OpenCV-only shell around the existing live panels."""
    camera_height, camera_width = camera_frame.shape[:2]
    natural_panel_height = max(240, int(camera_height * 0.62))
    header_height = max(58, int(camera_height * .12))
    vertical_chrome = header_height + 12
    available_content_height = max(320, MAX_DISPLAY_HEIGHT - vertical_chrome)
    natural_content_height = camera_height + natural_panel_height
    target_content_height = min(natural_content_height, available_content_height)
    layout_scale = target_content_height / natural_content_height
    display_camera_height = max(180, int(camera_height * layout_scale))
    panel_height = max(180, target_content_height - display_camera_height)
    left_width = camera_width // 2
    right_width = camera_width - left_width
    character_panel = cv2.resize(character_frame, (left_width, panel_height),
                                 interpolation=cv2.INTER_AREA)
    bubble_message = _visible_voice_bubble(voice_status, voice_message)
    if bubble_message:
        _draw_voice_bubble(character_panel, bubble_message)
    if voice_status:
        label = voice_status
        _rounded_rectangle(character_panel, (7, panel_height - 76), (left_width - 7, panel_height - 42), 10, NAVY_RAISED, -1)
        cv2.circle(character_panel, (20, panel_height - 59), 5, TEAL, -1, cv2.LINE_AA)
        cv2.putText(character_panel, label[:40], (31, panel_height - 53), cv2.FONT_HERSHEY_SIMPLEX, 0.41, WHITE, 1, cv2.LINE_AA)
    gesture_label = (replay_gesture or "gesture").replace("_", " ").upper()
    if replay_frame is None:
        if replay_status == "preparing":
            message = "Recording gesture..."
        elif replay_status == "failed":
            message = f"{gesture_label} replay unavailable"
        else:
            message = "Waiting for gesture..."
        replay_panel = render_replay_placeholder(right_width, panel_height, message)
    else:
        replay_panel = cv2.resize(replay_frame, (right_width, panel_height),
                                  interpolation=cv2.INTER_AREA)
        cv2.rectangle(replay_panel, (0, 0), (right_width, 51), NAVY_RAISED, -1)
        cv2.circle(replay_panel, (22, 25), 6, TEAL, -1, cv2.LINE_AA)
        cv2.putText(replay_panel, f"Gesture: {gesture_label}", (36, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.50, WHITE, 2, cv2.LINE_AA)
        cv2.putText(replay_panel, "Playing animation...", (36, 43), cv2.FONT_HERSHEY_SIMPLEX, 0.37, TEAL_SOFT, 1, cv2.LINE_AA)
        _rounded_rectangle(replay_panel, (2, 2), (right_width - 3, panel_height - 3), 14, BORDER, 2)

    shell = np.full((header_height + display_camera_height + 12, camera_width, 3), NAVY, dtype=np.uint8)
    title_scale = .62 if camera_width >= 500 else .48
    cv2.circle(shell, (25, header_height // 2), 10, TEAL, 2, cv2.LINE_AA)
    cv2.circle(shell, (25, header_height // 2), 4, TEAL, -1, cv2.LINE_AA)
    cv2.putText(shell, "MIMIC", (44, header_height // 2 - 3), cv2.FONT_HERSHEY_SIMPLEX, title_scale, WHITE, 2, cv2.LINE_AA)
    cv2.putText(shell, "AI Interactive Companion", (44, header_height // 2 + 17), cv2.FONT_HERSHEY_SIMPLEX, max(.30, title_scale * .55), MUTED, 1, cv2.LINE_AA)
    if voice_status:
        status_text = voice_status.replace("...", "")
        status_width = cv2.getTextSize(status_text, cv2.FONT_HERSHEY_SIMPLEX, .38, 1)[0][0]
        chip_left = max(camera_width // 2, camera_width - status_width - 38)
        _rounded_rectangle(shell, (chip_left, header_height // 2 - 14), (camera_width - 10, header_height // 2 + 13), 13, NAVY_RAISED, -1)
        cv2.circle(shell, (chip_left + 12, header_height // 2), 4, TEAL, -1, cv2.LINE_AA)
        cv2.putText(shell, status_text, (chip_left + 21, header_height // 2 + 5), cv2.FONT_HERSHEY_SIMPLEX, .38, WHITE, 1, cv2.LINE_AA)

    camera_top = header_height + 4
    display_camera = cv2.resize(
        camera_frame, (camera_width, display_camera_height),
        interpolation=cv2.INTER_AREA,
    )
    shell[camera_top:camera_top + display_camera_height] = display_camera
    _rounded_rectangle(shell, (4, camera_top),
                       (camera_width - 5, camera_top + display_camera_height - 1),
                       14, TEAL_SOFT, 2)
    return np.vstack((shell, np.hstack((character_panel, replay_panel))))
