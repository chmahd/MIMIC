"""Automatic offline stories, narration flow, and storyteller layout."""

from __future__ import annotations

import textwrap
import threading
import time
from typing import Callable

import cv2
import numpy as np


# Written for ages 2-4: short sentences, everyday words, few characters.
# Optional section keys:
#   gesture - MIMIC performs this gesture
#   copy    - MIMIC then invites the child to copy it and checks with the camera
#   pause   - quiet seconds after the line, so a child has time to answer
STORIES = [
    {
        "id": 1,
        "title": "The Little Lost Star",
        "sections": [
            {"text": "Look! A little star. Twinkle, twinkle!", "emotion": "excited"},
            {"text": "Oh no. The star is lost.", "emotion": "curious"},
            {"text": "Where is Mama Star?", "emotion": "curious", "pause": 2.5},
            {"text": "Owl comes to help. Bunny comes too!", "emotion": "happy"},
            {"text": "There is Mama! The star waves hello.", "emotion": "excited",
             "gesture": "wave", "copy": "wave"},
            {"text": "Mama gives a big hug. Good night, little star.", "emotion": "happy"},
        ],
    },
    {
        "id": 2,
        "title": "Brave Little Bunny",
        "sections": [
            {"text": "This is Bunny. Hop, hop, hop!", "emotion": "happy"},
            {"text": "Bunny sees a bridge. Bunny is scared.", "emotion": "curious"},
            {"text": "Can Bunny do it?", "emotion": "curious", "pause": 2.5},
            {"text": "One step. Two steps. Three steps!", "emotion": "excited"},
            {"text": "Yay! Bunny did it! Bunny waves to Duck.", "emotion": "excited",
             "gesture": "wave", "copy": "wave"},
            {"text": "Bunny and Duck play. Bunny is happy.", "emotion": "happy"},
        ],
    },
    {
        "id": 3,
        "title": "The Robot and the Rainbow",
        "sections": [
            {"text": "This is Beep. Beep is a robot. Beep, beep!", "emotion": "excited"},
            {"text": "Rain, rain, rain. Then the sun comes out.", "emotion": "curious"},
            {"text": "What is in the sky?", "emotion": "curious", "pause": 2.5},
            {"text": "A rainbow! Red, yellow, green, blue!", "emotion": "excited"},
            {"text": "Beep waves to the rainbow.", "emotion": "happy",
             "gesture": "wave", "copy": "wave"},
            {"text": "Bye bye, rainbow! Beep is happy.", "emotion": "happy"},
        ],
    },
]

STORY_INTRODUCTION = "Okay! Let me tell you a story!"
STORY_ENDING = "The end! I hope you liked my story!"

COPY_PROMPTS = {
    "wave": "Can you wave too?",
    "clap": "Can you clap too?",
    "thumbs_up": "Can you show thumbs up too?",
}
COPY_WAIT_SECONDS = 8.0
# MIMIC shows the gesture again this often while it waits.
GESTURE_REPEAT_SECONDS = 2.5
COPY_PRAISE = "Great job!"
# Used when no copy was seen. It must never sound like the child failed.
COPY_CONTINUE = "That was fun! Let's go on."

Rect = tuple[int, int, int, int]  # left, top, right, bottom


def point_in_rect(x: int, y: int, rect: Rect | None) -> bool:
    return rect is not None and rect[0] <= x < rect[2] and rect[1] <= y < rect[3]


def draw_button(frame: np.ndarray, rect: Rect, label: str, color) -> None:
    """Draw one large touch or mouse target with a centered label."""
    left, top, right, bottom = rect
    cv2.rectangle(frame, (left, top), (right - 1, bottom - 1), color, -1)
    cv2.rectangle(frame, (left, top), (right - 1, bottom - 1), (255, 255, 255), 3)
    (text_width, text_height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 3)
    cv2.putText(
        frame, label,
        ((left + right - text_width) // 2, (top + bottom + text_height) // 2),
        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3, cv2.LINE_AA,
    )


def draw_home_buttons(frame: np.ndarray, bottom: int | None = None,
                      names=("play", "story", "stop", "parent")) -> dict[str, Rect]:
    """Draw the chosen large buttons in one row and return their click areas."""
    if bottom is None:
        # compose_display gives the camera at least the top 61% of the window.
        bottom = int(frame.shape[0] * 0.61)
    width = frame.shape[1]
    places = {
        "play": ((12, bottom - 70, 152, bottom), "PLAY", (79, 125, 46)),
        "story": ((164, bottom - 70, 304, bottom), "STORY", (190, 120, 40)),
        "stop": ((316, bottom - 70, 456, bottom), "STOP", (50, 50, 200)),
        "parent": ((width - 164, bottom - 56, width - 12, bottom), "PARENT", (110, 90, 80)),
    }
    for name in names:
        draw_button(frame, *places[name])
    return {name: places[name][0] for name in names}


for _story in STORIES:
    _story["text"] = "\n\n".join(section["text"] for section in _story["sections"])


def get_story(story_id: int):
    return next((story for story in STORIES if story["id"] == story_id), None)


def story_pages(story: dict) -> list[str]:
    return [section["text"] for section in story.get("sections", [])] or [""]


class StorySelector:
    """Cycle through local stories without an immediate repeat."""

    def __init__(self) -> None:
        self._last_index = -1

    def next_story(self) -> dict:
        self._last_index = (self._last_index + 1) % len(STORIES)
        return STORIES[self._last_index]


class StoryMode:
    """Automatically narrate one story and return to normal mode on completion."""

    def __init__(self, selector: StorySelector | None = None,
                 on_gesture_cue: Callable[[str, int], None] | None = None,
                 on_emotion_cue: Callable[[str, int], None] | None = None,
                 copy_wait: float = COPY_WAIT_SECONDS,
                 can_see: Callable[[], bool] = lambda: True) -> None:
        self.selector = selector or StorySelector()
        self._on_gesture_cue = on_gesture_cue or (lambda _gesture, _section: None)
        self._on_emotion_cue = on_emotion_cue or (lambda _emotion, _section: None)
        self._copy_wait = copy_wait
        self._can_see = can_see
        self._copy_done = threading.Event()
        self._line: str | None = None
        self.awaiting_gesture: str | None = None
        self.stop_button: Rect | None = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._worker: threading.Thread | None = None
        self._narrator = None
        self.active = False
        self.story = None
        self.section_index = 0
        self.current_gesture: str | None = None

    @property
    def page_index(self) -> int:
        return self.section_index

    @property
    def pages(self) -> list[str]:
        return story_pages(self.story) if self.story else []

    @property
    def subtitle(self) -> str:
        with self._lock:
            if self.story is None:
                return ""
            if self._line is not None:
                return self._line
            return self.story["sections"][self.section_index]["text"]

    def start(self, narrator, story: dict | None = None) -> bool:
        if self.active or (self._worker is not None and self._worker.is_alive()):
            return False
        with self._lock:
            self.active = True
            self.story = story or self.selector.next_story()
            self.section_index = 0
            self.current_gesture = None
            self.awaiting_gesture = None
            self._line = None
        self._narrator = narrator
        self._stop.clear()
        narrator.pause_listening()
        self._worker = threading.Thread(
            target=self._run_story, name="mimic-story-narration", daemon=True
        )
        self._worker.start()
        return True

    def _run_story(self) -> None:
        try:
            self._narrate()
        finally:
            with self._lock:
                self.active = False
                self.current_gesture = None
                self.awaiting_gesture = None
                self._line = None
            if self._narrator is not None:
                self._narrator.resume_listening()

    def _narrate(self) -> None:
        self._on_emotion_cue("excited", -1)
        if not self._speak(STORY_INTRODUCTION):
            return
        for index, section in enumerate(self.story["sections"]):
            if self._stop.is_set():
                return
            with self._lock:
                self.section_index = index
                self.current_gesture = section.get("gesture")
            self._on_emotion_cue(section.get("emotion", "happy"), index)
            if self.current_gesture:
                self._on_gesture_cue(self.current_gesture, index)
            if not self._speak(section["text"]):
                return
            # Without a camera MIMIC could not notice a copy, so it does not ask.
            if section.get("copy") and self._can_see():
                if not self._invite_copy(section["copy"], index):
                    return
            if section.get("pause") and self._stop.wait(section["pause"]):
                return
        self._on_emotion_cue("happy", len(self.story["sections"]))
        self._speak(STORY_ENDING)

    def child_gesture(self, gesture_name: str | None) -> bool:
        """Report a gesture seen by the camera; True when it is the awaited one."""
        if gesture_name is None or gesture_name != self.awaiting_gesture:
            return False
        self._copy_done.set()
        return True

    def _invite_copy(self, gesture: str, index: int) -> bool:
        """Ask the child to copy, wait a moment, then respond kindly either way."""
        copied = self._ask_to_copy(gesture, COPY_PROMPTS[gesture], index)
        if self._stop.is_set():
            return False
        self._on_emotion_cue("excited" if copied else "happy", index)
        finished = self._say(COPY_PRAISE if copied else COPY_CONTINUE)
        with self._lock:
            self._line = None
        return finished

    def _ask_to_copy(self, gesture: str, prompt: str, index: int) -> bool:
        """Say the prompt, keep showing the gesture, and report whether it was copied."""
        self._copy_done.clear()
        if self._stop.is_set():
            return False
        with self._lock:
            self.awaiting_gesture = gesture
        self._on_gesture_cue(gesture, index)
        copied = False
        if self._say(prompt):
            remaining = self._copy_wait
            while remaining > 0:
                step = min(remaining, GESTURE_REPEAT_SECONDS)
                copied = self._copy_done.wait(timeout=step)
                remaining -= step
                if copied:
                    break
                if remaining > 0:
                    self._on_gesture_cue(gesture, index)
        with self._lock:
            self.awaiting_gesture = None
        return copied and not self._stop.is_set()

    def _say(self, text: str) -> bool:
        """Speak a line that is not a story section, and show it as the subtitle."""
        with self._lock:
            self._line = text
        return self._speak(text)

    def _speak(self, text: str) -> bool:
        if self._stop.is_set():
            return False
        self._narrator.speak_response(text, wait=True)
        return not self._stop.is_set()

    def stop(self) -> None:
        self._stop.set()
        self._copy_done.set()  # Wake a pending copy invitation immediately.
        if self._narrator is not None:
            self._narrator.cancel_speech()
            self._narrator.resume_listening()
        if self._worker and self._worker.is_alive() and self._worker is not threading.current_thread():
            self._worker.join(timeout=2.0)
        with self._lock:
            self.active = False
            self.current_gesture = None
            self.awaiting_gesture = None
            self._line = None

    close = stop

    def handle_key(self, key: int) -> None:
        if key & 0xFF in (ord("b"), ord("B"), ord(" "), 27):
            self.stop()

    def handle_click(self, x: int, y: int) -> bool:
        """Stop the story when its large STOP button is pressed."""
        if self.active and point_in_rect(x, y, self.stop_button):
            self.stop()
            return True
        return False

    def render(self, camera_frame: np.ndarray, character_frame: np.ndarray) -> np.ndarray:
        """Compose camera-left and character-right with compact live subtitles."""
        height = max(camera_frame.shape[0], 480)
        left_width = max(camera_frame.shape[1], 480)
        right_width = max(character_frame.shape[1], 400)
        camera = cv2.resize(camera_frame, (left_width, height), interpolation=cv2.INTER_AREA)
        character = cv2.resize(character_frame, (right_width, height), interpolation=cv2.INTER_AREA)
        subtitle_height = max(100, height // 4)
        overlay_top = height - subtitle_height
        cv2.rectangle(character, (0, overlay_top), (right_width, height), (31, 24, 43), -1)
        cv2.line(character, (0, overlay_top), (right_width, overlay_top), (182, 189, 73), 2)
        lines = textwrap.wrap(self.subtitle, width=max(28, right_width // 11))[:4]
        y = overlay_top + 30
        for line in lines:
            cv2.putText(character, line, (18, y), cv2.FONT_HERSHEY_SIMPLEX,
                        0.48, (246, 244, 249), 1, cv2.LINE_AA)
            y += 24
        view = np.hstack((camera, character))
        self.stop_button = (12, height - 82, 192, height - 12)
        draw_button(view, self.stop_button, "STOP", (50, 50, 200))
        return view
