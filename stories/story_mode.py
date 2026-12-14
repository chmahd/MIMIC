"""Automatic offline stories, narration flow, and storyteller layout."""

from __future__ import annotations

import textwrap
import threading
import time
from typing import Callable

import cv2
import numpy as np


STORIES = [
    {
        "id": 1,
        "title": "The Little Star Who Got Lost",
        "sections": [
            {"text": "High above the trees, Little Star twinkled. Twinkle, twinkle, bright!", "emotion": "excited"},
            {"text": "Then—whoosh! A fluffy cloud rolled by. When it floated away, Little Star could not see her star family.", "emotion": "curious"},
            {"text": "'Oh dear. I am lost,' she whispered. 'Can someone help me?'", "emotion": "curious"},
            {"text": "Owl swooped down. Rabbit hopped over. Fox came tap, tap, tap! 'We will help,' they said.", "emotion": "happy"},
            {"text": "Can you guess what happened next? Together they climbed a tall hill. Up, up, up they went!", "emotion": "excited"},
            {"text": "Little Star called, 'Family, where are you?' Far away, the stars blinked three times. Blink, blink, blink!", "emotion": "curious"},
            {"text": "'There they are!' Little Star cheered. She waved goodbye to her kind new friends.", "emotion": "happy", "gesture": "wave"},
            {"text": "Little Star floated home to a warm, golden hug. Asking for help had led her home—and now she shone brighter than ever!", "emotion": "excited"},
        ],
    },
    {
        "id": 2,
        "title": "Bunny's Big Brave Day",
        "sections": [
            {"text": "Bunny loved his cozy burrow, his blue cup, and his soft red blanket.", "emotion": "happy"},
            {"text": "One sunny morning, his friends called, 'Come to the meadow picnic!' Bunny's tummy went flip, flop, flutter.", "emotion": "curious"},
            {"text": "'I have never been there,' Bunny whispered. Mama smiled. 'Brave can begin with one tiny step.'", "emotion": "curious"},
            {"text": "So Bunny took one step. Then another. Tap, tap, tap! Soon he reached the little bridge.", "emotion": "excited"},
            {"text": "Duck held out a wing. 'We can cross together.' Step, step, step—and they made it!", "emotion": "happy"},
            {"text": "Can you guess what Bunny tried next? A tiny red strawberry. Crunch! 'Yum!'", "emotion": "curious"},
            {"text": "Bunny rolled a yellow ball and waved to his new friends. Whee! Everyone laughed and played.", "emotion": "excited", "gesture": "wave"},
            {"text": "On the way home, Bunny stood tall. 'I felt scared, but I tried.' His brave little heart felt big, warm, and happy.", "emotion": "happy"},
        ],
    },
    {
        "id": 3,
        "title": "The Friendly Robot and the Rainbow",
        "sections": [
            {"text": "Beep was a small, friendly robot. Beep-boop! After the rain, he looked up and gasped. 'Wow!'", "emotion": "excited"},
            {"text": "A rainbow curved across the sky—but all its colors were gone. Where could they be?", "emotion": "curious"},
            {"text": "Robin brought a red berry. Cat found an orange leaf. Chick carried a yellow flower.", "emotion": "happy"},
            {"text": "Red, orange, yellow! Beep held them high. Zip, zap, zoom! Three bright bands began to glow.", "emotion": "excited"},
            {"text": "Frog found green grass. Butterfly showed blue wings. Snail shared a tiny purple shell.", "emotion": "happy"},
            {"text": "Then—whoosh! The wind mixed every color. Can you guess what the friends did?", "emotion": "curious"},
            {"text": "They formed a team and passed each color along. Beep placed every one in its special spot.", "emotion": "happy"},
            {"text": "The rainbow sparkled! Beep waved and cheered, 'We did it together!' Kindness and teamwork had filled the whole sky with color.", "emotion": "excited", "gesture": "wave"},
        ],
    },
]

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
                 on_emotion_cue: Callable[[str, int], None] | None = None) -> None:
        self.selector = selector or StorySelector()
        self._on_gesture_cue = on_gesture_cue or (lambda _gesture, _section: None)
        self._on_emotion_cue = on_emotion_cue or (lambda _emotion, _section: None)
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
            return self.story["sections"][self.section_index]["text"]

    def start(self, narrator, story: dict | None = None) -> bool:
        if self.active:
            return False
        with self._lock:
            self.active = True
            self.story = story or self.selector.next_story()
            self.section_index = 0
            self.current_gesture = None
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
            self._on_emotion_cue("excited", -1)
            if not self._speak("Okay! Let me tell you a story!"):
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
            self._on_emotion_cue("happy", len(self.story["sections"]))
            self._speak("The end! I hope you liked my story!")
        finally:
            with self._lock:
                self.active = False
                self.current_gesture = None
            if self._narrator is not None:
                self._narrator.resume_listening()

    def _speak(self, text: str) -> bool:
        if self._stop.is_set():
            return False
        self._narrator.speak_response(text, wait=True)
        return not self._stop.is_set()

    def stop(self) -> None:
        self._stop.set()
        if self._narrator is not None:
            self._narrator.cancel_speech()
            self._narrator.resume_listening()
        if self._worker and self._worker.is_alive() and self._worker is not threading.current_thread():
            self._worker.join(timeout=2.0)
        with self._lock:
            self.active = False
            self.current_gesture = None

    close = stop

    def handle_key(self, key: int) -> None:
        if key & 0xFF in (ord("b"), ord("B"), 27):
            self.stop()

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
        cv2.putText(character, "B / ESC: Stop story", (18, height - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.36, (184, 178, 195), 1, cv2.LINE_AA)
        return np.hstack((camera, character))
