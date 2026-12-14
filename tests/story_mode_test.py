"""Non-camera tests for automatic Story Mode narration."""

import sys
import threading
import time
import unittest
from pathlib import Path

import numpy as np


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from stories.story_mode import STORIES, StoryMode, StorySelector, get_story  # noqa: E402


class RecordingNarrator:
    def __init__(self, block=False):
        self.spoken = []
        self.paused = False
        self.cancelled = False
        self.block = block
        self.started = threading.Event()
        self.release = threading.Event()

    def pause_listening(self):
        self.paused = True

    def resume_listening(self):
        self.paused = False

    def speak_response(self, text, wait=True):
        self.spoken.append(text)
        self.started.set()
        if self.block:
            self.release.wait(timeout=1.0)

    def cancel_speech(self):
        self.cancelled = True
        self.release.set()


class StepNarrator(RecordingNarrator):
    def __init__(self):
        super().__init__()
        self.steps = threading.Semaphore(0)

    def speak_response(self, text, wait=True):
        self.spoken.append(text)
        self.started.set()
        self.steps.acquire(timeout=1.0)

    def cancel_speech(self):
        super().cancel_speech()
        self.steps.release()


def wait_until_complete(mode):
    deadline = time.monotonic() + 1.0
    while mode.active and time.monotonic() < deadline:
        time.sleep(0.005)
    if mode._worker is not None:
        mode._worker.join(timeout=1.0)


class StoryModeTests(unittest.TestCase):
    def test_exactly_three_complete_stories_with_unique_ids(self):
        self.assertEqual(len(STORIES), 3)
        self.assertEqual(len({story["id"] for story in STORIES}), 3)
        for story in STORIES:
            self.assertTrue(story["id"])
            self.assertTrue(story["title"])
            self.assertTrue(story["text"])
            self.assertTrue(story["sections"])

    def test_story_lookup_is_safe(self):
        self.assertEqual(get_story(1)["title"], "The Little Star Who Got Lost")
        self.assertEqual(get_story(2)["title"], "Bunny's Big Brave Day")
        self.assertEqual(get_story(3)["title"], "The Friendly Robot and the Rainbow")
        self.assertIsNone(get_story(99))

    def test_automatic_selection_cycles_without_immediate_repeat(self):
        selector = StorySelector()
        selected = [selector.next_story() for _ in range(4)]
        self.assertTrue(all(story in STORIES for story in selected))
        self.assertEqual([story["id"] for story in selected], [1, 2, 3, 1])

    def test_narration_sections_are_processed_in_order_and_complete(self):
        narrator = RecordingNarrator()
        mode = StoryMode()
        story = STORIES[0]
        self.assertTrue(mode.start(narrator, story=story))
        wait_until_complete(mode)
        self.assertEqual(
            narrator.spoken,
            ["Okay! Let me tell you a story!"]
            + [section["text"] for section in story["sections"]]
            + ["The end! I hope you liked my story!"],
        )
        self.assertFalse(mode.active)
        self.assertFalse(narrator.paused)

    def test_story_gesture_cue_fires_at_annotated_section(self):
        cues = []
        narrator = RecordingNarrator()
        mode = StoryMode(on_gesture_cue=lambda gesture, index: cues.append((gesture, index)))
        mode.start(narrator, story=STORIES[1])
        wait_until_complete(mode)
        expected = [
            (section["gesture"], index)
            for index, section in enumerate(STORIES[1]["sections"])
            if "gesture" in section
        ]
        self.assertEqual(cues, expected)
        self.assertEqual(cues, [("wave", 6)])

    def test_story_uses_camera_and_character_two_panel_view(self):
        narrator = RecordingNarrator(block=True)
        mode = StoryMode()
        mode.start(narrator, story=STORIES[2])
        self.assertTrue(narrator.started.wait(timeout=1.0))
        camera = np.zeros((480, 640, 3), dtype=np.uint8)
        character = np.ones((480, 400, 3), dtype=np.uint8)
        frame = mode.render(camera, character)
        self.assertEqual(frame.shape, (480, 1040, 3))
        self.assertTrue(mode.active)
        mode.stop()

    def test_subtitle_tracks_current_section_and_never_contains_whole_story(self):
        narrator = StepNarrator()
        mode = StoryMode()
        story = STORIES[0]
        mode.start(narrator, story=story)
        self.assertTrue(narrator.started.wait(timeout=1.0))
        narrator.steps.release()  # Finish the introduction.
        deadline = time.monotonic() + 1.0
        while len(narrator.spoken) < 2 and time.monotonic() < deadline:
            time.sleep(0.005)
        self.assertEqual(mode.subtitle, story["sections"][0]["text"])
        self.assertNotEqual(mode.subtitle, story["text"])
        narrator.steps.release()  # Finish section zero.
        deadline = time.monotonic() + 1.0
        while len(narrator.spoken) < 3 and time.monotonic() < deadline:
            time.sleep(0.005)
        self.assertEqual(mode.subtitle, story["sections"][1]["text"])
        mode.stop()

    def test_story_emotion_cues_are_safe_and_ordered(self):
        emotions = []
        narrator = RecordingNarrator()
        mode = StoryMode(on_emotion_cue=lambda emotion, index: emotions.append((emotion, index)))
        mode.start(narrator, story=STORIES[2])
        wait_until_complete(mode)
        self.assertEqual(emotions[0], ("excited", -1))
        self.assertEqual(
            emotions[1:-1],
            [(section["emotion"], index) for index, section in enumerate(STORIES[2]["sections"])],
        )
        self.assertEqual(emotions[-1][0], "happy")

    def test_exit_stops_narration_and_returns_to_normal_state(self):
        narrator = RecordingNarrator(block=True)
        mode = StoryMode()
        mode.start(narrator, story=STORIES[0])
        self.assertTrue(narrator.started.wait(timeout=1.0))
        mode.handle_key(27)
        wait_until_complete(mode)
        self.assertTrue(narrator.cancelled)
        self.assertFalse(mode.active)
        self.assertFalse(narrator.paused)


if __name__ == "__main__":
    unittest.main()
