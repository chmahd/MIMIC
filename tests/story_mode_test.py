"""Non-camera tests for automatic Story Mode narration."""

import re
import sys
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from stories.copy_check import CopyGestureWatcher  # noqa: E402
from stories.story_mode import (  # noqa: E402
    COPY_CONTINUE,
    COPY_PRAISE,
    COPY_PROMPTS,
    STORIES,
    StoryMode,
    StorySelector,
    draw_home_buttons,
    get_story,
    point_in_rect,
)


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


def quick(story):
    """Same story without the quiet pauses, to keep tests fast."""
    return {**story, "sections": [
        {key: value for key, value in section.items() if key != "pause"}
        for section in story["sections"]
    ]}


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
        self.assertEqual(get_story(1)["title"], "The Little Lost Star")
        self.assertEqual(get_story(2)["title"], "Brave Little Bunny")
        self.assertEqual(get_story(3)["title"], "The Robot and the Rainbow")
        self.assertIsNone(get_story(99))

    def test_automatic_selection_cycles_without_immediate_repeat(self):
        selector = StorySelector()
        selected = [selector.next_story() for _ in range(4)]
        self.assertTrue(all(story in STORIES for story in selected))
        self.assertEqual([story["id"] for story in selected], [1, 2, 3, 1])

    def test_stories_stay_simple_enough_for_ages_two_to_four(self):
        for story in STORIES:
            self.assertLessEqual(len(story["sections"]), 6)
            for section in story["sections"]:
                for sentence in re.split(r"[.!?]+", section["text"]):
                    self.assertLessEqual(len(sentence.split()), 8, sentence)

    def expected_lines(self, story, reply):
        lines = ["Okay! Let me tell you a story!"]
        for section in story["sections"]:
            lines.append(section["text"])
            if "copy" in section:
                lines += [COPY_PROMPTS[section["copy"]], reply]
        return lines + ["The end! I hope you liked my story!"]

    def test_narration_is_in_order_and_kind_when_child_does_not_copy(self):
        for story in STORIES:
            narrator = RecordingNarrator()
            mode = StoryMode(copy_wait=0.01)
            self.assertTrue(mode.start(narrator, story=quick(story)))
            wait_until_complete(mode)
            self.assertEqual(narrator.spoken, self.expected_lines(story, COPY_CONTINUE))
            self.assertFalse(mode.active)
            self.assertFalse(narrator.paused)

    def test_child_copy_is_praised_and_other_gestures_are_ignored(self):
        narrator = RecordingNarrator()
        mode = StoryMode(copy_wait=5.0)
        self.assertFalse(mode.child_gesture("wave"))
        mode.start(narrator, story=quick(STORIES[0]))
        deadline = time.monotonic() + 1.0
        while mode.awaiting_gesture is None and time.monotonic() < deadline:
            time.sleep(0.005)
        self.assertEqual(mode.subtitle, "Can you wave too?")
        self.assertFalse(mode.child_gesture(None))
        self.assertFalse(mode.child_gesture("clap"))
        self.assertTrue(mode.child_gesture("wave"))
        wait_until_complete(mode)
        self.assertEqual(narrator.spoken, self.expected_lines(STORIES[0], COPY_PRAISE))
        self.assertIsNone(mode.awaiting_gesture)

    def test_stop_interrupts_a_pending_copy_invitation(self):
        narrator = RecordingNarrator()
        mode = StoryMode(copy_wait=30.0)
        mode.start(narrator, story=quick(STORIES[0]))
        deadline = time.monotonic() + 1.0
        while mode.awaiting_gesture is None and time.monotonic() < deadline:
            time.sleep(0.005)
        started = time.monotonic()
        mode.stop()
        self.assertLess(time.monotonic() - started, 1.0)
        self.assertFalse(mode._worker.is_alive())
        self.assertNotIn(COPY_PRAISE, narrator.spoken)
        self.assertNotIn(COPY_CONTINUE, narrator.spoken)

    def test_question_leaves_quiet_time_and_stop_ends_it(self):
        narrator = RecordingNarrator()
        mode = StoryMode()
        story = {"id": 9, "title": "t", "sections": [
            {"text": "Where?", "pause": 30.0}, {"text": "Here!"},
        ]}
        mode.start(narrator, story=story)
        time.sleep(0.1)
        self.assertEqual(narrator.spoken[-1], "Where?")
        self.assertTrue(mode.active)
        mode.stop()
        self.assertFalse(mode._worker.is_alive())
        self.assertNotIn("Here!", narrator.spoken)

    def test_stop_and_story_buttons(self):
        narrator = RecordingNarrator(block=True)
        mode = StoryMode()
        mode.start(narrator, story=STORIES[0])
        self.assertTrue(narrator.started.wait(timeout=1.0))
        mode.render(np.zeros((480, 640, 3), np.uint8), np.zeros((480, 480, 3), np.uint8))
        self.assertFalse(mode.handle_click(600, 20))
        self.assertTrue(mode.active)
        left, top, right, bottom = mode.stop_button
        self.assertTrue(mode.handle_click((left + right) // 2, (top + bottom) // 2))
        self.assertFalse(mode.active)
        rect = draw_home_buttons(np.zeros((480, 640, 3), np.uint8))["story"]
        self.assertTrue(point_in_rect(rect[0], rect[1], rect))
        self.assertFalse(point_in_rect(rect[2], rect[3], rect))
        self.assertFalse(point_in_rect(1, 1, None))

    def test_copy_watcher_sees_a_wave_and_ignores_stillness(self):
        def pose(x):
            still = SimpleNamespace(x=0.5, y=0.5, visibility=1.0, presence=1.0)
            points = [still] * 33
            points[15] = SimpleNamespace(x=x, y=0.3, visibility=1.0, presence=1.0)
            points[16] = SimpleNamespace(x=0.1, y=0.9, visibility=1.0, presence=1.0)
            return points

        watcher = CopyGestureWatcher()
        self.assertEqual({watcher.update(pose(0.6), [], i / 10) for i in range(20)}, {None})
        watcher.reset()
        self.assertIsNone(watcher.update(None, [], 0.0))
        seen = [watcher.update(pose(0.6 if i % 2 else 0.7), [], i / 10) for i in range(1, 12)]
        self.assertIn("wave", seen)

    def test_mimic_waves_during_the_line_and_again_when_inviting(self):
        cues = []
        mode = StoryMode(on_gesture_cue=lambda gesture, index: cues.append((gesture, index)),
                         copy_wait=0.01)
        mode.start(RecordingNarrator(), story=quick(STORIES[1]))
        wait_until_complete(mode)
        self.assertEqual(cues, [("wave", 4), ("wave", 4)])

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
        mode = StoryMode(on_emotion_cue=lambda emotion, index: emotions.append((emotion, index)),
                         copy_wait=0.01)
        mode.start(narrator, story=quick(STORIES[2]))
        wait_until_complete(mode)
        self.assertEqual(emotions[0], ("excited", -1))
        expected = []
        for index, section in enumerate(STORIES[2]["sections"]):
            expected.append((section["emotion"], index))
            if "copy" in section:
                expected.append(("happy", index))
        self.assertEqual(emotions[1:-1], expected)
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
