"""Tests for parent controls. They use a temporary database, never mimic.db."""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from database import database_manager as db  # noqa: E402
from safety.parent_screen import ParentScreen  # noqa: E402
from safety.parent_settings import (  # noqa: E402
    LOCKOUT_SECONDS,
    MAX_WRONG_PINS,
    ParentSettings,
    PlayTimer,
)
from stories.story_mode import STORIES, StoryMode  # noqa: E402


class ParentSafetyTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "test.db"
        patcher = patch.object(db, "DATABASE_PATH", self.path)
        patcher.start()
        self.addCleanup(patcher.stop)
        db.initialize_database()
        self.now = 1000.0
        self.day = "2026-12-27"
        self.settings = ParentSettings(clock=lambda: self.now)
        self.timer = self.new_timer()
        self.screen = ParentScreen(self.settings, self.timer)

    def new_timer(self):
        return PlayTimer(self.settings, clock=lambda: self.now, today=lambda: self.day)

    def type_pin(self, pin):
        for digit in pin:
            self.screen.handle_key(ord(digit))

    def press(self, rect_index):
        self.screen.render()
        left, top, right, bottom = self.screen._buttons[rect_index][0]
        self.screen.handle_click((left + right) // 2, (top + bottom) // 2)

    def test_first_use_asks_for_a_pin_twice(self):
        self.screen.open()
        self.assertEqual(self.screen.page, "new_pin")
        self.type_pin("1234")
        self.type_pin("9999")
        self.assertFalse(self.settings.has_pin)
        self.type_pin("1234")
        self.type_pin("1234")
        self.assertEqual(self.screen.page, "home")
        self.assertTrue(ParentSettings().check_pin("1234"))

    def test_pin_is_not_stored_as_plain_text(self):
        self.settings.set_pin("4821")
        self.assertNotEqual(db.get_setting("parent_pin"), "4821")
        self.assertEqual(len(db.get_setting("parent_pin").split(":")[1]), 64)
        for bad in ("12", "12345", "abcd", "١٢٣٤"):
            with self.assertRaises(ValueError):
                self.settings.set_pin(bad)

    def test_wrong_pin_opens_nothing_and_many_tries_lock(self):
        self.settings.set_pin("1234")
        self.screen.open()
        for _ in range(MAX_WRONG_PINS):
            self.type_pin("0000")
            self.assertEqual(self.screen.page, "unlock")
        self.assertGreater(self.settings.seconds_locked(), 0)
        self.type_pin("1234")
        self.assertEqual(self.screen.page, "unlock")
        self.now += LOCKOUT_SECONDS + 1
        self.type_pin("1234")
        self.assertEqual(self.screen.page, "home")

    def test_closing_locks_the_screen_again(self):
        self.settings.set_pin("1234")
        self.screen.open()
        self.type_pin("1234")
        self.screen.close()
        self.screen.open()
        self.assertEqual(self.screen.page, "unlock")

    def test_camera_choice_survives_restart(self):
        self.assertTrue(self.settings.camera_enabled)
        self.settings.set_camera_enabled(False)
        self.assertFalse(ParentSettings().camera_enabled)

    def test_daily_limit_steps_and_bounds(self):
        self.assertIsNone(self.settings.daily_limit_minutes)
        self.settings.change_daily_limit(1)
        self.assertEqual(self.settings.daily_limit_minutes, 5)
        self.settings.change_daily_limit(-1)
        self.assertIsNone(self.settings.daily_limit_minutes)
        self.settings.change_daily_limit(500)
        self.assertEqual(ParentSettings().daily_limit_minutes, 120)

    def play(self, seconds, playing=True):
        self.timer.tick(playing)
        for _ in range(int(seconds * 2)):
            self.now += 0.5
            self.timer.tick(playing)

    def test_play_time_ends_and_starts_fresh_next_day(self):
        self.settings.change_daily_limit(1)
        self.play(299)
        self.assertFalse(self.timer.is_over)
        self.play(1)
        self.assertTrue(self.timer.is_over)
        self.timer.save()
        self.assertTrue(self.new_timer().is_over)  # Restarting is no way around it.
        self.day = "2026-12-28"
        self.timer.tick(True)
        self.assertFalse(self.timer.is_over)
        self.assertFalse(self.new_timer().is_over)

    def test_time_counts_only_while_playing(self):
        self.play(60, playing=False)
        self.assertEqual(self.timer.seconds_used, 0)
        self.now += 3600  # The laptop slept.
        self.timer.tick(True)
        self.assertLessEqual(self.timer.seconds_used, 1)

    def test_delete_removes_one_child_completely(self):
        secret = b"HIRA-FACE-NUMBERS" * 8
        motion = b"HIRA-MOVEMENT" * 8
        hira = db.add_face("Hira", secret)
        ali = db.add_face("Ali", b"ali")
        db.add_gesture(hira, "wave", motion)
        db.add_gesture(ali, "wave", b"ali-wave")
        self.assertIn(secret, self.path.read_bytes())
        self.settings.set_pin("1234")
        self.screen.open()
        self.type_pin("1234")
        self.screen._go("children")
        self.press(1)  # Newest first: Ali, then Hira.
        self.assertEqual(self.screen.page, "confirm")
        self.press(0)  # Cancel.
        self.assertEqual(len(db.get_all_faces()), 2)
        self.press(1)
        self.press(1)  # Delete.
        self.assertTrue(self.screen.faces_changed)
        self.assertEqual([row["name"] for row in db.get_all_faces()], ["Ali"])
        self.assertEqual(db.get_gestures_for_face(hira), [])
        self.assertEqual(len(db.get_gestures_for_face(ali)), 1)
        contents = self.path.read_bytes()
        self.assertNotIn(secret, contents)
        self.assertNotIn(motion, contents)

    def test_every_page_draws_including_long_or_urdu_names(self):
        for name in ("Hira", "حرا", "A very long name that does not fit at all", "D", "E"):
            db.add_face(name, b"x")
        for page in ("unlock", "new_pin", "home", "children"):
            self.screen._go(page)
            self.assertEqual(self.screen.render().shape, (660, 640, 3))
        self.screen._next_list_page()
        self.press(0)
        self.assertEqual(self.screen.render().shape, (660, 640, 3))

    def enter_child(self, name, age_button):
        self.settings.set_pin("1234")
        self.screen._encode_face = lambda frame, face: b"numbers"
        self.screen.open()
        self.type_pin("1234")
        self.screen._start_child()
        for letter in name:
            self.screen.handle_key(ord(letter))
        self.screen.handle_key(13)
        self.press(age_button)
        self.assertTrue(self.screen.wants_camera)

    def test_parent_adds_a_child_with_exactly_one_face(self):
        frame = np.zeros((480, 640, 3), np.uint8)
        face = np.array([100, 100, 80, 80] + [0] * 11, np.float32)
        self.enter_child("hira", 1)
        self.press(0)  # Nothing to save before the camera is ready.
        for faces in ([], [face, face]):
            self.screen.show_camera(frame, faces)
            self.press(0)
            self.assertEqual(db.get_all_faces(), [])
            self.assertTrue(self.screen._message)
        self.screen.show_camera(frame, [face])
        self.press(0)
        (child,) = db.get_all_faces()
        self.assertEqual((child["name"], child["age"], child["image_path"]), ("Hira", 3, None))
        self.assertTrue(self.screen.faces_changed)
        self.assertFalse(self.screen.wants_camera)

    def test_same_name_is_replaced_only_when_asked(self):
        old = db.add_face("Hira", b"old", age=2)
        self.settings.set_pin("1234")
        self.screen.open()
        self.type_pin("1234")
        self.screen._start_child()
        self.screen._typed = "hira"
        self.screen._name_done()
        self.assertEqual(self.screen.page, "child_replace")
        self.press(2)  # Cancel.
        self.assertEqual(db.get_all_faces()[0]["encoding"], b"old")
        self.assertEqual(db.get_all_faces()[0]["id"], old)

    def test_adding_a_child_needs_the_camera_switched_on(self):
        self.settings.set_camera_enabled(False)
        self.settings.set_pin("1234")
        self.screen.open()
        self.type_pin("1234")
        self.screen._start_child()
        self.assertEqual(self.screen.page, "home")
        self.assertFalse(self.screen.wants_camera)

    def test_older_database_gains_the_age_column(self):
        with db.get_connection() as connection:
            connection.execute("DROP TABLE gestures")
            connection.execute("DROP TABLE faces")
            connection.execute(
                "CREATE TABLE faces (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL,"
                " encoding BLOB, image_path TEXT, created_at TEXT NOT NULL)")
            connection.execute("INSERT INTO faces (name, created_at) VALUES ('Ali', 'x')")
        db.initialize_database()
        self.assertEqual([(r["name"], r["age"]) for r in db.get_all_faces()], [("Ali", None)])

    def test_story_does_not_ask_for_a_copy_when_camera_is_off(self):
        spoken = []

        class Narrator:
            def speak_response(self, text, wait=True):
                spoken.append(text)

            pause_listening = resume_listening = cancel_speech = lambda self: None

        mode = StoryMode(can_see=lambda: False)
        story = {**STORIES[0], "sections": [
            {k: v for k, v in s.items() if k != "pause"} for s in STORIES[0]["sections"]
        ]}
        mode.start(Narrator(), story=story)
        mode._worker.join(timeout=2)
        self.assertNotIn("Can you wave too?", spoken)
        self.assertEqual(spoken[-1], "The end! I hope you liked my story!")


if __name__ == "__main__":
    unittest.main()
