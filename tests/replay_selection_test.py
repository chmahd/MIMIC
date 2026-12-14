"""Tests for wave/thumbs-up replay selection and face-linked storage."""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from app.replay_selection import (  # noqa: E402
    ReplaySelection,
    activate_saved_replay,
    request_replay,
)
from database import database_manager  # noqa: E402


class FakeRenderer:
    def __init__(self, sequence=None):
        self.sequence = sequence
        self.clear_count = 0

    def clear(self):
        self.sequence = None
        self.clear_count += 1


class ReplaySelectionTests(unittest.TestCase):
    def test_switching_wave_to_thumbs_up_clears_both_renderers(self):
        selection = ReplaySelection()
        selection.request("wave")
        selection.activate_saved("wave")
        arm = FakeRenderer("wave")
        hand = FakeRenderer()
        request_replay(selection, "thumbs_up", arm, hand)
        self.assertEqual(selection.status, "preparing")
        self.assertEqual(selection.desired_gesture, "thumbs_up")
        self.assertIsNone(arm.sequence)
        self.assertIsNone(hand.sequence)

    def test_switching_thumbs_up_to_wave_selects_arm_renderer(self):
        selection = ReplaySelection()
        arm = FakeRenderer()
        hand = FakeRenderer("thumbs")
        selection.request("thumbs_up")
        selection.activate_saved("thumbs_up")
        request_replay(selection, "wave", arm, hand)
        self.assertTrue(activate_saved_replay(selection, "wave", arm, hand))
        self.assertEqual(selection.active_gesture, "wave")
        self.assertFalse(selection.uses_hand_renderer)

    def test_thumbs_up_uses_hand_renderer(self):
        selection = ReplaySelection()
        selection.request("thumbs_up")
        selection.activate_saved("thumbs_up")
        self.assertTrue(selection.uses_hand_renderer)
        self.assertTrue(selection.allows_rendering("THUMBS_UP"))
        self.assertFalse(selection.allows_rendering("wave"))

    def test_clap_uses_two_arm_renderer(self):
        selection = ReplaySelection()
        selection.request("clap")
        selection.activate_saved("clap")
        self.assertFalse(selection.uses_hand_renderer)
        self.assertTrue(selection.allows_rendering("CLAP"))
        self.assertFalse(selection.allows_rendering("wave"))

    def test_older_save_cannot_replace_newer_request(self):
        selection = ReplaySelection()
        selection.request("wave")
        selection.request("thumbs_up")
        self.assertFalse(selection.activate_saved("wave"))
        self.assertTrue(selection.activate_saved("thumbs_up"))

    def test_failed_save_has_no_active_replay(self):
        selection = ReplaySelection()
        selection.request("thumbs_up")
        self.assertTrue(selection.fail("thumbs_up"))
        self.assertEqual(selection.status, "failed")
        self.assertIsNone(selection.active_gesture)

    def test_same_face_stores_wave_thumbs_up_and_clap_separately(self):
        with tempfile.TemporaryDirectory() as temporary:
            database_path = Path(temporary) / "mimic-test.db"
            with patch.object(database_manager, "DATABASE_PATH", database_path):
                database_manager.initialize_database()
                face_id = database_manager.add_face("Replay Test")
                database_manager.add_gesture(face_id, "wave", b"wave-data")
                database_manager.add_gesture(
                    face_id, "thumbs_up", b"thumbs-data"
                )
                database_manager.add_gesture(face_id, "clap", b"clap-data")
                wave = database_manager.get_gesture_for_face(face_id, "WAVE")
                thumbs = database_manager.get_gesture_for_face(
                    face_id, "thumbs_up"
                )
                clap = database_manager.get_gesture_for_face(face_id, "clap")
                rows = database_manager.get_gestures_for_face(face_id)
        self.assertEqual(wave["gesture_data"], b"wave-data")
        self.assertEqual(thumbs["gesture_data"], b"thumbs-data")
        self.assertEqual(clap["gesture_data"], b"clap-data")
        self.assertEqual(
            {row["gesture_name"] for row in rows},
            {"wave", "thumbs_up", "clap"},
        )


if __name__ == "__main__":
    unittest.main()
