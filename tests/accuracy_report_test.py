"""Tests for the accuracy records and report; no camera is used."""

import sys
import tempfile
import unittest
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from evaluation.accuracy_test import group_of, load_trials, report, save_trial  # noqa: E402


class AccuracyReportTests(unittest.TestCase):
    def test_counts_are_right_and_groups_stay_apart(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "results.csv"
            for person, group, expected, seen, seconds in (
                ("A1", "adult", "wave", "wave", "1.0"),
                ("A1", "adult", "wave", "wave", "3.0"),
                ("A2", "adult", "wave", "nothing", ""),
                ("A2", "adult", "wave", "clap", "2.0"),
                ("C1", "child", "wave", "wave", "2.5"),
            ):
                save_trial(path, test="gestures", person=person, group=group,
                           expected=expected, seen=seen, seconds=seconds)
            text = report(load_trials(path))
        self.assertIn("Gestures, adults: 4 trials, 2 people", text)
        self.assertIn("| wave | 4 | 2 | 50% | nothing (1), clap (1) | 2.0 s |", text)
        self.assertIn("Gestures, children: 1 trials", text)

    def test_report_hides_face_names(self):
        text = report([
            {"test": "faces", "person": "Faris", "group": "adult", "expected": "Faris",
             "seen": seen, "seconds": "0.1"} for seen in ("Faris", "Basil", "unknown")
        ])
        self.assertIn("| enrolled person | 3 | 1 | 33% | wrong name (1), unknown (1)", text)
        self.assertNotIn("Faris", text)

    def test_only_codes_are_accepted(self):
        self.assertEqual((group_of("A1"), group_of("C12")), ("adult", "child"))
        for bad in ("Hira", "", "B1"):
            with self.assertRaises(ValueError):
                group_of(bad)


if __name__ == "__main__":
    unittest.main()
