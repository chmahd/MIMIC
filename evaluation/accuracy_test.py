"""Measure how well MIMIC sees gestures and faces, and how fast it runs.

    python evaluation/accuracy_test.py gestures A1      # person A1 follows the screen
    python evaluation/accuracy_test.py faces Faris      # Faris sits in front (enrolled)
    python evaluation/accuracy_test.py faces unknown    # someone who is not enrolled
    python evaluation/accuracy_test.py speed            # time per camera picture
    python evaluation/accuracy_test.py report           # tables from all saved trials

Use a code such as A1 (adult) or C1 (child) for a person, never a full name.
Test children only with written parent consent and the approval your university needs.
No picture or video is saved: each trial is one line in ``results.csv``.
"""

from __future__ import annotations

import argparse
import csv
import random
import re
import statistics
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import cv2

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

RESULTS_PATH = Path(__file__).resolve().parent / "results.csv"
FIELDS = ("time", "test", "person", "group", "expected", "seen", "seconds")
# "nothing" trials show how often MIMIC sees a gesture that nobody made.
GESTURES = ("wave", "clap", "thumbs_up", "nothing")
INSTRUCTIONS = {
    "wave": "WAVE", "clap": "CLAP", "thumbs_up": "THUMBS UP", "nothing": "SIT STILL",
}
GROUP_NAMES = {"adult": "adults", "child": "children"}
GET_READY_SECONDS = 2.0
TRIAL_SECONDS = 8.0  # The same wait as in the copy game.
WINDOW = "MIMIC accuracy test"


def group_of(person: str) -> str:
    """A1 is an adult and C1 a child; anything else is refused."""
    if not re.fullmatch(r"[AC]\d{1,3}", person):
        raise ValueError("Use a code: A1, A2... for adults, C1, C2... for children.")
    return "adult" if person[0] == "A" else "child"


def save_trial(path: Path, **values) -> None:
    is_new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, FIELDS)
        if is_new:
            writer.writeheader()
        writer.writerow({"time": datetime.now().isoformat(timespec="seconds"), **values})


def load_trials(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def report(trials: list[dict]) -> str:
    """Markdown tables with counts, adults and children kept apart."""
    if not trials:
        return "No trials are saved yet."
    lines = []
    for test in ("gestures", "faces"):
        for group in ("adult", "child"):
            rows = [t for t in trials if t["test"] == test and t["group"] == group]
            if not rows:
                continue
            people = len({t["person"] for t in rows})
            lines += ["", f"### {test.title()}, {GROUP_NAMES[group]}: {len(rows)} trials, {people} people", "",
                      "| Shown | Trials | Right | Accuracy | Seen instead | Typical time |",
                      "|---|---|---|---|---|---|"]
            by_expected = defaultdict(list)
            for row in rows:
                key = row["expected"]
                if test == "faces" and key != "unknown":
                    key = "enrolled person"
                by_expected[key].append(row)
            for expected, group_rows in by_expected.items():
                right = [r for r in group_rows if r["seen"] == r["expected"]]
                wrong = defaultdict(int)
                for row in group_rows:
                    if row["seen"] != row["expected"]:
                        seen = row["seen"]
                        if test == "faces" and seen != "unknown" and seen != "no face":
                            seen = "wrong name"
                        wrong[seen] += 1
                times = [float(r["seconds"]) for r in right if r["seconds"]]
                lines.append(
                    f"| {expected.replace('_', ' ')} | {len(group_rows)} | {len(right)} "
                    f"| {100 * len(right) / len(group_rows):.0f}% "
                    f"| {', '.join(f'{k} ({v})' for k, v in wrong.items()).replace('_', ' ') or '-'} "
                    f"| {f'{statistics.median(times):.1f} s' if times else '-'} |"
                )
    return "\n".join(lines).strip()


class Camera:
    """The default webcam plus a simple picture with one instruction."""

    def __enter__(self):
        from tracking.pose_tracking import open_default_camera
        self._camera = open_default_camera()
        if not self._camera.isOpened():
            raise RuntimeError("Could not open the webcam.")
        return self

    def __exit__(self, *_details):
        self._camera.release()
        cv2.destroyAllWindows()

    def read(self):
        success, frame = self._camera.read()
        if not success:
            raise RuntimeError("Could not read from the webcam.")
        return frame

    @staticmethod
    def show(frame, text: str, detail: str, color=(255, 255, 255)) -> None:
        view = frame.copy()
        cv2.rectangle(view, (0, 0), (view.shape[1], 95), (28, 18, 35), -1)
        cv2.putText(view, text, (16, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.3, color, 3, cv2.LINE_AA)
        cv2.putText(view, detail, (16, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (246, 244, 249), 1, cv2.LINE_AA)
        cv2.imshow(WINDOW, view)
        if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
            raise KeyboardInterrupt


class Eyes:
    """The same landmark models and copy check that the game uses."""

    def __enter__(self):
        import mediapipe
        from gestures.thumbs_up import create_hand_landmarker
        from stories.copy_check import CopyGestureWatcher
        from tracking.pose_tracking import create_pose_landmarker
        self._mediapipe = mediapipe
        self._pose = create_pose_landmarker().__enter__()
        self._hand = create_hand_landmarker().__enter__()
        self.watcher = CopyGestureWatcher()
        self._started = time.monotonic()
        self._last = -1
        return self

    def __exit__(self, *details):
        self._pose.__exit__(*details)
        self._hand.__exit__(*details)

    def gesture(self, frame) -> str | None:
        from gestures.thumbs_up import hands_from_result
        now = time.monotonic()
        image = self._mediapipe.Image(
            image_format=self._mediapipe.ImageFormat.SRGB,
            data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
        )
        self._last = max(self._last + 1, int((now - self._started) * 1000))
        pose = self._pose.detect_for_video(image, self._last)
        hands = self._hand.detect_for_video(image, self._last)
        return self.watcher.update(
            pose.pose_landmarks[0] if pose.pose_landmarks else None,
            hands_from_result(hands), now,
        )


def test_gestures(person: str, rounds: int) -> None:
    group = group_of(person)
    order = [gesture for gesture in GESTURES for _ in range(rounds)]
    random.shuffle(order)
    with Camera() as camera, Eyes() as eyes:
        for number, expected in enumerate(order, 1):
            detail = f"{number} of {len(order)}   Q stops"
            until = time.monotonic() + GET_READY_SECONDS
            while time.monotonic() < until:
                camera.show(camera.read(), "Hands down...", detail)
            eyes.watcher.reset()
            started = time.monotonic()
            seen = None
            while seen is None and time.monotonic() - started < TRIAL_SECONDS:
                frame = camera.read()
                seen = eyes.gesture(frame)
                camera.show(frame, INSTRUCTIONS[expected], detail, (90, 230, 90))
            save_trial(
                RESULTS_PATH, test="gestures", person=person, group=group, expected=expected,
                seen=seen or "nothing",
                seconds=f"{time.monotonic() - started:.2f}" if seen else "",
            )
            print(f"{number}/{len(order)} shown: {expected}, seen: {seen or 'nothing'}")


def test_faces(who: str, group: str, trials: int) -> None:
    from database.database_manager import get_face_by_name, initialize_database
    from face.face_encoding import create_face_encoding, detect_faces, load_face_models
    from face.recognize_face import find_best_face_match, load_registered_face_records
    initialize_database()
    expected = "unknown"
    if who.lower() != "unknown":
        row = get_face_by_name(who)
        if row is None:
            raise ValueError(f"{who} is not enrolled. Add the face in the parent screen first.")
        expected = row["name"]
    known = load_registered_face_records()
    detector, recognizer = load_face_models()
    with Camera() as camera:
        for number in range(1, trials + 1):
            until = time.monotonic() + GET_READY_SECONDS
            while time.monotonic() < until:
                camera.show(camera.read(), "Move a little, then look here",
                            f"{number} of {trials}   Q stops")
            started = time.monotonic()
            frame = camera.read()
            faces = detect_faces(frame, detector)
            seen = "no face"
            if len(faces) == 1:
                encoding = create_face_encoding(frame, faces[0], recognizer)
                face_id, name, _score = find_best_face_match(encoding, known, recognizer)
                seen = name if face_id is not None else "unknown"
            save_trial(RESULTS_PATH, test="faces", person=who, group=group, expected=expected,
                       seen=seen, seconds=f"{time.monotonic() - started:.2f}")
            print(f"{number}/{trials} expected: {expected}, seen: {seen}")


def test_speed(pictures: int) -> None:
    from face.face_encoding import create_face_encoding, detect_faces, load_face_models
    detector, recognizer = load_face_models()
    durations = []
    with Camera() as camera, Eyes() as eyes:
        for number in range(pictures + 10):
            frame = camera.read()
            started = time.perf_counter()
            faces = detect_faces(frame, detector)
            if len(faces):
                create_face_encoding(frame, faces[0], recognizer)
            eyes.gesture(frame)
            if number >= 10:  # The first pictures include start-up time.
                durations.append((time.perf_counter() - started) * 1000)
            camera.show(frame, "Speed test", f"{number} of {pictures + 10}")
    typical = statistics.median(durations)
    slow = sorted(durations)[int(len(durations) * 0.95)]
    print(f"Typical: {typical:.0f} ms per picture ({1000 / typical:.1f} pictures a second). "
          f"Slowest 5%: {slow:.0f} ms or more. Pictures measured: {len(durations)}.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("test", choices=("gestures", "faces", "speed", "report"))
    parser.add_argument("person", nargs="?", default="")
    parser.add_argument("--rounds", type=int, default=5, help="trials of each gesture")
    parser.add_argument("--trials", type=int, default=20, help="trials for faces")
    parser.add_argument("--child", action="store_true", help="the face belongs to a child")
    options = parser.parse_args()
    try:
        if options.test == "gestures":
            test_gestures(options.person.upper(), options.rounds)
        elif options.test == "faces":
            if not options.person:
                raise ValueError("Say who is in front: an enrolled name, or unknown.")
            test_faces(options.person, "child" if options.child else "adult", options.trials)
        elif options.test == "speed":
            test_speed(200)
            return 0
        print("\n" + report(load_trials(RESULTS_PATH)))
    except KeyboardInterrupt:
        print("Stopped. Finished trials are saved.")
    except (ValueError, RuntimeError, OSError, cv2.error) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
