"""Non-camera tests for the copy game and for starting it once per visit."""

import sys
import threading
import time
import unittest
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from personality.character_renderer import CharacterRenderer  # noqa: E402
from personality.emotion_engine import EmotionEngine  # noqa: E402
from personality.emotion_state import EmotionState  # noqa: E402
from stories.copy_game import (  # noqa: E402
    GAME_ENDING,
    GAME_INTRODUCTION,
    GAME_PRAISE,
    GAME_REPEAT,
    GAME_ROUNDS,
    CopyGame,
)
from stories.story_mode import COPY_CONTINUE  # noqa: E402
from stories.visit import VisitStarter  # noqa: E402


class Narrator:
    def __init__(self, on_line=None):
        self.spoken = []
        self.paused = False
        self.on_line = on_line or (lambda _text: None)

    def speak_response(self, text, wait=True):
        self.spoken.append(text)
        self.on_line(text)

    def pause_listening(self):
        self.paused = True

    def resume_listening(self):
        self.paused = False

    def cancel_speech(self):
        pass


class CopyGameTests(unittest.TestCase):
    def play(self, game, narrator, **options):
        self.assertTrue(game.start(narrator, **options))
        game._worker.join(timeout=5)
        self.assertFalse(game.active)
        self.assertFalse(narrator.paused)
        return narrator.spoken

    def test_child_who_copies_is_greeted_and_praised(self):
        shown = []
        game = CopyGame(on_gesture_cue=lambda gesture, _i: shown.append(gesture), copy_wait=1)
        spoken = self.play(game, Narrator(lambda _t: game.child_gesture(game.awaiting_gesture)),
                           name="Hira")
        expected = ["Hello Hira!", GAME_INTRODUCTION]
        for (_, prompt), praise in zip(GAME_ROUNDS, GAME_PRAISE):
            expected += [prompt, praise]
        self.assertEqual(spoken, expected + [GAME_ENDING])
        self.assertEqual(shown, ["wave", "clap", "thumbs_up"])

    def test_no_copy_is_repeated_once_and_never_negative(self):
        spoken = self.play(CopyGame(copy_wait=0.01), Narrator())
        self.assertNotIn("Hello", spoken[0])
        self.assertEqual(spoken.count(GAME_REPEAT), 3)
        self.assertEqual(spoken.count(COPY_CONTINUE), 3)
        self.assertFalse(set(spoken) & set(GAME_PRAISE))
        words = " ".join(spoken).lower().replace("!", " ").replace(".", " ").split()
        self.assertFalse({"no", "wrong", "bad", "not", "fail", "failed"} & set(words))

    def test_another_gesture_is_not_praised(self):
        game = CopyGame(copy_wait=0.01)
        other = {"wave": "clap", "clap": "thumbs_up", "thumbs_up": "wave"}
        spoken = self.play(game, Narrator(
            lambda _t: game.child_gesture(other.get(game.awaiting_gesture))))
        self.assertFalse(set(spoken) & set(GAME_PRAISE))

    def test_a_different_gesture_goes_first_each_time(self):
        game = CopyGame(copy_wait=0.01)
        first = [self.play(game, Narrator())[1] for _ in range(3)]
        self.assertEqual(first, [prompt for _, prompt in GAME_ROUNDS])

    def test_stop_ends_the_game_at_once(self):
        asked = threading.Event()
        narrator = Narrator(lambda text: asked.set() if "Wave" in text else None)
        game = CopyGame(copy_wait=30)
        game.start(narrator)
        self.assertTrue(asked.wait(2))
        started = time.monotonic()
        game.stop()
        self.assertLess(time.monotonic() - started, 1.0)
        self.assertFalse(game.active)
        self.assertNotIn(GAME_ENDING, narrator.spoken)

    def test_every_gesture_looks_different(self):
        pictures = []
        for gesture, _ in GAME_ROUNDS:
            engine = EmotionEngine(now=0.0)
            engine.show_gesture(gesture, 1.0)
            self.assertEqual(engine.state is EmotionState.NEUTRAL, False)
            pictures.append(CharacterRenderer().render(
                EmotionState.HAPPY, reaction=engine.active_reaction, progress=0.5))
        for a, b in ((0, 1), (0, 2), (1, 2)):
            self.assertTrue((pictures[a] != pictures[b]).any())


class VisitTests(unittest.TestCase):
    def setUp(self):
        self.visit = VisitStarter()

    def watch(self, face_id, start, end):
        """Return when a game would start while this face is seen at 10 fps."""
        return [t / 10 for t in range(int(start * 10), int(end * 10))
                if self.visit.update(face_id, t / 10)]

    def test_starts_once_per_visit(self):
        starts = self.watch(7, 0, 50)
        self.assertEqual(len(starts), 1)
        self.assertLess(starts[0], 3.0)
        self.assertEqual(self.watch(None, 50, 70), [])
        self.assertEqual(self.watch(7, 70, 90), [])
        self.watch(None, 90, 200)
        self.assertEqual(len(self.watch(7, 200, 210)), 1)

    def test_unknown_people_and_short_glimpses_start_nothing(self):
        self.assertEqual(self.watch(None, 0, 20), [])
        self.assertEqual(self.watch(7, 20, 20.5), [])

    def test_a_long_game_does_not_start_another(self):
        self.watch(7, 0, 5)
        for second in range(5, 200):
            self.visit.hold(second)
        self.assertEqual(self.watch(7, 200, 220), [])

    def test_stop_before_the_game_keeps_it_from_starting(self):
        self.watch(7, 0, 0.5)
        self.visit.skip(0.5)
        self.assertEqual(self.watch(7, 0.5, 20), [])

    def test_second_child_gets_a_game_too(self):
        self.assertEqual(len(self.watch(7, 0, 5)), 1)
        self.assertEqual(len(self.watch(8, 5, 10)), 1)


if __name__ == "__main__":
    unittest.main()
