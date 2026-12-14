"""Unit tests for the independent personality layer."""

import sys
import unittest
from pathlib import Path

import numpy as np

try:
    import cv2
except ImportError:  # State-machine tests can still run without rendering extras.
    cv2 = None

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from personality.emotion_engine import EmotionEngine  # noqa: E402
from personality.emotion_state import EmotionState  # noqa: E402
from personality.reactions import ReactionKind, reaction_for_gesture  # noqa: E402

if cv2 is not None:
    from personality.character_renderer import (  # noqa: E402
        CharacterRenderer,
        compose_display,
        replay_animation_active,
    )


class EmotionEngineTests(unittest.TestCase):
    def test_user_and_gesture_transitions(self):
        engine = EmotionEngine(now=0.0)
        self.assertEqual(engine.state, EmotionState.NEUTRAL)
        engine.set_user_present(True, now=1.0)
        self.assertEqual(engine.state, EmotionState.HAPPY)
        engine.gesture_detected("wave", now=2.0)
        self.assertEqual(engine.state, EmotionState.HAPPY)
        self.assertEqual(engine.active_reaction.kind, ReactionKind.WAVE_BACK)
        engine.gesture_detected("thumbs_up", now=3.0)
        self.assertEqual(engine.state, EmotionState.EXCITED)
        engine.gesture_detected("clap", now=4.0)
        self.assertEqual(engine.active_reaction.kind, ReactionKind.CELEBRATE)

    def test_idle_states_and_unknown_gesture(self):
        engine = EmotionEngine(now=0.0)
        engine.set_user_present(True, now=0.0)
        engine.update(29.9)
        self.assertEqual(engine.state, EmotionState.HAPPY)
        engine.update(30.0)
        self.assertEqual(engine.state, EmotionState.CURIOUS)
        engine.update(45.0)
        self.assertEqual(engine.state, EmotionState.SLEEPY)
        engine.gesture_detected("not_a_gesture", now=46.0)
        self.assertIsNone(engine.active_reaction)
        self.assertEqual(engine.state, EmotionState.SLEEPY)

    def test_gesture_resets_idle_timer(self):
        engine = EmotionEngine(now=0.0)
        engine.set_user_present(True, now=0.0)
        engine.gesture_detected("wave", now=20.0)
        engine.update(49.0)
        self.assertEqual(engine.state, EmotionState.HAPPY)
        engine.update(50.0)
        self.assertEqual(engine.state, EmotionState.CURIOUS)
        engine.update(65.0)
        self.assertEqual(engine.state, EmotionState.SLEEPY)

    def test_voice_wakes_sleepy_mimic_and_resets_idle_timer(self):
        engine = EmotionEngine(now=0.0)
        engine.set_user_present(True, now=0.0)
        engine.update(45.0)
        self.assertEqual(engine.state, EmotionState.SLEEPY)

        engine.voice_intent_received("WAKE_UP", now=46.0)

        self.assertEqual(engine.state, EmotionState.HAPPY)
        self.assertEqual(engine.active_reaction.kind, ReactionKind.WAKE_UP)
        engine.update(75.9)
        self.assertEqual(engine.state, EmotionState.HAPPY)

    def test_clap_behavior_depends_on_sleep_state(self):
        awake = EmotionEngine(now=0.0)
        awake.set_user_present(True, now=0.0)
        self.assertIsNone(awake.gesture_detected("clap", now=1.0))
        self.assertEqual(awake.state, EmotionState.EXCITED)
        self.assertEqual(awake.active_reaction.kind, ReactionKind.CELEBRATE)

        sleeping = EmotionEngine(now=0.0)
        sleeping.set_user_present(True, now=0.0)
        sleeping.update(45.0)
        response = sleeping.gesture_detected("clap", now=46.0)
        self.assertEqual(response, "Oh! You called me?")
        self.assertEqual(sleeping.state, EmotionState.CURIOUS)
        self.assertEqual(sleeping.active_reaction.kind, ReactionKind.WAKE_UP)

    def test_story_emotions_and_wave_reaction_are_supported(self):
        engine = EmotionEngine(now=0.0)
        for index, emotion in enumerate(("excited", "curious", "happy"), start=1):
            engine.story_emotion_changed(emotion, now=float(index))
            self.assertEqual(engine.state, EmotionState(emotion))
        engine.gesture_detected("wave", now=4.0)
        self.assertEqual(engine.active_reaction.kind, ReactionKind.WAVE_BACK)


class ReactionTests(unittest.TestCase):
    def test_reaction_selection(self):
        self.assertEqual(reaction_for_gesture("wave").kind, ReactionKind.WAVE_BACK)
        self.assertEqual(reaction_for_gesture("THUMBS_UP").kind, ReactionKind.BOUNCE)
        self.assertEqual(reaction_for_gesture("clap").kind, ReactionKind.CELEBRATE)
        self.assertIsNone(reaction_for_gesture("unknown"))


@unittest.skipUnless(
    cv2 is not None and all(
        hasattr(cv2, operation) for operation in ("circle", "ellipse", "line", "resize")
    ),
    "OpenCV drawing functions are not installed in this test environment",
)
class RendererTests(unittest.TestCase):
    def test_state_switching_produces_valid_distinct_frames(self):
        renderer = CharacterRenderer()
        frames = [renderer.render(state, width=320, height=360) for state in EmotionState]
        self.assertTrue(all(frame.shape == (360, 320, 3) for frame in frames))
        self.assertTrue(all(frame.dtype == np.uint8 for frame in frames))
        self.assertTrue(all(not np.array_equal(frames[0], frame) for frame in frames[1:]))

    def test_speaking_state_animates_the_mouth(self):
        renderer = CharacterRenderer()
        closed = renderer.render(EmotionState.HAPPY, 320, 360, speaking=True,
                                 speaking_phase=0.0)
        opened = renderer.render(EmotionState.HAPPY, 320, 360, speaking=True,
                                 speaking_phase=0.25)
        self.assertFalse(np.array_equal(closed, opened))

    def test_wake_up_reaction_has_distinct_animation_stages(self):
        renderer = CharacterRenderer()
        engine = EmotionEngine(now=0.0)
        engine.voice_intent_received("WAKE_UP", now=0.0)
        eyes_opening = renderer.render(
            engine.state, 320, 360, engine.active_reaction, 0.1
        )
        stretching = renderer.render(
            engine.state, 320, 360, engine.active_reaction, 0.5
        )
        bouncing = renderer.render(
            engine.state, 320, 360, engine.active_reaction, 0.8
        )
        self.assertFalse(np.array_equal(eyes_opening, stretching))
        self.assertFalse(np.array_equal(stretching, bouncing))

    def test_display_keeps_camera_size_and_adds_companion_panel(self):
        camera = np.zeros((240, 320, 3), dtype=np.uint8)
        character = CharacterRenderer().render(EmotionState.HAPPY, 300, 300)
        replay = np.ones((240, 200, 3), dtype=np.uint8)
        display = compose_display(camera, character, replay)
        self.assertGreater(display.shape[0], 240)
        self.assertEqual(display.shape[1], 320)

    def test_replay_panel_states_keep_the_same_layout(self):
        camera = np.zeros((240, 320, 3), dtype=np.uint8)
        character = CharacterRenderer().render(EmotionState.HAPPY, 300, 300)
        recording = compose_display(
            camera, character, replay_status="preparing", replay_gesture="wave"
        )
        unavailable = compose_display(
            camera, character, replay_status="failed", replay_gesture="clap"
        )
        self.assertEqual(recording.shape, unavailable.shape)
        self.assertFalse(np.array_equal(recording, unavailable))

    def test_replay_visibility_ends_after_recorded_duration(self):
        sequence = np.asarray([[0.0, 0.0], [0.8, 0.0]], dtype=np.float32)
        self.assertTrue(replay_animation_active(sequence, 10.0, 10.9))
        self.assertFalse(replay_animation_active(sequence, 10.0, 11.1))


if __name__ == "__main__":
    unittest.main()
