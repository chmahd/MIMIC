"""Tests for gentle replies and recorded human lines (no audio hardware)."""

import sys
import tempfile
import unittest
import wave
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from voice.line_catalogue import all_lines  # noqa: E402
from voice.recorded_speech import RecordedSpeechOutput, clip_name  # noqa: E402
from voice.speech_output import SpeechOutput  # noqa: E402
from voice.voice_controller import (  # noqa: E402
    FALLBACK_RESPONSES,
    OFFER_DECLINED,
    STORY_OFFER,
    VoiceController,
)


class Backup(SpeechOutput):
    def __init__(self):
        self.spoken = []

    def speak(self, text):
        self.spoken.append(text)


class ReplyTests(unittest.TestCase):
    def setUp(self):
        self.now = 100.0
        self.intents = []
        self.backup = Backup()
        self.voice = VoiceController(
            on_intent=lambda intent: self.intents.append(intent.name),
            speech_output=self.backup, clock=lambda: self.now,
        )
        self.addCleanup(self.voice.stop)

    def say(self, text):
        return self.voice.respond_to_text(text, wait=True).text

    def test_new_phrases_get_answers(self):
        for text, intent in (
            ("What's your name?", "ASK_NAME"), ("I love you", "LOVE"),
            ("bye bye", "GOODBYE"),
        ):
            self.assertTrue(self.say(text), text)
            self.assertEqual(self.intents[-1], intent)

    def test_lets_play_starts_the_game_instead_of_a_reply(self):
        self.assertEqual(self.say("let's play"), "")
        self.assertEqual(self.intents, ["PLAY_REQUEST"])

    def test_yes_after_offer_starts_story(self):
        self.assertEqual(self.say("the blue elephant sneezed"), STORY_OFFER)
        self.now += 3
        self.assertEqual(self.say("Yes!"), "")
        self.assertEqual(self.intents, ["STORY_REQUEST"])

    def test_no_after_offer_is_respected(self):
        self.say("the blue elephant sneezed")
        self.assertEqual(self.say("no"), OFFER_DECLINED)
        self.assertEqual(self.intents, [])

    def test_yes_without_or_long_after_an_offer_does_nothing(self):
        self.assertEqual(self.say("yes"), "")
        self.say("the blue elephant sneezed")
        self.now += 60
        self.say("yes")
        self.assertEqual(self.intents, [])

    def test_background_talk_cannot_keep_mimic_chattering(self):
        replies = []
        for _ in range(20):
            replies.append(self.say("and now the evening news"))
            self.now += 30
        self.assertEqual([r for r in replies if r], list(FALLBACK_RESPONSES))
        self.say("hello")
        self.assertEqual(self.say("and now the evening news"), STORY_OFFER)

    def test_single_unknown_word_is_ignored_as_noise(self):
        self.assertEqual(self.say("mmm"), "")


class RecordedSpeechTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.backup = Backup()
        self.written = []
        test = self

        class Stream:
            def __init__(self, **options):
                test.options = options

            def __enter__(self):
                return self

            def __exit__(self, *_):
                return False

            def write(self, block):
                test.written.append(block)
                test.on_write()

        self.on_write = lambda: None
        self.output = RecordedSpeechOutput(self.backup, self.folder, Stream)

    def record(self, text, frames=5000, width=2):
        with wave.open(str(self.folder / clip_name(text)), "wb") as clip:
            clip.setnchannels(1)
            clip.setsampwidth(width)
            clip.setframerate(44100)
            clip.writeframes(b"\0" * frames * width)

    def test_recording_is_played_instead_of_computer_voice(self):
        self.record("Great job!")
        self.output.speak("Great job!")
        self.assertEqual(sum(map(len, self.written)), 10000)
        self.assertEqual(self.options["samplerate"], 44100)
        self.assertEqual(self.backup.spoken, [])

    def test_missing_or_bad_recording_uses_computer_voice(self):
        self.output.speak("Hello!")
        self.record("Bad clip", width=1)
        self.output.speak("Bad clip")
        self.assertEqual(self.backup.spoken, ["Hello!", "Bad clip"])

    def test_stop_interrupts_a_recording(self):
        self.record("Great job!", frames=100_000)
        self.on_write = self.output.stop
        self.output.speak("Great job!")
        self.assertEqual(len(self.written), 1)
        self.assertEqual(self.backup.spoken, [])

    def test_every_line_has_its_own_clip_name(self):
        texts = {text for _group, text in all_lines()}
        self.assertEqual(len({clip_name(text) for text in texts}), len(texts))


if __name__ == "__main__":
    unittest.main()
