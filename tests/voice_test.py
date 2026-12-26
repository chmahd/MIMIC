"""Hardware-free tests for the Phase 1 voice pipeline."""

import sys
import threading
import time
import types
import unittest
from types import SimpleNamespace
from collections import deque
from pathlib import Path
from unittest.mock import patch

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from voice.intent_detector import IntentDetector  # noqa: E402
from voice.speech_recognition import (  # noqa: E402
    FasterWhisperRecognizer,
    clean_transcript,
    is_likely_incomplete_transcript,
    is_portaudio_stream_error,
)
from voice.speech_output import Pyttsx3SpeechOutput, SpeechOutput  # noqa: E402
from voice.voice_controller import (  # noqa: E402
    RESPONSES,
    VoiceController,
    VoiceStatus,
    response_display_duration,
)


class RecordingSpeechOutput(SpeechOutput):
    def __init__(self, failures=0, block=False):
        self.spoken = []
        self.failures = failures
        self.block = block
        self.started = threading.Event()
        self.release = threading.Event()
        self.closed = False

    def speak(self, text):
        self.spoken.append(text)
        self.started.set()
        if self.block:
            self.release.wait(timeout=2.0)
        if self.failures:
            self.failures -= 1
            raise RuntimeError("simulated TTS failure")

    def close(self):
        self.closed = True


class SequenceRecognizer:
    def __init__(self, transcripts):
        self.transcripts = deque(transcripts)

    def listen(self):
        if self.transcripts:
            return self.transcripts.popleft()
        time.sleep(0.01)
        return ""


class IntentDetectorTests(unittest.TestCase):
    def setUp(self):
        self.detector = IntentDetector()

    def test_greeting_recognition(self):
        for phrase in (
            "hello mimic", "hello mimmic", "hello my mimic", "hello my back",
            "hey mimic", "hey mimmic", "hi mimic", "hi",
        ):
            with self.subTest(phrase=phrase):
                self.assertEqual(self.detector.detect(phrase).name, "GREETING")

    def test_how_are_you_variations(self):
        for phrase in ("how are you", "how r u", "how are you doing", "how do you feel"):
            with self.subTest(phrase=phrase):
                self.assertEqual(self.detector.detect(phrase).name, "HOW_ARE_YOU")

    def test_wake_command_variations(self):
        for phrase in ("wake up mimic", "wake up", "hey mimic wake up", "mimic wake up"):
            with self.subTest(phrase=phrase):
                self.assertEqual(self.detector.detect(phrase).name, "WAKE_UP")

    def test_story_request_variations(self):
        for phrase in (
            "tell me a story", "tell a story", "story time",
            "can you tell me a story",
        ):
            with self.subTest(phrase=phrase):
                self.assertEqual(self.detector.detect(phrase).name, "STORY_REQUEST")

    def test_unrelated_speech_does_not_request_a_story(self):
        for phrase in ("what is the weather", "read the sign", "banana time"):
            with self.subTest(phrase=phrase):
                self.assertNotEqual(self.detector.detect(phrase).name, "STORY_REQUEST")

    def test_transcript_is_clean_lowercase_text(self):
        self.assertEqual(clean_transcript("  Hello, MIMIC!  "), "hello mimic")

    def test_wave_command_recognition(self):
        self.assertEqual(self.detector.detect("please wave").name, "WAVE_COMMAND")
        self.assertEqual(self.detector.detect("say hi").name, "WAVE_COMMAND")

    def test_thanks_recognition(self):
        for phrase in ("thank you", "thanks", "thank you mimic", "thanks mimic"):
            with self.subTest(phrase=phrase):
                self.assertEqual(self.detector.detect(phrase).name, "THANKS")

    def test_unknown_speech(self):
        self.assertEqual(self.detector.detect("what is the weather").name, "UNKNOWN")
        self.assertEqual(self.detector.detect("").name, "UNKNOWN")

    def test_only_likely_incomplete_command_fragments_are_held(self):
        for fragment in ("how", "how are", "you", "thank", "wake"):
            self.assertTrue(is_likely_incomplete_transcript(fragment))
        for complete_or_unrelated in ("how are you", "banana", "tell me a story"):
            self.assertFalse(is_likely_incomplete_transcript(complete_or_unrelated))


class SpeechCaptureTests(unittest.TestCase):
    def test_portaudio_stream_failure_is_detected(self):
        self.assertTrue(
            is_portaudio_stream_error(
                RuntimeError("Stream is stopped [PaErrorCode -9983]")
            )
        )
        self.assertFalse(is_portaudio_stream_error(RuntimeError("model failed")))

    def test_transcription_uses_in_memory_samples_not_a_file(self):
        import numpy as np

        received = []

        class Model:
            def transcribe(self, audio, **_options):
                received.append(audio)
                return [SimpleNamespace(text=" Tell me a story! ")], None

        recognizer = FasterWhisperRecognizer.__new__(FasterWhisperRecognizer)
        recognizer._model = Model()
        audio = np.array([0, 16384, -32768], dtype=np.int16).tobytes()
        self.assertEqual(recognizer._transcribe(audio), "tell me a story")
        self.assertEqual(received[0].dtype, np.float32)
        self.assertEqual(received[0].tolist(), [0.0, 0.5, -1.0])

    def test_microphone_stream_restarts_and_supports_later_conversation(self):
        recognizer = FasterWhisperRecognizer.__new__(FasterWhisperRecognizer)
        recognizer.max_stream_restarts = 3
        capture_calls = []
        transcripts = deque(("hello mimic", "thank you"))

        def capture(resumed=False):
            capture_calls.append(resumed)
            if len(capture_calls) == 1:
                raise RuntimeError("Stream is stopped [PaErrorCode -9983]")
            return b"valid audio"

        recognizer._capture_utterance = capture
        recognizer._transcribe = lambda _audio: transcripts.popleft()

        with patch("builtins.print") as debug_log:
            self.assertEqual(recognizer.listen(), "hello mimic")
            self.assertEqual(recognizer.listen(), "thank you")

        messages = [call.args[0] for call in debug_log.call_args_list]
        self.assertIn("Audio stream lost", messages)
        self.assertIn("Reinitializing microphone", messages)
        self.assertTrue(capture_calls[1])
        self.assertFalse(capture_calls[2])

    def test_capture_handles_leading_silence_speaking_pause_and_trailing_silence(self):
        import numpy as np

        blocks = (
            [np.zeros((480, 1), dtype=np.int16) for _ in range(4)]
            + [np.full((480, 1), 1800, dtype=np.int16) for _ in range(5)]
            + [np.zeros((480, 1), dtype=np.int16) for _ in range(10)]
            + [np.full((480, 1), 1800, dtype=np.int16) for _ in range(5)]
            + [np.zeros((480, 1), dtype=np.int16) for _ in range(20)]
        )

        class FakeStream:
            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def read(self, _size):
                return blocks.pop(0), False

        recognizer = FasterWhisperRecognizer.__new__(FasterWhisperRecognizer)
        recognizer._sd = types.SimpleNamespace(InputStream=lambda **_kwargs: FakeStream())
        recognizer.sample_rate = 16_000
        recognizer.block_duration = 0.03
        recognizer.end_silence = 0.55
        recognizer.start_timeout = 2.0
        recognizer.max_utterance = 6.0
        recognizer.minimum_speech = 0.24
        recognizer._block_size = 480
        recognizer._noise_floor = 120.0

        captured = recognizer._capture_utterance()

        self.assertTrue(captured)
        self.assertGreaterEqual(len(blocks), 1)


class VoiceIntentCallbackTests(unittest.TestCase):
    def test_unknown_does_not_publish_event(self):
        received = []
        controller = VoiceController(on_intent=received.append)
        response = controller.process_text("tell me a long story")
        self.assertEqual(response.intent.name, "UNKNOWN")
        self.assertEqual(response.text, "")
        self.assertEqual(received, [])

    def test_story_request_is_published_to_the_app(self):
        received = []
        controller = VoiceController(on_intent=received.append)
        response = controller.process_text("tell me a story")
        self.assertEqual(response.intent.name, "STORY_REQUEST")
        self.assertEqual([intent.name for intent in received], ["STORY_REQUEST"])


class VoiceResponsePipelineTests(unittest.TestCase):
    def test_combined_greeting_and_question_response(self):
        received = []
        controller = VoiceController(received.append)
        result = controller.process_text("hello mimic how are you")
        self.assertEqual(result.intent.name, "HOW_ARE_YOU")
        self.assertEqual(
            result.text,
            "Hello! Nice to see you. I'm feeling happy and ready to play!",
        )
        self.assertEqual(received[0].name, "HOW_ARE_YOU")

    def test_combined_greeting_and_thanks_response(self):
        controller = VoiceController(lambda _intent: None)
        result = controller.process_text("hello mimic thank you")
        self.assertEqual(result.intent.name, "THANKS")
        self.assertEqual(
            result.text, "You're welcome! It's always nice talking with you."
        )

    def test_existing_single_command_responses_are_unchanged(self):
        controller = VoiceController(lambda _intent: None)
        for phrase, intent_name in (
            ("hello mimic", "GREETING"),
            ("how are you", "HOW_ARE_YOU"),
            ("thank you", "THANKS"),
            ("wake up", "WAKE_UP"),
        ):
            with self.subTest(phrase=phrase):
                result = controller.process_text(phrase)
                self.assertEqual(result.intent.name, intent_name)
                self.assertEqual(result.text, RESPONSES[intent_name])

    def test_incomplete_phrase_is_joined_before_intent_processing(self):
        output = RecordingSpeechOutput()
        recognizer = SequenceRecognizer(("how are", "you"))
        controller = VoiceController(
            lambda _intent: None, recognizer=recognizer, speech_output=output
        )
        try:
            self.assertTrue(controller.start())
            deadline = time.monotonic() + 1.0
            while not output.spoken and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertEqual(output.spoken, [RESPONSES["HOW_ARE_YOU"]])
        finally:
            controller.stop()

    def test_short_unknown_fragments_do_not_reach_tts(self):
        output = RecordingSpeechOutput()
        recognizer = SequenceRecognizer(("and", "how", ""))
        controller = VoiceController(
            lambda _intent: None, recognizer=recognizer, speech_output=output
        )
        try:
            self.assertTrue(controller.start())
            time.sleep(0.05)
            self.assertEqual(output.spoken, [])
        finally:
            controller.stop()

    def test_speech_queue_preserves_request_order(self):
        output = RecordingSpeechOutput()
        controller = VoiceController(lambda _intent: None, speech_output=output)
        try:
            controller.respond_to_text("hello", wait=False)
            controller.respond_to_text("thanks", wait=False)
            controller.respond_to_text("wake up", wait=False)
            controller._speech_queue.join()
            self.assertEqual(
                output.spoken,
                [RESPONSES["GREETING"], RESPONSES["THANKS"], RESPONSES["WAKE_UP"]],
            )
        finally:
            controller.stop()

    def test_multiple_consecutive_responses_use_one_speech_worker(self):
        output = RecordingSpeechOutput()
        controller = VoiceController(lambda _intent: None, speech_output=output)
        try:
            controller.respond_to_text("hello mimic", wait=True)
            controller.respond_to_text("how are you", wait=True)
            self.assertEqual(
                output.spoken,
                [RESPONSES["GREETING"], RESPONSES["HOW_ARE_YOU"]],
            )
            self.assertEqual(controller.status, VoiceStatus.LISTENING)
        finally:
            controller.stop()

    def test_five_consecutive_responses_are_all_spoken(self):
        output = RecordingSpeechOutput()
        controller = VoiceController(lambda _intent: None, speech_output=output)
        phrases = ("hello", "how are you", "thanks", "wave", "clap")
        try:
            for phrase in phrases:
                controller.respond_to_text(phrase, wait=True)
            self.assertEqual(len(output.spoken), 5)
            self.assertEqual(
                output.spoken,
                [
                    RESPONSES["GREETING"], RESPONSES["HOW_ARE_YOU"],
                    RESPONSES["THANKS"], RESPONSES["WAVE_COMMAND"],
                    RESPONSES["CLAP_COMMAND"],
                ],
            )
        finally:
            controller.stop()

    def test_speech_continues_after_wake_command(self):
        output = RecordingSpeechOutput()
        controller = VoiceController(lambda _intent: None, speech_output=output)
        try:
            controller.respond_to_text("wake up", wait=True)
            controller.respond_to_text("thanks", wait=True)
            self.assertEqual(
                output.spoken, [RESPONSES["WAKE_UP"], RESPONSES["THANKS"]]
            )
        finally:
            controller.stop()

    def test_every_supported_intent_reaches_visible_text_and_tts(self):
        output = RecordingSpeechOutput()
        controller = VoiceController(lambda _intent: None, speech_output=output)
        phrases = (
            "hello mimic",
            "how are you",
            "wave",
            "clap",
            "thumbs up",
            "thanks",
            "wake up",
            "what's your name",
            "i love you",
            "let's play",
            "bye bye",
        )
        try:
            for phrase in phrases:
                response = controller.respond_to_text(phrase, wait=True)
                self.assertEqual(controller.visible_message(), response.text)
            self.assertEqual(output.spoken, list(RESPONSES.values()))
        finally:
            controller.stop()

    def test_tts_failure_does_not_stop_later_requests(self):
        output = RecordingSpeechOutput(failures=1)
        controller = VoiceController(lambda _intent: None, speech_output=output)
        try:
            controller.respond_to_text("hello", wait=True)
            self.assertIn("simulated TTS failure", controller.error)
            controller.respond_to_text("thanks", wait=True)
            self.assertEqual(
                output.spoken, [RESPONSES["GREETING"], RESPONSES["THANKS"]]
            )
            self.assertEqual(controller.status, VoiceStatus.LISTENING)
        finally:
            controller.stop()

    def test_pyttsx3_engine_retries_failure_and_resets_between_speech(self):
        engines = []

        class FakeEngine:
            def __init__(self, should_fail):
                self.should_fail = should_fail

            def setProperty(self, _name, _value):
                pass

            def say(self, _text):
                pass

            def runAndWait(self):
                if self.should_fail:
                    raise RuntimeError("broken engine")

            def stop(self):
                pass

        def initialize_engine():
            engine = FakeEngine(should_fail=not engines)
            engines.append(engine)
            return engine

        fake_pyttsx3 = types.SimpleNamespace(init=initialize_engine)
        clock_values = iter((0.0, 1.0, 2.0, 3.0, 4.0))
        with patch.dict(sys.modules, {"pyttsx3": fake_pyttsx3}):
            output = Pyttsx3SpeechOutput(clock=lambda: next(clock_values))
            output.speak("first")
            output.speak("second")
            output.close()
        self.assertEqual(len(engines), 3)

    def test_pyttsx3_retries_suspiciously_fast_playback_once(self):
        engines = []

        class FastEngine:
            def setProperty(self, _name, _value):
                pass

            def say(self, _text):
                pass

            def runAndWait(self):
                pass

            def stop(self):
                pass

        def initialize_engine():
            engine = FastEngine()
            engines.append(engine)
            return engine

        clock_values = iter((0.0, 0.01, 1.0, 2.0))
        with patch.dict(
            sys.modules, {"pyttsx3": types.SimpleNamespace(init=initialize_engine)}
        ):
            output = Pyttsx3SpeechOutput(clock=lambda: next(clock_values))
            output.speak("hello mimic")
        self.assertEqual(len(engines), 2)

    def test_response_duration_scales_and_expires_after_minimum(self):
        now = [10.0]
        output = RecordingSpeechOutput()
        controller = VoiceController(
            lambda _intent: None, speech_output=output, clock=lambda: now[0]
        )
        try:
            controller.respond_to_text("hello", wait=True)
            self.assertGreaterEqual(response_display_duration("short"), 4.0)
            self.assertGreater(
                response_display_duration("this is a deliberately longer response with many words"),
                response_display_duration("short"),
            )
            greeting_duration = response_display_duration(RESPONSES["GREETING"])
            self.assertTrue(controller.visible_message(now=10.0 + greeting_duration - 0.1))
            self.assertEqual(
                controller.visible_message(now=10.0 + greeting_duration + 0.1), ""
            )
        finally:
            controller.stop()

    def test_speaking_state_tracks_actual_playback(self):
        output = RecordingSpeechOutput(block=True)
        controller = VoiceController(lambda _intent: None, speech_output=output)
        caller = threading.Thread(
            target=lambda: controller.respond_to_text("hello", wait=True)
        )
        try:
            caller.start()
            self.assertTrue(output.started.wait(timeout=1.0))
            self.assertTrue(controller.is_speaking)
            self.assertEqual(controller.status, VoiceStatus.SPEAKING)
            self.assertEqual(controller.visible_message(), RESPONSES["GREETING"])
            output.release.set()
            caller.join(timeout=1.0)
            self.assertFalse(controller.is_speaking)
            self.assertEqual(controller.status, VoiceStatus.LISTENING)
            self.assertTrue(controller.visible_message())
        finally:
            output.release.set()
            controller.stop()


if __name__ == "__main__":
    unittest.main()
