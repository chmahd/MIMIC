"""Orchestrate speech input, intents, personality events, and speech output."""

import queue
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Dict, Optional

from .intent_detector import IntentDetector, VoiceIntent
from .speech_output import SpeechOutput, create_default_speech_output
from .speech_recognition import (
    SpeechRecognizer,
    clean_transcript,
    create_default_recognizer,
    is_likely_incomplete_transcript,
)


class VoiceStatus(str, Enum):
    DISABLED = "Voice unavailable"
    LISTENING = "Listening..."
    PROCESSING = "Thinking..."
    SPEAKING = "Speaking..."


@dataclass(frozen=True)
class VoiceResponse:
    intent: VoiceIntent
    text: str


@dataclass
class SpeechRequest:
    text: str
    completed: threading.Event = field(default_factory=threading.Event)
    succeeded: bool = False


RESPONSES: Dict[str, str] = {
    "GREETING": "Hello! Nice to see you!",
    "HOW_ARE_YOU": "I'm feeling happy and ready to play!",
    "WAVE_COMMAND": "Hello! I am waving back",
    "CLAP_COMMAND": "Let's celebrate!",
    "THUMBS_UP_COMMAND": "Thank you! Thumbs up!",
    "THANKS": "You're welcome!",
    "WAKE_UP": "I'm awake! What are we doing?",
    "ASK_NAME": "I am MIMIC! I am your friendly toy!",
    "LOVE": "Aww! That makes me so happy!",
    "GOODBYE": "Bye bye! See you soon!",
}

# Gentle replies to speech MIMIC does not understand. The first offers a story,
# so a "yes" soon afterwards starts one.
STORY_OFFER = "Hmm! Do you want a story?"
FALLBACK_RESPONSES = (STORY_OFFER, "I am still learning! Can you wave to me?")
OFFER_DECLINED = "Okay! Maybe later."
# The copy game needs the camera, so a story is told instead.
CAMERA_OFF_PLAY = "My eyes are closed. Let's have a story!"
# A television or adults talking must not keep MIMIC chattering: it stays quiet
# after this many misses in a row until it hears something it knows.
MAX_CONSECUTIVE_FALLBACKS = 2
FALLBACK_COOLDOWN_SECONDS = 8.0
OFFER_ANSWER_SECONDS = 12.0
YES_WORDS = frozenset(("yes", "yeah", "yep", "yay", "ok", "okay", "please"))
NO_WORDS = frozenset(("no", "nope"))

COMBINED_RESPONSES = {
    frozenset(("GREETING", "HOW_ARE_YOU")): (
        "Hello! Nice to see you. I'm feeling happy and ready to play!"
    ),
    frozenset(("GREETING", "THANKS")): (
        "You're welcome! It's always nice talking with you."
    ),
}


def response_display_duration(text: str) -> float:
    """Give short responses four seconds and scale naturally for longer text."""
    return max(4.0, min(10.0, 2.5 + len(text.split()) * 0.35))


class VoiceController:
    """Coordinate recognition and one serialized, recoverable speech worker."""

    def __init__(self, on_intent: Callable[[VoiceIntent], None],
                 recognizer: Optional[SpeechRecognizer] = None,
                 speech_output: Optional[SpeechOutput] = None,
                 detector: Optional[IntentDetector] = None,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.on_intent = on_intent
        self.recognizer = recognizer
        self.speech_output = speech_output
        self.detector = detector or IntentDetector()
        self._clock = clock
        self.status = VoiceStatus.DISABLED
        self.last_message = ""
        self.is_speaking = False
        self.error: Optional[str] = None
        self._message_visible_until = 0.0
        self._fallback_count = 0
        self._last_fallback_at = float("-inf")
        self._offer_expires_at = float("-inf")
        self._state_lock = threading.Lock()
        self._stop = threading.Event()
        self._listening_paused = threading.Event()
        self._speech_queue: queue.Queue[Optional[SpeechRequest]] = queue.Queue()
        self._listener_thread: Optional[threading.Thread] = None
        self._speech_thread: Optional[threading.Thread] = None

    def start(self) -> bool:
        if self._listener_thread and self._listener_thread.is_alive():
            return True
        try:
            self.recognizer = self.recognizer or create_default_recognizer()
            self.speech_output = self.speech_output or create_default_speech_output()
        except Exception as error:  # Voice remains optional to the vision runtime.
            self.error = str(error)
            self.status = VoiceStatus.DISABLED
            return False
        self._stop.clear()
        self._ensure_speech_thread()
        self._listener_thread = threading.Thread(
            target=self._listen_loop, name="mimic-voice-listener", daemon=True
        )
        self._listener_thread.start()
        return True

    def process_text(self, text: str) -> VoiceResponse:
        """Detect intent and publish it to personality; audio is handled separately."""
        matched = self.detector.detect_all(text)
        intent = matched[0] if matched else self.detector.UNKNOWN
        matched_names = frozenset(item.name for item in matched)
        response = COMBINED_RESPONSES.get(
            matched_names, RESPONSES.get(intent.name, "")
        )
        if intent.name != "UNKNOWN":
            self.on_intent(intent)
        return VoiceResponse(intent, response)

    def respond_to_text(self, text: str, wait: bool = False) -> VoiceResponse:
        """Run recognized text through the single response/TTS path."""
        print(f"Transcript received: {text}")
        self.status = VoiceStatus.PROCESSING
        result = self._answer_story_offer(text) or self.process_text(text)
        if result.intent.name == "UNKNOWN":
            result = VoiceResponse(result.intent, self._fallback_text(text))
        else:
            self._fallback_count = 0
        print(f"Intent detected: {result.intent.name}")
        if not result.text:
            self.status = VoiceStatus.LISTENING
            return result
        print(f"Response generated: {result.text}")
        self.speak_response(result.text, wait=wait)
        if result.text == STORY_OFFER:
            self._offer_expires_at = self._clock() + OFFER_ANSWER_SECONDS
        return result

    def _answer_story_offer(self, text: str) -> Optional[VoiceResponse]:
        """Treat a short yes or no as the answer to a recent story offer."""
        if self._clock() > self._offer_expires_at:
            return None
        self._offer_expires_at = float("-inf")
        words = clean_transcript(text).split()
        if not words or len(words) > 3:
            return None
        if NO_WORDS.intersection(words):
            return VoiceResponse(VoiceIntent("OFFER_DECLINED"), OFFER_DECLINED)
        if YES_WORDS.intersection(words):
            intent = VoiceIntent("STORY_REQUEST")
            self.on_intent(intent)
            return VoiceResponse(intent, "")
        return None

    def _fallback_text(self, text: str) -> str:
        """Pick a gentle reply, or nothing for noise and background talk."""
        now = self._clock()
        if (
            len(clean_transcript(text).split()) < 2
            or self._fallback_count >= MAX_CONSECUTIVE_FALLBACKS
            or now - self._last_fallback_at < FALLBACK_COOLDOWN_SECONDS
        ):
            return ""
        reply = FALLBACK_RESPONSES[self._fallback_count % len(FALLBACK_RESPONSES)]
        self._fallback_count += 1
        self._last_fallback_at = now
        return reply

    def speak_response(self, text: str, wait: bool = False) -> None:
        """Queue an interaction response through the same serialized TTS path."""
        print(f"TTS request received: {text}")
        request = SpeechRequest(text)
        try:
            self._ensure_speech_output()
        except Exception as error:
            self.error = str(error)
            self.status = VoiceStatus.LISTENING
            print(f"TTS failed: {error}")
            return
        self._ensure_speech_thread()
        self._speech_queue.put(request)
        if wait:
            request.completed.wait()

    def visible_message(self, now: Optional[float] = None) -> str:
        timestamp = self._clock() if now is None else now
        with self._state_lock:
            if self.is_speaking or timestamp < self._message_visible_until:
                return self.last_message
        return ""

    def stop(self) -> None:
        self._stop.set()
        self.cancel_speech()
        self._speech_queue.put(None)
        if self._speech_thread and self._speech_thread.is_alive():
            self._speech_thread.join(timeout=2.0)

    def pause_listening(self) -> None:
        """Pause new microphone captures while MIMIC is narrating."""
        self._listening_paused.set()

    def resume_listening(self) -> None:
        self._listening_paused.clear()

    def cancel_speech(self) -> None:
        """Discard queued speech and interrupt current output when possible."""
        while True:
            try:
                request = self._speech_queue.get_nowait()
            except queue.Empty:
                break
            if request is not None:
                request.completed.set()
            self._speech_queue.task_done()
        if self.speech_output is not None:
            self.speech_output.stop()

    def _ensure_speech_output(self) -> None:
        if self.speech_output is None:
            self.speech_output = create_default_speech_output()

    def _ensure_speech_thread(self) -> None:
        if self._speech_thread and self._speech_thread.is_alive():
            return
        self._speech_thread = threading.Thread(
            target=self._speech_loop, name="mimic-speech-output", daemon=True
        )
        self._speech_thread.start()

    def _listen_loop(self) -> None:
        assert self.recognizer is not None
        pending_fragment = ""
        pending_at = 0.0
        while not self._stop.is_set():
            try:
                if self._listening_paused.is_set():
                    self._stop.wait(0.05)
                    continue
                self.status = VoiceStatus.LISTENING
                text = self.recognizer.listen()
                if self._stop.is_set() or not text:
                    pending_fragment = ""
                    continue
                now = self._clock()
                if pending_fragment:
                    if now - pending_at <= 1.5:
                        text = f"{pending_fragment} {text}"
                    pending_fragment = ""
                preview = self.detector.detect(text)
                if preview.name == "UNKNOWN" and is_likely_incomplete_transcript(text):
                    pending_fragment = text
                    pending_at = now
                    print(f"Incomplete transcript held: {text}")
                    continue
                if preview.name == "UNKNOWN" and text.strip() in {"and"}:
                    print(f"Short transcript ignored: {text}")
                    continue
                self.respond_to_text(text, wait=True)
            except Exception as error:  # Microphone/STT failure is isolated from the app.
                self.error = str(error)
                self.status = VoiceStatus.DISABLED
                print(f"Voice input failed: {error}")
                return

    def _speech_loop(self) -> None:
        while True:
            request = self._speech_queue.get()
            if request is None:
                self._speech_queue.task_done()
                break
            self._speak_request(request)
            self._speech_queue.task_done()
        if self.speech_output is not None:
            try:
                self.speech_output.close()
            except Exception as error:
                print(f"TTS cleanup failed: {error}")

    def _speak_request(self, request: SpeechRequest) -> None:
        minimum_duration = response_display_duration(request.text)
        started_at = self._clock()
        with self._state_lock:
            self.last_message = request.text
            self._message_visible_until = started_at + minimum_duration
            self.is_speaking = True
            self.status = VoiceStatus.SPEAKING
        print(f"TTS started: {request.text}")
        try:
            assert self.speech_output is not None
            self.speech_output.speak(request.text)
            request.succeeded = True
            print("TTS finished")
        except Exception as error:
            self.error = str(error)
            print(f"TTS failed: {error}")
        finally:
            finished_at = self._clock()
            with self._state_lock:
                self.is_speaking = False
                self._message_visible_until = max(
                    self._message_visible_until, finished_at
                )
                self.status = VoiceStatus.LISTENING
            request.completed.set()
