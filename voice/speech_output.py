"""Replaceable local text-to-speech output."""

import threading
import time
from abc import ABC, abstractmethod

# Words per minute. Slower than the pyttsx3 default so ages 2-4 can follow.
DEFAULT_SPEECH_RATE = 135


class SpeechOutput(ABC):
    @abstractmethod
    def speak(self, text: str) -> None:
        """Speak text synchronously, returning when playback is complete."""

    def close(self) -> None:
        """Release backend resources when needed."""

    def stop(self) -> None:
        """Stop current playback when the backend supports interruption."""


class Pyttsx3SpeechOutput(SpeechOutput):
    """Local system voice with a fresh, queue-thread-owned playback engine."""

    MINIMUM_PLAUSIBLE_PLAYBACK_SECONDS = 0.12

    def __init__(self, rate: int = DEFAULT_SPEECH_RATE,
                 clock=time.monotonic) -> None:
        try:
            import pyttsx3  # noqa: F401 - validate the optional backend early
        except ImportError as error:
            raise RuntimeError("Voice output needs the optional pyttsx3 package") from error
        self._rate = rate
        self._engine = None
        self._owner_thread = None
        self._clock = clock

    def _ensure_engine(self):
        current_thread = threading.get_ident()
        if self._engine is not None:
            if self._owner_thread != current_thread:
                raise RuntimeError("pyttsx3 engine must be used by its owning speech thread")
            return self._engine
        import pyttsx3

        self._engine = pyttsx3.init()
        self._engine.setProperty("rate", self._rate)
        self._select_friendly_voice(self._engine)
        self._owner_thread = current_thread
        print("TTS engine created")
        return self._engine

    @staticmethod
    def _select_friendly_voice(engine) -> None:
        """Prefer an available clear English voice and safely keep the default."""
        try:
            voices = engine.getProperty("voices") or []
            preferred = ("zira", "hazel", "susan", "female")
            for voice in voices:
                description = " ".join(
                    str(value).lower() for value in (
                        getattr(voice, "name", ""),
                        getattr(voice, "id", ""),
                        getattr(voice, "gender", ""),
                    )
                )
                if any(label in description for label in preferred):
                    engine.setProperty("voice", voice.id)
                    return
        except Exception:
            pass

    def speak(self, text: str) -> None:
        last_error = None
        for attempt in range(2):
            engine = self._ensure_engine()
            started_at = self._clock()
            try:
                print("TTS speaking started")
                engine.say(text)
                engine.runAndWait()
                elapsed = self._clock() - started_at
                print("TTS speaking ended")
                if (
                    elapsed < self.MINIMUM_PLAUSIBLE_PLAYBACK_SECONDS
                    and attempt == 0
                ):
                    print("TTS retry attempted")
                    continue
                return
            except Exception as error:
                last_error = error
                if attempt == 0:
                    print("TTS retry attempted")
                    continue
                raise
            finally:
                # runAndWait can report completion while the Windows driver is
                # left in a stale loop state. Always release it so the next
                # queued utterance starts from a known-good engine.
                self._reset_engine()
        if last_error is not None:
            raise last_error

    def _reset_engine(self) -> None:
        engine = self._engine
        self._engine = None
        self._owner_thread = None
        if engine is not None:
            try:
                engine.stop()
            except Exception:
                pass
            print("TTS engine reset")

    def close(self) -> None:
        self._reset_engine()

    def stop(self) -> None:
        engine = self._engine
        if engine is not None:
            try:
                engine.stop()
            except Exception:
                pass


def create_default_speech_output() -> SpeechOutput:
    from .recorded_speech import RecordedSpeechOutput

    return RecordedSpeechOutput(Pyttsx3SpeechOutput())
