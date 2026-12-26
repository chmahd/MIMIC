"""Play human recordings for MIMIC's fixed lines, with synthetic speech as backup."""

import re
import threading
import wave
from pathlib import Path

from .speech_output import SpeechOutput


CLIPS_DIRECTORY = Path(__file__).resolve().parent / "clips"


def clip_name(text: str) -> str:
    """File name for a line. It follows the words, so an edited line needs a new clip."""
    words = re.sub(r"[^a-z0-9 ]+", "", text.lower().replace("-", " ")).split()
    return "_".join(words)[:80] + ".wav"


class RecordedSpeechOutput(SpeechOutput):
    """Use a 16-bit WAV clip when one exists; otherwise speak with the backup."""

    BLOCK_FRAMES = 1024

    def __init__(self, fallback: SpeechOutput,
                 directory: Path = CLIPS_DIRECTORY, stream_factory=None) -> None:
        self._fallback = fallback
        self._directory = directory
        self._stream_factory = stream_factory
        self._interrupt = threading.Event()

    def speak(self, text: str) -> None:
        self._interrupt.clear()
        path = self._directory / clip_name(text)
        if path.is_file():
            try:
                self._play(path)
                return
            except Exception as error:  # A bad clip must never leave MIMIC silent.
                print(f"Recording could not be played ({path.name}): {error}")
        if not self._interrupt.is_set():
            self._fallback.speak(text)

    def _play(self, path: Path) -> None:
        with wave.open(str(path), "rb") as clip:
            if clip.getsampwidth() != 2:
                raise ValueError("clip must be a 16-bit WAV file")
            factory = self._stream_factory
            if factory is None:
                import sounddevice
                factory = sounddevice.RawOutputStream
            with factory(samplerate=clip.getframerate(),
                         channels=clip.getnchannels(), dtype="int16") as stream:
                while not self._interrupt.is_set():
                    block = clip.readframes(self.BLOCK_FRAMES)
                    if not block:
                        break
                    stream.write(block)

    def stop(self) -> None:
        self._interrupt.set()
        self._fallback.stop()

    def close(self) -> None:
        self._fallback.close()
