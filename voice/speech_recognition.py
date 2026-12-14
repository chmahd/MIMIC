"""Offline microphone transcription with utterance-aware audio capture."""

import os
import re
import tempfile
import time
import wave
from abc import ABC, abstractmethod
from collections import deque
from pathlib import Path
from typing import Optional


WHISPER_COMMAND_PROMPT = (
    "Commands for a toy named MIMIC: Hello MIMIC. Wake up MIMIC. "
    "How are you? Tell me a story. Story time. Thank you. Wave. Clap. Thumbs up."
)


class SpeechRecognizer(ABC):
    """Interface implemented by microphone/STT backends."""

    @abstractmethod
    def listen(self) -> str:
        """Capture one complete utterance and return normalized lowercase text."""


class FasterWhisperRecognizer(SpeechRecognizer):
    """Capture speech until a natural pause, then transcribe it locally."""

    def __init__(self, model: Optional[str] = None, sample_rate: int = 16_000,
                 block_duration: float = 0.03, end_silence: float = 0.55,
                 start_timeout: float = 6.0, max_utterance: float = 6.0,
                 minimum_speech: float = 0.24,
                 max_stream_restarts: int = 3) -> None:
        try:
            import sounddevice as sd
            from faster_whisper import WhisperModel
        except ImportError as error:
            raise RuntimeError(
                "Voice input needs the optional faster-whisper and sounddevice packages"
            ) from error
        self._sd = sd
        self.sample_rate = sample_rate
        self.block_duration = block_duration
        self.end_silence = end_silence
        self.start_timeout = start_timeout
        self.max_utterance = max_utterance
        self.minimum_speech = minimum_speech
        self.max_stream_restarts = max_stream_restarts
        self._block_size = max(1, int(sample_rate * block_duration))
        self._noise_floor = 120.0
        model_name = model or os.environ.get("MIMIC_WHISPER_MODEL", "tiny.en")
        self._model = WhisperModel(model_name, device="cpu", compute_type="int8")

    def listen(self) -> str:
        print("Listening started")
        restart_count = 0
        while True:
            try:
                audio = self._capture_utterance(resumed=restart_count > 0)
                break
            except Exception as error:
                if not is_portaudio_stream_error(error):
                    raise
                restart_count += 1
                print("Audio stream lost")
                if restart_count > self.max_stream_restarts:
                    raise
                print("Reinitializing microphone")
        if not audio:
            return ""
        print("Transcribing audio")
        transcript = self._transcribe(audio)
        print(f"Transcript received: {transcript}")
        return transcript

    def _capture_utterance(self, resumed: bool = False) -> bytes:
        import numpy as np

        pre_roll = deque(maxlen=max(1, int(0.18 / self.block_duration)))
        chunks = []
        speech_started = False
        voiced_blocks = 0
        speech_blocks = 0
        silent_blocks = 0
        required_voiced = max(2, int(0.06 / self.block_duration))
        required_speech = max(1, int(self.minimum_speech / self.block_duration))
        end_silence_blocks = max(1, int(self.end_silence / self.block_duration))
        maximum_blocks = max(1, int(self.max_utterance / self.block_duration))
        started_waiting = time.monotonic()

        with self._sd.InputStream(
            samplerate=self.sample_rate,
            channels=1,
            dtype="int16",
            blocksize=self._block_size,
        ) as stream:
            if resumed:
                print("Listening resumed")
            while True:
                block, overflowed = stream.read(self._block_size)
                if overflowed:
                    print("Voice input warning: microphone buffer overflow")
                samples = np.asarray(block, dtype=np.float32).reshape(-1)
                rms = float(np.sqrt(np.mean(samples * samples))) if samples.size else 0.0
                threshold = max(260.0, self._noise_floor * 2.8)
                voiced = rms >= threshold
                block_bytes = block.copy().tobytes()

                if not speech_started:
                    pre_roll.append(block_bytes)
                    if voiced:
                        voiced_blocks += 1
                    else:
                        voiced_blocks = 0
                        self._noise_floor = self._noise_floor * 0.92 + rms * 0.08
                    if voiced_blocks >= required_voiced:
                        speech_started = True
                        chunks.extend(pre_roll)
                        speech_blocks = voiced_blocks
                        print("Speech detected")
                    elif time.monotonic() - started_waiting >= self.start_timeout:
                        return b""
                    continue

                chunks.append(block_bytes)
                if voiced:
                    speech_blocks += 1
                    silent_blocks = 0
                else:
                    silent_blocks += 1

                if len(chunks) >= maximum_blocks:
                    print("Speech ended")
                    break
                if silent_blocks >= end_silence_blocks and speech_blocks >= required_speech:
                    print("Speech ended")
                    break

        return b"".join(chunks)

    def _transcribe(self, audio: bytes) -> str:
        temporary_path = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temporary:
                temporary_path = Path(temporary.name)
            with wave.open(str(temporary_path), "wb") as output:
                output.setnchannels(1)
                output.setsampwidth(2)
                output.setframerate(self.sample_rate)
                output.writeframes(audio)
            segments, _ = self._model.transcribe(
                str(temporary_path),
                language="en",
                vad_filter=True,
                vad_parameters={
                    "min_silence_duration_ms": 350,
                    "speech_pad_ms": 180,
                },
                initial_prompt=WHISPER_COMMAND_PROMPT,
                condition_on_previous_text=False,
                beam_size=3,
            )
            transcript = " ".join(segment.text.strip() for segment in segments)
            return clean_transcript(transcript)
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)


def create_default_recognizer() -> SpeechRecognizer:
    """Create the current local backend behind the stable recognizer interface."""
    return FasterWhisperRecognizer()


def clean_transcript(text: str) -> str:
    """Return predictable lowercase words for downstream intent matching."""
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9']+", " ", text.lower())).strip()


def is_likely_incomplete_transcript(text: str) -> bool:
    """Identify narrow command fragments worth joining to the next chunk."""
    words = clean_transcript(text).split()
    if not words or len(words) > 2:
        return False
    fragments = {
        "how", "how are", "are you", "you", "thank", "wake", "hello",
        "hello mimic", "wake mimic",
    }
    return " ".join(words) in fragments


def is_portaudio_stream_error(error: Exception) -> bool:
    """Recognize recoverable sounddevice/PortAudio stream-loss failures."""
    message = str(error).lower()
    return (
        "portaudio" in message
        or "paerrorcode" in message
        or "stream is stopped" in message
        or "stream is closed" in message
    )
