"""Make natural voice clips for MIMIC's fixed lines, once, on a developer's computer.

MIMIC only plays the finished WAV files, so the toy itself needs neither this
tool nor the internet. The voice is Kokoro (Apache 2.0), an artificial voice.

    pip install kokoro-onnx
    python voice/make_clips.py kokoro-v1.0.onnx voices-v1.0.bin

Both model files are on the kokoro-onnx GitHub page under "model-files-v1.0".
Pitch changes need ffmpeg built with rubberband. Existing clips are kept unless
``--replace`` is given, so a human recording is never overwritten by accident.
"""

import argparse
import re
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from stories.story_mode import STORIES  # noqa: E402
from voice.line_catalogue import all_lines  # noqa: E402
from voice.recorded_speech import CLIPS_DIRECTORY, clip_name  # noqa: E402

DEFAULT_VOICE = "af_bella"
SENTENCE_GAP_SECONDS = 0.28
# Mood -> speaking speed and pitch change in semitones.
MOODS = {
    "excited": (0.88, 2.4),
    "happy": (0.82, 1.6),
    "curious": (0.80, 1.2),
    "sad": (0.74, 0.2),
    "sleepy": (0.72, 0.4),
}
# The written word is right on screen but the voice would read it wrongly.
# Repeated words and lists are said one by one, so a small child can follow them.
RESPELLINGS = {
    "Basil": "Baasil",
    "Wisam": "Wissaam",
    "Aww": "Aw",
    "Hop, hop, hop!": "Hop! Hop! Hop!",
    "Beep, beep!": "Beep! Beep!",
    "Rain, rain, rain.": "Rain. Rain. Rain.",
    "Red, yellow, green, blue!": "Red! Yellow! Green! Blue!",
}


def sentence_mood(sentence: str, default: str) -> str:
    """Choose how to say one sentence from its words and punctuation."""
    lowered = sentence.lower()
    if re.search(r"\b(oh no|lost|scared)\b", lowered):
        return "sad"
    if re.search(r"\b(good night|maybe later)\b", lowered):
        return "sleepy"
    if sentence.endswith("?"):
        return "curious"
    if sentence.endswith("!"):
        return "excited"
    return default


def trim(samples: np.ndarray, rate: int) -> np.ndarray:
    """Cut silence from both ends, leaving a short natural edge."""
    loud = np.flatnonzero(np.abs(samples) > 0.003)
    if not len(loud):
        raise ValueError("The voice produced silence.")
    edge = int(rate * 0.06)  # Keeps soft sounds such as the "h" in "hop".
    return samples[max(0, loud[0] - edge):loud[-1] + edge]


def shift_pitch(samples: np.ndarray, rate: int, semitones: float) -> np.ndarray:
    result = subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-f", "f32le", "-ar", str(rate), "-ac", "1",
         "-i", "-", "-af", f"rubberband=pitch={2 ** (semitones / 12):.5f}:pitchq=quality",
         "-f", "f32le", "-"],
        input=samples.astype("<f4").tobytes(), stdout=subprocess.PIPE, check=True,
    )
    return np.frombuffer(result.stdout, "<f4")


def make_line(engine, text: str, mood: str, voice: str) -> tuple[np.ndarray, int]:
    pieces = []
    rate = 24000
    for written, spoken in RESPELLINGS.items():
        text = text.replace(written, spoken)
    for sentence in re.findall(r"[^.!?]+[.!?]*", text):
        sentence = sentence.strip()
        speed, semitones = MOODS[sentence_mood(sentence, mood)]
        samples, rate = engine.create(sentence, voice=voice, speed=speed, lang="en-us")
        pieces += [trim(shift_pitch(samples, rate, semitones), rate),
                   np.zeros(int(rate * SENTENCE_GAP_SECONDS), np.float32)]
    line = np.concatenate(pieces[:-1])
    # Same loudness for every line, and never clipped.
    line = line * (0.11 / np.sqrt(np.mean(line ** 2)))
    return line * min(1.0, 0.95 / np.abs(line).max()), rate


def save_wav(path: Path, samples: np.ndarray, rate: int) -> None:
    with wave.open(str(path), "wb") as clip:
        clip.setnchannels(1)
        clip.setsampwidth(2)
        clip.setframerate(rate)
        clip.writeframes((samples * 32767).astype("<i2").tobytes())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model")
    parser.add_argument("voices")
    parser.add_argument("--voice", default=DEFAULT_VOICE)
    parser.add_argument("--output", type=Path, default=CLIPS_DIRECTORY)
    parser.add_argument("--replace", action="store_true")
    parser.add_argument("--say", action="append", default=[],
                        help="also make this extra line, such as a greeting by name")
    options = parser.parse_args()

    from kokoro_onnx import Kokoro
    engine = Kokoro(options.model, options.voices)
    moods = {s["text"]: s["emotion"] for story in STORIES for s in story["sections"]}
    options.output.mkdir(parents=True, exist_ok=True)
    for text in [line for _, line in all_lines()] + options.say:
        path = options.output / clip_name(text)
        if path.exists() and not options.replace:
            print(f"kept  {path.name}")
            continue
        save_wav(path, *make_line(engine, text, moods.get(text, "happy"), options.voice))
        print(f"made  {path.name}")


if __name__ == "__main__":
    main()
