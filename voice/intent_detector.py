"""Small, deterministic intent detector for Phase 1 voice interaction."""

import re
from dataclasses import dataclass
from typing import Dict, Iterable


@dataclass(frozen=True)
class VoiceIntent:
    """A structured result that can be published to the personality layer."""

    name: str


class IntentDetector:
    """Match normalized speech using explicit phrases, without an LLM."""

    UNKNOWN = VoiceIntent("UNKNOWN")
    _PHRASES: Dict[str, Iterable[str]] = {
        # Wake phrases must be checked before greetings such as "hey mimic".
        "WAKE_UP": ("wake up", "wake up mimic", "mimic wake up", "hey mimic wake up"),
        "STORY_REQUEST": (
            "tell me a story",
            "tell a story",
            "story time",
            "can you tell me a story",
        ),
        "ASK_NAME": ("what's your name", "what is your name", "who are you"),
        "LOVE": ("i love you", "love you", "i like you"),
        "PLAY_REQUEST": ("let's play", "lets play", "play with me", "play a game"),
        "GOODBYE": ("bye", "goodbye", "good night", "see you"),
        "HOW_ARE_YOU": ("how are you", "how are you doing", "how do you feel"),
        "THUMBS_UP_COMMAND": ("thumbs up", "good job"),
        "WAVE_COMMAND": ("wave", "say hi"),
        "CLAP_COMMAND": ("clap", "celebrate"),
        "THANKS": ("thank you", "thanks", "thank you mimic", "thanks mimic"),
        "GREETING": ("hello", "hello mimic", "hey mimic", "hi mimic", "hi"),
    }

    def detect(self, text: str) -> VoiceIntent:
        matches = self.detect_all(text)
        return matches[0] if matches else self.UNKNOWN

    def detect_all(self, text: str):
        """Return every conservative phrase match in existing priority order."""
        normalized = self._normalize(text)
        if not normalized:
            return ()
        padded = f" {normalized} "
        matches = []
        for name, phrases in self._PHRASES.items():
            if any(f" {phrase} " in padded for phrase in phrases):
                matches.append(VoiceIntent(name))
        return tuple(matches)

    @staticmethod
    def _normalize(text: str) -> str:
        normalized = re.sub(r"\s+", " ", re.sub(r"[^a-z0-9']+", " ", text.lower())).strip()
        # Conservative corrections for recurring Whisper substitutions. They
        # only normalize MIMIC's name and one explicit conversational phrase.
        normalized = re.sub(r"\b(?:mimmic|my mimic|my back)\b", "mimic", normalized)
        normalized = re.sub(r"\bhow r u\b", "how are you", normalized)
        return normalized
