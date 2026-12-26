"""Map interaction events to companion-only animations."""

from dataclasses import dataclass
from enum import Enum
from typing import Optional

from .emotion_state import EmotionState


class ReactionKind(str, Enum):
    SMILE = "smile"
    WAVE_BACK = "wave_back"
    BOUNCE = "bounce"
    CELEBRATE = "celebrate"
    WAKE_UP = "wake_up"


@dataclass(frozen=True)
class Reaction:
    kind: ReactionKind
    emotion: EmotionState
    duration: float


_GESTURE_REACTIONS = {
    "wave": Reaction(ReactionKind.WAVE_BACK, EmotionState.HAPPY, 1.6),
    "thumbs_up": Reaction(ReactionKind.BOUNCE, EmotionState.EXCITED, 1.1),
    "clap": Reaction(ReactionKind.CELEBRATE, EmotionState.EXCITED, 1.5),
}

_VOICE_REACTIONS = {
    "GREETING": Reaction(ReactionKind.SMILE, EmotionState.HAPPY, 1.8),
    "HOW_ARE_YOU": Reaction(ReactionKind.SMILE, EmotionState.HAPPY, 1.8),
    "WAVE_COMMAND": Reaction(ReactionKind.WAVE_BACK, EmotionState.HAPPY, 1.6),
    "CLAP_COMMAND": Reaction(ReactionKind.CELEBRATE, EmotionState.EXCITED, 1.5),
    "THUMBS_UP_COMMAND": Reaction(ReactionKind.BOUNCE, EmotionState.EXCITED, 1.1),
    "THANKS": Reaction(ReactionKind.SMILE, EmotionState.HAPPY, 1.8),
    "ASK_NAME": Reaction(ReactionKind.WAVE_BACK, EmotionState.HAPPY, 1.6),
    "LOVE": Reaction(ReactionKind.CELEBRATE, EmotionState.EXCITED, 1.5),
    "PLAY_REQUEST": Reaction(ReactionKind.BOUNCE, EmotionState.EXCITED, 1.1),
    "GOODBYE": Reaction(ReactionKind.WAVE_BACK, EmotionState.HAPPY, 1.6),
    "WAKE_UP": Reaction(ReactionKind.WAKE_UP, EmotionState.HAPPY, 2.2),
}

SLEEPING_CLAP_REACTION = Reaction(
    ReactionKind.WAKE_UP, EmotionState.CURIOUS, 2.2
)


def reaction_for_gesture(gesture_name: str) -> Optional[Reaction]:
    """Return a companion reaction without affecting gesture replay selection."""
    return _GESTURE_REACTIONS.get(gesture_name.lower())


def reaction_for_voice_intent(intent_name: str) -> Optional[Reaction]:
    """Translate voice semantics into companion behavior, not renderer commands."""
    return _VOICE_REACTIONS.get(intent_name.upper())
