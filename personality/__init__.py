"""MIMIC's independent emotion and 2D companion layer."""

from .emotion_engine import EmotionEngine, PersonalityEvent
from .emotion_state import EmotionState

__all__ = ["EmotionEngine", "EmotionState", "PersonalityEvent"]
