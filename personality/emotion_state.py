"""Emotion state definitions for the MIMIC companion."""

from enum import Enum


class EmotionState(str, Enum):
    """Small, explicit set of expressions supported by the renderer."""

    NEUTRAL = "neutral"
    HAPPY = "happy"
    EXCITED = "excited"
    SLEEPY = "sleepy"
    CURIOUS = "curious"
