"""Event-driven personality state machine, independent of vision code."""

import time
from enum import Enum
from typing import Callable, Dict, List, Optional

from .emotion_state import EmotionState
from .reactions import (
    SLEEPING_CLAP_REACTION,
    Reaction,
    demonstration_for_gesture,
    reaction_for_gesture,
    reaction_for_voice_intent,
)


class PersonalityEvent(str, Enum):
    USER_DETECTED = "user_detected"
    USER_LOST = "user_lost"
    GESTURE_DETECTED = "gesture_detected"
    VOICE_INTENT = "voice_intent"
    STORY_EMOTION = "story_emotion"


EventCallback = Callable[[PersonalityEvent, Optional[str], float], None]


class EmotionEngine:
    """Own emotion state and expose a small callback/event interface."""

    CURIOUS_AFTER = 30.0
    SLEEPY_AFTER = 45.0

    def __init__(self, now: Optional[float] = None) -> None:
        timestamp = time.monotonic() if now is None else now
        self.state = EmotionState.NEUTRAL
        self.active_reaction: Optional[Reaction] = None
        self.reaction_started_at = timestamp
        self.last_interaction_at = timestamp
        self.user_present = False
        self._callbacks: Dict[PersonalityEvent, List[EventCallback]] = {
            event: [] for event in PersonalityEvent
        }
        self.subscribe(PersonalityEvent.USER_DETECTED, self._on_user_detected)
        self.subscribe(PersonalityEvent.USER_LOST, self._on_user_lost)
        self.subscribe(PersonalityEvent.GESTURE_DETECTED, self._on_gesture)
        self.subscribe(PersonalityEvent.VOICE_INTENT, self._on_voice_intent)
        self.subscribe(PersonalityEvent.STORY_EMOTION, self._on_story_emotion)

    def subscribe(self, event: PersonalityEvent, callback: EventCallback) -> None:
        self._callbacks[event].append(callback)

    def emit(
        self, event: PersonalityEvent, value: Optional[str] = None,
        now: Optional[float] = None,
    ) -> None:
        timestamp = time.monotonic() if now is None else now
        for callback in tuple(self._callbacks[event]):
            callback(event, value, timestamp)

    def set_user_present(self, present: bool, now: Optional[float] = None) -> None:
        """Emit presence events only on an edge, not on every camera frame."""
        if present == self.user_present:
            return
        self.user_present = present
        event = PersonalityEvent.USER_DETECTED if present else PersonalityEvent.USER_LOST
        self.emit(event, now=now)

    def gesture_detected(self, gesture_name: str,
                         now: Optional[float] = None) -> Optional[str]:
        was_sleeping = self.state == EmotionState.SLEEPY
        self.emit(PersonalityEvent.GESTURE_DETECTED, gesture_name, now)
        if was_sleeping and gesture_name.lower() == "clap":
            return "Oh! You called me?"
        return None

    def show_gesture(self, gesture_name: str, now: Optional[float] = None) -> None:
        """Demonstrate a gesture so a child can copy it."""
        self._react(demonstration_for_gesture(gesture_name),
                    time.monotonic() if now is None else now)

    def voice_intent_received(self, intent_name: str,
                              now: Optional[float] = None) -> None:
        self.emit(PersonalityEvent.VOICE_INTENT, intent_name, now)

    def story_emotion_changed(self, emotion_name: str,
                              now: Optional[float] = None) -> None:
        """Apply one explicit author-provided story emotion."""
        self.emit(PersonalityEvent.STORY_EMOTION, emotion_name, now)

    def update(self, now: Optional[float] = None) -> EmotionState:
        timestamp = time.monotonic() if now is None else now
        if self.active_reaction is not None:
            if timestamp - self.reaction_started_at < self.active_reaction.duration:
                return self.state
            self.active_reaction = None

        idle_for = timestamp - self.last_interaction_at
        if idle_for >= self.SLEEPY_AFTER:
            self.state = EmotionState.SLEEPY
        elif self.user_present and idle_for >= self.CURIOUS_AFTER:
            self.state = EmotionState.CURIOUS
        elif not self.user_present:
            self.state = EmotionState.NEUTRAL
        return self.state

    def reaction_progress(self, now: Optional[float] = None) -> float:
        if self.active_reaction is None:
            return 0.0
        timestamp = time.monotonic() if now is None else now
        return min(max((timestamp - self.reaction_started_at) / self.active_reaction.duration, 0.0), 1.0)

    def _on_user_detected(self, _event, _value, now: float) -> None:
        self.state = EmotionState.HAPPY
        self.last_interaction_at = now

    def _on_user_lost(self, _event, _value, now: float) -> None:
        self.active_reaction = None
        self.state = EmotionState.NEUTRAL
        self.last_interaction_at = now

    def _on_gesture(self, _event, gesture_name: Optional[str], now: float) -> None:
        normalized = (gesture_name or "").lower()
        if self.state == EmotionState.SLEEPY and normalized == "clap":
            reaction = SLEEPING_CLAP_REACTION
        else:
            reaction = reaction_for_gesture(normalized)
        self._react(reaction, now)

    def _on_voice_intent(self, _event, intent_name: Optional[str], now: float) -> None:
        self._react(reaction_for_voice_intent(intent_name or ""), now)

    def _react(self, reaction: Optional[Reaction], now: float) -> None:
        if reaction is None:
            return
        self.state = reaction.emotion
        self.active_reaction = reaction
        self.reaction_started_at = now
        self.last_interaction_at = now

    def _on_story_emotion(self, _event, emotion_name: Optional[str], now: float) -> None:
        try:
            self.state = EmotionState((emotion_name or "").lower())
        except ValueError:
            return
        self.last_interaction_at = now
