"""Stand-alone copy game: show a gesture, wait, notice the copy, and praise."""

from __future__ import annotations

from stories.story_mode import COPY_CONTINUE, StoryMode


GAME_INTRODUCTION = "Let's play! Copy me!"
# One short word, then the matching gesture (wave, clap, or thumbs-up).
GAME_ROUNDS = (
    ("wave", "Hi! Wave to me!"),
    ("clap", "Yay! Clap your hands!"),
    ("thumbs_up", "Good! Thumbs up!"),
)
GAME_PRAISE = ("Great job!", "You did it!", "Yay! Well done!")
GAME_REPEAT = "Watch me! One more time!"
GAME_ENDING = "What a fun game!"
REPEATS = 1  # A gesture is shown again once, then the game kindly moves on.


def greeting(name: str) -> str:
    return f"Hello {name}!"


class CopyGame(StoryMode):
    """Shares narration, STOP, and the copy check with Story Mode."""

    def __init__(self, **options) -> None:
        super().__init__(**options)
        self._name: str | None = None
        self._first_round = -1

    def start(self, narrator, name: str | None = None) -> bool:
        """Start one short game; a known child is greeted by name first."""
        if self.active:
            return False
        self._name = name
        self._first_round = (self._first_round + 1) % len(GAME_ROUNDS)
        return super().start(
            narrator, {"title": "Copy game", "sections": [{"text": GAME_INTRODUCTION}]}
        )

    def _narrate(self) -> None:
        self._on_emotion_cue("happy", 0)
        if self._name and not self._say(greeting(self._name)):
            return
        if not self._say(GAME_INTRODUCTION):
            return
        # A different gesture goes first each time.
        rounds = GAME_ROUNDS[self._first_round:] + GAME_ROUNDS[:self._first_round]
        for index, (gesture, prompt) in enumerate(rounds):
            copied = False
            for attempt in range(1 + REPEATS):
                if attempt and not self._say(GAME_REPEAT):
                    return
                copied = self._ask_to_copy(gesture, prompt, index)
                if self._stop.is_set():
                    return
                if copied:
                    break
            self._on_emotion_cue("excited" if copied else "happy", index)
            if not self._say(GAME_PRAISE[index % len(GAME_PRAISE)] if copied else COPY_CONTINUE):
                return
        self._on_emotion_cue("happy", len(rounds))
        self._say(GAME_ENDING)
