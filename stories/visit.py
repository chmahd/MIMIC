"""Decide when MIMIC may start a game by itself: once per visit of a child."""

from __future__ import annotations


class VisitStarter:
    """A visit begins when a known child appears after being away for a while."""

    STEADY_SECONDS = 1.0  # Seen this long, so a wrong single frame starts nothing.
    GAP_SECONDS = 0.5     # A short recognition gap does not restart the wait.
    AWAY_SECONDS = 60.0

    def __init__(self) -> None:
        self._seen_at: dict[int, float] = {}  # Children already welcomed this visit.
        self._child: int | None = None
        self._since = 0.0
        self._last = 0.0

    def update(self, face_id: int | None, now: float) -> bool:
        """Report who is seen this frame; True once, when a game should start."""
        if face_id is None:
            if self._child is not None and now - self._last > self.GAP_SECONDS:
                self._child = None
            return False
        if face_id != self._child or now - self._last > self.GAP_SECONDS:
            self._child, self._since = face_id, now
        self._last = now
        welcomed_at = self._seen_at.get(face_id)
        if welcomed_at is not None and now - welcomed_at <= self.AWAY_SECONDS:
            self._seen_at[face_id] = now
            return False
        self._seen_at.pop(face_id, None)
        if now - self._since < self.STEADY_SECONDS:
            return False
        self._seen_at[face_id] = now
        return True

    def hold(self, now: float) -> None:
        """Keep the visit open while MIMIC plays or the parent screen is open."""
        for face_id in self._seen_at:
            self._seen_at[face_id] = now

    def skip(self, now: float) -> None:
        """Start nothing by itself for the child who is here now (STOP was pressed)."""
        if self._child is not None:
            self._seen_at[self._child] = now
