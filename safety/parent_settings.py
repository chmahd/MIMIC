"""Parent PIN, camera choice, and daily play time, stored only on this device."""

from __future__ import annotations

import hashlib
import hmac
import math
import os
import time
from datetime import date

from database.database_manager import get_setting, set_setting


PIN_LENGTH = 4
MAX_WRONG_PINS = 5
LOCKOUT_SECONDS = 30.0
MIN_PLAY_MINUTES = 5
MAX_PLAY_MINUTES = 120
PLAY_MINUTES_STEP = 5
SAVE_INTERVAL_SECONDS = 5.0


def _protect(pin: str, salt: bytes) -> str:
    return hashlib.pbkdf2_hmac("sha256", pin.encode(), salt, 200_000).hex()


class ParentSettings:
    """Read once at startup, then keep memory and SQLite in step."""

    def __init__(self, clock=time.monotonic) -> None:
        self._clock = clock
        self._pin = get_setting("parent_pin")
        self._wrong_pins = 0
        self._locked_until = 0.0
        self.camera_enabled = get_setting("camera_enabled") != "0"
        stored_limit = get_setting("daily_limit_minutes")
        self.daily_limit_minutes = int(stored_limit) if stored_limit else None

    @property
    def has_pin(self) -> bool:
        return self._pin is not None

    def set_pin(self, pin: str) -> None:
        if len(pin) != PIN_LENGTH or not (pin.isascii() and pin.isdigit()):
            raise ValueError(f"The PIN must be {PIN_LENGTH} digits.")
        salt = os.urandom(16)
        self._pin = f"{salt.hex()}:{_protect(pin, salt)}"
        set_setting("parent_pin", self._pin)

    def seconds_locked(self) -> int:
        """Seconds to wait after too many wrong PINs, or zero."""
        return max(0, math.ceil(self._locked_until - self._clock()))

    def check_pin(self, pin: str) -> bool:
        if self._pin is None or self.seconds_locked():
            return False
        salt, expected = self._pin.split(":")
        if hmac.compare_digest(_protect(pin, bytes.fromhex(salt)), expected):
            self._wrong_pins = 0
            return True
        self._wrong_pins += 1
        if self._wrong_pins >= MAX_WRONG_PINS:
            self._wrong_pins = 0
            self._locked_until = self._clock() + LOCKOUT_SECONDS
        return False

    def set_camera_enabled(self, enabled: bool) -> None:
        set_setting("camera_enabled", "1" if enabled else "0")
        self.camera_enabled = enabled

    def change_daily_limit(self, steps: int) -> None:
        """Move the limit up or down; below the minimum means no limit."""
        current = self.daily_limit_minutes or MIN_PLAY_MINUTES - PLAY_MINUTES_STEP
        minutes = min(current + steps * PLAY_MINUTES_STEP, MAX_PLAY_MINUTES)
        self.daily_limit_minutes = minutes if minutes >= MIN_PLAY_MINUTES else None
        set_setting("daily_limit_minutes", str(self.daily_limit_minutes or ""))


class PlayTimer:
    """Count today's play and remember it across restarts."""

    def __init__(self, settings: ParentSettings, clock=time.monotonic,
                 today=lambda: date.today().isoformat()) -> None:
        self._settings = settings
        self._clock = clock
        self._today = today
        self._last_tick: float | None = None
        self._unsaved = 0.0
        self._day = today()
        saved_day, _, saved_seconds = (get_setting("play_today") or "").partition("|")
        self.seconds_used = float(saved_seconds) if saved_day == self._day else 0.0

    @property
    def minutes_used(self) -> int:
        return int(self.seconds_used // 60)

    @property
    def is_over(self) -> bool:
        limit = self._settings.daily_limit_minutes
        return limit is not None and self.seconds_used >= limit * 60

    def tick(self, playing: bool) -> None:
        """Call once per frame; time counts only while a child is playing."""
        now = self._clock()
        # A long gap means the app was busy or asleep, so it is not play time.
        elapsed = 0.0 if self._last_tick is None else min(now - self._last_tick, 1.0)
        self._last_tick = now
        if self._today() != self._day:
            self._day = self._today()
            self.seconds_used = 0.0
            self.save()
        if playing:
            self.seconds_used += elapsed
            self._unsaved += elapsed
            if self._unsaved >= SAVE_INTERVAL_SECONDS:
                self.save()

    def save(self) -> None:
        set_setting("play_today", f"{self._day}|{self.seconds_used:.1f}")
        self._unsaved = 0.0
