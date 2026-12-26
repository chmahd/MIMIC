"""PIN-protected parent screen drawn with OpenCV. No child-facing content."""

from __future__ import annotations

import cv2
import numpy as np

from database.database_manager import delete_face, get_all_faces
from safety.parent_settings import PIN_LENGTH, ParentSettings, PlayTimer
from stories.story_mode import point_in_rect


WIDTH, HEIGHT = 640, 660
BACKGROUND = (250, 247, 244)
INK = (55, 41, 31)
GRAY = (120, 110, 100)
BLUE = (178, 111, 31)
RED = (50, 50, 200)
GREEN = (79, 125, 46)
PALE = (240, 232, 224)
CHILDREN_PER_PAGE = 4


def printable(name: str) -> str:
    """OpenCV fonts draw ASCII only, so other letters become question marks."""
    return name.encode("ascii", "replace").decode()[:22]


class ParentScreen:
    """Small state machine: PIN, home, choose a child, confirm deletion."""

    def __init__(self, settings: ParentSettings, timer: PlayTimer) -> None:
        self._settings = settings
        self._timer = timer
        self._buttons: list[tuple[tuple[int, int, int, int], object]] = []
        self.is_open = False
        self.faces_changed = False
        self._reset("unlock")

    def _reset(self, page: str) -> None:
        self._buttons.clear()  # Buttons of the old page must not stay clickable.
        self.page = page
        self._typed = ""
        self._first_pin: str | None = None
        self._message = ""
        self._child = None
        self._list_page = 0

    def open(self) -> None:
        self._reset("unlock" if self._settings.has_pin else "new_pin")
        self.is_open = True

    def close(self) -> None:
        self._reset("unlock")
        self.is_open = False

    # -- input ---------------------------------------------------------------
    def handle_click(self, x: int, y: int) -> None:
        for rect, action in self._buttons:
            if point_in_rect(x, y, rect):
                action()
                return

    def handle_key(self, key: int) -> None:
        key &= 0xFF
        if key == 27:
            self.close()
        elif self.page in ("unlock", "new_pin"):
            if key in (8, 127):
                self._typed = self._typed[:-1]
            elif ord("0") <= key <= ord("9"):
                self._digit(chr(key))

    def _digit(self, digit: str) -> None:
        if self._settings.seconds_locked():
            return
        self._message = ""
        self._typed += digit
        if len(self._typed) < PIN_LENGTH:
            return
        pin, self._typed = self._typed, ""
        if self.page == "unlock":
            if self._settings.check_pin(pin):
                self._go("home")
            else:
                self._message = "Wrong PIN. Please try again."
        elif self._first_pin is None:
            self._first_pin = pin
        elif pin == self._first_pin:
            self._settings.set_pin(pin)
            self._go("home")
            self._message = "PIN saved."
        else:
            self._first_pin = None
            self._message = "The PINs did not match. Start again."

    def _go(self, page: str) -> None:
        self._reset(page)

    def _choose(self, child) -> None:
        self._buttons.clear()
        self._child = child
        self._message = ""
        self.page = "confirm"

    def _delete(self) -> None:
        name = printable(self._child["name"])
        delete_face(self._child["id"])
        self.faces_changed = True
        self._go("children")
        self._message = f"{name} was deleted."

    def _toggle_camera(self) -> None:
        self._message = ""
        self._settings.set_camera_enabled(not self._settings.camera_enabled)

    # -- drawing -------------------------------------------------------------
    def _text(self, text: str, y: int, scale=0.65, color=INK, thickness=1,
              x: int | None = None) -> None:
        if x is None:
            width = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)[0][0]
            x = (WIDTH - width) // 2
        cv2.putText(self._canvas, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale,
                    color, thickness, cv2.LINE_AA)

    def _button(self, rect, label, action, fill=PALE, color=INK) -> None:
        left, top, right, bottom = rect
        cv2.rectangle(self._canvas, (left, top), (right, bottom), fill, -1)
        (width, height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.75, 2)
        cv2.putText(self._canvas, label,
                    ((left + right - width) // 2, (top + bottom + height) // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2, cv2.LINE_AA)
        self._buttons.append((rect, action))

    def render(self) -> np.ndarray:
        self._canvas = np.full((HEIGHT, WIDTH, 3), BACKGROUND, np.uint8)
        self._buttons = []
        getattr(self, f"_draw_{self.page}")()
        return self._canvas

    def _draw_pin(self, title: str, hint: str) -> None:
        self._text(title, 60, 1.0, INK, 2)
        locked = self._settings.seconds_locked()
        message = f"Too many tries. Wait {locked} seconds." if locked else self._message
        self._text(message or hint, 100, 0.6, RED if message else GRAY)
        for index in range(PIN_LENGTH):
            center = (WIDTH // 2 - 60 + index * 40, 140)
            filled = index < len(self._typed)
            cv2.circle(self._canvas, center, 11, BLUE, -1 if filled else 2, cv2.LINE_AA)
        for index, digit in enumerate(("1", "2", "3", "4", "5", "6", "7", "8", "9", "0")):
            row, column = (3, 1) if digit == "0" else divmod(index, 3)
            left, top = 185 + column * 92, 175 + row * 90
            self._button((left, top, left + 82, top + 80), digit,
                         lambda value=digit: self._digit(value))
        self._button((369, 445, 451, 525), "Del", lambda: self.handle_key(8))
        self._button((170, 570, 470, 630), "Back to MIMIC", self.close)

    def _draw_unlock(self) -> None:
        self._draw_pin("Parent screen", "Enter your PIN")

    def _draw_new_pin(self) -> None:
        if self._first_pin is None:
            self._draw_pin("Choose a parent PIN", "4 digits. Keep it secret from your child.")
        else:
            self._draw_pin("Repeat the PIN", "Type the same 4 digits again")

    def _draw_home(self) -> None:
        self._text("Parent screen", 60, 1.0, INK, 2)
        self._text(self._message, 95, 0.6, GREEN)
        camera_on = self._settings.camera_enabled
        self._text("Camera", 155, 0.8, INK, 2, 50)
        self._text("On: MIMIC can see" if camera_on else "Off: MIMIC cannot see",
                   185, 0.6, GREEN if camera_on else RED, 1, 50)
        self._button((400, 125, 590, 195), "Turn off" if camera_on else "Turn on",
                     self._toggle_camera, RED if camera_on else GREEN, (255, 255, 255))
        limit = self._settings.daily_limit_minutes
        self._text("Play time each day", 270, 0.8, INK, 2, 50)
        self._text(f"{self._timer.minutes_used} minutes used today", 300, 0.6, GRAY, 1, 50)
        self._button((50, 325, 130, 395), "-", lambda: self._settings.change_daily_limit(-1))
        self._text(f"{limit} minutes" if limit else "No limit", 370, 0.9, BLUE, 2, 165)
        self._button((400, 325, 480, 395), "+", lambda: self._settings.change_daily_limit(1))
        self._button((50, 445, 590, 510), "Delete a child's data",
                     lambda: self._go("children"), PALE, RED)
        self._button((50, 560, 590, 630), "Done", self.close, BLUE, (255, 255, 255))

    def _draw_children(self) -> None:
        self._text("Delete a child's data", 60, 1.0, INK, 2)
        children = get_all_faces()
        pages = max(1, -(-len(children) // CHILDREN_PER_PAGE))
        self._list_page %= pages
        self._text(self._message or ("Choose a child" if children else "No children are saved"),
                   100, 0.6, GREEN if self._message else GRAY)
        start = self._list_page * CHILDREN_PER_PAGE
        for row, child in enumerate(children[start:start + CHILDREN_PER_PAGE]):
            top = 130 + row * 85
            self._button((50, top, 590, top + 70), printable(child["name"]),
                         lambda chosen=child: self._choose(chosen))
        if pages > 1:
            self._button((50, 480, 590, 535), f"More ({self._list_page + 1} of {pages})",
                         self._next_list_page)
        self._button((50, 560, 590, 630), "Back", lambda: self._go("home"))

    def _next_list_page(self) -> None:
        self._list_page += 1

    def _draw_confirm(self) -> None:
        self._text(f"Delete {printable(self._child['name'])}?", 90, 1.0, INK, 2)
        for index, line in enumerate((
            "This removes from MIMIC:", "- the name", "- the face numbers",
            "- the movement recordings",
        )):
            self._text(line, 170 + index * 38, 0.7, INK, 1, 130)
        self._text("This cannot be undone.", 360, 0.75, RED, 2)
        self._button((50, 430, 590, 500), "Cancel", lambda: self._go("children"),
                     BLUE, (255, 255, 255))
        self._button((50, 550, 590, 620), "Delete", self._delete, RED, (255, 255, 255))
