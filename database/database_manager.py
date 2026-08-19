"""SQLite helpers for the MIMIC project."""

from datetime import datetime, timezone
from pathlib import Path
import sqlite3


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
DATABASE_PATH = REPOSITORY_ROOT / "mimic.db"


def get_connection() -> sqlite3.Connection:
    """Return a SQLite connection with foreign keys enabled."""
    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def initialize_database() -> Path:
    """Create the database and required tables if they do not exist."""
    with get_connection() as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS faces (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                encoding BLOB,
                image_path TEXT,
                created_at TEXT NOT NULL
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS gestures (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                face_id INTEGER,
                gesture_name TEXT NOT NULL,
                gesture_data BLOB,
                created_at TEXT NOT NULL,
                FOREIGN KEY(face_id) REFERENCES faces(id)
            )
            """
        )

    return DATABASE_PATH


def _created_at() -> str:
    return datetime.now(timezone.utc).isoformat()


def add_face(name: str, encoding=None, image_path: str | None = None) -> int:
    """Insert a face row and return its database id."""
    with get_connection() as connection:
        cursor = connection.execute(
            """
            INSERT INTO faces (name, encoding, image_path, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (name, encoding, image_path, _created_at()),
        )
        return int(cursor.lastrowid)


def get_all_faces() -> list[sqlite3.Row]:
    """Return all stored faces ordered by newest first."""
    with get_connection() as connection:
        cursor = connection.execute(
            """
            SELECT id, name, encoding, image_path, created_at
            FROM faces
            ORDER BY id DESC
            """
        )
        return cursor.fetchall()


def get_face_by_name(name: str):
    """Return the most recent face row for a name, or None."""
    with get_connection() as connection:
        cursor = connection.execute(
            """
            SELECT id, name, encoding, image_path, created_at
            FROM faces
            WHERE name = ? COLLATE NOCASE
            ORDER BY id DESC
            LIMIT 1
            """,
            (name,),
        )
        return cursor.fetchone()


def replace_face(name: str, encoding, image_path: str | None = None) -> int:
    """Replace the most recent existing row for a name."""
    with get_connection() as connection:
        existing = connection.execute(
            "SELECT id FROM faces WHERE name = ? COLLATE NOCASE ORDER BY id DESC LIMIT 1",
            (name,),
        ).fetchone()
        if existing is None:
            raise LookupError(f"No registered face exists for {name!r}.")

        face_id = int(existing["id"])
        connection.execute(
            """
            UPDATE faces
            SET name = ?, encoding = ?, image_path = ?, created_at = ?
            WHERE id = ?
            """,
            (name, encoding, image_path, _created_at(), face_id),
        )
        return face_id


def add_gesture(face_id: int | None, gesture_name: str, gesture_data=None) -> int:
    """Insert a gesture row and return its database id."""
    with get_connection() as connection:
        cursor = connection.execute(
            """
            INSERT INTO gestures (face_id, gesture_name, gesture_data, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (face_id, gesture_name, gesture_data, _created_at()),
        )
        return int(cursor.lastrowid)


def get_gestures_for_face(face_id: int) -> list[sqlite3.Row]:
    """Return gestures linked to a face ordered by newest first."""
    with get_connection() as connection:
        cursor = connection.execute(
            """
            SELECT id, face_id, gesture_name, gesture_data, created_at
            FROM gestures
            WHERE face_id = ?
            ORDER BY id DESC
            """,
            (face_id,),
        )
        return cursor.fetchall()
