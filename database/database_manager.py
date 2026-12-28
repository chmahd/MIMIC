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
    # Overwrite deleted rows so removed face data cannot be read from the file.
    connection.execute("PRAGMA secure_delete = ON")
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
                created_at TEXT NOT NULL,
                age INTEGER
            )
            """
        )
        # Databases made before ages were stored gain the column here.
        columns = {row["name"] for row in connection.execute("PRAGMA table_info(faces)")}
        if "age" not in columns:
            connection.execute("ALTER TABLE faces ADD COLUMN age INTEGER")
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
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS settings (
                name TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )
            """
        )

    return DATABASE_PATH


def _created_at() -> str:
    return datetime.now(timezone.utc).isoformat()


def add_face(name: str, encoding=None, image_path: str | None = None,
             age: int | None = None) -> int:
    """Insert a face row and return its database id."""
    with get_connection() as connection:
        cursor = connection.execute(
            """
            INSERT INTO faces (name, encoding, image_path, created_at, age)
            VALUES (?, ?, ?, ?, ?)
            """,
            (name, encoding, image_path, _created_at(), age),
        )
        return int(cursor.lastrowid)


def get_all_faces() -> list[sqlite3.Row]:
    """Return all stored faces ordered by newest first."""
    with get_connection() as connection:
        cursor = connection.execute(
            """
            SELECT id, name, encoding, image_path, created_at, age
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
            SELECT id, name, encoding, image_path, created_at, age
            FROM faces
            WHERE name = ? COLLATE NOCASE
            ORDER BY id DESC
            LIMIT 1
            """,
            (name,),
        )
        return cursor.fetchone()


def replace_face(name: str, encoding, image_path: str | None = None,
                 age: int | None = None) -> int:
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
            SET name = ?, encoding = ?, image_path = ?, created_at = ?, age = ?
            WHERE id = ?
            """,
            (name, encoding, image_path, _created_at(), age, face_id),
        )
        return face_id


def delete_face(face_id: int) -> None:
    """Delete one person and everything recorded about them, or nothing."""
    with get_connection() as connection:
        connection.execute("DELETE FROM gestures WHERE face_id = ?", (face_id,))
        connection.execute("DELETE FROM faces WHERE id = ?", (face_id,))


def get_setting(name: str) -> str | None:
    """Return one stored parent setting, or None when it was never set."""
    with get_connection() as connection:
        row = connection.execute(
            "SELECT value FROM settings WHERE name = ?", (name,)
        ).fetchone()
        return None if row is None else row["value"]


def set_setting(name: str, value: str | None) -> None:
    """Store one parent setting; None removes it."""
    with get_connection() as connection:
        if value is None:
            connection.execute("DELETE FROM settings WHERE name = ?", (name,))
        else:
            connection.execute(
                "INSERT INTO settings (name, value) VALUES (?, ?) "
                "ON CONFLICT(name) DO UPDATE SET value = excluded.value",
                (name, value),
            )


def gesture_exists_for_face(face_id: int, gesture_name: str) -> bool:
    """Return whether a face already has the named gesture."""
    if face_id is None:
        return False
    with get_connection() as connection:
        return connection.execute(
            """
            SELECT 1
            FROM gestures
            WHERE face_id = ? AND gesture_name = ? COLLATE NOCASE
            LIMIT 1
            """,
            (face_id, gesture_name.strip()),
        ).fetchone() is not None


def add_gesture(face_id: int, gesture_name: str, gesture_data=None) -> int:
    """Insert a gesture once and return its new or existing database id.

    A gesture is a learned capability in the current schema, rather than an
    event log. Repeated saves update the existing row's data when supplied.
    """
    if face_id is None:
        raise ValueError("face_id is required when saving a gesture.")
    cleaned_name = gesture_name.strip()
    if not cleaned_name:
        raise ValueError("gesture_name cannot be empty.")

    with get_connection() as connection:
        face = connection.execute(
            "SELECT 1 FROM faces WHERE id = ?",
            (face_id,),
        ).fetchone()
        if face is None:
            raise LookupError(f"No registered face exists with id {face_id}.")

        existing = connection.execute(
            """
            SELECT id
            FROM gestures
            WHERE face_id = ? AND gesture_name = ? COLLATE NOCASE
            ORDER BY id
            LIMIT 1
            """,
            (face_id, cleaned_name),
        ).fetchone()
        if existing is not None:
            if gesture_data is not None:
                connection.execute(
                    """
                    UPDATE gestures
                    SET gesture_data = ?, created_at = ?
                    WHERE id = ?
                    """,
                    (gesture_data, _created_at(), int(existing["id"])),
                )
            return int(existing["id"])

        cursor = connection.execute(
            """
            INSERT INTO gestures (face_id, gesture_name, gesture_data, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (face_id, cleaned_name, gesture_data, _created_at()),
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


def get_gesture_for_face(face_id: int, gesture_name: str):
    """Return the newest named gesture for a face, or None."""
    with get_connection() as connection:
        return connection.execute(
            """
            SELECT id, face_id, gesture_name, gesture_data, created_at
            FROM gestures
            WHERE face_id = ? AND gesture_name = ? COLLATE NOCASE
            ORDER BY id DESC
            LIMIT 1
            """,
            (face_id, gesture_name.strip()),
        ).fetchone()
