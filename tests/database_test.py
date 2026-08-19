"""Smoke test for the MIMIC SQLite database foundation."""

import sys
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from database.database_manager import (  # noqa: E402
    add_face,
    add_gesture,
    get_connection,
    get_face_by_name,
    get_gestures_for_face,
    initialize_database,
)


TEST_FACE_NAME = "__mimic_database_test_face__"
TEST_GESTURE_NAME = "__mimic_database_test_gesture__"


def cleanup_test_data() -> None:
    with get_connection() as connection:
        connection.execute(
            """
            DELETE FROM gestures
            WHERE face_id IN (
                SELECT id FROM faces WHERE name = ?
            )
            """,
            (TEST_FACE_NAME,),
        )
        connection.execute(
            """
            DELETE FROM faces
            WHERE name = ?
            """,
            (TEST_FACE_NAME,),
        )


def run_database_test() -> bool:
    initialize_database()
    cleanup_test_data()

    try:
        face_id = add_face(
            TEST_FACE_NAME,
            encoding=b"temporary-sample-encoding",
            image_path="data/faces/temporary-test-face.jpg",
        )
        face = get_face_by_name(TEST_FACE_NAME)

        if face is None:
            print("FAIL: Inserted face was not found.")
            return False

        if face["id"] != face_id or face["name"] != TEST_FACE_NAME:
            print("FAIL: Inserted face data did not match.")
            return False

        gesture_id = add_gesture(
            face_id,
            TEST_GESTURE_NAME,
            gesture_data=b"temporary-sample-gesture",
        )
        gestures = get_gestures_for_face(face_id)

        if not gestures:
            print("FAIL: Inserted gesture was not found.")
            return False

        gesture = gestures[0]
        if (
            gesture["id"] != gesture_id
            or gesture["face_id"] != face_id
            or gesture["gesture_name"] != TEST_GESTURE_NAME
        ):
            print("FAIL: Inserted gesture data did not match.")
            return False

        print("PASS: Database initialized, face inserted/read, gesture inserted/read.")
        return True
    finally:
        cleanup_test_data()


def main() -> int:
    try:
        return 0 if run_database_test() else 1
    except Exception as error:
        print(f"FAIL: Database test error: {error}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
