"""Smoke test for the MIMIC SQLite database foundation."""

import sys
from pathlib import Path

import numpy as np


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from database.database_manager import (  # noqa: E402
    add_face,
    add_gesture,
    get_connection,
    get_face_by_name,
    get_gestures_for_face,
    gesture_exists_for_face,
    initialize_database,
)
from face.face_encoding import (  # noqa: E402
    EMBEDDING_SIZE,
    deserialize_encoding,
    serialize_encoding,
)


TEST_FACE_NAME = "__mimic_database_test_face__"
OTHER_TEST_FACE_NAME = "__mimic_database_test_other_face__"


def cleanup_test_data() -> None:
    with get_connection() as connection:
        connection.execute(
            """
            DELETE FROM gestures
            WHERE face_id IN (
                SELECT id FROM faces WHERE name IN (?, ?)
            )
            """,
            (TEST_FACE_NAME, OTHER_TEST_FACE_NAME),
        )
        connection.execute(
            """
            DELETE FROM faces
            WHERE name IN (?, ?)
            """,
            (TEST_FACE_NAME, OTHER_TEST_FACE_NAME),
        )


def run_database_test() -> bool:
    initialize_database()
    cleanup_test_data()

    try:
        original_encoding = np.linspace(
            -1.0, 1.0, EMBEDDING_SIZE, dtype=np.float32
        )
        serialized_encoding = serialize_encoding(original_encoding)
        face_id = add_face(
            TEST_FACE_NAME,
            encoding=serialized_encoding,
            image_path="data/faces/temporary-test-face.jpg",
        )
        face = get_face_by_name(TEST_FACE_NAME)

        if face is None:
            print("FAIL: Inserted face was not found.")
            return False

        if face["id"] != face_id or face["name"] != TEST_FACE_NAME:
            print("FAIL: Inserted face data did not match.")
            return False

        reconstructed_encoding = deserialize_encoding(face["encoding"])
        if not np.array_equal(reconstructed_encoding, original_encoding):
            print("FAIL: Stored face encoding was not reconstructed correctly.")
            return False

        gesture_id = add_gesture(
            face_id,
            "wave",
            gesture_data=b"temporary-sample-gesture",
        )
        other_face_id = add_face(OTHER_TEST_FACE_NAME)
        duplicate_id = add_gesture(face_id, "WAVE")
        replacement_data = b"replacement-wave-landmarks"
        updated_id = add_gesture(face_id, "wave", gesture_data=replacement_data)

        with get_connection() as connection:
            rows_before_retrieval = connection.execute(
                "SELECT id, face_id, gesture_name, gesture_data, created_at FROM gestures ORDER BY id"
            ).fetchall()

        gestures = get_gestures_for_face(face_id)
        other_gestures = get_gestures_for_face(other_face_id)
        missing_gestures = get_gestures_for_face(face_id + 1_000_000)

        with get_connection() as connection:
            rows_after_retrieval = connection.execute(
                "SELECT id, face_id, gesture_name, gesture_data, created_at FROM gestures ORDER BY id"
            ).fetchall()

        if not gestures:
            print("FAIL: Inserted gesture was not found.")
            return False

        gesture = gestures[0]
        if (
            gesture["id"] != gesture_id
            or gesture["face_id"] != face_id
            or gesture["gesture_name"] != "wave"
        ):
            print("FAIL: Inserted gesture data did not match.")
            return False
        if duplicate_id != gesture_id or len(gestures) != 1:
            print("FAIL: Duplicate wave save created another row.")
            return False
        if updated_id != gesture_id or gesture["gesture_data"] != replacement_data:
            print("FAIL: Existing wave row data was not updated in place.")
            return False
        if other_gestures:
            print("FAIL: A different face received another face's gesture.")
            return False
        if missing_gestures:
            print("FAIL: A face with no gestures did not return an empty result.")
            return False
        if [tuple(row) for row in rows_after_retrieval] != [
            tuple(row) for row in rows_before_retrieval
        ]:
            print("FAIL: Gesture retrieval modified the database.")
            return False
        if not gesture_exists_for_face(face_id, "wave"):
            print("FAIL: Existing wave was not detected by the helper.")
            return False

        for invalid_face_id in (None, face_id + 1_000_000):
            try:
                add_gesture(invalid_face_id, "wave")
            except (ValueError, LookupError):
                pass
            else:
                print("FAIL: Gesture save accepted an invalid face id.")
                return False

        print(
            "PASS: Encoding serialized/stored/reconstructed; "
            "gesture retrieval was face-specific and existing wave data updated in place."
        )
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
