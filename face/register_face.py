"""Register one person's face using the default webcam."""

import sqlite3
import sys
from pathlib import Path

import cv2


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from database.database_manager import (  # noqa: E402
    add_face,
    get_face_by_name,
    initialize_database,
    replace_face,
)
from face.face_detection import open_default_camera  # noqa: E402
from face.face_encoding import (  # noqa: E402
    create_face_encoding,
    detect_faces,
    load_face_models,
    serialize_encoding,
)


WINDOW_NAME = "MIMIC Face Registration"


def prompt_for_name() -> tuple[str, bool] | None:
    """Prompt for a valid name and confirm replacement when it already exists."""
    name = input("Enter the person's name: ").strip()
    if not name:
        print("Error: Name cannot be empty or contain only whitespace.", file=sys.stderr)
        return None

    existing = get_face_by_name(name)
    if existing is not None:
        answer = input(
            f"A face named '{existing['name']}' is already registered. Replace it? [y/N]: "
        ).strip().lower()
        if answer not in ("y", "yes"):
            print("Registration cancelled; the existing face was not changed.")
            return None
    return name, existing is not None


def draw_preview(frame, faces) -> None:
    """Draw detected faces, registration status, and keyboard instructions."""
    face_count = len(faces)
    if face_count == 1:
        status, color = "Ready: exactly one face visible", (0, 200, 0)
    elif face_count == 0:
        status, color = "No face detected - show one face", (0, 0, 255)
    else:
        status, color = "Multiple faces detected - only one allowed", (0, 0, 255)

    for face in faces:
        x, y, width, height = face[:4].astype(int)
        cv2.rectangle(frame, (x, y), (x + width, y + height), color, 2)
        for landmark_index in range(5):
            landmark_x = int(face[4 + landmark_index * 2])
            landmark_y = int(face[5 + landmark_index * 2])
            cv2.circle(frame, (landmark_x, landmark_y), 2, color, 2)

    lines = (status, "Press S to save/register", "Press Q or ESC to cancel")
    for index, line in enumerate(lines):
        cv2.putText(
            frame,
            line,
            (12, 30 + index * 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            color if index == 0 else (255, 255, 255),
            2,
            cv2.LINE_AA,
        )


def main() -> int:
    try:
        initialize_database()
        registration = prompt_for_name()
    except (sqlite3.Error, OSError) as error:
        print(f"Error: Database failure: {error}", file=sys.stderr)
        return 1
    except (EOFError, KeyboardInterrupt):
        print("\nRegistration cancelled.")
        return 0

    if registration is None:
        return 0
    name, replace_existing = registration

    try:
        face_detector, face_recognizer = load_face_models()
    except (AttributeError, FileNotFoundError, RuntimeError, cv2.error) as error:
        print(f"Error: Could not load the YuNet/SFace models: {error}", file=sys.stderr)
        return 1

    camera = open_default_camera()
    if not camera.isOpened():
        camera.release()
        cv2.destroyAllWindows()
        print(
            "Error: Could not open the default webcam. Check that it is connected, "
            "enabled, and not in use by another app.",
            file=sys.stderr,
        )
        return 1

    print("Registration started. Press S to save, or Q/ESC to cancel.")
    try:
        while True:
            success, frame = camera.read()
            if not success:
                print("Error: Could not read a frame from the webcam.", file=sys.stderr)
                return 1

            try:
                faces = detect_faces(frame, face_detector)
            except (ValueError, cv2.error) as error:
                print(f"Error: Face detection failed: {error}", file=sys.stderr)
                return 1
            draw_preview(frame, faces)
            cv2.imshow(WINDOW_NAME, frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                print("Registration cancelled.")
                return 0
            if key not in (ord("s"), ord("S")):
                continue
            if len(faces) == 0:
                print("Cannot register: no face detected.", file=sys.stderr)
                continue
            if len(faces) > 1:
                print("Cannot register: multiple faces detected.", file=sys.stderr)
                continue

            try:
                embedding = create_face_encoding(frame, faces[0], face_recognizer)
                encoding_blob = serialize_encoding(embedding)
            except (ValueError, cv2.error) as error:
                print(f"Error: Face encoding failed: {error}", file=sys.stderr)
                continue

            try:
                if replace_existing:
                    face_id = replace_face(name, encoding=encoding_blob)
                else:
                    face_id = add_face(name, encoding=encoding_blob)
            except (sqlite3.Error, OSError, LookupError) as error:
                print(f"Error: Database failure: {error}", file=sys.stderr)
                return 1

            print(f"Registered '{name}' successfully (face id {face_id}).")
            return 0
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    raise SystemExit(main())
