"""Recognize registered faces using YuNet, SFace, and the default webcam."""

import sqlite3
import sys
from pathlib import Path

import cv2
import numpy as np


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from database.database_manager import get_all_faces, initialize_database  # noqa: E402
from face.face_detection import open_default_camera  # noqa: E402
from face.face_encoding import (  # noqa: E402
    EMBEDDING_SIZE,
    create_face_encoding,
    deserialize_encoding,
    detect_faces,
    load_face_models,
)


WINDOW_NAME = "MIMIC Face Recognition"
# OpenCV's SFace example recommends 0.363 cosine similarity for same-identity
# matching. Keep this named and centralized so it can be tuned for MIMIC data.
COSINE_SIMILARITY_THRESHOLD = 0.363


def load_registered_faces(rows=None) -> list[tuple[str, np.ndarray]]:
    """Deserialize valid 128-value SFace encodings, skipping old/bad rows."""
    registered_faces = []
    for row in get_all_faces() if rows is None else rows:
        try:
            encoding = deserialize_encoding(row["encoding"])
            if encoding.shape != (EMBEDDING_SIZE,):
                raise ValueError(
                    f"expected shape ({EMBEDDING_SIZE},), got {encoding.shape}"
                )
        except (TypeError, ValueError, OSError) as error:
            name = row["name"] if row["name"] else f"id {row['id']}"
            print(f"Warning: Ignoring incompatible face encoding for {name!r}: {error}")
            continue
        registered_faces.append((str(row["name"]), encoding))
    return registered_faces


def load_registered_face_records(rows=None) -> list[tuple[int, str, np.ndarray]]:
    """Load valid encodings while retaining their database face ids."""
    records = []
    for row in get_all_faces() if rows is None else rows:
        try:
            encoding = deserialize_encoding(row["encoding"])
            if encoding.shape != (EMBEDDING_SIZE,):
                raise ValueError(
                    f"expected shape ({EMBEDDING_SIZE},), got {encoding.shape}"
                )
        except (TypeError, ValueError, OSError) as error:
            name = row["name"] if row["name"] else f"id {row['id']}"
            print(f"Warning: Ignoring incompatible face encoding for {name!r}: {error}")
            continue
        records.append((int(row["id"]), str(row["name"]), encoding))
    return records


def find_best_face_match(
    query_encoding: np.ndarray,
    registered_faces: list[tuple[int, str, np.ndarray]],
    recognizer,
    threshold: float = COSINE_SIMILARITY_THRESHOLD,
) -> tuple[int | None, str, float]:
    """Return the matched database id, name, and similarity."""
    query = np.asarray(query_encoding, dtype=np.float32).reshape(-1)
    if query.shape != (EMBEDDING_SIZE,):
        raise ValueError(f"Query encoding must have shape ({EMBEDDING_SIZE},).")

    best_name = "Unknown"
    best_face_id = None
    best_score = -1.0
    for face_id, name, saved_encoding in registered_faces:
        saved = np.asarray(saved_encoding, dtype=np.float32).reshape(-1)
        if saved.shape != (EMBEDDING_SIZE,):
            continue
        candidate_score = float(
            recognizer.match(
                query,
                saved,
                cv2.FaceRecognizerSF_FR_COSINE,
            )
        )
        if candidate_score > best_score:
            best_face_id, best_name, best_score = face_id, name, candidate_score

    if best_score < threshold:
        return None, "Unknown", best_score
    return best_face_id, best_name, best_score


def find_best_match(
    query_encoding: np.ndarray,
    registered_faces: list[tuple[str, np.ndarray]],
    recognizer,
    threshold: float = COSINE_SIMILARITY_THRESHOLD,
) -> tuple[str, float]:
    """Return the best name and cosine similarity, or Unknown below threshold."""
    query = np.asarray(query_encoding, dtype=np.float32).reshape(-1)
    if query.shape != (EMBEDDING_SIZE,):
        raise ValueError(f"Query encoding must have shape ({EMBEDDING_SIZE},).")

    best_name = "Unknown"
    best_score = -1.0
    for name, saved_encoding in registered_faces:
        saved = np.asarray(saved_encoding, dtype=np.float32).reshape(-1)
        if saved.shape != (EMBEDDING_SIZE,):
            continue
        score = float(
            recognizer.match(query, saved, cv2.FaceRecognizerSF_FR_COSINE)
        )
        if score > best_score:
            best_name, best_score = name, score

    if best_score < threshold:
        best_name = "Unknown"
    return best_name, best_score


def draw_result(frame, face: np.ndarray, name: str, score: float) -> None:
    """Draw one recognition result on a camera frame."""
    x, y, width, height = face[:4].astype(int)
    color = (0, 200, 0) if name != "Unknown" else (0, 0, 255)
    cv2.rectangle(frame, (x, y), (x + width, y + height), color, 2)
    score_text = f"{score:.3f}" if np.isfinite(score) and score >= 0 else "n/a"
    cv2.putText(
        frame,
        f"{name} ({score_text})",
        (x, max(y - 10, 20)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        color,
        2,
        cv2.LINE_AA,
    )


def main() -> int:
    camera = None
    face_detector = None
    face_recognizer = None
    try:
        initialize_database()
        registered_faces = load_registered_faces()
        if registered_faces:
            print(f"Loaded {len(registered_faces)} registered face(s).")
        else:
            print(
                "No compatible registered faces found. Faces will be shown as Unknown; "
                "run face\\register_face.py to register someone."
            )

        face_detector, face_recognizer = load_face_models()
        camera = open_default_camera()
        if not camera.isOpened():
            print(
                "Error: Could not open the default webcam. Check that it is connected, "
                "enabled, and not in use by another app.",
                file=sys.stderr,
            )
            return 1

        print("Face recognition started. Press Q or ESC in the preview to close.")
        while True:
            success, frame = camera.read()
            if not success:
                print("Error: Could not read a frame from the webcam.", file=sys.stderr)
                return 1

            faces = detect_faces(frame, face_detector)
            for face in faces:
                try:
                    query = create_face_encoding(frame, face, face_recognizer)
                    name, score = find_best_match(
                        query, registered_faces, face_recognizer
                    )
                except (ValueError, cv2.error) as error:
                    print(f"Warning: Could not encode a detected face: {error}")
                    name, score = "Unknown", -1.0
                draw_result(frame, face, name, score)

            if not registered_faces:
                cv2.putText(
                    frame,
                    "No registered faces - run face\\register_face.py",
                    (12, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 165, 255),
                    2,
                    cv2.LINE_AA,
                )

            cv2.imshow(WINDOW_NAME, frame)
            if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q"), 27):
                return 0
    except (sqlite3.Error, OSError) as error:
        print(f"Error: Database failure: {error}", file=sys.stderr)
        return 1
    except (AttributeError, FileNotFoundError, RuntimeError, ValueError, cv2.error) as error:
        print(f"Error: Face recognition failed: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nFace recognition stopped.")
        return 0
    finally:
        if camera is not None:
            camera.release()
        cv2.destroyAllWindows()
        face_detector = None
        face_recognizer = None


if __name__ == "__main__":
    raise SystemExit(main())
