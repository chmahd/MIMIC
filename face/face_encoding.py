"""Create and serialize pretrained OpenCV SFace embeddings."""

import io
from pathlib import Path

import numpy as np


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIRECTORY = REPOSITORY_ROOT / "data" / "models"
SFACE_MODEL_PATH = MODEL_DIRECTORY / "face_recognition_sface_2021dec.onnx"
YUNET_MODEL_PATH = MODEL_DIRECTORY / "face_detection_yunet_2023mar.onnx"
EMBEDDING_SIZE = 128


def load_face_models():
    """Load the official OpenCV Zoo YuNet detector and SFace recognizer."""
    import cv2

    for model_path in (YUNET_MODEL_PATH, SFACE_MODEL_PATH):
        if not model_path.is_file():
            raise FileNotFoundError(f"Required face model was not found: {model_path}")

    detector_factory = getattr(cv2, "FaceDetectorYN_create", None)
    if detector_factory is None:
        detector_factory = cv2.FaceDetectorYN.create
    recognizer_factory = getattr(cv2, "FaceRecognizerSF_create", None)
    if recognizer_factory is None:
        recognizer_factory = cv2.FaceRecognizerSF.create

    detector = detector_factory(str(YUNET_MODEL_PATH), "", (320, 320), 0.9, 0.3, 5000)
    recognizer = recognizer_factory(str(SFACE_MODEL_PATH), "")
    return detector, recognizer


def detect_faces(frame: np.ndarray, detector) -> np.ndarray:
    """Detect faces and five-point landmarks in a BGR frame with YuNet."""
    if frame is None or frame.size == 0:
        raise ValueError("The camera frame is empty.")
    height, width = frame.shape[:2]
    detector.setInputSize((width, height))
    _, faces = detector.detect(frame)
    if faces is None:
        return np.empty((0, 15), dtype=np.float32)
    return faces


def create_face_encoding(frame: np.ndarray, face: np.ndarray, recognizer) -> np.ndarray:
    """Align one YuNet detection and return its 128-value SFace embedding."""
    if frame is None or frame.size == 0:
        raise ValueError("The camera frame is empty.")
    face_data = np.asarray(face, dtype=np.float32)
    if face_data.shape != (15,) or not np.all(np.isfinite(face_data)):
        raise ValueError("YuNet face data must contain a box, five landmarks, and score.")

    aligned_face = recognizer.alignCrop(frame, face_data)
    embedding = np.asarray(recognizer.feature(aligned_face), dtype=np.float32).reshape(-1)
    if embedding.size != EMBEDDING_SIZE or not np.all(np.isfinite(embedding)):
        raise ValueError(
            f"SFace returned an invalid embedding; expected {EMBEDDING_SIZE} values."
        )
    return np.ascontiguousarray(embedding, dtype=np.float32)


def serialize_encoding(encoding: np.ndarray) -> bytes:
    """Serialize an encoding as a portable NumPy binary BLOB."""
    array = np.asarray(encoding, dtype=np.float32)
    if array.ndim != 1 or array.size == 0 or not np.all(np.isfinite(array)):
        raise ValueError("Face encoding must be a non-empty finite 1-D array.")

    buffer = io.BytesIO()
    np.save(buffer, array, allow_pickle=False)
    return buffer.getvalue()


def deserialize_encoding(blob: bytes) -> np.ndarray:
    """Reconstruct a face encoding from its SQLite BLOB value."""
    if not blob:
        raise ValueError("The stored face encoding is empty.")

    array = np.load(io.BytesIO(blob), allow_pickle=False)
    if array.dtype != np.float32 or array.ndim != 1 or array.size == 0:
        raise ValueError("The stored face encoding has an invalid format.")
    if not np.all(np.isfinite(array)):
        raise ValueError("The stored face encoding contains invalid values.")
    return array
