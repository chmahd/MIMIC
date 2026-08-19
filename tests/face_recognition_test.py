"""Non-camera tests for SFace matching and stored-encoding compatibility."""

import sys
import types
import unittest
from pathlib import Path

import numpy as np

# These are deliberately non-camera tests. The verification environment may not
# have OpenCV installed, so provide only the matching constant needed on import.
try:
    import cv2  # noqa: F401
except ModuleNotFoundError:
    sys.modules["cv2"] = types.SimpleNamespace(FaceRecognizerSF_FR_COSINE=0)


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from face.face_encoding import EMBEDDING_SIZE, serialize_encoding  # noqa: E402
from face.recognize_face import (  # noqa: E402
    COSINE_SIMILARITY_THRESHOLD,
    find_best_face_match,
    find_best_match,
    load_registered_face_records,
    load_registered_faces,
)


class CosineRecognizer:
    """Small test double with the same matching interface as FaceRecognizerSF."""

    def match(self, first, second, _metric):
        first = np.asarray(first).reshape(-1)
        second = np.asarray(second).reshape(-1)
        return float(
            np.dot(first, second)
            / (np.linalg.norm(first) * np.linalg.norm(second))
        )


class FaceRecognitionTests(unittest.TestCase):
    def setUp(self):
        self.recognizer = CosineRecognizer()
        self.alice = np.zeros(EMBEDDING_SIZE, dtype=np.float32)
        self.alice[0] = 1.0

    def test_matches_same_and_similar_embeddings(self):
        similar = self.alice.copy()
        similar[1] = 0.05
        for query in (self.alice, similar):
            name, score = find_best_match(
                query, [("Alice", self.alice)], self.recognizer
            )
            self.assertEqual(name, "Alice")
            self.assertGreaterEqual(score, COSINE_SIMILARITY_THRESHOLD)

    def test_rejects_clearly_different_embedding(self):
        different = np.zeros(EMBEDDING_SIZE, dtype=np.float32)
        different[1] = 1.0
        name, score = find_best_match(
            different, [("Alice", self.alice)], self.recognizer
        )
        self.assertEqual(name, "Unknown")
        self.assertLess(score, COSINE_SIMILARITY_THRESHOLD)

    def test_database_id_is_retained_for_match(self):
        rows = [
            {"id": 42, "name": "Alice", "encoding": serialize_encoding(self.alice)}
        ]
        records = load_registered_face_records(rows)
        face_id, name, score = find_best_face_match(
            self.alice, records, self.recognizer
        )
        self.assertEqual(face_id, 42)
        self.assertEqual(name, "Alice")
        self.assertGreaterEqual(score, COSINE_SIMILARITY_THRESHOLD)

    def test_ignores_incompatible_stored_embedding_shape(self):
        rows = [
            {
                "id": 1,
                "name": "Old",
                "encoding": serialize_encoding(np.ones(64, dtype=np.float32)),
            },
            {
                "id": 2,
                "name": "Alice",
                "encoding": serialize_encoding(self.alice),
            },
        ]
        loaded = load_registered_faces(rows)
        self.assertEqual(len(loaded), 1)
        self.assertEqual(loaded[0][0], "Alice")
        self.assertEqual(loaded[0][1].shape, (EMBEDDING_SIZE,))


if __name__ == "__main__":
    unittest.main()
