"""Run face recognition and wave persistence from one webcam stream."""

import sqlite3
import sys
import time
from pathlib import Path

import cv2
import mediapipe as mp


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from database.database_manager import (  # noqa: E402
    add_gesture,
    get_gestures_for_face,
    gesture_exists_for_face,
    initialize_database,
)
from face.face_encoding import create_face_encoding, detect_faces, load_face_models  # noqa: E402
from face.recognize_face import (  # noqa: E402
    draw_result,
    find_best_face_match,
    load_registered_face_records,
)
from gestures.gesture_detection import (  # noqa: E402
    DETECTION_MESSAGE_SECONDS,
    LEFT_ARM,
    RIGHT_ARM,
    WaveDetector,
    draw_arm,
    reliable_arm_points,
)
from tracking.pose_tracking import (  # noqa: E402
    LandmarkSmoother,
    create_pose_landmarker,
    landmark_is_reliable,
    open_default_camera,
)


WINDOW_NAME = "MIMIC Face + Wave"


def draw_integration_status(
    frame, recognition: str, saved_gesture: str, gesture: str, save: str
) -> None:
    """Draw the high-level recognition, retrieval, detection, and save states."""
    for index, (text, color) in enumerate(
        (
            (recognition, (0, 255, 0) if recognition.startswith("Recognized") else (0, 0, 255)),
            (saved_gesture, (255, 255, 255)),
            (gesture, (0, 255, 255) if "DETECTED" in gesture else (255, 255, 255)),
            (save, (0, 255, 0) if save.startswith("Saved") else (0, 165, 255)),
        )
    ):
        cv2.putText(
            frame, text, (12, 30 + index * 30), cv2.FONT_HERSHEY_SIMPLEX,
            0.65, color, 2, cv2.LINE_AA,
        )


def main() -> int:
    camera = None
    try:
        initialize_database()
        registered_faces = load_registered_face_records()
        face_detector, face_recognizer = load_face_models()

        with create_pose_landmarker() as pose_landmarker:
            camera = open_default_camera()
            if not camera.isOpened():
                raise RuntimeError("Could not open the default webcam.")

            smoother = LandmarkSmoother()
            wave_detector = WaveDetector()
            started_at = time.monotonic()
            last_pose_timestamp = -1
            detected_until = 0.0
            save_status = "No gesture saved"
            save_status_until = 0.0
            print("Integrated face + wave detection started. Press Q or ESC to close.")

            while True:
                success, frame = camera.read()
                if not success:
                    raise RuntimeError("Could not read a frame from the webcam.")
                now = time.monotonic()
                analysis_frame = frame.copy()

                faces = detect_faces(analysis_frame, face_detector)
                matches = []
                for face in faces:
                    try:
                        encoding = create_face_encoding(
                            analysis_frame, face, face_recognizer
                        )
                        face_id, name, score = find_best_face_match(
                            encoding, registered_faces, face_recognizer
                        )
                    except (ValueError, cv2.error):
                        face_id, name, score = None, "Unknown", -1.0
                    matches.append((face_id, name))
                    draw_result(frame, face, name, score)

                sole_match = matches[0] if len(matches) == 1 and matches[0][0] is not None else None
                if sole_match:
                    recognition_status = f"Recognized: {sole_match[1]}"
                    saved_gestures = get_gestures_for_face(sole_match[0])
                    saved_gesture_status = (
                        "Saved Gesture: "
                        + ", ".join(row["gesture_name"] for row in saved_gestures)
                        if saved_gestures
                        else "Saved Gesture: None"
                    )
                elif len(faces) > 1:
                    recognition_status = "Multiple faces - ownership ambiguous"
                    saved_gesture_status = "Saved Gesture: Not retrieved"
                elif faces.size:
                    recognition_status = "Unknown face"
                    saved_gesture_status = "Saved Gesture: Not retrieved"
                else:
                    recognition_status = "No face detected"
                    saved_gesture_status = "Saved Gesture: Not retrieved"

                rgb = cv2.cvtColor(analysis_frame, cv2.COLOR_BGR2RGB)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                pose_timestamp = max(
                    last_pose_timestamp + 1, int((now - started_at) * 1000)
                )
                last_pose_timestamp = pose_timestamp
                pose = pose_landmarker.detect_for_video(image, pose_timestamp)
                wave_detected = False
                arms = {"left": None, "right": None}
                if pose.pose_landmarks:
                    landmarks = pose.pose_landmarks[0]
                    reliable = {
                        index for index in (*LEFT_ARM, *RIGHT_ARM)
                        if landmark_is_reliable(landmarks[index])
                    }
                    smoothed = smoother.update(landmarks, reliable)
                    arms["left"] = reliable_arm_points(landmarks, smoothed, LEFT_ARM)
                    arms["right"] = reliable_arm_points(landmarks, smoothed, RIGHT_ARM)
                    for side in ("left", "right"):
                        wave_detected = wave_detector.update(side, arms[side], now) or wave_detected
                    draw_arm(frame, arms["left"], (0, 255, 0))
                    draw_arm(frame, arms["right"], (255, 180, 0))
                else:
                    smoother.reset()
                    wave_detector.reset_arm("left")
                    wave_detector.reset_arm("right")

                if wave_detected:
                    detected_until = now + DETECTION_MESSAGE_SECONDS
                    if sole_match:
                        face_id, name = sole_match
                        if gesture_exists_for_face(face_id, "wave"):
                            save_status = f"Wave already saved for {name}"
                        else:
                            add_gesture(face_id, "wave")
                            save_status = f"Saved gesture for {name}"
                    else:
                        save_status = "Wave not saved - one recognized face required"
                    save_status_until = now + DETECTION_MESSAGE_SECONDS

                gesture_status = (
                    "Gesture: WAVE DETECTED" if now < detected_until else "No gesture"
                )
                draw_integration_status(
                    frame,
                    recognition_status,
                    saved_gesture_status,
                    gesture_status,
                    save_status if now < save_status_until else "No gesture saved",
                )
                cv2.imshow(WINDOW_NAME, frame)
                if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q"), 27):
                    return 0
    except (sqlite3.Error, FileNotFoundError, LookupError, OSError, RuntimeError, cv2.error) as error:
        print(f"Error: Integrated flow failed: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 0
    finally:
        if camera is not None:
            camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    raise SystemExit(main())
