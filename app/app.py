"""Run face recognition and gesture detection from one webcam stream."""

import queue
import sqlite3
import sys
import threading
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from database.database_manager import (  # noqa: E402
    add_gesture,
    get_gesture_for_face,
    get_gestures_for_face,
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
    GestureClassifier,
    draw_arm,
    reliable_arm_points,
    reliable_wrist_point,
)
from gestures.gesture_replay import (  # noqa: E402
    WaveLandmarkRecorder,
    WaveReplay,
    serialize_landmark_sequence,
)
from gestures.hand_replay import (  # noqa: E402
    HandLandmarkRecorder,
    HandReplay,
    serialize_hand_sequence,
)
from gestures.thumbs_up import (  # noqa: E402
    ThumbsUpDetector,
    create_hand_landmarker,
    hands_from_result,
)
from personality.character_renderer import CharacterRenderer, compose_display  # noqa: E402
from personality.emotion_engine import EmotionEngine  # noqa: E402
from stories.copy_check import CopyGestureWatcher  # noqa: E402
from stories.story_mode import (  # noqa: E402
    StoryMode,
    draw_story_button,
    point_in_rect,
)
from tracking.pose_tracking import (  # noqa: E402
    LandmarkSmoother,
    create_pose_landmarker,
    landmark_is_reliable,
    open_default_camera,
)
from voice.voice_controller import VoiceController  # noqa: E402
from app.replay_selection import (  # noqa: E402
    ReplaySelection,
    activate_saved_replay,
    request_replay,
)


WINDOW_NAME = "MIMIC Face + Gestures"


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
    voice_controller = None
    try:
        initialize_database()
        registered_faces = load_registered_face_records()
        face_detector, face_recognizer = load_face_models()

        with (
            create_pose_landmarker() as pose_landmarker,
            create_hand_landmarker() as hand_landmarker,
        ):
            camera = open_default_camera()
            if not camera.isOpened():
                raise RuntimeError("Could not open the default webcam.")

            smoother = LandmarkSmoother()
            gesture_classifier = GestureClassifier()
            thumbs_detector = ThumbsUpDetector()
            recorder = WaveLandmarkRecorder()
            hand_recorder = HandLandmarkRecorder()
            replay = WaveReplay()
            hand_replay = HandReplay()
            replay_selection = ReplaySelection()
            emotion_engine = EmotionEngine()
            character_renderer = CharacterRenderer()
            story_mode = StoryMode(
                on_gesture_cue=lambda gesture, _index: emotion_engine.gesture_detected(gesture),
                on_emotion_cue=lambda emotion, _index: emotion_engine.story_emotion_changed(emotion),
            )
            story_requested = threading.Event()

            def handle_voice_intent(intent) -> None:
                emotion_engine.voice_intent_received(intent.name)
                if intent.name == "STORY_REQUEST":
                    story_requested.set()

            copy_watcher = CopyGestureWatcher()
            copy_watching = False
            story_button = None
            clicks = queue.SimpleQueue()

            def handle_mouse(event, x, y, _flags, _data) -> None:
                if event == cv2.EVENT_LBUTTONDOWN:
                    clicks.put((x, y))

            cv2.namedWindow(WINDOW_NAME)
            cv2.setMouseCallback(WINDOW_NAME, handle_mouse)

            voice_controller = VoiceController(on_intent=handle_voice_intent)
            if not voice_controller.start():
                print(f"Voice disabled: {voice_controller.error}", file=sys.stderr)
            replay_identity = None
            started_at = time.monotonic()
            last_pose_timestamp = -1
            detected_until = 0.0
            detected_gesture = None
            recording_arm_gesture = None
            save_status = "Recording: None"
            save_status_until = 0.0
            print("Integrated wave + thumbs-up + clap detection started. Press the STORY button or SPACE, or say 'tell me a story'; Q or ESC closes.")

            while True:
                success, frame = camera.read()
                if not success:
                    raise RuntimeError("Could not read a frame from the webcam.")
                now = time.monotonic()
                analysis_frame = frame.copy()

                while not clicks.empty():
                    click = clicks.get()
                    if story_mode.active:
                        story_mode.handle_click(*click)
                    elif point_in_rect(*click, story_button):
                        story_requested.set()

                if story_requested.is_set() and not story_mode.active:
                    story_requested.clear()
                    replay.clear()
                    hand_replay.clear()
                    story_mode.start(voice_controller)

                if story_mode.active:
                    if story_mode.awaiting_gesture is not None:
                        if not copy_watching:
                            copy_watcher.reset()
                            copy_watching = True
                        image = mp.Image(
                            image_format=mp.ImageFormat.SRGB,
                            data=cv2.cvtColor(analysis_frame, cv2.COLOR_BGR2RGB),
                        )
                        last_pose_timestamp = max(
                            last_pose_timestamp + 1, int((now - started_at) * 1000)
                        )
                        pose = pose_landmarker.detect_for_video(image, last_pose_timestamp)
                        hand_result = hand_landmarker.detect_for_video(
                            image, last_pose_timestamp
                        )
                        story_mode.child_gesture(copy_watcher.update(
                            pose.pose_landmarks[0] if pose.pose_landmarks else None,
                            hands_from_result(hand_result),
                            now,
                        ))
                    else:
                        copy_watching = False
                    emotion = emotion_engine.update(now)
                    character_frame = character_renderer.render(
                        emotion,
                        width=480,
                        height=max(frame.shape[0], 480),
                        reaction=emotion_engine.active_reaction,
                        progress=emotion_engine.reaction_progress(now),
                        speaking=voice_controller.is_speaking,
                        speaking_phase=now * 3.5,
                    )
                    cv2.imshow(WINDOW_NAME, story_mode.render(frame, character_frame))
                    key = cv2.waitKeyEx(1)
                    if key != -1:
                        if key & 0xFF in (ord("q"), ord("Q")):
                            return 0
                        story_mode.handle_key(key)
                    continue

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
                    try:
                        saved_gestures = get_gestures_for_face(sole_match[0])
                        saved_gesture_status = (
                            "Saved Gesture: "
                            + ", ".join(row["gesture_name"] for row in saved_gestures)
                            if saved_gestures
                            else "Saved Gesture: None"
                        )
                    except sqlite3.Error:
                        saved_gestures = []
                        saved_gesture_status = "Saved Gesture: Database unavailable"
                        replay.clear()
                        hand_replay.clear()
                        replay_selection.reset()
                    if replay_identity != sole_match[0]:
                        replay.clear()
                        hand_replay.clear()
                        replay_selection.reset()
                        replay_identity = sole_match[0]
                        default_row = next(
                            (
                                row for gesture_name in ("wave", "thumbs_up", "clap")
                                for row in saved_gestures
                                if row["gesture_name"].lower() == gesture_name
                                and row["gesture_data"]
                            ),
                            None,
                        )
                        if default_row is not None:
                            default_name = default_row["gesture_name"].lower()
                            replay_selection.request(default_name)
                            replay_selection.activate_saved(default_name)
                elif len(faces) > 1:
                    recognition_status = "Multiple faces - ownership ambiguous"
                    saved_gesture_status = "Saved Gesture: Not retrieved"
                    replay.clear()
                    hand_replay.clear()
                    replay_selection.reset()
                    replay_identity = None
                elif faces.size:
                    recognition_status = "Unknown face"
                    saved_gesture_status = "Saved Gesture: Not retrieved"
                    replay.clear()
                    hand_replay.clear()
                    replay_selection.reset()
                    replay_identity = None
                else:
                    recognition_status = "No face detected"
                    saved_gesture_status = "Saved Gesture: Not retrieved"
                    replay.clear()
                    hand_replay.clear()
                    replay_selection.reset()
                    replay_identity = None

                owner_id = sole_match[0] if sole_match else None
                emotion_engine.set_user_present(sole_match is not None, now)
                if recorder.set_owner(owner_id):
                    if recording_arm_gesture is not None:
                        replay_selection.fail(recording_arm_gesture)
                        recording_arm_gesture = None
                    save_status = "Recording cancelled - face ownership changed"
                    save_status_until = now + DETECTION_MESSAGE_SECONDS
                if hand_recorder.set_owner(owner_id):
                    replay_selection.fail("thumbs_up")
                    save_status = "Recording cancelled - face ownership changed"
                    save_status_until = now + DETECTION_MESSAGE_SECONDS

                rgb = cv2.cvtColor(analysis_frame, cv2.COLOR_BGR2RGB)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                pose_timestamp = max(
                    last_pose_timestamp + 1, int((now - started_at) * 1000)
                )
                last_pose_timestamp = pose_timestamp
                pose = pose_landmarker.detect_for_video(image, pose_timestamp)
                hand_result = hand_landmarker.detect_for_video(image, pose_timestamp)
                detected_hands = hands_from_result(hand_result)
                hand_recorder.observe(detected_hands, now)
                thumbs_side = thumbs_detector.update(
                    detected_hands, now
                )
                suppressed_wave_sides = (
                    thumbs_detector.confirming_sides | thumbs_detector.released_sides
                )
                gesture_name = None
                detected_side = None
                arms = {"left": None, "right": None}
                wrists = {"left": None, "right": None}
                if pose.pose_landmarks:
                    landmarks = pose.pose_landmarks[0]
                    reliable = {
                        index for index in (*LEFT_ARM, *RIGHT_ARM)
                        if landmark_is_reliable(landmarks[index])
                    }
                    smoothed = smoother.update(landmarks, reliable)
                    arms["left"] = reliable_arm_points(landmarks, smoothed, LEFT_ARM)
                    arms["right"] = reliable_arm_points(landmarks, smoothed, RIGHT_ARM)
                    wrists["left"] = reliable_wrist_point(landmarks, smoothed, LEFT_ARM)
                    wrists["right"] = reliable_wrist_point(landmarks, smoothed, RIGHT_ARM)
                    for side in ("left", "right"):
                        recorder.observe(side, arms[side], now)
                    gesture_name, detected_side = gesture_classifier.update(
                        wrists["left"],
                        wrists["right"],
                        now,
                        suppressed_wave_sides,
                    )
                    draw_arm(frame, arms["left"], (0, 255, 0))
                    draw_arm(frame, arms["right"], (255, 180, 0))
                else:
                    smoother.reset()
                    gesture_classifier.update(
                        None, None, now, suppressed_wave_sides
                    )

                if (
                    gesture_classifier.clap_owns_classifier
                    or gesture_name == "clap"
                ):
                    thumbs_detector.cancel_all("CLAP owns classifier")
                    thumbs_side = None
                elif thumbs_side is not None:
                    gesture_classifier.reset_wave_sides({thumbs_side})
                    gesture_name = "thumbs_up"
                    detected_side = thumbs_side

                if recorder.cancel_if_tracking_lost(now):
                    if recording_arm_gesture is not None:
                        replay_selection.fail(recording_arm_gesture)
                        recording_arm_gesture = None
                    save_status = "Recording cancelled - pose landmarks lost"
                    save_status_until = now + DETECTION_MESSAGE_SECONDS

                if gesture_name is not None:
                    emotion_engine.gesture_detected(gesture_name, now)
                    detected_gesture = gesture_name
                    detected_until = now + DETECTION_MESSAGE_SECONDS
                    if sole_match:
                        face_id, name = sole_match
                        request_replay(
                            replay_selection, gesture_name, replay, hand_replay
                        )
                        if gesture_name == "thumbs_up":
                            started = hand_recorder.start(
                                detected_side, face_id, now
                            )
                        else:
                            recording_sides = (
                                ("left", "right")
                                if gesture_name == "clap"
                                else detected_side
                            )
                            started = recorder.start(
                                recording_sides, face_id, now
                            )
                            if started:
                                recording_arm_gesture = gesture_name
                        if started:
                            label = gesture_name.replace("_", " ")
                            save_status = f"Recording: {label} for {name}"
                        else:
                            replay_selection.fail(gesture_name)
                            label = gesture_name.replace("_", " ").title()
                            save_status = f"{label} not saved - recording unavailable"
                    else:
                        label = gesture_name.replace("_", " ").title()
                        save_status = (
                            f"{label} not saved - one recognized face required"
                        )
                    save_status_until = now + DETECTION_MESSAGE_SECONDS

                completed = recorder.finish_if_ready(now)
                if completed is not None:
                    face_id, sequence = completed
                    completed_gesture = recording_arm_gesture or "wave"
                    recording_arm_gesture = None
                    try:
                        add_gesture(
                            face_id,
                            completed_gesture,
                            serialize_landmark_sequence(sequence),
                        )
                        activate_saved_replay(
                            replay_selection,
                            completed_gesture,
                            replay,
                            hand_replay,
                        )
                        recorded_name = next(
                            (name for known_id, name in matches if known_id == face_id),
                            "recognized person",
                        )
                        save_status = (
                            f"Saved {len(sequence)} {completed_gesture} landmarks "
                            f"for {recorded_name}"
                        )
                    except (sqlite3.Error, LookupError, ValueError, OSError):
                        replay_selection.fail(completed_gesture)
                        label = completed_gesture.replace("_", " ").title()
                        save_status = f"{label} not saved - database write failed"
                    save_status_until = now + DETECTION_MESSAGE_SECONDS

                hand_completed = hand_recorder.finish_if_ready(now)
                if hand_completed is not None:
                    face_id, sequence = hand_completed
                    try:
                        add_gesture(
                            face_id,
                            "thumbs_up",
                            serialize_hand_sequence(sequence),
                        )
                        activate_saved_replay(
                            replay_selection, "thumbs_up", replay, hand_replay
                        )
                        recorded_name = next(
                            (name for known_id, name in matches if known_id == face_id),
                            "recognized person",
                        )
                        save_status = (
                            f"Saved {len(sequence)} thumbs-up landmarks "
                            f"for {recorded_name}"
                        )
                    except (sqlite3.Error, LookupError, ValueError, OSError):
                        replay_selection.fail("thumbs_up")
                        save_status = "Thumbs up not saved - database write failed"
                    save_status_until = now + DETECTION_MESSAGE_SECONDS

                gesture_status = (
                    "Current Gesture: "
                    f"{detected_gesture.replace('_', ' ').upper()} DETECTED"
                    if now < detected_until
                    else "Current Gesture: None"
                )
                draw_integration_status(
                    frame,
                    recognition_status,
                    saved_gesture_status,
                    gesture_status,
                    save_status if now < save_status_until else "Recording: None",
                )
                replay_frame = None
                if sole_match and replay_selection.active_gesture is not None:
                    gesture_row = get_gesture_for_face(
                        sole_match[0], replay_selection.active_gesture
                    )
                    if (
                        gesture_row is not None
                        and gesture_row["gesture_data"]
                        and replay_selection.allows_rendering(
                            gesture_row["gesture_name"]
                        )
                    ):
                        token = (gesture_row["id"], gesture_row["created_at"])
                        if replay_selection.uses_hand_renderer:
                            if hand_replay.start_once(
                                token,
                                gesture_row["gesture_data"],
                                sole_match[1],
                                now,
                            ):
                                replay_frame = hand_replay.frame(now, frame.shape[0])
                            else:
                                replay_selection.fail("thumbs_up")
                        else:
                            if replay.start_once(
                                token,
                                gesture_row["gesture_data"],
                                sole_match[1],
                                now,
                                gesture_row["gesture_name"].lower(),
                            ):
                                replay_frame = replay.frame(now, frame.shape[0])
                            else:
                                replay_selection.fail(
                                    gesture_row["gesture_name"].lower()
                                )
                emotion = emotion_engine.update(now)
                character_frame = character_renderer.render(
                    emotion,
                    width=400,
                    height=frame.shape[0],
                    reaction=emotion_engine.active_reaction,
                    progress=emotion_engine.reaction_progress(now),
                    speaking=voice_controller.is_speaking,
                    speaking_phase=now * 3.5,
                )
                display_frame = compose_display(
                    frame,
                    character_frame,
                    replay_frame,
                    replay_status=replay_selection.status,
                    replay_gesture=(
                        replay_selection.active_gesture
                        or replay_selection.desired_gesture
                    ),
                    voice_status=voice_controller.status.value,
                    voice_message=voice_controller.visible_message(now),
                )
                story_button = draw_story_button(display_frame)
                cv2.imshow(WINDOW_NAME, display_frame)
                key = cv2.waitKeyEx(1)
                if key & 0xFF in (ord("s"), ord("S"), ord(" ")):
                    replay.clear()
                    hand_replay.clear()
                    story_mode.start(voice_controller)
                elif key & 0xFF in (ord("q"), ord("Q"), 27):
                    return 0
    except (sqlite3.Error, FileNotFoundError, LookupError, OSError, RuntimeError, cv2.error) as error:
        print(f"Error: Integrated flow failed: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 0
    finally:
        if "story_mode" in locals():
            story_mode.close()
        if voice_controller is not None:
            voice_controller.stop()
        if camera is not None:
            camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    raise SystemExit(main())
