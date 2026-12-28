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
from face.face_encoding import (  # noqa: E402
    create_face_encoding,
    detect_faces,
    load_face_models,
    serialize_encoding,
)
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
from safety.parent_screen import ParentScreen  # noqa: E402
from safety.parent_settings import ParentSettings, PlayTimer  # noqa: E402
from safety.resting_view import draw_camera_sign, render_resting_view  # noqa: E402
from stories.copy_check import CopyGestureWatcher  # noqa: E402
from stories.copy_game import CopyGame  # noqa: E402
from stories.story_mode import (  # noqa: E402
    StoryMode,
    draw_home_buttons,
    point_in_rect,
)
from stories.visit import VisitStarter  # noqa: E402
from tracking.pose_tracking import (  # noqa: E402
    LandmarkSmoother,
    create_pose_landmarker,
    landmark_is_reliable,
    open_default_camera,
)
from voice.voice_controller import (  # noqa: E402
    CAMERA_OFF_PLAY,
    RESPONSES,
    VoiceController,
)
from app.replay_selection import (  # noqa: E402
    ReplaySelection,
    activate_saved_replay,
    request_replay,
)


WINDOW_NAME = "MIMIC Face + Gestures"
# The copy game ends quietly when nobody has been in view for this long.
CHILD_LEFT_SECONDS = 12.0
PRESENCE_CHECK_SECONDS = 0.5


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
            settings = ParentSettings()
            play_timer = PlayTimer(settings)
            parent_screen = ParentScreen(
                settings, play_timer,
                encode_face=lambda picture, face: serialize_encoding(
                    create_face_encoding(picture, face, face_recognizer)
                ),
            )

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
                can_see=lambda: settings.camera_enabled,
            )
            copy_game = CopyGame(
                on_gesture_cue=lambda gesture, _index: emotion_engine.show_gesture(gesture),
                on_emotion_cue=lambda emotion, _index: emotion_engine.story_emotion_changed(emotion),
            )
            visit = VisitStarter()
            story_requested = threading.Event()
            play_requested = threading.Event()

            def current_activity() -> StoryMode | None:
                return next((item for item in (story_mode, copy_game) if item.active), None)


            def handle_voice_intent(intent) -> None:
                emotion_engine.voice_intent_received(intent.name)
                if intent.name == "STORY_REQUEST":
                    story_requested.set()
                elif intent.name == "PLAY_REQUEST":
                    play_requested.set()

            copy_watcher = CopyGestureWatcher()
            copy_watching = False
            child_seen_at = 0.0
            presence_checked_at = 0.0
            buttons = {}
            said_goodbye = False
            was_quiet = False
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

            def stop_everything() -> None:
                """Silence and still MIMIC at once, whatever it was doing."""
                nonlocal recording_arm_gesture
                story_requested.clear()
                play_requested.clear()
                visit.skip(time.monotonic())
                story_mode.stop()
                copy_game.stop()
                voice_controller.cancel_speech()
                replay.clear()
                hand_replay.clear()
                replay_selection.reset()
                recorder.set_owner(None)
                hand_recorder.set_owner(None)
                recording_arm_gesture = None
                emotion_engine.active_reaction = None

            def open_parent_screen() -> None:
                stop_everything()
                parent_screen.open()

            def press_button(x: int, y: int) -> None:
                if parent_screen.is_open:
                    parent_screen.handle_click(x, y)
                elif (activity := current_activity()) is not None:
                    if point_in_rect(x, y, activity.stop_button):
                        stop_everything()
                elif point_in_rect(x, y, buttons.get("play")):
                    play_requested.set()
                elif point_in_rect(x, y, buttons.get("story")):
                    story_requested.set()
                elif point_in_rect(x, y, buttons.get("stop")):
                    stop_everything()
                elif point_in_rect(x, y, buttons.get("parent")):
                    open_parent_screen()

            def press_key(key: int) -> bool:
                """Run a keyboard shortcut; return True when the app should close."""
                pressed = chr(key & 0xFF).lower() if key != -1 else ""
                if pressed in ("s", " ") and "story" in buttons:
                    story_requested.set()
                elif pressed == "g" and "play" in buttons:
                    play_requested.set()
                elif pressed == "b":
                    stop_everything()
                elif pressed == "p":
                    open_parent_screen()
                return pressed in ("q", "\x1b")

            def resting_view(title: str, detail: str, now: float):
                return render_resting_view(
                    character_renderer.render(
                        emotion_engine.update(now), width=320, height=400,
                        reaction=emotion_engine.active_reaction,
                        progress=emotion_engine.reaction_progress(now),
                        speaking=voice_controller.is_speaking,
                        speaking_phase=now * 3.5,
                    ),
                    title, detail,
                )

            started_at = time.monotonic()
            last_pose_timestamp = -1
            detected_until = 0.0
            detected_gesture = None
            recording_arm_gesture = None
            save_status = "Recording: None"
            save_status_until = 0.0
            print("Integrated wave + thumbs-up + clap detection started. Press PLAY (G) or STORY (SPACE), or say 'let's play' or 'tell me a story'; Q or ESC closes.")

            while True:
                now = time.monotonic()
                while not clicks.empty():
                    press_button(*clicks.get())

                if parent_screen.faces_changed:
                    parent_screen.faces_changed = False
                    registered_faces = load_registered_face_records()
                    replay_identity = None

                activity = current_activity()
                time_over = play_timer.is_over and activity is None
                quiet = parent_screen.is_open or time_over
                if quiet:
                    voice_controller.pause_listening()
                elif was_quiet:
                    voice_controller.resume_listening()
                was_quiet = quiet

                # The camera is released, not just ignored, when MIMIC may not look.
                camera_wanted = settings.camera_enabled and (
                    not quiet or parent_screen.wants_camera
                )
                if camera is not None and not camera_wanted:
                    camera.release()
                    camera = None
                    emotion_engine.set_user_present(False, now)
                elif camera is None and camera_wanted:
                    camera = open_default_camera()
                    if not camera.isOpened():
                        raise RuntimeError("Could not open the default webcam.")

                if parent_screen.is_open:
                    play_timer.tick(False)
                    visit.hold(now)
                    buttons = {}
                    if parent_screen.wants_camera and camera is not None:
                        success, frame = camera.read()
                        if not success:
                            raise RuntimeError("Could not read a frame from the webcam.")
                        parent_screen.show_camera(frame, detect_faces(frame, face_detector))
                    cv2.imshow(WINDOW_NAME, parent_screen.render())
                    key = cv2.waitKeyEx(20)
                    if key != -1:
                        parent_screen.handle_key(key)
                    continue

                if time_over:
                    play_timer.tick(False)
                    story_requested.clear()
                    play_requested.clear()
                    if not said_goodbye:
                        said_goodbye = True
                        voice_controller.speak_response(RESPONSES["GOODBYE"])
                    view = resting_view("Play time is over", "See you tomorrow!", now)
                    draw_camera_sign(view, False)
                    buttons = draw_home_buttons(view, 640, ("parent",))
                    cv2.imshow(WINDOW_NAME, view)
                    if press_key(cv2.waitKeyEx(20)):
                        return 0
                    continue
                said_goodbye = False

                if camera is not None:
                    success, frame = camera.read()
                    if not success:
                        raise RuntimeError("Could not read a frame from the webcam.")
                else:
                    frame = np.full((480, 640, 3), (43, 29, 53), np.uint8)
                analysis_frame = frame.copy()

                if activity is None and play_requested.is_set() and camera is None:
                    # The game needs the camera; a story does not.
                    play_requested.clear()
                    voice_controller.speak_response(CAMERA_OFF_PLAY)
                    story_requested.set()
                if activity is None and (story_requested.is_set() or play_requested.is_set()):
                    replay.clear()
                    hand_replay.clear()
                    if story_requested.is_set():
                        story_mode.start(voice_controller)
                    else:
                        copy_game.start(voice_controller)
                    story_requested.clear()
                    play_requested.clear()
                    child_seen_at = now
                    activity = current_activity()

                if activity is not None:
                    play_timer.tick(True)
                    visit.hold(now)
                    if activity is copy_game and now - presence_checked_at >= PRESENCE_CHECK_SECONDS:
                        presence_checked_at = now
                        if camera is not None and len(detect_faces(analysis_frame, face_detector)):
                            child_seen_at = now
                        elif now - child_seen_at >= CHILD_LEFT_SECONDS:
                            copy_game.stop()
                            continue
                    if activity.awaiting_gesture is not None and camera is not None:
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
                        activity.child_gesture(copy_watcher.update(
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
                    draw_camera_sign(frame, camera is not None)
                    cv2.imshow(WINDOW_NAME, activity.render(frame, character_frame))
                    key = cv2.waitKeyEx(1)
                    if key != -1:
                        if key & 0xFF in (ord("q"), ord("Q")):
                            return 0
                        if key & 0xFF in (ord("b"), ord("B"), ord(" "), 27):
                            stop_everything()
                    continue

                if camera is None:
                    play_timer.tick(False)
                    view = resting_view(
                        "My eyes are closed", "The camera is off. Stories still work.", now
                    )
                    draw_camera_sign(view, False)
                    buttons = draw_home_buttons(view, 640, ("story", "stop", "parent"))
                    cv2.imshow(WINDOW_NAME, view)
                    if press_key(cv2.waitKeyEx(20)):
                        return 0
                    continue

                faces = detect_faces(analysis_frame, face_detector)
                play_timer.tick(len(faces) > 0)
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
                if visit.update(owner_id, now):
                    # MIMIC starts the play by itself: once per visit, by name.
                    replay.clear()
                    hand_replay.clear()
                    child_seen_at = now
                    copy_game.start(voice_controller, name=sole_match[1])
                    continue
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
                draw_camera_sign(frame, True)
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
                buttons = draw_home_buttons(display_frame)
                cv2.imshow(WINDOW_NAME, display_frame)
                if press_key(cv2.waitKeyEx(1)):
                    return 0
    except (sqlite3.Error, FileNotFoundError, LookupError, OSError, RuntimeError, cv2.error) as error:
        print(f"Error: Integrated flow failed: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 0
    finally:
        if "story_mode" in locals():
            story_mode.close()
        if "copy_game" in locals():
            copy_game.close()
        if "play_timer" in locals():
            play_timer.save()
        if voice_controller is not None:
            voice_controller.stop()
        if camera is not None:
            camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    raise SystemExit(main())
