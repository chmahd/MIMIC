# MIMIC

MIMIC is a final year project workspace integrating YuNet/SFace face identity,
MediaPipe pose tracking, wave recording, SQLite persistence, and replay.

## Setup

Run these commands from the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If OpenCV 5 was installed earlier, reinstall the pinned dependency:

```powershell
python -m pip install --force-reinstall -r requirements.txt
```

## Run Camera Test

```powershell
python tests\camera_test.py
```

The camera preview opens the default Windows webcam. Press `Q` or `ESC` while
the preview window is active to close it safely.

## Run Face Detection

```powershell
python face\face_detection.py
```

The face detection preview opens the default Windows webcam, detects visible
faces using OpenCV's Haar Cascade classifier, draws a rectangle around each
face, and displays `Face Detected` above each detection. Press `Q` or `ESC`
while the preview window is active to close it safely.

## Register a Face

```powershell
python face\register_face.py
```

Enter the person's name before the camera opens. The preview requires exactly
one visible face. Press `S` to create and store the face encoding, or press `Q`
or `ESC` to cancel. Registering an existing name requires explicit confirmation
before its stored encoding is replaced.

Registration uses OpenCV Zoo's `face_detection_yunet_2023mar.onnx` to detect a
face and its five landmarks. OpenCV's `FaceRecognizerSF.alignCrop()` uses those
landmarks to align the face before `face_recognition_sface_2021dec.onnx`
produces a 128-value `float32` SFace embedding. The embedding is serialized as
a NumPy binary value and stored in the existing SQLite `faces.encoding` BLOB.

## Recognize Faces

```powershell
python face\recognize_face.py
```

The live preview uses YuNet landmarks to align every visible face and SFace
cosine similarity to compare it with registered embeddings. It labels matched
people by name and all unmatched faces as `Unknown`. Press `Q` or `ESC` to
close safely.

Both ONNX files under `data/models/` were downloaded unchanged from these
official OpenCV Zoo locations:

- [face_detection_yunet_2023mar.onnx](https://github.com/opencv/opencv_zoo/blob/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx)
  (`SHA-256: 8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4`)
- [face_recognition_sface_2021dec.onnx](https://github.com/opencv/opencv_zoo/blob/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx)
  (`SHA-256: 0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79`)

## Run Body Tracking

```powershell
python tracking\pose_tracking.py
```

The body tracking preview uses the existing MediaPipe Pose Landmarker Full
model to track one person, draw the major body joints, and display tracking
status and FPS. Press `Q` or `ESC` while the preview window is active to close
it safely.

## Run Gesture Detection

```powershell
python gestures\gesture_detection.py
```

Raise either wrist above its shoulder and move it left and right repeatedly to
detect a wave. The preview shows arm state, detection feedback, and FPS. Press
`Q` or `ESC` while the preview window is active to close safely.

## Run Integrated Face + Gesture Retrieval and Wave Saving

```powershell
python app\app.py
```

The integrated preview opens the webcam once, recognizes faces with YuNet and
SFace, and runs the existing MediaPipe wave detector on each corresponding
frame. When exactly one registered person is recognized, the preview retrieves
and displays gesture labels linked to that person's database face id. A wave is
saved to SQLite only when exactly one face is visible and it matches a
registered face.

The recorder reuses the smoothed MediaPipe pose output and samples only the
triggering arm's shoulder, elbow, and wrist at up to 20 Hz. Detection starts a
short recording made from up to one second of pre-roll plus half a second of
post-roll, capped at 30 samples. Each sample contains relative time, arm side,
and normalized x/y coordinates; no camera frame or face image is stored. The
NumPy `float32` array is serialized with pickling disabled into
`gestures.gesture_data`. A later wave updates the existing person's `wave` row
instead of inserting a duplicate.

Recording pose history is scoped to the sole recognized face and is cleared
when that person leaves or ownership becomes unknown or ambiguous. Brief pose
landmark dropouts are tolerated, while sustained loss cancels an active
recording. Invalid/non-finite landmark samples are ignored and database read or
write errors are reported in the preview without assigning data to another
person.

When exactly one registered person is visible and their saved wave has valid
landmark data, a side panel animates the stored shoulder-elbow-wrist stick arm
using the recorded timing. It shows the gesture, person's name, and frame
progress, and does not restart every camera frame. Missing, empty, or malformed
data displays `Replay unavailable` while the saved gesture label remains
visible. Unknown or multiple faces never retrieve or replay another person's
gesture. Press `Q` or `ESC` to close safely.

## Initialize Database

```powershell
python database\init_db.py
```

This creates `mimic.db` in the repository root with the initial `faces` and
`gestures` tables.

## Run Database Test

```powershell
python tests\database_test.py
```

The database test initializes the schema, verifies face-specific read-only
gesture retrieval (including empty results), prints `PASS` or `FAIL`, and
cleans up its sample rows before exiting.

## Run Non-Camera Tests

```powershell
python tests\database_test.py
python tests\face_recognition_test.py
python tests\gesture_detection_test.py
python tests\gesture_replay_test.py
```

The replay tests cover safe landmark serialization, the stored array shape,
bounded pre/post-roll recording, malformed data, coordinate scaling, and
GUI-independent replay frame generation. The database test verifies that a
second wave save updates the existing row and does not create a duplicate.
