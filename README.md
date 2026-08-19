# MIMIC

MIMIC is a final year project workspace. The current milestone adds a basic
OpenCV webcam test and Haar Cascade face detection.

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

## Run Body Tracking

```powershell
python tracking\pose_tracking.py
```

The body tracking preview uses the existing MediaPipe Pose Landmarker Full
model to track one person, draw the major body joints, and display tracking
status and FPS. Press `Q` or `ESC` while the preview window is active to close
it safely.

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

The database test initializes the schema, inserts and reads one temporary face,
inserts and reads one linked temporary gesture, prints `PASS` or `FAIL`, and
cleans up its sample rows before exiting.
