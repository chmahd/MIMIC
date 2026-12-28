# MIMIC

## Overview

MIMIC is a Final Year Project (FYP): a companion toy for children aged 2–4. It knows the child, plays a copy game (wave, clap, thumbs up), and tells short stories. This repository is the laptop version. It has not yet been tested with children.

## Key Features

- Copy game that greets a known child by name and starts by itself once per visit
- Parent screen with PIN: add a child, camera off, daily play time, delete data
- Accuracy and speed measurement tool
- Real-time webcam processing
- Face registration and recognition with YuNet and SFace
- Body tracking with MediaPipe
- Wave detection and landmark-based gesture recording
- SQLite identity and gesture linking
- Saved gesture retrieval and landmark replay
- Safety handling for unknown and multiple faces
- Automated non-camera tests for core behavior
- Built-in offline Story Mode with three short stories for ages 2–4, with a “can you wave too?” moment

## How It Works

1. The camera supplies frames to the integrated runtime.
2. YuNet detects faces and facial landmarks.
3. SFace creates an embedding and compares it with registered identities.
4. MediaPipe Pose tracks body landmarks for the recognized person.
5. `WaveDetector` identifies a raised hand moving horizontally with repeated direction changes.
6. The recorder captures the triggering arm's shoulder, elbow, and wrist motion.
7. SQLite stores the recording against the recognized person's `face_id`.
8. Later recognition retrieves that person's saved gesture.
9. The replay renderer animates the stored landmarks.

```text
Camera -> YuNet face detection -> SFace embedding/recognition
       -> MediaPipe pose tracking -> wave detection -> landmark recording
       -> SQLite save -> gesture retrieval -> replay
```

## Architecture

```mermaid
flowchart TB
    Webcam[Webcam] --> App[app/app.py<br/>Integrated runtime]

    subgraph Face[Face Pipeline]
        YuNet[YuNet<br/>face detection] --> SFace[SFace<br/>embedding and recognition]
        Faces[(SQLite faces)] -->|stored encoding| SFace
    end

    subgraph Pose[Pose and Gesture Pipeline]
        MediaPipe[MediaPipe Pose] --> Wave[WaveDetector] --> Recorder[Landmark Recorder]
    end

    subgraph Retrieval[Gesture Retrieval and Replay]
        Gestures[(SQLite gestures)] --> Renderer[Replay Renderer]
    end

    App --> YuNet
    App --> MediaPipe
    SFace -->|recognized face_id| App
    App -->|recognized face_id| Recorder
    Recorder -->|gesture_data and face_id| Gestures
    Faces -->|faces.id = gestures.face_id| Gestures
    Renderer --> App
```

See [docs/architecture.md](docs/architecture.md) for the expanded architecture, runtime flow, database relationship, and recording/replay sequence.

## Project Structure

```text
MIMIC/
|-- app/
|   `-- app.py                    # Integrated recognition, recording, retrieval, and replay
|-- face/
|   |-- face_detection.py         # Webcam helper and standalone detection preview
|   |-- face_encoding.py          # YuNet/SFace loading, embeddings, and serialization
|   |-- register_face.py          # Registers or replaces one face embedding
|   `-- recognize_face.py         # Recognizes registered faces
|-- tracking/
|   `-- pose_tracking.py          # MediaPipe tracking and landmark smoothing
|-- gestures/
|   |-- gesture_detection.py      # WaveDetector and standalone wave preview
|   `-- gesture_replay.py         # Recording, serialization, and replay rendering
|-- stories/
|   |-- story_mode.py             # Automatic local stories, buttons, and copy moments
|   |-- copy_game.py              # Stand-alone copy game
|   |-- visit.py                  # Starts the game by itself, once per visit
|   `-- copy_check.py             # Camera check for the gesture a child copies
|-- safety/                       # Parent PIN, child profiles, camera switch, and play time
|-- evaluation/                   # Accuracy and speed measurement
|-- voice/                        # Offline recognition, intents, and speech output
|-- database/
|   |-- init_db.py                # Creates the SQLite schema
|   `-- database_manager.py       # Face and gesture persistence helpers
|-- tests/                        # Non-camera automated tests
|-- data/models/                  # Pretrained YuNet, SFace, and MediaPipe models
`-- requirements.txt              # Python dependencies
```

## Technologies

- Python
- OpenCV
- OpenCV Zoo YuNet
- OpenCV Zoo SFace
- MediaPipe Tasks Vision
- NumPy
- SQLite

## Models

MIMIC uses established pretrained, open-source computer-vision models rather than training every component from scratch:

- **YuNet** detects faces and five-point facial landmarks.
- **SFace** creates face embeddings and performs similarity-based recognition.
- **MediaPipe Pose Landmarker** produces body landmarks for tracking and gesture analysis.

The existing model provenance is preserved:

- [YuNet model](https://github.com/opencv/opencv_zoo/blob/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx) — SHA-256 `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4`
- [SFace model](https://github.com/opencv/opencv_zoo/blob/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx) — SHA-256 `0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79`

## Database Design

SQLite stores identities in `faces` and learned gestures in `gestures`. Their foreign-key relationship is `faces.id -> gestures.face_id`.

- `faces.encoding` stores the safely serialized NumPy SFace embedding.
- `faces.age` stores the age chosen by the parent, or nothing for an adult tester.
- `gestures.gesture_name` stores the gesture label: `wave`, `clap`, or `thumbs_up`.
- `gestures.gesture_data` stores the serialized motion-landmark sequence.

No raw camera frame is required for gesture recording. Private local database contents are not included in this documentation.

## Gesture Recording Format

A recording is safely serialized with NumPy pickling disabled. After validation, it is a `float32` array with shape `(N, 8)`, where `N` is at most 30 samples. Positions use normalized image coordinates.

| Column | Value |
|---:|---|
| 0 | `relative_time_seconds` |
| 1 | `arm_side` (`0` left, `1` right) |
| 2 | `shoulder_x` |
| 3 | `shoulder_y` |
| 4 | `elbow_x` |
| 5 | `elbow_y` |
| 6 | `wrist_x` |
| 7 | `wrist_y` |

## Wave Detection

The hand must be raised above its shoulder and move far enough horizontally. Direction reversals are counted within a three-second detection window, and a cooldown reduces duplicate triggers. Brief tracking gaps are tolerated; unreliable landmarks do not produce samples.

## Setup

From the repository root in Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The application initializes the database when needed. It can also be initialized explicitly:

```powershell
python database\init_db.py
```

Start MIMIC, press `PARENT`, choose a PIN, and add a child:

```powershell
python app\app.py
```

`python face\register_face.py` still registers a face from the command line.

Press `Q` or `Esc` in a preview window to close it safely.

## Copy Game

- **Starts by itself** about one second after MIMIC recognizes one enrolled child: it says “Hello Hira!” and begins. It does this once per visit; a new visit starts after 60 seconds away. Unknown people and groups start nothing. It also starts with the `PLAY` button, `G`, or by saying `let's play`.
- **Play:** MIMIC says a short line, shows the gesture on screen, waits up to eight seconds, and praises a copy. Without a copy it shows the gesture once more, then says “That was fun! Let's go on.” It never says the child was wrong.
- **Ends** after three gestures, on `STOP`, or quietly when nobody has been in view for 12 seconds. Nothing from the copy check is saved.
- With the camera off the game cannot see a copy, so MIMIC offers a story instead.

A name is spoken by the computer voice unless a clip exists. Make one with `python voice\make_clips.py ... --say "Hello Hira!"`. Do not commit a child's name.

## Story Mode

Story Mode is designed for children aged 2–4. It includes three fixed stories stored locally, each with six short parts, short sentences, and everyday words. It has been tested with automated tests only, not yet with children.

- **Start:** press the large `STORY` button on the screen, press `Space`, or say `tell me a story`, `tell a story`, or `story time`. The button matters because speech recognition is unreliable for very young voices. `S` also works.
- **During the story:** MIMIC narrates slowly in an offline voice, changes expression, and waves. After a question it stays quiet for a moment so the child can answer.
- **Copy moment:** MIMIC waves, asks “Can you wave too?”, and watches with the camera for up to eight seconds. If it sees a wave it says “Great job!”. If not, it says “That was fun! Let's go on.” It never tells the child they were wrong. Nothing from this check is recorded or saved.
- **Stop:** press the large `STOP` button, `Space`, `B`, or `Esc` at any time.

Stories rotate, so the same one is never told twice in a row. Recognition uses local Faster Whisper and narration uses local `pyttsx3`, so no cloud service or API is required.

## Safety and Parent Controls

- **STOP** is on screen whenever MIMIC can speak or play. It ends voice, story, replay, and recording at once, and never needs a PIN. `B` does the same.
- **PARENT** (or `P`) opens the parent screen. The first use asks for a 4-digit PIN; five wrong PINs lock it for 30 seconds. A forgotten PIN is removed with `python safety\reset_pin.py`.
- **Camera off** releases the camera, so MIMIC cannot see. Stories still work and skip the copy moment. The picture always says `CAMERA ON` or `CAMERA OFF`.
- **Play time** can be limited from 5 to 120 minutes a day. A story in progress finishes, then MIMIC says goodbye, turns the camera off, and starts nothing new until the next day. Time counts while a face is visible or a story plays.
- **Add a child** asks for a nickname and age, then saves face numbers when exactly one face is visible. No photo is saved.
- **Delete a child** removes the name, age, face numbers, and movement recordings, and overwrites them in the database file.

All settings stay on this device. The PIN is stored only in protected form.

## Talking With MIMIC

MIMIC only says fixed lines the team has written and checked; it does not generate free conversation. It answers greetings, `how are you`, `what's your name`, `I love you`, `thank you`, `bye`, and requests for a wave, clap, thumbs up, or story.

When it does not understand a phrase it asks “Hmm! Do you want a story?”, and `yes` starts one. After two misses in a row it stays quiet until it hears something it knows, so a television does not keep it talking.

Fixed lines are played from natural-sounding clips in `voice/clips`, so no internet is needed. They were made once with an artificial voice; a person's recording can replace any of them: see [voice/clips/README.md](voice/clips/README.md). Lines without a clip use the computer voice.

## Usage

```powershell
# Face registration
python face\register_face.py

# Face recognition
python face\recognize_face.py

# Body tracking
python tracking\pose_tracking.py

# Wave detection
python gestures\gesture_detection.py

# Integrated MIMIC
python app\app.py
```

## Measuring Accuracy and Speed

```powershell
python evaluation\accuracy_test.py gestures A1      # person A1: 5 trials of each gesture + sitting still
python evaluation\accuracy_test.py faces Faris      # an enrolled person, 20 trials
python evaluation\accuracy_test.py faces unknown    # someone who is not enrolled, 20 trials
python evaluation\accuracy_test.py speed            # time per camera picture
python evaluation\accuracy_test.py report           # tables with counts
```

Codes start with `A` for adults and `C` for children, and the two are reported apart. Trials are saved in `evaluation/results.csv` on the tester's computer only; no picture is saved. **No accuracy has been measured yet.** Test children only with written parent consent and the required approval.

## Testing

These automated tests do not require a camera:

```powershell
python tests\database_test.py
python tests\face_recognition_test.py
python tests\gesture_detection_test.py
python tests\gesture_replay_test.py
python tests\story_mode_test.py
python tests\parent_safety_test.py
python tests\copy_game_test.py
python tests\accuracy_report_test.py
python tests\voice_replies_test.py
```

Syntax compilation:

```powershell
python -m compileall -q app database face gestures stories tracking voice safety evaluation tests
```

## Runtime Safety / Edge Cases

- **No face:** no identity is assigned and saved gestures are not retrieved.
- **Unknown face:** the person cannot own a recording.
- **Multiple faces:** ownership is ambiguous, so saving and retrieval are disabled.
- **Missing gesture:** no saved gesture is reported.
- **Malformed `gesture_data`:** invalid data is rejected and replay is unavailable.
- **Face ownership change during recording:** history is cleared and recording is cancelled.
- **Temporary or sustained pose loss:** brief loss is tolerated; sustained loss cancels recording.
- **Database read/write failure:** failure is reported without assigning data to another person.
- **Camera failure:** startup and read errors produce a clear error and safe cleanup.

## Current Limitations

- The system supports three gestures: wave, clap, and thumbs up.
- Accuracy and speed have not been measured, and nothing has been tested with children.
- Replay visualizes landmarks rather than raw video.
- Recognition depends on lighting, camera quality, and face visibility.
- Multi-person gesture ownership is intentionally restricted for safety.
- The implementation is desktop- and webcam-based.

## Future Work

- Running on the toy hardware
- More gesture types
- Richer replay and visualization
- Simultaneous multi-user gesture handling
- A parent phone app
- Gesture comparison and scoring
- Improved robustness and performance

## Contributors

See the repository's GitHub contributors page for project contributors.
