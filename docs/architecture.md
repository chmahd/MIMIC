# MIMIC Architecture

MIMIC combines identity, pose tracking, gesture detection, persistence, and replay in one webcam runtime. `app/app.py` coordinates the components while keeping ownership explicit through `face_id`.

## Component Architecture

```mermaid
flowchart TB
    User[User] --> Webcam[Default Windows webcam] --> Runtime[app/app.py<br/>Integrated runtime]

    subgraph FacePipeline[Face Pipeline]
        Frames[Camera frame] --> YuNet[YuNet detector<br/>face and five landmarks]
        YuNet --> SFace[SFace<br/>alignment and embedding]
        FaceStore[(faces table<br/>id, name, encoding)] -->|registered encodings| SFace
        SFace -->|best match or Unknown| Identity[Identity decision]
    end

    subgraph GesturePipeline[Pose and Gesture Pipeline]
        Pose[MediaPipe Pose Landmarker] --> Smoother[LandmarkSmoother]
        Smoother --> Arms[Reliable arm points]
        Arms --> Detector[WaveDetector]
        Arms --> Recorder[WaveLandmarkRecorder]
        Detector -->|wave side and trigger| Recorder
    end

    subgraph ReplayPipeline[Retrieval and Replay]
        GestureStore[(gestures table<br/>face_id, gesture_name, gesture_data)]
        Retrieval[Lookup by face_id] --> Validation[Safe NumPy validation]
        Validation --> Renderer[Landmark replay renderer]
        GestureStore --> Retrieval
    end

    Runtime --> Frames
    Runtime --> Pose
    Identity -->|sole recognized face_id| Runtime
    Runtime -->|set owner| Recorder
    Recorder -->|float32 sequence, wave, face_id| GestureStore
    FaceStore -->|faces.id = gestures.face_id| GestureStore
    Runtime -->|query face_id| Retrieval
    Renderer -->|side-panel frames| Runtime
    Runtime --> Display[OpenCV display]
```

## Modules

- `app/app.py` owns the webcam loop and coordinates recognition, pose analysis, recording, persistence, retrieval, and replay.
- `face/face_encoding.py` loads YuNet and SFace, creates embeddings, and safely serializes them.
- `face/register_face.py` registers one visible face; `face/recognize_face.py` matches faces and retains their database IDs.
- `tracking/pose_tracking.py` configures MediaPipe Pose, filters unreliable landmarks, and smooths coordinates.
- `gestures/gesture_detection.py` extracts arm points and implements the wave state machine.
- `gestures/gesture_replay.py` buffers landmarks, records bounded sequences, validates serialization, and renders replay frames.
- `database/database_manager.py` initializes SQLite and provides face and gesture persistence operations.

## Runtime Data Flow

1. `app/app.py` reads one frame and keeps an unannotated analysis copy.
2. YuNet detects faces; SFace compares embeddings with records from `faces`.
3. Only exactly one recognized face becomes the gesture owner. No face, an unknown face, or multiple faces disables identity-specific saving and retrieval.
4. MediaPipe produces pose landmarks. Reliable shoulder, elbow, and wrist coordinates are smoothed and sent to the detector and recorder.
5. A wave starts a bounded recording containing pre-roll and post-roll samples.
6. The sequence is validated, converted to `float32`, safely serialized, and saved as the owner's `wave` gesture.
7. Gestures for the current `face_id` are retrieved and animated. Missing or malformed data produces an unavailable state.

## Database Relationship

```mermaid
erDiagram
    FACES ||--o{ GESTURES : owns
    FACES {
        INTEGER id PK
        TEXT name
        BLOB encoding
        TEXT image_path
        TEXT created_at
    }
    GESTURES {
        INTEGER id PK
        INTEGER face_id FK
        TEXT gesture_name
        BLOB gesture_data
        TEXT created_at
    }
```

The link is `faces.id -> gestures.face_id`. `faces.encoding` holds an SFace embedding; `gestures.gesture_name` identifies the gesture; and `gestures.gesture_data` holds its landmark sequence. Repeated wave saves update the existing wave row for that face.

## Recording and Replay Sequence

```mermaid
sequenceDiagram
    actor User
    participant Camera as Webcam
    participant App as app/app.py
    participant Face as YuNet and SFace
    participant Pose as MediaPipe Pose
    participant Wave as Wave Detector and Recorder
    participant DB as SQLite
    participant Replay as Replay Renderer

    User->>Camera: Enters frame
    Camera->>App: Video frame
    App->>Face: Detect and recognize face
    Face->>DB: Load registered embeddings
    DB-->>Face: Faces with IDs
    Face-->>App: Recognized face_id
    App->>Pose: Track body landmarks
    Pose-->>Wave: Arm landmarks
    Wave-->>App: Wave detected
    App->>Wave: Record owned landmark sequence
    Wave-->>App: Completed float32 sequence
    App->>DB: Save wave with face_id

    Note over User,Replay: The registered user returns later
    User->>Camera: Re-enters frame
    Camera->>App: Video frame
    App->>Face: Detect and recognize
    Face-->>App: Same face_id
    App->>DB: Retrieve gestures for face_id
    DB-->>App: Saved wave data
    App->>Replay: Validate and render
    Replay-->>User: Show landmark replay
```

The recording owner resets whenever the sole recognized identity changes or becomes unavailable, preventing landmarks from being attached to the wrong face.
