"""Detect faces from the default webcam using OpenCV Haar Cascade."""

import sys

import cv2


WINDOW_NAME = "MIMIC Face Detection"
CASCADE_FILENAME = "haarcascade_frontalface_default.xml"


def load_face_cascade():
    cascade_path = cv2.data.haarcascades + CASCADE_FILENAME
    cascade = cv2.CascadeClassifier(cascade_path)

    if cascade.empty():
        raise RuntimeError(f"Could not load Haar Cascade file: {cascade_path}")

    return cascade


def open_default_camera():
    """Open the default Windows webcam."""
    return cv2.VideoCapture(0, cv2.CAP_DSHOW)


def draw_face_labels(
    frame,
    faces,
    label: str = "Face Detected",
) -> None:
    for x, y, width, height in faces:
        cv2.rectangle(frame, (x, y), (x + width, y + height), (0, 255, 0), 2)

        label_y = max(y - 10, 20)
        cv2.putText(
            frame,
            label,
            (x, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )


def main() -> int:
    try:
        face_cascade = load_face_cascade()
    except RuntimeError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    camera = open_default_camera()

    if not camera.isOpened():
        print(
            "Error: Could not open the default webcam. "
            "Check that the camera is connected, enabled, and not in use by another app.",
            file=sys.stderr,
        )
        return 1

    print("Face detection started. Press Q or ESC in the preview window to close.")

    try:
        while True:
            success, frame = camera.read()
            if not success:
                print("Error: Could not read a frame from the webcam.", file=sys.stderr)
                return 1

            gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(
                gray_frame,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(30, 30),
            )

            draw_face_labels(frame, faces)
            cv2.imshow(WINDOW_NAME, frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
