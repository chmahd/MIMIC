"""Open the default webcam and show a live preview."""

import sys

import cv2


WINDOW_NAME = "MIMIC Camera Test"


def open_default_camera():
    """Open the default Windows webcam."""
    return cv2.VideoCapture(0, cv2.CAP_DSHOW)


def main() -> int:
    camera = open_default_camera()

    if not camera.isOpened():
        print(
            "Error: Could not open the default webcam. "
            "Check that the camera is connected, enabled, and not in use by another app.",
            file=sys.stderr,
        )
        return 1

    print("Camera opened. Press Q or ESC in the preview window to close.")

    try:
        while True:
            success, frame = camera.read()
            if not success:
                print("Error: Could not read a frame from the webcam.", file=sys.stderr)
                return 1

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
