"""Select among saved wave, thumbs-up, and clap replay renderers."""


class ReplaySelection:
    def __init__(self) -> None:
        self.desired_gesture: str | None = None
        self.active_gesture: str | None = None
        self.status = "idle"

    def reset(self) -> None:
        self.desired_gesture = None
        self.active_gesture = None
        self.status = "idle"

    def request(self, gesture_name: str) -> None:
        if gesture_name not in ("wave", "thumbs_up", "clap"):
            raise ValueError(f"Unsupported replay gesture: {gesture_name}")
        self.desired_gesture = gesture_name
        self.active_gesture = None
        self.status = "preparing"

    def activate_saved(self, gesture_name: str) -> bool:
        if gesture_name != self.desired_gesture:
            return False
        self.active_gesture = gesture_name
        self.status = "active"
        return True

    def fail(self, gesture_name: str) -> bool:
        if gesture_name != self.desired_gesture:
            return False
        self.active_gesture = None
        self.status = "failed"
        return True

    @property
    def uses_hand_renderer(self) -> bool:
        return self.active_gesture == "thumbs_up"

    def allows_rendering(self, gesture_name: str) -> bool:
        return (
            self.status == "active"
            and self.active_gesture is not None
            and gesture_name.lower() == self.active_gesture
        )


def clear_replay_renderers(arm_renderer, hand_renderer) -> None:
    arm_renderer.clear()
    hand_renderer.clear()


def request_replay(selection, gesture_name, arm_renderer, hand_renderer) -> None:
    selection.request(gesture_name)
    clear_replay_renderers(arm_renderer, hand_renderer)


def activate_saved_replay(
    selection, gesture_name, arm_renderer, hand_renderer
) -> bool:
    if not selection.activate_saved(gesture_name):
        return False
    clear_replay_renderers(arm_renderer, hand_renderer)
    return True
