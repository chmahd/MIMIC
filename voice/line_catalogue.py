"""Every fixed line MIMIC can say, for recording and for safety review.

Run ``python voice/line_catalogue.py`` to list the lines and missing recordings.
"""

import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from stories.story_mode import (  # noqa: E402
    COPY_CONTINUE,
    COPY_PRAISE,
    COPY_PROMPTS,
    STORIES,
    STORY_ENDING,
    STORY_INTRODUCTION,
)
from voice.recorded_speech import CLIPS_DIRECTORY, clip_name  # noqa: E402
from voice.voice_controller import (  # noqa: E402
    COMBINED_RESPONSES,
    FALLBACK_RESPONSES,
    OFFER_DECLINED,
    RESPONSES,
)


def all_lines() -> list[tuple[str, str]]:
    """Return unique ``(group, text)`` pairs in recording order."""
    lines = [("Story", STORY_INTRODUCTION)]
    for story in STORIES:
        lines += [(story["title"], section["text"]) for section in story["sections"]]
    used = {s["copy"] for story in STORIES for s in story["sections"] if "copy" in s}
    lines += [("Copy game", COPY_PROMPTS[name]) for name in COPY_PROMPTS if name in used]
    lines += [("Copy game", COPY_PRAISE), ("Copy game", COPY_CONTINUE)]
    lines += [("Story", STORY_ENDING)]
    for text in (*RESPONSES.values(), *COMBINED_RESPONSES.values(),
                 *FALLBACK_RESPONSES, OFFER_DECLINED):
        lines.append(("Talking", text))
    return list(dict.fromkeys(lines))


if __name__ == "__main__":
    for group, line in all_lines():
        name = clip_name(line)
        state = "recorded" if (CLIPS_DIRECTORY / name).is_file() else "MISSING "
        print(f"{state} | {group} | {line} | {name}")
