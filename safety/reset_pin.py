"""Remove a forgotten parent PIN. Run on this computer only."""

import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from database.database_manager import initialize_database, set_setting  # noqa: E402


if __name__ == "__main__":
    initialize_database()
    set_setting("parent_pin", None)
    print("The parent PIN was removed. MIMIC asks for a new one next time.")
