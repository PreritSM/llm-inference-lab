"""Put this project's `src/` on sys.path so scripts run as `python scripts/<name>.py` from any cwd."""

import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR / "src"))
