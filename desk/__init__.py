"""FinZeta: an AI research desk that is right, sourced and hard to fool."""

import os
from pathlib import Path

_ENV_FILE = Path(__file__).resolve().parent.parent / ".env"


def _load_env(path: Path = _ENV_FILE) -> None:
    """Read KEY=value lines from a local, git-ignored .env file (no extra dependency)."""
    if path.exists():
        for raw in path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_env()
