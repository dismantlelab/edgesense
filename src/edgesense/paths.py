import os
from pathlib import Path

WEIGHTS = Path(__file__).resolve().parent / "weights"


def model_home():
    return Path(os.environ.get("EDGESENSE_HOME", "~/.cache/edgesense")).expanduser()
