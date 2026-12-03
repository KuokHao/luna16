import os
from pathlib import Path

SERVER_DATA_DIR = Path("/tia/lab-share/u5619062/LUNA16")
LOCAL_DATA_DIR = Path(__file__).parent / "sample_data"

# Repo cloned inside the data folder: data sits next to or above the repo root.
_HERE = Path(__file__).resolve().parent
_PARENT_CANDIDATES = [_HERE.parent, _HERE.parent.parent]


def _resolve_data_dir():
    for candidate in _PARENT_CANDIDATES:
        if (candidate / "annotations.csv").exists() and (candidate / "subset0").is_dir():
            return candidate
    return SERVER_DATA_DIR if SERVER_DATA_DIR.exists() else LOCAL_DATA_DIR


DATA_DIR = _resolve_data_dir()