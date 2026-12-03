import os
from pathlib import Path

SERVER_DATA_DIR = Path("/tia/lab-share/u5619062/LUNA16")
LOCAL_DATA_DIR = Path(__file__).parent / "sample_data"

DATA_DIR = SERVER_DATA_DIR if SERVER_DATA_DIR.exists() else LOCAL_DATA_DIR