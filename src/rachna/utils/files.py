"""File and path management, temp cleanup."""

import os
import shutil
import tempfile
from pathlib import Path

from rachna import config


def get_output_dir() -> Path:
    path = Path(config.get("paths.output", str(Path.home() / "rachna_output")))
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_project_dir(project_name: str) -> Path:
    """Create a timestamped project directory for a single generation run."""
    from datetime import datetime

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_name = "".join(c if c.isalnum() or c in "-_ " else "" for c in project_name)
    safe_name = safe_name.strip().replace(" ", "_")[:50]
    dirname = f"{timestamp}_{safe_name}" if safe_name else timestamp
    path = get_output_dir() / dirname
    path.mkdir(parents=True, exist_ok=True)
    (path / "images").mkdir(exist_ok=True)
    return path


def create_temp_dir() -> str:
    return tempfile.mkdtemp(prefix="rachna_")


def cleanup_temp(path: str):
    if os.path.exists(path):
        shutil.rmtree(path, ignore_errors=True)


def safe_filename(text: str, max_length: int = 50) -> str:
    safe = "".join(c if c.isalnum() or c in "-_ " else "" for c in text)
    return safe.strip().replace(" ", "_")[:max_length]
