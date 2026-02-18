"""Settings management for Rachna. JSON-based config in ~/.rachna/config.json."""

import json
from pathlib import Path
from typing import Any

CONFIG_DIR = Path.home() / ".rachna"
CONFIG_PATH = CONFIG_DIR / "config.json"

DEFAULTS = {
    "llm": {
        "model": "qwen3-4b",
    },
    "image": {
        "model": "sdxl-turbo",
        "steps": 1,
        "guidance_scale": 0.0,
        "negative_prompt": (
            "ugly, blurred, dim, indistinct, low quality, deformed, "
            "disfigured, watermark, text, signature"
        ),
    },
    "tts": {
        "engine": "kokoro",
        "voice": "af_heart",
        "speed": 1.0,
        "language": "en",
    },
    "stt": {
        "model_size": "small",
    },
    "video": {
        "format": "portrait",
        "fps": 24,
        "zoom_speed": 0.04,
        "blur_background": True,
        "transition": "crossfade",
        "enable_captions": True,
    },
    "paths": {
        "output": str(Path.home() / "rachna_output"),
        "models": str(CONFIG_DIR / "models"),
    },
}


def _ensure_dir():
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)


def load() -> dict:
    _ensure_dir()
    if CONFIG_PATH.exists():
        with open(CONFIG_PATH, "r") as f:
            saved = json.load(f)
        return _merge(DEFAULTS, saved)
    return DEFAULTS.copy()


def save(config: dict):
    _ensure_dir()
    with open(CONFIG_PATH, "w") as f:
        json.dump(config, f, indent=2)


def reset():
    save(DEFAULTS)
    return DEFAULTS.copy()


def get(key: str, default: Any = None) -> Any:
    """Get a nested key like 'llm.model'."""
    config = load()
    keys = key.split(".")
    val = config
    for k in keys:
        if isinstance(val, dict):
            val = val.get(k)
        else:
            return default
    return val if val is not None else default


def set_value(key: str, value: Any):
    """Set a nested key like 'llm.model'."""
    config = load()
    keys = key.split(".")
    target = config
    for k in keys[:-1]:
        target = target.setdefault(k, {})
    target[keys[-1]] = value
    save(config)


def _merge(defaults: dict, overrides: dict) -> dict:
    """Deep merge overrides into defaults."""
    result = defaults.copy()
    for k, v in overrides.items():
        if k in result and isinstance(result[k], dict) and isinstance(v, dict):
            result[k] = _merge(result[k], v)
        else:
            result[k] = v
    return result
