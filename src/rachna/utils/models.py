"""Model catalog and download manager for Rachna.

All models are downloaded from HuggingFace. GGUF models for LLM,
diffusers models for image generation, CTranslate2 for STT.
"""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from rachna import config

log = logging.getLogger(__name__)


@dataclass
class ModelInfo:
    id: str
    name: str
    repo_id: str
    filename: str  # for GGUF single-file models, empty for diffusers
    size_gb: float
    min_ram_gb: int
    description: str
    license: str
    category: str  # "llm", "image", "stt"


# --- LLM Models (GGUF via llama-cpp-python) ---
LLM_MODELS = {
    "qwen3-4b": ModelInfo(
        id="qwen3-4b",
        name="Qwen3 4B Instruct",
        repo_id="unsloth/Qwen3-4B-Instruct-2507-GGUF",
        filename="Qwen3-4B-Instruct-2507-Q4_K_M.gguf",
        size_gb=2.5,
        min_ram_gb=6,
        description="Best for creative writing (score 83.5). 262K context. Apache 2.0.",
        license="Apache 2.0",
        category="llm",
    ),
    "qwen3-1.7b": ModelInfo(
        id="qwen3-1.7b",
        name="Qwen3 1.7B",
        repo_id="unsloth/Qwen3-1.7B-GGUF",
        filename="Qwen3-1.7B-Q4_K_M.gguf",
        size_gb=1.0,
        min_ram_gb=4,
        description="Lightweight with thinking mode. Good for limited RAM.",
        license="Apache 2.0",
        category="llm",
    ),
    "qwen2.5-3b": ModelInfo(
        id="qwen2.5-3b",
        name="Qwen 2.5 3B",
        repo_id="Qwen/Qwen2.5-3B-Instruct-GGUF",
        filename="qwen2.5-3b-instruct-q4_k_m.gguf",
        size_gb=2.1,
        min_ram_gb=6,
        description="Proven, stable. Great balance of quality and speed.",
        license="Apache 2.0",
        category="llm",
    ),
    "qwen2.5-1.5b": ModelInfo(
        id="qwen2.5-1.5b",
        name="Qwen 2.5 1.5B",
        repo_id="Qwen/Qwen2.5-1.5B-Instruct-GGUF",
        filename="qwen2.5-1.5b-instruct-q4_k_m.gguf",
        size_gb=1.1,
        min_ram_gb=4,
        description="Ultra-compact. Fast inference on any hardware.",
        license="Apache 2.0",
        category="llm",
    ),
}

# --- Image Models (diffusers) ---
IMAGE_MODELS = {
    "sdxl-turbo": ModelInfo(
        id="sdxl-turbo",
        name="SDXL Turbo",
        repo_id="stabilityai/sdxl-turbo",
        filename="",
        size_gb=3.6,
        min_ram_gb=8,
        description="Fast 1-step generation. Good quality at 512px.",
        license="SAI Community",
        category="image",
    ),
}

# --- STT Models (faster-whisper / CTranslate2) ---
STT_MODELS = {
    "tiny": ModelInfo(
        id="tiny", name="Whisper Tiny", repo_id="", filename="",
        size_gb=0.075, min_ram_gb=2,
        description="Fastest, lowest quality. Good for drafts.",
        license="MIT", category="stt",
    ),
    "base": ModelInfo(
        id="base", name="Whisper Base", repo_id="", filename="",
        size_gb=0.145, min_ram_gb=2,
        description="Fast with fair quality.",
        license="MIT", category="stt",
    ),
    "small": ModelInfo(
        id="small", name="Whisper Small", repo_id="", filename="",
        size_gb=0.465, min_ram_gb=4,
        description="Good balance of speed and quality.",
        license="MIT", category="stt",
    ),
    "medium": ModelInfo(
        id="medium", name="Whisper Medium", repo_id="", filename="",
        size_gb=1.5, min_ram_gb=6,
        description="Very good quality. Recommended for 16GB+ RAM.",
        license="MIT", category="stt",
    ),
    "large-v3-turbo": ModelInfo(
        id="large-v3-turbo", name="Whisper Large v3 Turbo", repo_id="", filename="",
        size_gb=1.6, min_ram_gb=6,
        description="Near-perfect accuracy at medium speed. Best value.",
        license="MIT", category="stt",
    ),
}

ALL_MODELS = {**LLM_MODELS, **IMAGE_MODELS, **STT_MODELS}


def get_models_dir() -> Path:
    path = Path(config.get("paths.models", str(Path.home() / ".rachna" / "models")))
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_gguf_path(model_id: str) -> str | None:
    """Get the local file path for a downloaded GGUF model."""
    model = LLM_MODELS.get(model_id)
    if not model:
        return None

    try:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(
            repo_id=model.repo_id,
            filename=model.filename,
            local_files_only=True,
        )
        return path
    except Exception:
        return None


def is_gguf_downloaded(model_id: str) -> bool:
    """Check if a GGUF model file is already downloaded."""
    return get_gguf_path(model_id) is not None


def download_gguf(
    model_id: str,
    progress_callback: Callable[[str, float], None] | None = None,
) -> str:
    """Download a GGUF model from HuggingFace. Returns the local file path."""
    model = LLM_MODELS.get(model_id)
    if not model:
        raise ValueError(f"Unknown LLM model: {model_id}. Available: {list(LLM_MODELS)}")

    # Check if already downloaded
    existing = get_gguf_path(model_id)
    if existing:
        if progress_callback:
            progress_callback(f"{model.name} already downloaded", 1.0)
        return existing

    if progress_callback:
        progress_callback(f"Downloading {model.name} ({model.size_gb}GB)...", 0.0)

    from huggingface_hub import hf_hub_download

    path = hf_hub_download(
        repo_id=model.repo_id,
        filename=model.filename,
    )

    if progress_callback:
        progress_callback(f"{model.name} ready", 1.0)

    log.info(f"Downloaded {model.name} to {path}")
    return path


def recommend_llm(ram_gb: int) -> str:
    """Recommend the best LLM model based on available RAM."""
    if ram_gb >= 8:
        return "qwen3-4b"
    elif ram_gb >= 4:
        return "qwen3-1.7b"
    else:
        return "qwen2.5-1.5b"


def recommend_stt(ram_gb: int) -> str:
    """Recommend the best STT model based on available RAM."""
    if ram_gb >= 16:
        return "large-v3-turbo"
    elif ram_gb >= 8:
        return "small"
    elif ram_gb >= 4:
        return "base"
    else:
        return "tiny"
