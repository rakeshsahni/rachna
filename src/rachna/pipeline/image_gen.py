"""Image generation via diffusers (SDXL Turbo default).

On CUDA: uses float16 with madebyollin/sdxl-vae-fp16-fix for fast, stable inference.
On MPS (Apple Silicon): uses float32 for the entire pipeline — float16 UNet produces
NaN on MPS attention layers, causing blank/black images regardless of VAE precision.
On CPU: uses float32 (float16 not accelerated).

See: https://huggingface.co/madebyollin/sdxl-vae-fp16-fix
See: https://huggingface.co/docs/diffusers/en/optimization/mps
"""

import gc
import logging
import os
from pathlib import Path
from typing import Callable

from rachna import config
from rachna.utils.device import get_torch_device

log = logging.getLogger(__name__)

# Enable MPS fallback for unsupported ops (must be set before torch import)
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

# CLIP (used by SDXL) has a hard limit of 77 tokens per prompt.
# Prompts longer than this get silently truncated, losing important details.
MAX_PROMPT_WORDS = 35

# Image dimensions per format
# CUDA: higher res (fp16 is fast). MPS/CPU: optimized res
DIMENSIONS_FAST = {
    "landscape": (768, 512),
    "portrait": (512, 768),
    "square": (512, 512),
}
DIMENSIONS_QUALITY = {
    "landscape": (1024, 576),
    "portrait": (576, 1024),
    "square": (768, 768),
}

_pipe = None
_pipe_device = None


def _get_pipeline():
    global _pipe, _pipe_device
    if _pipe is not None:
        return _pipe

    import torch
    from diffusers import AutoencoderKL, DiffusionPipeline

    device = get_torch_device()
    _pipe_device = device
    model_id = "stabilityai/sdxl-turbo"

    # Dtype selection:
    # - CUDA: float16 — fast, well-supported. Uses fp16-fix VAE to prevent
    #   NaN in VAE decoder (the only component that overflows in fp16 on CUDA).
    # - MPS: float32 — float16 UNet produces NaN on Apple Silicon MPS attention
    #   layers (softmax overflow). Even with fp16-fix VAE, the NaN latents from
    #   the UNet make the final image blank. float32 is the only reliable option.
    # - CPU: float32 — float16 not accelerated on CPU.
    if device == "cuda":
        dtype = torch.float16
    else:
        dtype = torch.float32

    log.info(f"Loading image model: {model_id} on {device} ({dtype})")

    if device == "cuda":
        # CUDA: float16 pipeline with fp16-safe VAE
        log.info("Loading fp16-fix VAE (madebyollin/sdxl-vae-fp16-fix)")
        vae = AutoencoderKL.from_pretrained(
            "madebyollin/sdxl-vae-fp16-fix",
            torch_dtype=torch.float16,
        )

        try:
            _pipe = DiffusionPipeline.from_pretrained(
                model_id,
                vae=vae,
                torch_dtype=dtype,
                variant="fp16",
            )
        except OSError:
            _pipe = DiffusionPipeline.from_pretrained(
                model_id,
                vae=vae,
                torch_dtype=dtype,
            )
    else:
        # MPS / CPU: float32 pipeline, standard VAE is fine at full precision
        _pipe = DiffusionPipeline.from_pretrained(model_id, torch_dtype=dtype)

    # Move to device with CPU fallback
    if device != "cpu":
        try:
            _pipe = _pipe.to(device)
        except Exception as e:
            log.warning(f"Failed to use {device}: {e}. Falling back to CPU.")
            _pipe = _pipe.to("cpu")
            _pipe_device = "cpu"

    _pipe.set_progress_bar_config(disable=True)

    # --- Memory optimizations (device-appropriate) ---
    # CUDA: PyTorch 2.0+ SDPA is built-in and faster than attention slicing.
    #   Do NOT enable attention slicing on CUDA — it has a known bug causing
    #   black images on 2nd+ pipeline calls, and SDPA is 2x faster anyway.
    # MPS/CPU: attention slicing reduces peak memory (critical for MPS shared memory).
    if _pipe_device != "cuda":
        try:
            _pipe.enable_attention_slicing()
        except Exception:
            pass

    try:
        _pipe.vae.enable_slicing()
    except Exception:
        pass

    return _pipe


def _is_blank_image(image, threshold=5) -> bool:
    """Check if a PIL image is effectively blank (all black or nearly uniform).

    Uses standard deviation of pixel values — a real image has std >> 5,
    while a blank/black/white image has std ~ 0.
    """
    import numpy as np
    arr = np.array(image)
    return arr.std() < threshold


def _truncate_prompt(prompt: str, max_words: int = MAX_PROMPT_WORDS) -> str:
    """Truncate prompt to fit within CLIP's 77 token limit.

    CLIP tokenizer produces ~1.3 tokens per word on average.
    35 words ≈ 45-50 tokens, safely under the 77 limit.
    """
    words = prompt.split()
    if len(words) <= max_words:
        return prompt
    return " ".join(words[:max_words])


def generate_image(
    prompt: str,
    output_path: str,
    video_format: str = "portrait",
    negative_prompt: str | None = None,
) -> str:
    """Generate a single image from a prompt. Returns the output path."""
    import torch

    cfg = config.load()["image"]
    steps = cfg.get("steps", 1)
    guidance = cfg.get("guidance_scale", 0.0)

    if negative_prompt is None:
        negative_prompt = cfg.get("negative_prompt", "")

    device = get_torch_device()
    dims = DIMENSIONS_QUALITY if device == "cuda" else DIMENSIONS_FAST
    w, h = dims.get(video_format, dims["portrait"])

    # Truncate prompt to stay within CLIP's 77-token limit
    prompt = _truncate_prompt(prompt)
    if negative_prompt:
        negative_prompt = _truncate_prompt(negative_prompt)

    pipe = _get_pipeline()

    # inference_mode: no gradient computation = faster + less memory
    with torch.inference_mode():
        result = pipe(
            prompt=prompt,
            negative_prompt=negative_prompt or None,
            num_inference_steps=steps,
            guidance_scale=guidance,
            width=w,
            height=h,
        )

    # Ensure MPS async computation is complete before accessing results
    if _pipe_device == "mps":
        torch.mps.synchronize()

    image = result.images[0]

    # Safety net: detect blank/black images (NaN→cast→all-zero)
    if _is_blank_image(image):
        log.warning(f"Detected blank image for prompt: {prompt[:60]}...")

    image.save(output_path)
    return output_path


def generate_batch(
    prompts: list[str],
    output_dir: str,
    video_format: str = "portrait",
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> list[str]:
    """Generate images for a list of prompts. Returns list of output paths."""
    paths = []
    total = len(prompts)
    for i, prompt in enumerate(prompts):
        if progress_callback:
            progress_callback(i, total, prompt)

        out_path = str(Path(output_dir) / f"{i:03d}.png")
        generate_image(prompt, out_path, video_format=video_format)
        paths.append(out_path)

    if progress_callback:
        progress_callback(total, total, "Done")

    return paths


def unload_model():
    """Free GPU/MPS memory by unloading the model."""
    global _pipe, _pipe_device
    if _pipe is not None:
        del _pipe
        _pipe = None
        _pipe_device = None
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
                torch.mps.empty_cache()
        except Exception:
            pass
