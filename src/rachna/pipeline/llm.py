"""LLM client using llama-cpp-python with GGUF models from HuggingFace.

No external dependencies (no Ollama). Everything runs in-process.
Models auto-download from HuggingFace on first use.
"""

import logging
import re
from pathlib import Path

from rachna import config
from rachna.utils.models import download_gguf, get_gguf_path, LLM_MODELS

log = logging.getLogger(__name__)

PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"

_llm = None
_loaded_model_id = None


def _get_llm():
    """Load the GGUF model via llama-cpp-python. Cached across calls."""
    global _llm, _loaded_model_id

    model_id = config.get("llm.model", "qwen3-4b")

    # Return cached model if same model is already loaded
    if _llm is not None and _loaded_model_id == model_id:
        return _llm

    # Unload previous model
    if _llm is not None:
        del _llm
        _llm = None

    from llama_cpp import Llama

    # Download if needed, get local path
    model_path = get_gguf_path(model_id)
    if not model_path:
        log.info(f"Model {model_id} not found locally, downloading...")
        model_path = download_gguf(model_id)

    model_info = LLM_MODELS.get(model_id)
    log.info(f"Loading LLM: {model_info.name if model_info else model_id}")

    _llm = Llama(
        model_path=model_path,
        n_ctx=4096,
        n_gpu_layers=-1,  # Offload all layers to GPU (Metal/CUDA) if available
        verbose=False,
    )
    _loaded_model_id = model_id

    return _llm


def _load_prompt(name: str) -> str:
    path = PROMPTS_DIR / name
    if path.exists():
        return path.read_text(encoding="utf-8")
    return ""


def _chat(system: str, user: str, temperature: float = 0.7, max_tokens: int = 2048) -> str:
    """Run a chat completion using the local GGUF model."""
    llm = _get_llm()

    response = llm.create_chat_completion(
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        temperature=temperature,
        max_tokens=max_tokens,
    )

    return response["choices"][0]["message"]["content"].strip()


def summarize(text: str) -> str:
    """Summarize long text using LLM."""
    system_prompt = _load_prompt("summarize.txt")
    if not system_prompt:
        system_prompt = (
            "You are a concise summarizer. Summarize the following text into a clear, "
            "engaging narrative suitable for a short video narration. Keep the key story "
            "points and emotional arc. Output only the summary, nothing else."
        )
    return _chat(system_prompt, text)


def generate_image_prompts(story: str, num_prompts: int) -> list[str]:
    """Generate image prompts from a story for visual storytelling."""
    system_prompt = _load_prompt("image_prompt.txt")
    if not system_prompt:
        system_prompt = (
            "You are a visual storytelling expert. Generate image prompts for an AI "
            "image generator. Each prompt should be a detailed, vivid visual description "
            "suitable for Stable Diffusion. Focus on composition, lighting, mood, and "
            "visual details. Output ONLY the prompts, one per line, numbered."
        )

    user_msg = (
        f"Generate exactly {num_prompts} image prompts from this story. "
        f"Each prompt should capture a key visual moment.\n\n"
        f"STORY:\n{story}\n\n"
        f"Output exactly {num_prompts} prompts, numbered 1 to {num_prompts}, one per line."
    )

    raw = _chat(system_prompt, user_msg, temperature=0.8)

    # Robust parser: handles markdown, headers, varied numbering from any LLM
    lines = raw.strip().split("\n")
    prompts = []
    for line in lines:
        line = line.strip()
        if not line:
            continue

        # Strip markdown formatting: **bold**, *italic*, ##headers
        cleaned = re.sub(r"\*{1,2}([^*]*)\*{1,2}", r"\1", line)
        cleaned = re.sub(r"^#+\s*", "", cleaned)

        # Remove numbering: "1.", "1:", "1)", "- ", "PROMPT 1:", etc.
        cleaned = re.sub(r"^(?:PROMPT\s*)?\d+[.:)\-]\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"^[-•]\s*", "", cleaned)
        cleaned = cleaned.strip()

        # Skip empty lines, pure headers, or lines that are just labels
        if not cleaned:
            continue
        if re.match(r"^(prompt|image|scene|description|here|note)[:\s]*$", cleaned, re.IGNORECASE):
            continue
        if len(cleaned) < 15:
            continue

        prompts.append(cleaned)

    # Pad if we got fewer prompts than requested
    while len(prompts) < num_prompts and prompts:
        prompts.append(prompts[-1])

    return prompts[:num_prompts]


def test_connection() -> dict:
    """Test the LLM. Returns {ok: bool, message: str, model: str}."""
    model_id = config.get("llm.model", "qwen3-4b")
    try:
        result = _chat(
            "You are helpful.", "Say hello in one sentence.", max_tokens=30
        )
        return {"ok": True, "message": result, "model": model_id}
    except Exception as e:
        return {"ok": False, "message": str(e), "model": model_id}


def unload_model():
    """Free memory by unloading the LLM."""
    global _llm, _loaded_model_id
    if _llm is not None:
        del _llm
        _llm = None
        _loaded_model_id = None
        import gc
        gc.collect()
