"""Speech-to-text via faster-whisper for caption generation."""

import logging

from rachna import config
from rachna.utils.device import get_torch_device

log = logging.getLogger(__name__)


def transcribe(audio_path: str) -> list[dict]:
    """Transcribe audio file and return list of segments.

    Each segment: {start: float, end: float, text: str}

    Device handling:
    - CUDA: Uses GPU with float16 (fastest)
    - MPS: Falls back to CPU (faster-whisper uses CTranslate2 which doesn't support MPS)
    - CPU: Uses int8 compute for speed, or float32 as fallback
    """
    from faster_whisper import WhisperModel

    model_size = config.get("stt.model_size", "small")
    device = get_torch_device()

    # faster-whisper / CTranslate2 only supports "cuda" or "cpu"
    if device == "cuda":
        ct2_device = "cuda"
        compute_type = "float16"
    else:
        # MPS, CPU, or anything else → use CPU
        ct2_device = "cpu"
        # int8 is faster than float32 on CPU and uses less memory
        compute_type = "int8"

    log.info(f"Loading whisper model: {model_size} on {ct2_device} ({compute_type})")

    try:
        model = WhisperModel(model_size, device=ct2_device, compute_type=compute_type)
    except Exception as e:
        # Fallback: if int8 fails (rare, some platforms), try float32
        if compute_type == "int8":
            log.warning(f"int8 failed ({e}), falling back to float32")
            model = WhisperModel(model_size, device="cpu", compute_type="float32")
        else:
            raise

    segments, _info = model.transcribe(audio_path, beam_size=5)

    result = []
    for seg in segments:
        result.append(
            {
                "start": seg.start,
                "end": seg.end,
                "text": seg.text.strip(),
            }
        )

    return result
