"""TTS abstraction: Kokoro (English default), Piper (multilingual)."""

import abc
import wave
from pathlib import Path

from rachna import config


class TTSEngine(abc.ABC):
    @abc.abstractmethod
    def synthesize(
        self, text: str, output_path: str, language: str = "en"
    ) -> float:
        """Synthesize text to audio file. Returns duration in seconds."""
        ...

    @abc.abstractmethod
    def name(self) -> str: ...


class KokoroTTS(TTSEngine):
    """Kokoro TTS - fast, CPU-friendly, English-focused."""

    def __init__(self):
        self._pipeline = None

    def _ensure_loaded(self):
        if self._pipeline is not None:
            return
        from kokoro import KPipeline

        self._pipeline = KPipeline(lang_code="a")

    def synthesize(
        self, text: str, output_path: str, language: str = "en"
    ) -> float:
        self._ensure_loaded()
        cfg = config.load()["tts"]
        voice = cfg.get("voice", "af_heart")
        speed = cfg.get("speed", 1.0)

        # Generate audio samples
        samples_list = []
        for _, _, audio in self._pipeline(text, voice=voice, speed=speed):
            if audio is not None:
                samples_list.append(audio)

        if not samples_list:
            raise RuntimeError("Kokoro TTS produced no audio")

        import numpy as np

        all_samples = np.concatenate(samples_list)
        sample_rate = 24000

        # Write WAV file
        _write_wav(output_path, all_samples, sample_rate)

        duration = len(all_samples) / sample_rate
        return duration

    def name(self) -> str:
        return "Kokoro"


class PiperTTS(TTSEngine):
    """Piper TTS - lightweight, multilingual, CPU-only."""

    def synthesize(
        self, text: str, output_path: str, language: str = "en"
    ) -> float:
        import subprocess
        import shutil

        piper_bin = shutil.which("piper")
        if not piper_bin:
            raise RuntimeError(
                "Piper TTS not found. Install with: pip install piper-tts"
            )

        result = subprocess.run(
            [piper_bin, "--output_file", output_path],
            input=text,
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            raise RuntimeError(f"Piper TTS failed: {result.stderr}")

        return _get_wav_duration(output_path)

    def name(self) -> str:
        return "Piper"


def get_tts_engine(name: str | None = None) -> TTSEngine:
    """Factory function to get TTS engine by name."""
    if name is None:
        name = config.get("tts.engine", "kokoro")

    engines = {
        "kokoro": KokoroTTS,
        "piper": PiperTTS,
    }

    engine_cls = engines.get(name.lower())
    if engine_cls is None:
        raise ValueError(f"Unknown TTS engine: {name}. Available: {list(engines)}")
    return engine_cls()


def _write_wav(path: str, samples, sample_rate: int):
    """Write float32 numpy samples to a WAV file."""
    import numpy as np

    samples = np.clip(samples, -1.0, 1.0)
    int_samples = (samples * 32767).astype(np.int16)

    with wave.open(path, "w") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(int_samples.tobytes())


def _get_wav_duration(path: str) -> float:
    with wave.open(path, "r") as wf:
        frames = wf.getnframes()
        rate = wf.getframerate()
        return frames / rate
