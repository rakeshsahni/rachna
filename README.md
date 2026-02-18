# Rachna (रचना) - Open-Source Text-to-Video Generator

**Turn any story into a narrated video with AI-generated images, voice narration, zoom effects, and captions — 100% local, 100% offline, no API keys needed.**

Rachna (Hindi/Sanskrit for "Creation") runs entirely on your machine. No data leaves your computer. No subscriptions. No API keys.

---

## What It Does

```
Your Story Text
    → LLM generates image prompts (Qwen via llama-cpp-python)
    → AI images generated (SDXL Turbo)
    → Voice narration (Kokoro TTS)
    → Captions from audio (faster-whisper)
    → Final video assembled (MoviePy)
    → MP4 + SRT
```

**Output formats:** Landscape (16:9) · Portrait (9:16) · Square (1:1)

---

## Prerequisites

### Python 3.10+

Most systems already have this. Check with:

```bash
python3 --version
```

If not installed:
- **macOS:** `brew install python`
- **Ubuntu/Debian:** `sudo apt install python3 python3-pip python3-venv`
- **Windows:** Download from [python.org](https://www.python.org/downloads/)

> **Note:** On macOS/Linux, `llama-cpp-python` compiles from source during install.
> You may need a C++ compiler (`xcode-select --install` on macOS, `sudo apt install build-essential` on Ubuntu).

---

## Installation

### Install from Source

```bash
# 1. Clone the repo
git clone https://github.com/rakeshsahni/rachna.git
cd rachna

# 2. Create a virtual environment
python3 -m venv ~/.rachna-env
source ~/.rachna-env/bin/activate    # macOS / Linux
# .rachna-env\Scripts\activate       # Windows

# 3. Install
pip install -e .

# 4. Launch
rachna
```

That's it. The app opens in your browser at `http://localhost:8080` and guides you through first-time setup.

### Updating

```bash
source ~/.rachna-env/bin/activate
cd rachna && git pull && pip install -e .
```

### Uninstalling

```bash
# Remove the virtual environment
rm -rf ~/.rachna-env

# Remove config and cached models (optional)
rm -rf ~/.rachna
```

---

## Quick Start

1. Activate your environment: `source ~/.rachna-env/bin/activate`
2. Launch: `rachna`
3. On first launch, the **Setup Wizard** detects your hardware and lets you download an LLM model
4. Enter a story → click **Generate Video** → done!

### First Run

The first generation takes longer because ML models are downloaded automatically:
- **LLM** (Qwen3 4B, ~2.5GB) — text processing (via llama-cpp-python, GGUF format)
- **SDXL Turbo** (~3.6GB) — image generation
- **Whisper Small** (~500MB) — caption generation
- **Kokoro** (~80MB) — text-to-speech

After the first run, everything is cached locally in `~/.rachna/models/`.

---

## How It Works

| Stage | Tool | What it does |
|-------|------|-------------|
| **Text Processing** | Qwen3 4B (llama-cpp-python) | Summarizes text, generates image prompts |
| **Image Generation** | SDXL Turbo (diffusers) | Creates AI images from prompts |
| **Voice Narration** | Kokoro TTS | Converts story text to speech |
| **Captions** | faster-whisper | Transcribes audio to SRT subtitles |
| **Video Assembly** | MoviePy + ffmpeg | Combines images + audio + effects into MP4 |

All tools run **locally on your machine**. Nothing is sent to the cloud.

---

## System Requirements

| | Minimum | Recommended |
|--|---------|-------------|
| **RAM** | 8GB | 16GB+ |
| **Storage** | 10GB free | 20GB+ free |
| **GPU** | None (CPU works) | NVIDIA 6GB+ / Apple Silicon |
| **OS** | macOS, Linux, Windows | macOS (Apple Silicon) or Linux (NVIDIA) |

**GPU support:** CUDA (NVIDIA), MPS (Apple Silicon), or CPU fallback.
CPU-only works but image generation will be slower.

---

## Project Structure

```
rachna/
├── pyproject.toml              # Dependencies, metadata, entry point
├── README.md
├── LICENSE                     # MIT
├── SECURITY.md
└── src/rachna/
    ├── __init__.py
    ├── __main__.py             # CLI entry point
    ├── app.py                  # NiceGUI app routes
    ├── config.py               # JSON settings (~/.rachna/config.json)
    ├── prompts/
    │   ├── summarize.txt       # LLM summarization prompt
    │   └── image_prompt.txt    # Image prompt generation template
    ├── pipeline/
    │   ├── orchestrator.py     # Coordinates all stages
    │   ├── llm.py              # LLM client (llama-cpp-python / GGUF)
    │   ├── tts.py              # Text-to-speech (Kokoro/Piper)
    │   ├── stt.py              # Speech-to-text (faster-whisper)
    │   ├── image_gen.py        # Image generation (SDXL Turbo)
    │   ├── video.py            # Video assembly (MoviePy)
    │   └── captions.py         # SRT generation
    ├── ui/
    │   ├── main_page.py        # Main creation page
    │   ├── settings_page.py    # Settings page
    │   ├── setup_page.py       # First-run setup wizard
    │   └── components.py       # Reusable UI components
    └── utils/
        ├── device.py           # Hardware detection
        ├── models.py           # Model download manager
        └── files.py            # File/path utilities
```

---

## Configuration

Settings are stored in `~/.rachna/config.json`. You can edit them via the **Settings** page in the UI or manually.

Generated videos are saved to `~/rachna_output/` by default.

---

## Model Licenses

- **Qwen3 / Qwen2.5** (LLM): Apache 2.0
- **SDXL Turbo** (Image): [Stability AI Community License](https://huggingface.co/stabilityai/sdxl-turbo/blob/main/LICENSE.md)
- **Whisper** (STT): MIT
- **Kokoro** (TTS): Apache 2.0

---

## License

[MIT](LICENSE) — Use it, modify it, share it.

---

## Contributing

Contributions welcome! Please open an issue first to discuss what you'd like to change.

---

## Privacy

- **No telemetry.** Zero analytics, zero tracking.
- **No API keys.** Everything runs locally.
- **No network calls** after initial model downloads.
- **Your data stays on your machine.**

---

<p align="center">
Built by <a href="https://github.com/rakeshsahni">Rakesh</a> · AI-assisted development (vibe coded with Claude)
<br/>
<sub>Proof that one developer + AI can ship real software. 100% open-source, 100% local.</sub>
</p>
