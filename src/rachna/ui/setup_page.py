"""First-run setup wizard: hardware detection, model downloads, ready check."""

import asyncio
import sys

from nicegui import ui

from rachna import config
from rachna.utils.device import detect_device, recommend_models
from rachna.utils.models import (
    LLM_MODELS, STT_MODELS, IMAGE_MODELS,
    is_gguf_downloaded, download_gguf, get_gguf_path,
)


def is_first_run() -> bool:
    cfg_path = config.CONFIG_PATH
    return not cfg_path.exists()


def create_setup_page():
    hw = detect_device()
    recs = recommend_models(hw)

    # -- Hero header --
    with ui.column().classes("w-full rachna-gradient items-center py-12 px-4"):
        ui.label("RACHNA").classes("text-5xl font-black text-white tracking-widest")
        ui.label("रचना").classes("text-2xl text-white/80 -mt-1")
        ui.label("Open-Source Text-to-Video Generator").classes(
            "text-white/60 text-sm mt-2 tracking-wide"
        )

    with ui.column().classes("max-w-2xl mx-auto px-6 py-8 gap-5 w-full"):
        ui.label("Let's get you set up").classes("text-2xl font-bold")
        ui.label(
            "Rachna needs to download a few AI models. Everything is from HuggingFace — "
            "standard, trusted, open-source."
        ).classes("text-gray-500 -mt-3")

        # -- Hardware Detection --
        with ui.card().classes("w-full rachna-card p-0 overflow-hidden"):
            with ui.row().classes("bg-slate-50 dark:bg-slate-800 px-5 py-3 items-center gap-3"):
                with ui.element("div").classes(
                    "rachna-section-icon bg-indigo-100 dark:bg-indigo-900 text-indigo-600"
                ):
                    ui.icon("memory").classes("text-xl")
                ui.label("Your System").classes("font-bold text-lg")

            with ui.column().classes("px-5 py-4 gap-2"):
                with ui.row().classes("gap-4 items-center"):
                    _chip(hw["device_name"], "indigo")
                    _chip(f'{hw["device"].upper()}', "violet")
                    _chip(f'{hw["ram_gb"]}GB RAM', "slate")

                ui.label(
                    f'Python {sys.version_info.major}.{sys.version_info.minor} · '
                    f'{hw["platform"]} · {hw["arch"]}'
                ).classes("text-xs text-gray-400")

        # -- LLM Model --
        _model_download_card(
            title="LLM (Text Processing)",
            icon="psychology",
            color="violet",
            models=LLM_MODELS,
            recommended=recs["llm_model"],
            config_key="llm.model",
            category="llm",
        )

        # -- Image Model --
        with ui.card().classes("w-full rachna-card p-0 overflow-hidden"):
            with ui.row().classes("bg-sky-50 dark:bg-sky-900/20 px-5 py-3 items-center gap-3"):
                with ui.element("div").classes(
                    "rachna-section-icon bg-sky-100 dark:bg-sky-900 text-sky-600"
                ):
                    ui.icon("image").classes("text-xl")
                ui.label("Image Generation").classes("font-bold text-lg")

            with ui.column().classes("px-5 py-4 gap-2"):
                with ui.row().classes("items-center gap-2"):
                    ui.icon("check_circle").classes("text-green-500")
                    ui.label("SDXL Turbo (~3.6GB)").classes("font-semibold text-sm")
                ui.label(
                    "Downloads automatically on first video generation from HuggingFace."
                ).classes("text-xs text-gray-400")

        # -- STT Model --
        with ui.card().classes("w-full rachna-card p-0 overflow-hidden"):
            with ui.row().classes("bg-emerald-50 dark:bg-emerald-900/20 px-5 py-3 items-center gap-3"):
                with ui.element("div").classes(
                    "rachna-section-icon bg-emerald-100 dark:bg-emerald-900 text-emerald-600"
                ):
                    ui.icon("subtitles").classes("text-xl")
                ui.label("Captions (Speech-to-Text)").classes("font-bold text-lg")

            with ui.column().classes("px-5 py-4 gap-2"):
                rec_stt = STT_MODELS.get(recs["stt_model"])
                with ui.row().classes("items-center gap-2"):
                    ui.icon("check_circle").classes("text-green-500")
                    ui.label(f'{rec_stt.name} (~{rec_stt.size_gb}GB)').classes("font-semibold text-sm")
                ui.label(
                    "Downloads automatically when captions are enabled. "
                    "You can change the model size in Settings."
                ).classes("text-xs text-gray-400")

        # -- TTS Model --
        with ui.card().classes("w-full rachna-card p-0 overflow-hidden"):
            with ui.row().classes("bg-amber-50 dark:bg-amber-900/20 px-5 py-3 items-center gap-3"):
                with ui.element("div").classes(
                    "rachna-section-icon bg-amber-100 dark:bg-amber-900 text-amber-600"
                ):
                    ui.icon("record_voice_over").classes("text-xl")
                ui.label("Voice (Text-to-Speech)").classes("font-bold text-lg")

            with ui.column().classes("px-5 py-4 gap-2"):
                with ui.row().classes("items-center gap-2"):
                    ui.icon("check_circle").classes("text-green-500")
                    ui.label("Kokoro TTS (~80MB)").classes("font-semibold text-sm")
                ui.label(
                    "Downloads automatically on first use."
                ).classes("text-xs text-gray-400")

        # -- Start Button --
        ui.button(
            "Start Using Rachna",
            icon="rocket_launch",
            on_click=_finish_setup,
        ).props("unelevated size=lg color=primary").classes("w-full")

        ui.label(
            "All models download from HuggingFace (huggingface.co). "
            "No API keys, no accounts needed. 100% offline after download."
        ).classes("text-center text-xs text-gray-300 mt-2")


def _model_download_card(
    title: str, icon: str, color: str,
    models: dict, recommended: str, config_key: str, category: str,
):
    """Render a model selection + download card."""
    with ui.card().classes("w-full rachna-card p-0 overflow-hidden"):
        with ui.row().classes(
            f"bg-{color}-50 dark:bg-{color}-900/20 px-5 py-3 items-center gap-3"
        ):
            with ui.element("div").classes(
                f"rachna-section-icon bg-{color}-100 dark:bg-{color}-900 text-{color}-600"
            ):
                ui.icon(icon).classes("text-xl")
            ui.label(title).classes("font-bold text-lg")

        with ui.column().classes("px-5 py-4 gap-3"):
            for model_id, info in models.items():
                is_rec = model_id == recommended
                is_downloaded = is_gguf_downloaded(model_id) if category == "llm" else False

                with ui.card().classes(
                    f"w-full !shadow-none !p-3 border "
                    f"{'border-indigo-300 bg-indigo-50/50 dark:bg-indigo-900/10' if is_rec else 'border-gray-100 dark:border-gray-800'}"
                ):
                    with ui.row().classes("w-full items-center gap-3"):
                        # Status icon
                        if is_downloaded:
                            ui.icon("check_circle").classes("text-green-500 text-lg")
                        else:
                            ui.icon("cloud_download").classes("text-gray-300 text-lg")

                        # Model info
                        with ui.column().classes("flex-1 gap-0"):
                            with ui.row().classes("items-center gap-2"):
                                ui.label(info.name).classes("font-semibold text-sm")
                                if is_rec:
                                    ui.badge("Recommended", color="indigo").props("outline")
                                _chip(f"{info.size_gb}GB", "slate")
                                _chip(info.license, "emerald")

                            ui.label(info.description).classes("text-xs text-gray-500")

                        # Download button
                        status_label = ui.label("").classes("text-xs text-gray-400 min-w-[80px] text-right")

                        if is_downloaded:
                            status_label.set_text("Ready")
                            select_btn = ui.button(
                                "Use This", icon="check",
                                on_click=lambda mid=model_id: _select_model(config_key, mid),
                            ).props("flat dense color=primary size=sm")
                        else:
                            dl_btn = ui.button(
                                "Download", icon="download",
                            ).props("unelevated dense color=primary size=sm")

                            async def _do_download(btn=dl_btn, slabel=status_label, mid=model_id, ckey=config_key):
                                btn.disable()
                                slabel.set_text("Downloading...")
                                try:
                                    path = await asyncio.get_event_loop().run_in_executor(
                                        None, lambda: download_gguf(mid)
                                    )
                                    slabel.set_text("Ready!")
                                    btn.set_text("Use This")
                                    btn.props("flat")
                                    _select_model(ckey, mid)
                                    ui.notify(f"Downloaded! Model set to {mid}", type="positive")
                                except Exception as e:
                                    slabel.set_text(f"Error")
                                    ui.notify(f"Download failed: {e}", type="negative")
                                btn.enable()

                            dl_btn.on_click(_do_download)


def _select_model(config_key: str, model_id: str):
    """Set the selected model in config."""
    config.set_value(config_key, model_id)


def _finish_setup():
    cfg = config.load()
    config.save(cfg)
    ui.navigate.to("/")


def _chip(text: str, color: str):
    ui.label(text).classes(
        f"text-xs px-2 py-0.5 rounded-md font-medium "
        f"bg-{color}-100 dark:bg-{color}-900/30 text-{color}-600 dark:text-{color}-400"
    )
