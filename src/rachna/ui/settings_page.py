"""Settings configuration page."""

from nicegui import ui

from rachna import config
from rachna.pipeline.llm import test_connection
from rachna.utils.device import detect_device, recommend_models
from rachna.utils.models import LLM_MODELS, STT_MODELS, is_gguf_downloaded


def create_settings_page():
    cfg = config.load()
    hw_info = detect_device()
    recs = recommend_models(hw_info)

    # -- Header --
    with ui.header().classes("bg-slate-900 text-white items-center justify-between px-6"):
        with ui.row().classes("items-center gap-3"):
            ui.button(
                icon="arrow_back", on_click=lambda: ui.navigate.to("/"),
            ).props("flat round color=white size=sm")
            ui.icon("settings").classes("text-lg")
            ui.label("Settings").classes("text-lg font-bold")
        ui.label("").classes("flex-1")

    with ui.column().classes("max-w-3xl mx-auto px-6 py-8 gap-5 w-full"):

        # -- LLM --
        with ui.card().classes("w-full rachna-card p-0 overflow-hidden"):
            _section_header("LLM (Text Processing)", "psychology", "indigo")
            with ui.column().classes("px-5 py-4 gap-3"):
                # Build options from catalog
                llm_options = {}
                for mid, info in LLM_MODELS.items():
                    downloaded = is_gguf_downloaded(mid)
                    status = " [Downloaded]" if downloaded else f" ({info.size_gb}GB)"
                    llm_options[mid] = f"{info.name}{status}"

                current_llm = cfg["llm"].get("model", "qwen2.5-3b")
                llm_select = ui.select(
                    label="Model",
                    options=llm_options,
                    value=current_llm if current_llm in llm_options else list(llm_options.keys())[0],
                ).classes("w-full").props("outlined dense")

                llm_status = ui.row().classes("items-center gap-2 min-h-[32px]")

                async def _test_llm():
                    config.set_value("llm.model", llm_select.value)
                    llm_status.clear()
                    with llm_status:
                        ui.spinner(size="sm").classes("text-indigo-500")
                        ui.label("Loading & testing model...").classes("text-sm text-gray-500")

                    import asyncio
                    result = await asyncio.get_event_loop().run_in_executor(
                        None, test_connection
                    )

                    llm_status.clear()
                    with llm_status:
                        if result["ok"]:
                            ui.icon("check_circle").classes("text-green-500")
                            ui.label(f'OK: "{result["message"][:60]}"').classes(
                                "text-sm text-green-600"
                            )
                        else:
                            ui.icon("error").classes("text-red-500")
                            ui.label(f'Error: {result["message"][:80]}').classes(
                                "text-sm text-red-600"
                            )

                ui.button(
                    "Test Model", icon="sync", on_click=_test_llm
                ).props("unelevated color=primary")

                ui.label(
                    "Models are GGUF files from HuggingFace, run locally via llama-cpp-python. "
                    "Download new models from the Setup page."
                ).classes("text-xs text-gray-400")

        # -- Image Generation --
        with ui.card().classes("w-full rachna-card p-0 overflow-hidden"):
            _section_header("Image Generation", "image", "violet")
            with ui.column().classes("px-5 py-4 gap-3"):
                ui.select(
                    label="Model",
                    options={"sdxl-turbo": "SDXL Turbo (fast, recommended)"},
                    value="sdxl-turbo",
                ).classes("w-full").props("outlined dense disable")

                with ui.row().classes("gap-4 w-full"):
                    img_steps = ui.number(
                        label="Steps", value=cfg["image"].get("steps", 4),
                        min=1, max=50,
                    ).classes("flex-1").props("outlined dense")
                    img_guidance = ui.number(
                        label="Guidance Scale", value=cfg["image"].get("guidance_scale", 0.0),
                        min=0.0, max=20.0, step=0.5,
                    ).classes("flex-1").props("outlined dense")

                ui.label(
                    f"Detected: {hw_info['device_name']}  |  {hw_info['device'].upper()}"
                ).classes("text-xs text-gray-400")

        # -- TTS --
        with ui.card().classes("w-full rachna-card p-0 overflow-hidden"):
            _section_header("Text-to-Speech", "record_voice_over", "emerald")
            with ui.column().classes("px-5 py-4 gap-3"):
                with ui.row().classes("gap-4 w-full"):
                    tts_engine = ui.select(
                        label="Engine",
                        options={"kokoro": "Kokoro (EN)", "piper": "Piper (Multi)"},
                        value=cfg["tts"].get("engine", "kokoro"),
                    ).classes("flex-1").props("outlined dense")
                    tts_voice = ui.input(
                        label="Voice", value=cfg["tts"].get("voice", "af_heart"),
                    ).classes("flex-1").props("outlined dense")
                    tts_speed = ui.number(
                        label="Speed", value=cfg["tts"].get("speed", 1.0),
                        min=0.5, max=2.0, step=0.1,
                    ).classes("w-24").props("outlined dense")

        # -- STT --
        with ui.card().classes("w-full rachna-card p-0 overflow-hidden"):
            _section_header("Captions (STT)", "subtitles", "sky")
            with ui.column().classes("px-5 py-4 gap-3"):
                stt_options = {
                    mid: f"{info.name} (~{info.size_gb}GB)"
                    for mid, info in STT_MODELS.items()
                }
                stt_model = ui.select(
                    label="Whisper Model",
                    options=stt_options,
                    value=cfg["stt"].get("model_size", "small"),
                ).classes("w-full").props("outlined dense")

        # -- Video Effects --
        with ui.card().classes("w-full rachna-card p-0 overflow-hidden"):
            _section_header("Video Effects", "movie_filter", "amber")
            with ui.column().classes("px-5 py-4 gap-3"):
                with ui.row().classes("gap-4 w-full items-center"):
                    ui.label("Zoom Speed").classes("text-sm min-w-[100px]")
                    zoom_slider = ui.slider(
                        min=0.0, max=0.1, step=0.005,
                        value=cfg["video"].get("zoom_speed", 0.04),
                    ).props("color=indigo").classes("flex-1")
                    zoom_label = ui.label(
                        f'{cfg["video"].get("zoom_speed", 0.04):.3f}'
                    ).classes("text-sm font-mono min-w-[50px] text-right")
                    zoom_slider.on_value_change(
                        lambda e: zoom_label.set_text(f"{e.value:.3f}")
                    )

                with ui.row().classes("gap-6"):
                    blur_toggle = ui.switch(
                        "Blur Background", value=cfg["video"].get("blur_background", True),
                    ).props("dense color=indigo")
                    caption_toggle = ui.switch(
                        "Burn-in Captions", value=cfg["video"].get("enable_captions", True),
                    ).props("dense color=indigo")

                with ui.row().classes("gap-4 w-full"):
                    fps_select = ui.select(
                        label="FPS", options={"24": "24", "30": "30"},
                        value=str(cfg["video"].get("fps", 24)),
                    ).classes("flex-1").props("outlined dense")
                    transition_select = ui.select(
                        label="Transition",
                        options={"crossfade": "Crossfade", "cut": "Cut"},
                        value=cfg["video"].get("transition", "crossfade"),
                    ).classes("flex-1").props("outlined dense")

        # -- Paths --
        with ui.card().classes("w-full rachna-card p-0 overflow-hidden"):
            _section_header("Paths", "folder", "gray")
            with ui.column().classes("px-5 py-4 gap-3"):
                output_path = ui.input(
                    label="Output Directory",
                    value=cfg["paths"].get("output", ""),
                ).classes("w-full").props("outlined dense")
                models_path = ui.input(
                    label="Models Cache",
                    value=cfg["paths"].get("models", ""),
                ).classes("w-full").props("outlined dense")

        # -- Save / Reset --
        with ui.row().classes("gap-3 mt-2"):
            def _save():
                c = config.load()
                c["llm"]["model"] = llm_select.value
                c["image"]["steps"] = int(img_steps.value)
                c["image"]["guidance_scale"] = float(img_guidance.value)
                c["tts"]["engine"] = tts_engine.value
                c["tts"]["voice"] = tts_voice.value
                c["tts"]["speed"] = float(tts_speed.value)
                c["stt"]["model_size"] = stt_model.value
                c["video"]["zoom_speed"] = float(zoom_slider.value)
                c["video"]["blur_background"] = blur_toggle.value
                c["video"]["enable_captions"] = caption_toggle.value
                c["video"]["fps"] = int(fps_select.value)
                c["video"]["transition"] = transition_select.value
                c["paths"]["output"] = output_path.value
                c["paths"]["models"] = models_path.value
                config.save(c)
                ui.notify("Settings saved!", type="positive")

            ui.button(
                "Save Settings", icon="save", on_click=_save,
            ).props("unelevated color=primary")

            ui.button(
                "Setup Page", icon="build",
                on_click=lambda: ui.navigate.to("/setup"),
            ).props("flat")

            ui.button(
                "Reset to Defaults", icon="restart_alt",
                on_click=lambda: (config.reset(), ui.navigate.to("/settings")),
            ).props("flat")


def _section_header(title: str, icon_name: str, color: str):
    with ui.row().classes(
        f"bg-{color}-50 dark:bg-{color}-900/20 px-5 py-3 items-center gap-3"
    ):
        with ui.element("div").classes(
            f"rachna-section-icon bg-{color}-100 dark:bg-{color}-900 text-{color}-600"
        ):
            ui.icon(icon_name).classes("text-xl")
        ui.label(title).classes("font-bold text-lg")
