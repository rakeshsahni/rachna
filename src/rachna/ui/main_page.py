"""Main creation page: sidebar + content area."""

import asyncio

from nicegui import ui

from rachna import config
from rachna.pipeline.orchestrator import PipelineResult, ProgressInfo, run_pipeline
from rachna.ui.components import hardware_info_card, image_gallery
from rachna.utils.device import detect_device, recommend_models


def create_main_page():
    hw_info = detect_device()
    cfg = config.load()

    state = {"generating": False, "result": None}

    # -- Header --
    with ui.header().classes(
        "bg-slate-900 text-white items-center justify-between px-6"
    ):
        with ui.row().classes("items-center gap-3"):
            with ui.element("div").classes(
                "w-8 h-8 rounded-lg rachna-gradient flex items-center justify-center"
            ):
                ui.label("R").classes("text-white font-black text-sm")
            ui.label("RACHNA").classes("text-lg font-bold tracking-wider")
            ui.label("रचना").classes("text-sm text-white/50")

        with ui.row().classes("items-center gap-1"):
            ui.button(
                icon="tune",
                on_click=lambda: ui.navigate.to("/settings"),
            ).props("flat round color=white size=sm")
            dark = ui.dark_mode()
            ui.button(
                icon="dark_mode",
                on_click=lambda: dark.toggle(),
            ).props("flat round color=white size=sm")

    # -- Body --
    with ui.row().classes("w-full min-h-screen"):

        # -- Sidebar --
        with ui.column().classes(
            "w-72 shrink-0 p-5 gap-5 bg-slate-50 dark:bg-slate-900 "
            "border-r border-gray-100 dark:border-gray-800"
        ):
            # Video Format
            ui.label("Video Format").classes("font-bold text-xs text-gray-400 uppercase tracking-wider")
            format_radio = ui.radio(
                options={
                    "landscape": "Landscape 16:9",
                    "portrait": "Portrait 9:16",
                    "square": "Square 1:1",
                },
                value=cfg["video"].get("format", "portrait"),
            ).props("dense")

            ui.separator().classes("my-1")

            # Language
            ui.label("Language").classes("font-bold text-xs text-gray-400 uppercase tracking-wider")
            language_select = ui.select(
                options={"en": "English", "hi": "Hindi"},
                value=cfg["tts"].get("language", "en"),
            ).classes("w-full").props("outlined dense")

            # TTS
            ui.label("Voice Engine").classes(
                "font-bold text-xs text-gray-400 uppercase tracking-wider mt-2"
            )
            tts_select = ui.select(
                options={"kokoro": "Kokoro (EN)", "piper": "Piper (Multi)"},
                value=cfg["tts"].get("engine", "kokoro"),
            ).classes("w-full").props("outlined dense")

            ui.separator().classes("my-1")

            # Hardware card
            hardware_info_card(hw_info)

        # -- Main Content --
        with ui.column().classes("flex-1 p-8 gap-5 max-w-4xl"):

            # Title + description
            ui.label("Create a Video").classes("text-2xl font-bold")
            ui.label(
                "Paste your story below. Rachna will generate narration, AI images, "
                "and assemble everything into a video with captions."
            ).classes("text-gray-500 text-sm -mt-3")

            # Story input
            story_input = ui.textarea(
                placeholder=(
                    "Once upon a time in a small village...\n\n"
                    "Paste any story, article, or script here. "
                    "Rachna handles the rest."
                ),
            ).classes("w-full").props("outlined rows=10")

            # Title input
            title_input = ui.input(
                label="Video Title",
                placeholder="My Amazing Story",
            ).classes("w-full").props("outlined dense")

            # Options row
            with ui.card().classes("w-full rachna-card"):
                with ui.row().classes("items-center gap-2 mb-3"):
                    ui.icon("tune").classes("text-indigo-500")
                    ui.label("Options").classes("font-semibold text-sm")

                with ui.row().classes("gap-6 flex-wrap items-center"):
                    caption_toggle = ui.switch(
                        "Captions", value=cfg["video"].get("enable_captions", True)
                    ).props("dense color=indigo")
                    blur_toggle = ui.switch(
                        "Blur BG", value=cfg["video"].get("blur_background", True)
                    ).props("dense color=indigo")

                    with ui.row().classes("items-center gap-2 ml-auto"):
                        ui.label("Images:").classes("text-xs text-gray-400")
                        image_count = ui.select(
                            options={"auto": "Auto", "3": "3", "5": "5", "8": "8", "10": "10", "15": "15"},
                            value="auto",
                        ).classes("w-20").props("outlined dense")

            # Generate Button
            generate_btn = ui.button(
                "Generate Video", icon="play_arrow",
                on_click=lambda: start_generation(),
            ).props("unelevated size=lg color=primary").classes("w-full")

            # Progress
            progress_container = ui.column().classes("w-full gap-2")
            progress_container.set_visibility(False)

            # Preview
            preview_container = ui.column().classes("w-full gap-4")
            preview_container.set_visibility(False)

            # -- Generation logic --
            progress_bar = None
            progress_label = None
            progress_stage = None

            async def start_generation():
                text = story_input.value
                if not text or not text.strip():
                    ui.notify("Please enter a story first", type="warning")
                    return
                if state["generating"]:
                    ui.notify("Already generating", type="warning")
                    return

                state["generating"] = True
                generate_btn.disable()

                progress_container.clear()
                progress_container.set_visibility(True)
                preview_container.clear()
                preview_container.set_visibility(False)

                nonlocal progress_bar, progress_label, progress_stage
                with progress_container:
                    with ui.card().classes("w-full rachna-card"):
                        progress_stage = ui.label("Starting...").classes("font-bold text-indigo-600")
                        progress_bar = ui.linear_progress(value=0, show_value=False).props(
                            "color=indigo"
                        ).classes("w-full mt-2")
                        progress_label = ui.label("Initializing pipeline...").classes(
                            "text-xs text-gray-400 mt-1"
                        )

                title = title_input.value or "Untitled"
                fmt = format_radio.value
                n_images = image_count.value

                c = config.load()
                c["video"]["format"] = fmt
                c["video"]["enable_captions"] = caption_toggle.value
                c["video"]["blur_background"] = blur_toggle.value
                c["tts"]["engine"] = tts_select.value
                c["tts"]["language"] = language_select.value
                config.save(c)

                def on_progress(info: ProgressInfo):
                    if progress_bar:
                        progress_bar.set_value(info.overall_progress)
                    if progress_stage:
                        progress_stage.set_text(
                            f"Step {info.stage_num}/{info.total_stages}: {info.stage}"
                        )
                    if progress_label:
                        progress_label.set_text(info.detail)

                try:
                    result = await asyncio.get_event_loop().run_in_executor(
                        None,
                        lambda: run_pipeline(
                            text=text, title=title,
                            video_format=fmt, num_images=n_images,
                            progress_callback=on_progress,
                        ),
                    )
                    state["result"] = result
                    if result.error:
                        ui.notify(f"Error: {result.error}", type="negative", timeout=10000)
                        progress_stage.set_text(f"Error: {result.error}")
                    else:
                        ui.notify("Video generated!", type="positive")
                        _show_preview(preview_container, result)
                except Exception as e:
                    ui.notify(f"Error: {e}", type="negative", timeout=10000)
                finally:
                    state["generating"] = False
                    generate_btn.enable()


def _show_preview(container, result: PipelineResult):
    container.clear()
    container.set_visibility(True)

    with container:
        ui.label("Your Video is Ready").classes("text-xl font-bold text-green-600")

        with ui.row().classes("w-full gap-4 flex-wrap"):
            if result.video_path:
                with ui.card().classes("flex-1 min-w-[300px] rachna-card"):
                    with ui.row().classes("items-center gap-2 mb-3"):
                        ui.icon("smart_display").classes("text-indigo-500 text-xl")
                        ui.label("Video").classes("font-semibold")
                    ui.video(result.video_path).classes("w-full rounded-lg")

            if result.audio_path:
                with ui.card().classes("flex-1 min-w-[300px] rachna-card"):
                    with ui.row().classes("items-center gap-2 mb-3"):
                        ui.icon("audiotrack").classes("text-violet-500 text-xl")
                        ui.label("Audio").classes("font-semibold")
                    ui.audio(result.audio_path).classes("w-full")

        if result.image_paths:
            ui.label("Generated Images").classes("text-lg font-semibold mt-2")
            image_gallery(result.image_paths)

        with ui.row().classes("gap-3 mt-4"):
            if result.video_path:
                ui.button(
                    "Download MP4", icon="download",
                    on_click=lambda: ui.download(result.video_path),
                ).props("unelevated color=primary")
            if result.srt_path:
                ui.button(
                    "Download SRT", icon="subtitles",
                    on_click=lambda: ui.download(result.srt_path),
                ).props("outline")

        if result.project_dir:
            ui.label(f"Saved to: {result.project_dir}").classes("text-xs text-gray-400 mt-2")
