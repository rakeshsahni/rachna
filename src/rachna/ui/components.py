"""Reusable UI components for Rachna."""

from nicegui import ui


def hardware_info_card(info: dict):
    """Display hardware information in the sidebar."""
    with ui.card().classes("w-full rachna-card"):
        with ui.row().classes("items-center gap-2 mb-2"):
            ui.icon("memory").classes("text-indigo-400 text-lg")
            ui.label("Hardware").classes("font-bold text-xs text-gray-400 uppercase tracking-wider")

        device_name = info.get("device_name", "Unknown")
        device = info.get("device", "cpu").upper()
        ram = info.get("ram_gb", 0)
        vram = info.get("vram_gb", 0)

        ui.label(device_name).classes("text-sm font-semibold")

        with ui.row().classes("gap-3 mt-1"):
            _chip(device, "indigo")
            _chip(f"{ram}GB RAM", "slate")
            if vram > 0 and device != "CPU":
                _chip(f"{vram}GB VRAM", "violet")


def image_gallery(image_paths: list[str]):
    """Display a scrollable gallery of generated images."""
    with ui.row().classes("w-full flex-wrap gap-3"):
        for path in image_paths:
            ui.image(path).classes(
                "w-28 h-28 object-cover rounded-lg border border-gray-100 "
                "dark:border-gray-800 cursor-pointer hover:scale-105 transition-transform"
            )


def _chip(text: str, color: str):
    """Small colored chip/badge."""
    ui.label(text).classes(
        f"text-xs px-2 py-0.5 rounded-md font-medium "
        f"bg-{color}-100 dark:bg-{color}-900/30 text-{color}-600 dark:text-{color}-400"
    )
