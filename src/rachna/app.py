"""NiceGUI app: routes, layout, launch."""

from nicegui import app, ui

from rachna import __app_name__, __version__

# Global CSS injected into every page for consistent theming
_GLOBAL_CSS = """
<style>
    :root {
        --rachna-primary: #6366f1;
        --rachna-primary-dark: #4f46e5;
        --rachna-accent: #f59e0b;
        --rachna-bg: #0f172a;
    }
    body { font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important; }
    .rachna-gradient { background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 50%, #a855f7 100%); }
    .rachna-card {
        border: 1px solid rgba(99, 102, 241, 0.15);
        border-radius: 12px !important;
        transition: box-shadow 0.2s ease, border-color 0.2s ease;
    }
    .rachna-card:hover {
        border-color: rgba(99, 102, 241, 0.3);
        box-shadow: 0 4px 20px rgba(99, 102, 241, 0.08);
    }
    .rachna-section-icon {
        width: 40px; height: 40px; border-radius: 10px;
        display: flex; align-items: center; justify-content: center;
        font-size: 20px;
    }
    .q-field--outlined .q-field__control { border-radius: 10px !important; }
    .q-btn { border-radius: 10px !important; text-transform: none !important; font-weight: 600 !important; }
</style>
"""


def run(port: int = 8080):
    """Launch the Rachna NiceGUI application."""
    from pathlib import Path

    from rachna import config

    cfg = config.load()
    output_dir = Path(cfg["paths"]["output"])
    output_dir.mkdir(parents=True, exist_ok=True)
    app.add_media_files("/output", output_dir)

    @ui.page("/")
    def main_page():
        from rachna.ui.setup_page import is_first_run

        ui.add_head_html(_GLOBAL_CSS)

        if is_first_run():
            # Render setup inline — no redirect avoids WebSocket drops
            ui.page_title(f"{__app_name__} - Setup")
            from rachna.ui.setup_page import create_setup_page
            create_setup_page()
        else:
            ui.page_title(f"{__app_name__} (रचना) - Text to Video")
            from rachna.ui.main_page import create_main_page
            create_main_page()

    @ui.page("/setup")
    def setup_page():
        ui.add_head_html(_GLOBAL_CSS)
        ui.page_title(f"{__app_name__} - Setup")
        from rachna.ui.setup_page import create_setup_page
        create_setup_page()

    @ui.page("/settings")
    def settings_page():
        ui.add_head_html(_GLOBAL_CSS)
        ui.page_title(f"{__app_name__} - Settings")
        from rachna.ui.settings_page import create_settings_page
        create_settings_page()

    print(f"\n  {__app_name__} (रचना) v{__version__}")
    print(f"  Open http://localhost:{port} in your browser\n")

    ui.run(
        title=f"{__app_name__} (रचना)",
        port=port,
        reload=False,
        show=True,
    )
