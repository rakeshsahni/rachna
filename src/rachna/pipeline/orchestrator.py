"""Main pipeline orchestrator: coordinates all stages from text to video."""

from pathlib import Path
from typing import Callable

from rachna import config
from rachna.pipeline import captions, image_gen, llm, stt, tts, video
from rachna.utils.files import get_project_dir


class PipelineResult:
    def __init__(self):
        self.video_path: str = ""
        self.audio_path: str = ""
        self.srt_path: str = ""
        self.image_paths: list[str] = []
        self.prompts: list[str] = []
        self.project_dir: str = ""
        self.error: str | None = None


class ProgressInfo:
    def __init__(self, stage: str, stage_num: int, total_stages: int,
                 detail: str = "", progress: float = 0.0):
        self.stage = stage
        self.stage_num = stage_num
        self.total_stages = total_stages
        self.detail = detail
        self.progress = progress

    @property
    def overall_progress(self) -> float:
        stage_weight = 1.0 / self.total_stages
        return (self.stage_num - 1) / self.total_stages + stage_weight * self.progress


ProgressCallback = Callable[[ProgressInfo], None]


def run_pipeline(
    text: str,
    title: str = "Untitled",
    video_format: str | None = None,
    num_images: str | int = "auto",
    progress_callback: ProgressCallback | None = None,
) -> PipelineResult:
    """Run the full text-to-video pipeline.

    Stages: LLM prompts → TTS audio → Image generation → STT captions → Video assembly
    """
    result = PipelineResult()
    cfg = config.load()

    if video_format is None:
        video_format = cfg["video"].get("format", "portrait")

    # Determine number of images
    if num_images == "auto" or num_images is None:
        word_count = len(text.split())
        num_images = max(3, min(word_count // 25, 20))
    else:
        num_images = int(num_images)

    total_stages = 5
    enable_captions = cfg["video"].get("enable_captions", True)

    def _progress(stage: str, stage_num: int, detail: str = "", progress: float = 0.0):
        if progress_callback:
            progress_callback(ProgressInfo(stage, stage_num, total_stages, detail, progress))

    try:
        # Setup project directory
        project_dir = get_project_dir(title)
        result.project_dir = str(project_dir)
        images_dir = project_dir / "images"

        # --- Stage 1: LLM - Summarize if needed & generate image prompts ---
        _progress("Generating prompts", 1, "Processing text with LLM...", 0.0)

        story = text
        if len(text.split()) > 500:
            _progress("Generating prompts", 1, "Summarizing long text...", 0.2)
            story = llm.summarize(text)

        _progress("Generating prompts", 1, f"Creating {num_images} image prompts...", 0.5)
        prompts = llm.generate_image_prompts(story, num_images)
        result.prompts = prompts
        _progress("Generating prompts", 1, f"Got {len(prompts)} prompts", 1.0)

        # --- Stage 2: TTS - Generate narration audio ---
        _progress("Generating audio", 2, "Synthesizing speech...", 0.0)
        audio_path = str(project_dir / "narration.wav")
        tts_engine = tts.get_tts_engine()
        duration = tts_engine.synthesize(story, audio_path)
        result.audio_path = audio_path
        _progress("Generating audio", 2, f"Audio: {duration:.1f}s", 1.0)

        # --- Stage 3: Image generation ---
        _progress("Generating images", 3, "Loading image model...", 0.0)

        def _img_progress(i, total, prompt):
            _progress("Generating images", 3, f"Image {i+1}/{total}", i / total)

        image_paths = image_gen.generate_batch(
            prompts, str(images_dir), video_format=video_format,
            progress_callback=_img_progress,
        )
        result.image_paths = image_paths
        _progress("Generating images", 3, "All images generated", 1.0)

        # Free GPU memory after image generation
        image_gen.unload_model()

        # --- Stage 4: STT + Captions ---
        srt_path = None
        if enable_captions:
            _progress("Generating captions", 4, "Transcribing audio...", 0.0)
            segments = stt.transcribe(audio_path)
            srt_path = str(project_dir / "captions.srt")
            captions.segments_to_srt(segments, srt_path)
            result.srt_path = srt_path
            _progress("Generating captions", 4, f"{len(segments)} caption segments", 1.0)
        else:
            _progress("Generating captions", 4, "Skipped", 1.0)

        # --- Stage 5: Video assembly (with burned-in captions if enabled) ---
        _progress("Assembling video", 5, "Building video...", 0.0)
        video_path = str(project_dir / "output.mp4")

        def _video_progress(detail, pct):
            _progress("Assembling video", 5, detail, pct)

        video.assemble_video(
            image_paths, audio_path, video_path,
            srt_path=srt_path, video_format=video_format,
            progress_callback=_video_progress,
        )
        result.video_path = video_path
        _progress("Assembling video", 5, "Video complete!", 1.0)

    except Exception as e:
        result.error = str(e)
        if progress_callback:
            progress_callback(ProgressInfo("Error", 0, total_stages, str(e), 0.0))

    return result
