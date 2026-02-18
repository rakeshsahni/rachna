"""Video assembly via MoviePy v2: images + audio + effects.
Captions burned via ffmpeg subtitle filter (reliable, cross-platform)."""

import logging
import os
import subprocess
import shutil

import numpy as np
from PIL import Image, ImageFilter

from rachna import config

log = logging.getLogger(__name__)

# Target video dimensions per format
TARGET_SIZES = {
    "landscape": (1920, 1080),
    "portrait": (1080, 1920),
    "square": (1080, 1080),
}


def assemble_video(
    image_paths: list[str],
    audio_path: str,
    output_path: str,
    srt_path: str | None = None,
    video_format: str = "portrait",
    progress_callback=None,
) -> str:
    """Assemble final video from images + audio, then burn captions via ffmpeg."""
    from moviepy import (
        AudioFileClip,
        CompositeVideoClip,
        ImageClip,
        concatenate_videoclips,
    )

    cfg = config.load()["video"]
    fps = cfg.get("fps", 24)
    zoom_speed = cfg.get("zoom_speed", 0.04)
    blur_bg = cfg.get("blur_background", True)
    burn_captions = cfg.get("enable_captions", True) and srt_path is not None

    target_w, target_h = TARGET_SIZES.get(video_format, TARGET_SIZES["portrait"])

    audio_clip = AudioFileClip(audio_path)
    total_duration = audio_clip.duration
    num_images = len(image_paths)
    duration_per = total_duration / num_images

    if progress_callback:
        progress_callback("Building video clips", 0.1)

    # Build image clips
    clips = []
    for i, img_path in enumerate(image_paths):
        img = Image.open(img_path)

        fg_img = _fit_image(img, target_w, target_h)
        fg_array = np.array(fg_img)

        def make_zoom(t, speed=zoom_speed):
            return 1 + speed * t

        fg_clip = (
            ImageClip(fg_array)
            .with_duration(duration_per)
            .with_fps(fps)
            .resized(make_zoom)
            .with_position("center")
        )

        if blur_bg:
            bg_img = img.resize((target_w, target_h), Image.LANCZOS)
            bg_img = bg_img.filter(ImageFilter.GaussianBlur(radius=25))
            bg_array = np.array(bg_img)

            bg_clip = (
                ImageClip(bg_array)
                .with_duration(duration_per)
                .with_fps(fps)
                .resized(make_zoom)
                .with_position("center")
            )
            clip = CompositeVideoClip([bg_clip, fg_clip], size=(target_w, target_h))
        else:
            clip = CompositeVideoClip([fg_clip], size=(target_w, target_h))

        clips.append(clip)

        if progress_callback:
            progress_callback("Building video clips", 0.1 + 0.4 * (i + 1) / num_images)

    video = concatenate_videoclips(clips)
    video = video.with_audio(audio_clip)

    if progress_callback:
        progress_callback("Rendering video", 0.6)

    # If burning captions, render to temp file first, then overlay with ffmpeg
    if burn_captions:
        temp_path = output_path.replace(".mp4", "_temp.mp4")
    else:
        temp_path = output_path

    video.write_videofile(
        temp_path,
        codec="libx264",
        audio_codec="aac",
        fps=fps,
        logger=None,
    )

    video.close()
    audio_clip.close()

    # Burn captions using ffmpeg (reliable, cross-platform, no ImageMagick needed)
    if burn_captions:
        if progress_callback:
            progress_callback("Burning captions", 0.85)

        success = _burn_srt_with_ffmpeg(temp_path, srt_path, output_path, video_format)

        # Clean up temp file
        try:
            os.remove(temp_path)
        except OSError:
            pass

        if not success:
            # If ffmpeg subtitle burn failed, just use the video without captions
            log.warning("Caption burn failed, using video without captions")
            if not os.path.exists(output_path):
                os.rename(temp_path, output_path)

    if progress_callback:
        progress_callback("Video complete", 1.0)

    return output_path


def _burn_srt_with_ffmpeg(
    video_path: str, srt_path: str, output_path: str, video_format: str
) -> bool:
    """Burn SRT subtitles into video using ffmpeg's subtitle filter.

    This is the same approach used in professional subtitle workflows.
    Works on macOS, Windows, and Linux without any extra dependencies.
    """
    ffmpeg_bin = _get_ffmpeg_path()
    if not ffmpeg_bin:
        log.warning("ffmpeg not found, skipping caption burn")
        return False

    # Caption style tuned per format.
    # FontSize in ASS scales with video resolution, so we use small values.
    # MarginV pushes captions up from the bottom edge.
    styles = {
        "landscape": {"font_size": 8, "margin_v": 20, "margin_l": 200, "margin_r": 200},
        "portrait":  {"font_size": 8, "margin_v": 50, "margin_l": 40,  "margin_r": 40},
        "square":    {"font_size": 8, "margin_v": 30, "margin_l": 80,  "margin_r": 80},
    }
    s = styles.get(video_format, styles["portrait"])

    # ASS subtitle style: white text, black outline, bottom-center
    force_style = (
        f"FontSize={s['font_size']},"
        f"FontName=Arial,"
        f"PrimaryColour=&H00FFFFFF,"    # white text
        f"OutlineColour=&H00000000,"    # black outline
        f"BackColour=&H80000000,"       # semi-transparent black bg
        f"BorderStyle=4,"               # opaque box behind text
        f"Outline=1,"
        f"Shadow=0,"
        f"MarginV={s['margin_v']},"
        f"MarginL={s['margin_l']},"
        f"MarginR={s['margin_r']},"
        f"Alignment=2"                  # bottom center
    )

    # Escape the SRT path for ffmpeg filter (handle special chars and colons on Windows)
    srt_escaped = srt_path.replace("\\", "/").replace(":", "\\:")

    cmd = [
        ffmpeg_bin,
        "-i", video_path,
        "-vf", f"subtitles={srt_escaped}:force_style='{force_style}'",
        "-c:a", "copy",
        "-y",  # overwrite output
        output_path,
    ]

    log.info(f"Burning captions: {' '.join(cmd)}")

    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=300
        )
        if result.returncode == 0:
            log.info("Captions burned successfully")
            return True
        else:
            log.warning(f"ffmpeg subtitle burn failed: {result.stderr[:200]}")
            return False
    except Exception as e:
        log.warning(f"ffmpeg subtitle burn error: {e}")
        return False


def _get_ffmpeg_path() -> str | None:
    """Find ffmpeg: prefer imageio-ffmpeg bundled binary (guaranteed subtitle filter),
    fall back to system ffmpeg."""
    # Bundled via imageio-ffmpeg (guaranteed to have subtitles filter)
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        pass

    # System ffmpeg (may or may not have libass/subtitles filter)
    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        return system_ffmpeg

    return None


def _fit_image(img: Image.Image, target_w: int, target_h: int) -> Image.Image:
    """Resize image to fit within target dimensions while maintaining aspect ratio."""
    img_w, img_h = img.size
    ratio = min(target_w / img_w, target_h / img_h)
    new_w = int(img_w * ratio)
    new_h = int(img_h * ratio)
    return img.resize((new_w, new_h), Image.LANCZOS)
