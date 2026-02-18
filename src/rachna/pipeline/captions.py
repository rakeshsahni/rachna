"""SRT caption file generation from STT segments."""


def segments_to_srt(segments: list[dict], output_path: str) -> str:
    """Convert transcription segments to SRT subtitle file.

    Args:
        segments: List of {start: float, end: float, text: str}
        output_path: Path to write the .srt file

    Returns:
        The output_path
    """
    with open(output_path, "w", encoding="utf-8") as f:
        for i, seg in enumerate(segments, 1):
            start = _format_time(seg["start"])
            end = _format_time(seg["end"])
            text = seg["text"]
            f.write(f"{i}\n{start} --> {end}\n{text}\n\n")

    return output_path


def parse_srt(srt_path: str) -> list[dict]:
    """Parse an SRT file into segments."""
    segments = []
    with open(srt_path, "r", encoding="utf-8") as f:
        content = f.read()

    blocks = content.strip().split("\n\n")
    for block in blocks:
        lines = block.strip().split("\n")
        if len(lines) >= 3:
            time_parts = lines[1].split(" --> ")
            if len(time_parts) == 2:
                segments.append(
                    {
                        "start": _parse_time(time_parts[0].strip()),
                        "end": _parse_time(time_parts[1].strip()),
                        "text": " ".join(lines[2:]),
                    }
                )

    return segments


def _format_time(seconds: float) -> str:
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int((seconds % 1) * 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def _parse_time(time_str: str) -> float:
    parts = time_str.replace(",", ":").split(":")
    h, m, s, ms = int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3])
    return h * 3600 + m * 60 + s + ms / 1000
