# Summary: Video metadata extraction and shared timeline alignment.

"""Preprocess a clip so every evidence type shares one timeline.

Timestamps are stored in seconds. Frame indexes are 0-based decode order.
"""

from __future__ import annotations

from pathlib import Path

import av


def probe_video(video_path: Path) -> dict:
    """Read fps, frame count, duration, and resolution without keeping frames.

    Args:
        video_path: Path to an mp4 (or other PyAV-readable) clip.

    Returns:
        Dict with video_id, fps, frame_count, duration_sec, width, height.
    """
    if not video_path.is_file():
        raise FileNotFoundError(f"video not found: {video_path}")
    container = av.open(str(video_path))
    stream = container.streams.video[0]
    fps = float(stream.average_rate) if stream.average_rate else 1.0
    width = int(stream.width)
    height = int(stream.height)
    # Counting by decode is slower but matches later evidence frame indexes.
    frame_count = sum(1 for _ in container.decode(stream))
    container.close()
    if frame_count < 1:
        raise RuntimeError(f"no frames decoded from {video_path}")
    duration_sec = frame_count / fps if fps > 0 else float(frame_count)
    return {
        "video_id": video_path.stem,
        "video_path": str(video_path.resolve()),
        "fps": fps,
        "frame_count": frame_count,
        "duration_sec": duration_sec,
        "width": width,
        "height": height,
    }


def frame_index_to_sec(frame_idx: int, fps: float) -> float:
    """Map a 0-based frame index onto the shared second timeline."""
    if fps <= 0:
        return float(frame_idx)
    return float(frame_idx) / float(fps)


def sample_detect_indexes(frame_count: int, stride: int) -> list[int]:
    """Pick evenly spaced frame indexes for the object detector.

    Always include the first and last frame so short clips still get coverage.
    """
    if frame_count < 1:
        return []
    if stride < 1:
        raise ValueError("stride must be >= 1")
    indexes = list(range(0, frame_count, stride))
    if indexes[-1] != frame_count - 1:
        indexes.append(frame_count - 1)
    return indexes
