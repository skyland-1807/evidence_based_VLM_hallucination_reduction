# Summary: JSON schema helpers for raw / cleaned / selected evidence banks.

"""Evidence bank schemas matching the thesis O / T / A design.

O = per-frame detections, T = box tracks, A = temporal events/actions.
"""

from __future__ import annotations

from typing import Any


SCHEMA_VERSION = "0.2"


def empty_raw_bank(
    video_id: str,
    video_path: str,
    fps: float,
    duration_sec: float,
    frame_count: int,
    detector_name: str,
    tracker_name: str | None = None,
    action_name: str | None = None,
) -> dict[str, Any]:
    """Build an empty E_raw document with required metadata fields."""
    return {
        "schema_version": SCHEMA_VERSION,
        "video_id": video_id,
        "video_path": video_path,
        "fps": float(fps),
        "duration_sec": float(duration_sec),
        "frame_count": int(frame_count),
        "time_unit": "second",
        "experts": {
            "detector": detector_name,
            "tracker": tracker_name,
            "action": action_name,
        },
        "O": [],
        "T": [],
        "A": [],
        "R": [],
        "notes": "bbox_xyxy normalized to [0,1]; timestamps aligned to video timeline",
    }


def make_detection(
    det_id: str,
    category: str,
    bbox_xyxy: list[float],
    score: float,
    frame_idx: int,
    timestamp_sec: float,
) -> dict[str, Any]:
    """One O-item: category, box, confidence, frame index, timestamp."""
    return {
        "det_id": det_id,
        "category": category,
        "bbox_xyxy": [float(x) for x in bbox_xyxy],
        "score": float(score),
        "frame_idx": int(frame_idx),
        "timestamp_sec": float(timestamp_sec),
    }


def make_track(
    track_id: str,
    category: str,
    boxes: list[dict[str, Any]],
    score: float,
    t_start_sec: float,
    t_end_sec: float,
) -> dict[str, Any]:
    """One T-item matching thesis (id, category, per-frame boxes, span, score).

    Args:
        track_id: Stable track identifier, e.g. \"t0001\".
        category: Object class name shared by linked detections.
        boxes: Ordered list of {frame_idx, timestamp_sec, bbox_xyxy, score, det_id}.
        score: Mean detection confidence along the track.
        t_start_sec: First observation time in seconds.
        t_end_sec: Last observation time in seconds.
    """
    return {
        "track_id": track_id,
        "category": category,
        "boxes": boxes,
        "score": float(score),
        "t_start_sec": float(t_start_sec),
        "t_end_sec": float(t_end_sec),
        "duration_sec": float(max(0.0, t_end_sec - t_start_sec)),
        "num_boxes": len(boxes),
    }


def make_event(
    event_id: str,
    action: str,
    t_start_sec: float,
    t_end_sec: float,
    score: float,
) -> dict[str, Any]:
    """One A-item: action name, temporal interval, confidence."""
    return {
        "event_id": event_id,
        "action": action,
        "t_start_sec": float(t_start_sec),
        "t_end_sec": float(t_end_sec),
        "duration_sec": float(max(0.0, t_end_sec - t_start_sec)),
        "score": float(score),
    }
