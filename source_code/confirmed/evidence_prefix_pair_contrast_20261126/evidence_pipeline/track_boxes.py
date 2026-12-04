# Summary: Link per-frame YOLO boxes into category-consistent tracks (T).

"""Greedy IoU box tracker for strided open-vocabulary detections.

This is intentionally simple: same-category association by IoU, with a
bounded frame gap. It matches the thesis T fields without requiring a
separate ReID model. Replace with ByteTrack later if needed.
"""

from __future__ import annotations

from typing import Any

from evidence_pipeline.schema import make_track


def box_iou(a: list[float], b: list[float]) -> float:
    """IoU for normalized xyxy boxes."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    denom = area_a + area_b - inter
    if denom <= 0.0:
        return 0.0
    return inter / denom


def build_tracks_from_detections(
    detections: list[dict[str, Any]],
    *,
    iou_threshold: float = 0.3,
    max_frame_gap: int = 24,
    min_boxes: int = 1,
) -> list[dict[str, Any]]:
    """Associate O detections into box tracks.

    Args:
        detections: Raw O list from YOLO-World.
        iou_threshold: Minimum IoU to continue a track.
        max_frame_gap: Max frame index gap between linked detections.
        min_boxes: Drop tracks shorter than this many observations.

    Returns:
        List of T items (make_track).
    """
    if not detections:
        return []

    ordered = sorted(
        detections,
        key=lambda d: (int(d["frame_idx"]), -float(d.get("score", 0.0))),
    )

    # Active tracks: last box / frame / category / accumulated boxes.
    active: list[dict[str, Any]] = []
    finished: list[dict[str, Any]] = []

    def _close(track: dict[str, Any]) -> None:
        boxes = track["boxes"]
        if len(boxes) < min_boxes:
            return
        scores = [float(b["score"]) for b in boxes]
        finished.append(
            make_track(
                track_id="",  # filled after sort
                category=track["category"],
                boxes=boxes,
                score=sum(scores) / len(scores),
                t_start_sec=float(boxes[0]["timestamp_sec"]),
                t_end_sec=float(boxes[-1]["timestamp_sec"]),
            )
        )

    for det in ordered:
        frame_idx = int(det["frame_idx"])
        category = str(det["category"])
        bbox = [float(x) for x in det["bbox_xyxy"]]
        score = float(det.get("score", 0.0))
        point = {
            "frame_idx": frame_idx,
            "timestamp_sec": float(det["timestamp_sec"]),
            "bbox_xyxy": bbox,
            "score": score,
            "det_id": det.get("det_id"),
        }

        # Expire tracks that have been missing too long.
        still_active: list[dict[str, Any]] = []
        for track in active:
            if frame_idx - int(track["last_frame"]) > max_frame_gap:
                _close(track)
            else:
                still_active.append(track)
        active = still_active

        best_i = -1
        best_iou = iou_threshold
        for index, track in enumerate(active):
            if track["category"] != category:
                continue
            gap = frame_idx - int(track["last_frame"])
            if gap <= 0 or gap > max_frame_gap:
                continue
            iou = box_iou(track["last_bbox"], bbox)
            if iou >= best_iou:
                best_iou = iou
                best_i = index

        if best_i >= 0:
            track = active[best_i]
            track["boxes"].append(point)
            track["last_frame"] = frame_idx
            track["last_bbox"] = bbox
        else:
            active.append(
                {
                    "category": category,
                    "boxes": [point],
                    "last_frame": frame_idx,
                    "last_bbox": bbox,
                }
            )

    for track in active:
        _close(track)

    finished.sort(key=lambda t: (t["t_start_sec"], -t["score"]))
    for index, track in enumerate(finished, start=1):
        track["track_id"] = f"t{index:04d}"
    return finished
