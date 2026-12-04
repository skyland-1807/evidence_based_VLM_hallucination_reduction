# Summary: Orchestrate O detection, box tracks (T), and ActionFormer events (A).

"""Build a complete E_raw bank for one (video, question) pair."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from evidence_pipeline.detect_actionformer import build_events
from evidence_pipeline.detect_yolo_world import build_raw_object_bank, load_yolo_world
from evidence_pipeline.relation_evidence import attach_relations
from evidence_pipeline.track_boxes import build_tracks_from_detections


def build_raw_evidence(
    video_path: Path,
    meta: dict[str, Any],
    question: str,
    yolo_model,
    *,
    detect_stride: int = 8,
    detect_conf: float = 0.25,
    use_llm_vocab: bool = True,
    action_backend: str = "auto",
    action_device: str | None = None,
    action_conf: float = 0.0,
    track_iou: float = 0.3,
    track_max_frame_gap: int = 24,
) -> dict[str, Any]:
    """Run detector → box tracker → event expert into one E_raw document.

    Args:
        video_path: Clip path.
        meta: preprocess.probe_video output.
        question: Used for open-vocab class selection.
        yolo_model: Loaded YOLO-World model.
        detect_stride: Frame stride for YOLO-World.
        detect_conf: YOLO confidence threshold for kept detections.
        use_llm_vocab: DeepSeek NP vocab switch.
        action_backend: \"auto\" | \"xclip\" | \"actionformer\" | \"kinetics_sw\" | \"skip\".
        action_device: Optional device for action expert.
        action_conf: Minimum action score kept by the expert (0 keeps all).
        track_iou: IoU threshold for box association.
        track_max_frame_gap: Max gap (frames) when linking boxes.

    Returns:
        E_raw with O, T, A filled and experts annotated.
    """
    bank = build_raw_object_bank(
        video_path=video_path,
        meta=meta,
        question=question,
        model=yolo_model,
        stride=detect_stride,
        conf_threshold=detect_conf,
        use_llm_vocab=use_llm_vocab,
    )
    tracks = build_tracks_from_detections(
        bank["O"],
        iou_threshold=track_iou,
        max_frame_gap=track_max_frame_gap,
    )
    events, action_name = build_events(
        video_path,
        meta,
        backend=action_backend,
        conf_threshold=action_conf,
        device=action_device,
        question=question,
    )
    bank["T"] = tracks
    bank["A"] = events
    bank["experts"]["tracker"] = "iou_box_track"
    bank["experts"]["action"] = action_name
    bank["notes"] += f"; tracks={len(tracks)}; events={len(events)}; action={action_name}"
    # Question-constrained pairwise geometry (lightweight R channel).
    attach_relations(bank, question)
    return bank


__all__ = ["build_raw_evidence", "load_yolo_world"]
