# Summary: Build O evidence with YOLO-World open-vocabulary detection.

"""Run YOLO-World on selected frames and append detections to E_raw['O'].

Tracks (T) and events (A) are filled later by build_evidence.
Class names come from question noun-phrase extraction plus synonym expansion.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import av
from PIL import Image

from evidence_pipeline.preprocess import frame_index_to_sec, sample_detect_indexes
from evidence_pipeline.schema import empty_raw_bank, make_detection
from evidence_pipeline.vocab_classes import classes_from_question


def load_yolo_world(model_name: str = "yolov8s-worldv2.pt"):
    """Load an Ultralytics YOLO-World checkpoint.

    Args:
        model_name: Local path or Ultralytics model id.

    Returns:
        Loaded YOLO-World model.
    """
    from ultralytics import YOLO

    return YOLO(model_name)


def _decode_frame(video_path: Path, frame_idx: int) -> Image.Image:
    """Decode one frame by sequential index (matches probe frame_count)."""
    container = av.open(str(video_path))
    stream = container.streams.video[0]
    image = None
    for index, frame in enumerate(container.decode(stream)):
        if index == frame_idx:
            image = frame.to_image()
            break
    container.close()
    if image is None:
        raise RuntimeError(f"failed to decode frame {frame_idx} from {video_path}")
    return image


def build_raw_object_bank(
    video_path: Path,
    meta: dict,
    question: str,
    model,
    stride: int = 8,
    conf_threshold: float = 0.25,
    use_llm_vocab: bool = True,
) -> dict[str, Any]:
    """Detect objects on strided frames and return a filled E_raw dict.

    Args:
        video_path: Clip path.
        meta: Output of preprocess.probe_video.
        question: Used to build open-vocabulary classes.
        model: YOLO-World model from load_yolo_world.
        stride: Detect every N-th frame.
        conf_threshold: Minimum detector score kept in O.
        use_llm_vocab: If True, DeepSeek extracts noun phrases first.

    Returns:
        E_raw JSON-serializable dict with O filled; T and A empty.
    """
    classes = classes_from_question(question, use_llm=use_llm_vocab)
    vocab_source = getattr(classes_from_question, "last_source", "unknown")
    seed_phrases = getattr(classes_from_question, "last_phrases", [])
    # YOLO-World needs set_classes before predict for open vocabulary.
    model.set_classes(classes)

    bank = empty_raw_bank(
        video_id=meta["video_id"],
        video_path=meta["video_path"],
        fps=meta["fps"],
        duration_sec=meta["duration_sec"],
        frame_count=meta["frame_count"],
        detector_name=getattr(model, "model_name", None)
        or str(getattr(model, "ckpt_path", "yolov8s-worldv2")),
    )
    bank["vocab"] = {
        "source": vocab_source,
        "seed_phrases": list(seed_phrases),
        "classes": list(classes),
    }

    indexes = sample_detect_indexes(meta["frame_count"], stride)
    width = float(meta["width"])
    height = float(meta["height"])
    det_counter = 0
    for frame_idx in indexes:
        image = _decode_frame(video_path, frame_idx)
        results = model.predict(image, conf=conf_threshold, verbose=False)
        if not results:
            continue
        result = results[0]
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            continue
        xyxy = boxes.xyxy.cpu().tolist()
        scores = boxes.conf.cpu().tolist()
        cls_ids = boxes.cls.cpu().tolist()
        names = result.names
        timestamp = frame_index_to_sec(frame_idx, meta["fps"])
        for box, score, cls_id in zip(xyxy, scores, cls_ids):
            x1, y1, x2, y2 = box
            category = names.get(int(cls_id), str(int(cls_id)))
            norm = [
                max(0.0, min(1.0, x1 / width)),
                max(0.0, min(1.0, y1 / height)),
                max(0.0, min(1.0, x2 / width)),
                max(0.0, min(1.0, y2 / height)),
            ]
            det_counter += 1
            bank["O"].append(
                make_detection(
                    det_id=f"d{det_counter:04d}",
                    category=str(category),
                    bbox_xyxy=norm,
                    score=float(score),
                    frame_idx=frame_idx,
                    timestamp_sec=timestamp,
                )
            )
    bank["notes"] += (
        f"; detect_stride={stride}; classes={len(classes)}; vocab_source={vocab_source}"
    )
    return bank
