# Summary: Temporal event evidence (A) with ActionFormer as the target expert.

"""Build A events for E_raw.

Target expert: ActionFormer (Zhang et al., ECCV 2022). Official inference
needs the release code, a checkpoint, and matching video features under:

    E:/Essay/model/ActionFormer/

Until that bundle is installed, backend=\"auto\" falls back to a Kinetics-400
sliding-window classifier that writes the same A schema so filter/prefix can
be developed end-to-end. Recorded expert name always reflects the backend used.

Install official ActionFormer (manual):

    git clone https://github.com/happyharrycn/actionformer_release \\
        E:/Essay/model/ActionFormer/actionformer_release
    # then place config + checkpoint under model/ActionFormer/ckpt/
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import av
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from common.paths import project_root
from evidence_pipeline.schema import make_event


ACTIONFORMER_ROOT = project_root() / "model" / "ActionFormer"
ACTIONFORMER_RELEASE = ACTIONFORMER_ROOT / "actionformer_release"
ACTIONFORMER_CKPT = ACTIONFORMER_ROOT / "ckpt"
I3D_RGB = ACTIONFORMER_ROOT / "i3d_weights" / "i3d_rgb.pt"


def actionformer_is_ready() -> bool:
    """Return True when release code, AF checkpoint, and I3D RGB weights exist."""
    from evidence_pipeline.actionformer_infer import actionformer_bundle_ready

    return actionformer_bundle_ready() and I3D_RGB.is_file()


def _decode_rgb_frames(video_path: Path, max_frames: int = 256) -> tuple[list[Image.Image], float]:
    """Decode up to max_frames evenly spaced RGB frames."""
    container = av.open(str(video_path))
    stream = container.streams.video[0]
    fps = float(stream.average_rate) if stream.average_rate else 1.0
    frames = [frame.to_image().convert("RGB") for frame in container.decode(stream)]
    container.close()
    if not frames:
        raise RuntimeError(f"no frames decoded from {video_path}")
    if len(frames) <= max_frames:
        return frames, fps
    indexes = [
        round(i * (len(frames) - 1) / (max_frames - 1)) for i in range(max_frames)
    ]
    return [frames[i] for i in indexes], fps


def _temporal_iou(a: tuple[float, float], b: tuple[float, float]) -> float:
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    if inter <= 0.0:
        return 0.0
    union = max(a[1], b[1]) - min(a[0], b[0])
    return inter / union if union > 0 else 0.0


def _nms_events(
    events: list[dict[str, Any]],
    iou_threshold: float = 0.5,
    top_k: int = 20,
) -> list[dict[str, Any]]:
    """Greedy temporal NMS on same-action intervals."""
    ordered = sorted(events, key=lambda e: float(e["score"]), reverse=True)
    kept: list[dict[str, Any]] = []
    for event in ordered:
        span = (float(event["t_start_sec"]), float(event["t_end_sec"]))
        suppress = False
        for other in kept:
            if other["action"] != event["action"]:
                continue
            other_span = (float(other["t_start_sec"]), float(other["t_end_sec"]))
            if _temporal_iou(span, other_span) >= iou_threshold:
                suppress = True
                break
        if not suppress:
            kept.append(event)
        if len(kept) >= top_k:
            break
    kept.sort(key=lambda e: (e["t_start_sec"], -e["score"]))
    for index, event in enumerate(kept, start=1):
        event["event_id"] = f"a{index:04d}"
    return kept


def build_events_actionformer_official(
    video_path: Path,
    meta: dict[str, Any],
    *,
    conf_threshold: float = 0.05,
    device: str | None = None,
) -> list[dict[str, Any]]:
    """Extract I3D features then run ActionFormer for A events.

    Raises:
        FileNotFoundError: If release code, AF checkpoint, or I3D weights missing.
    """
    if not actionformer_is_ready():
        raise FileNotFoundError(
            "ActionFormer bundle not ready. Expected release under "
            f"{ACTIONFORMER_RELEASE}, a *.pth.tar under {ACTIONFORMER_CKPT}, "
            f"and I3D weights at {I3D_RGB}."
        )
    from evidence_pipeline.actionformer_infer import infer_events_from_features
    from evidence_pipeline.i3d_features import extract_i3d_features

    # Prefer CPU for ActionFormer release stability; I3D can use accelerator.
    i3d_device = device
    feat_pack = extract_i3d_features(
        Path(video_path),
        device=i3d_device,
        use_flow=True,
    )
    # Override duration with probe metadata when available.
    if meta.get("duration_sec"):
        feat_pack["duration_sec"] = float(meta["duration_sec"])
    if meta.get("fps"):
        feat_pack["fps"] = float(meta["fps"])
    return infer_events_from_features(
        feat_pack,
        device="cpu",
        conf_threshold=conf_threshold,
    )


@torch.inference_mode()
def build_events_kinetics_sliding_window(
    video_path: Path,
    meta: dict[str, Any],
    *,
    conf_threshold: float = 0.15,
    clip_len: int = 16,
    stride_sec: float = 0.5,
    device: str | None = None,
) -> list[dict[str, Any]]:
    """Temporary A backend: Kinetics-400 clip classifier on sliding windows.

    Produces ActionFormer-compatible A items (action, t_start, t_end, score)
    so the rest of the evidence pipeline can be tested before official
    ActionFormer features/checkpoints are wired.
    """
    from torchvision.models.video import R3D_18_Weights, r3d_18
    from torchvision.transforms.functional import to_tensor

    if device is None:
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            device = "xpu"
        elif torch.cuda.is_available():
            device = "cuda"
        else:
            device = "cpu"

    weights = R3D_18_Weights.DEFAULT
    categories = list(weights.meta["categories"])
    model = r3d_18(weights=weights).to(device)
    model.eval()

    frames, _fps = _decode_rgb_frames(video_path)
    duration = float(meta.get("duration_sec") or (len(frames) / max(_fps, 1e-6)))
    if len(frames) < 2:
        return []

    # Map decoded frames onto [0, duration].
    n = len(frames)
    frame_times = [i * duration / max(n - 1, 1) for i in range(n)]

    # Resize helper: Kinetics pretrained path expects 112x112 short clips.
    def _clip_tensor(pil_frames: list[Image.Image]) -> torch.Tensor:
        resized = [img.resize((112, 112), Image.BILINEAR) for img in pil_frames]
        tensors = [to_tensor(img) for img in resized]  # C,H,W in 0..1
        clip = torch.stack(tensors, dim=1)  # C,T,H,W
        # Rough Kinetics normalization.
        mean = torch.tensor([0.43216, 0.394666, 0.37645]).view(3, 1, 1, 1)
        std = torch.tensor([0.22803, 0.22145, 0.216989]).view(3, 1, 1, 1)
        clip = (clip - mean) / std
        return clip.unsqueeze(0).to(device)

    raw_events: list[dict[str, Any]] = []
    t = 0.0
    while t < duration:
        t_end = min(duration, t + max(duration / max(n / clip_len, 1.0), stride_sec))
        # Pick clip_len frames inside [t, t_end].
        indexes = [
            min(range(n), key=lambda i: abs(frame_times[i] - (t + (t_end - t) * r)))
            for r in np.linspace(0.0, 1.0, clip_len)
        ]
        clip = _clip_tensor([frames[i] for i in indexes])
        logits = model(clip)[0]
        prob = F.softmax(logits, dim=0)
        score, class_id = torch.max(prob, dim=0)
        score_f = float(score.item())
        if score_f >= conf_threshold:
            raw_events.append(
                make_event(
                    event_id="tmp",
                    action=str(categories[int(class_id.item())]),
                    t_start_sec=float(t),
                    t_end_sec=float(t_end),
                    score=score_f,
                )
            )
        t += stride_sec
        if stride_sec <= 0:
            break

    return _nms_events(raw_events, iou_threshold=0.5, top_k=12)


def build_events(
    video_path: Path,
    meta: dict[str, Any],
    *,
    backend: str = "auto",
    conf_threshold: float = 0.15,
    device: str | None = None,
    question: str | None = None,
) -> tuple[list[dict[str, Any]], str]:
    """Build A events and return (events, expert_name).

    Args:
        video_path: Input clip.
        meta: preprocess.probe_video metadata.
        backend: \"auto\" | \"xclip\" | \"actionformer\" | \"kinetics_sw\" | \"skip\".
        conf_threshold: Minimum event score kept before NMS.
        device: Torch device for the action expert.
        question: Required for xclip gating / phrase construction.

    Returns:
        (event list, expert backend name written into E_raw.experts.action).
    """
    backend = backend.lower().strip()
    if backend == "skip":
        # Used when A is known empty / out-of-domain; keeps O/T path unchanged.
        return [], "action_skipped"

    if backend == "xclip":
        from evidence_pipeline.detect_xclip import build_events_xclip

        if not question:
            return [], "xclip_no_question"
        events = build_events_xclip(
            video_path,
            meta,
            question,
            conf_threshold=conf_threshold,
            device=device,
        )
        return events, "xclip"

    if backend == "auto":
        # Prefer open-vocab X-CLIP when the question has an interaction verb.
        from evidence_pipeline.detect_xclip import build_events_xclip, xclip_is_ready
        from evidence_pipeline.relation_evidence import parse_interaction_verb

        if question and parse_interaction_verb(question) and xclip_is_ready():
            events = build_events_xclip(
                video_path,
                meta,
                question,
                conf_threshold=conf_threshold,
                device=device,
            )
            return events, "xclip"
        if actionformer_is_ready():
            try:
                events = build_events_actionformer_official(
                    video_path,
                    meta,
                    conf_threshold=conf_threshold,
                    device=device,
                )
                return events, "actionformer"
            except Exception as exc:  # noqa: BLE001
                print(f"[action] ActionFormer failed ({exc}); falling back to kinetics_sw")
        backend = "kinetics_sw"

    if backend == "actionformer":
        events = build_events_actionformer_official(
            video_path,
            meta,
            conf_threshold=conf_threshold,
            device=device,
        )
        return events, "actionformer"

    if backend == "kinetics_sw":
        events = build_events_kinetics_sliding_window(
            video_path,
            meta,
            conf_threshold=conf_threshold,
            device=device,
        )
        return events, "actionformer_pending_kinetics_sw"

    raise ValueError(f"unknown action backend: {backend}")
