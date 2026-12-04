# Summary: Run official ActionFormer inference on I3D features for one video.

"""Load ActionFormer THUMOS weights and decode temporal action segments.

Uses the cloned release under model/ActionFormer/actionformer_release.
A pure-Python Soft-NMS is used when the C++ nms_1d_cpu extension is missing
(common on Windows).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import yaml

from common.paths import project_root
from evidence_pipeline.schema import make_event


ACTIONFORMER_ROOT = project_root() / "model" / "ActionFormer"
RELEASE_DIR = ACTIONFORMER_ROOT / "actionformer_release"
CKPT_DIR = ACTIONFORMER_ROOT / "ckpt"
CONFIG_CANDIDATES = [
    CKPT_DIR / "thumos_i3d.yaml",
    RELEASE_DIR / "configs" / "thumos_i3d.yaml",
]
CKPT_CANDIDATES = [
    CKPT_DIR / "epoch_034.pth.tar",
    CKPT_DIR / "checkpoint_ema.pth.tar",
]

# THUMOS14 action names used by ActionFormer (label id order from annotations).
THUMOS14_CLASSES = [
    "BaseballPitch",
    "BasketballDunk",
    "Billiards",
    "CleanAndJerk",
    "CliffDiving",
    "CricketBowling",
    "CricketShot",
    "Diving",
    "FrisbeeCatch",
    "GolfSwing",
    "HammerThrow",
    "HighJump",
    "JavelinThrow",
    "LongJump",
    "PoleVault",
    "Shotput",
    "SoccerPenalty",
    "TennisSwing",
    "ThrowDiscus",
    "VolleyballSpiking",
]


def _ensure_release_on_path() -> None:
    root = str(RELEASE_DIR)
    if root not in sys.path:
        sys.path.insert(0, root)


def _install_python_nms_fallback() -> None:
    """Provide nms_1d_cpu stubs so ActionFormer imports work without C++ build."""
    try:
        import nms_1d_cpu  # noqa: F401

        return
    except Exception:
        pass

    import types

    def _nms(segs, scores, iou_threshold):
        segs = segs.float()
        scores = scores.float()
        order = scores.argsort(descending=True)
        keep = []
        while order.numel() > 0:
            i = int(order[0].item())
            keep.append(i)
            if order.numel() == 1:
                break
            rest = order[1:]
            xx1 = torch.maximum(segs[i, 0], segs[rest, 0])
            xx2 = torch.minimum(segs[i, 1], segs[rest, 1])
            inter = (xx2 - xx1).clamp(min=0)
            lens = (segs[rest, 1] - segs[rest, 0]).clamp(min=1e-6)
            cur_len = float(segs[i, 1] - segs[i, 0])
            iou = inter / (lens + cur_len - inter + 1e-6)
            order = rest[iou <= float(iou_threshold)]
        return torch.tensor(keep, dtype=torch.long)

    def _softnms(segs, scores, dets, iou_threshold, sigma, min_score, method):
        """Fill dets (N,3) with kept [start,end,score]; return index tensor."""
        segs = segs.float().clone()
        scores = scores.float().clone()
        order = torch.arange(scores.numel())
        write = 0
        kept_inds = []
        while order.numel() > 0 and write < dets.shape[0]:
            i = int(torch.argmax(scores[order]).item())
            idx = int(order[i].item())
            if float(scores[idx]) < float(min_score):
                break
            dets[write, 0] = segs[idx, 0]
            dets[write, 1] = segs[idx, 1]
            dets[write, 2] = scores[idx]
            kept_inds.append(idx)
            write += 1
            order = torch.cat([order[:i], order[i + 1 :]])
            if order.numel() == 0:
                break
            xx1 = torch.maximum(segs[idx, 0], segs[order, 0])
            xx2 = torch.minimum(segs[idx, 1], segs[order, 1])
            inter = (xx2 - xx1).clamp(min=0)
            lens = (segs[order, 1] - segs[order, 0]).clamp(min=1e-6)
            cur_len = float(segs[idx, 1] - segs[idx, 0])
            iou = inter / (lens + cur_len - inter + 1e-6)
            scores = scores.clone()
            scores[order] = scores[order] * torch.exp(-(iou * iou) / max(float(sigma), 1e-6))
            order = order[scores[order] >= float(min_score)]
        return torch.tensor(kept_inds, dtype=torch.long)

    stub = types.ModuleType("nms_1d_cpu")
    stub.nms = _nms
    stub.softnms = _softnms
    sys.modules["nms_1d_cpu"] = stub


def resolve_ckpt() -> Path:
    for path in CKPT_CANDIDATES:
        if path.is_file():
            return path
    raise FileNotFoundError(
        f"No ActionFormer checkpoint under {CKPT_DIR}. "
        "Run source_code/evidence_prefix/download_actionformer_assets.py"
    )


def resolve_config() -> Path:
    for path in CONFIG_CANDIDATES:
        if path.is_file():
            return path
    raise FileNotFoundError("thumos_i3d.yaml not found")


def actionformer_bundle_ready() -> bool:
    return RELEASE_DIR.is_dir() and any(p.is_file() for p in CKPT_CANDIDATES)


def _strip_module_prefix(state: dict) -> dict:
    out = {}
    for key, value in state.items():
        out[key[7:] if key.startswith("module.") else key] = value
    return out


def _pick_device(device: str | None) -> str:
    if device:
        return device
    if torch.cuda.is_available():
        return "cuda"
    # ActionFormer release was written for CUDA; prefer CPU over XPU for stability.
    return "cpu"


def load_actionformer_model(device: str | None = None):
    """Build LocPointTransformer and load EMA / plain weights."""
    _install_python_nms_fallback()
    _ensure_release_on_path()
    from libs.core import load_config
    from libs.modeling import make_meta_arch

    device = _pick_device(device)
    cfg = load_config(str(resolve_config()))
    # Force single-device list expected by release code.
    cfg["devices"] = [device if device != "cpu" else "cuda:0"]
    # On CPU machines, keep model on CPU explicitly after construction.
    model = make_meta_arch(cfg["model_name"], **cfg["model"])
    ckpt_path = resolve_ckpt()
    checkpoint = torch.load(str(ckpt_path), map_location="cpu")
    state = checkpoint.get("state_dict_ema") or checkpoint.get("state_dict")
    if state is None:
        raise RuntimeError(f"checkpoint missing state_dict: {ckpt_path}")
    state = _strip_module_prefix(state)
    model.load_state_dict(state, strict=False)
    model.to(torch.device("cpu") if device == "cpu" else device)
    model.eval()
    return model, cfg, ckpt_path


@torch.inference_mode()
def infer_events_from_features(
    feat_pack: dict[str, Any],
    *,
    device: str | None = None,
    conf_threshold: float = 0.05,
    top_k: int = 20,
) -> list[dict[str, Any]]:
    """Run ActionFormer on one feature pack and return A-schema events."""
    model, cfg, _ckpt = load_actionformer_model(device=device)
    feats = np.asarray(feat_pack["feats"], dtype=np.float32)
    if feats.ndim != 2 or feats.shape[1] != 2048:
        raise ValueError(f"expected feats shape (T,2048), got {feats.shape}")

    # ActionFormer dataloader uses C x T.
    feat_tensor = torch.from_numpy(np.ascontiguousarray(feats.T))
    video_list = [
        {
            "video_id": Path(str(feat_pack.get("video_path", "video"))).stem,
            "feats": feat_tensor,
            "segments": None,
            "labels": None,
            "fps": float(feat_pack["fps"]),
            "duration": float(feat_pack["duration_sec"]),
            "feat_stride": float(feat_pack["feat_stride"]),
            "feat_num_frames": float(feat_pack["num_frames"]),
        }
    ]

    # Release model.device property reads parameter device.
    results = model(video_list)
    if not results:
        return []
    result = results[0]
    segs = result["segments"].detach().cpu().numpy()
    scores = result["scores"].detach().cpu().numpy()
    labels = result["labels"].detach().cpu().numpy().astype(int)

    duration = float(feat_pack["duration_sec"])
    events: list[dict[str, Any]] = []
    for seg, score, label in zip(segs, scores, labels):
        if float(score) < conf_threshold:
            continue
        action = (
            THUMOS14_CLASSES[int(label)]
            if 0 <= int(label) < len(THUMOS14_CLASSES)
            else f"class_{int(label)}"
        )
        t0 = max(0.0, float(seg[0]))
        t1 = min(duration, float(seg[1]))
        if t1 <= t0:
            continue
        events.append(
            make_event(
                event_id="tmp",
                action=action,
                t_start_sec=t0,
                t_end_sec=t1,
                score=float(score),
            )
        )
    events.sort(key=lambda e: float(e["score"]), reverse=True)
    events = events[:top_k]
    events.sort(key=lambda e: (e["t_start_sec"], -e["score"]))
    for index, event in enumerate(events, start=1):
        event["event_id"] = f"a{index:04d}"
    return events
