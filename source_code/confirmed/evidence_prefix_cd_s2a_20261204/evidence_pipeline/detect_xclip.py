# Summary: Open-vocab action evidence (A) via X-CLIP phrase scoring.

"""Score question-conditioned interaction phrases with X-CLIP zero-shot.

Only runs when the question contains a lexicon interaction verb. Emits A items
whose action field is the scored phrase (not closed Kinetics/THUMOS labels).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import av
import numpy as np
import torch
from PIL import Image

from common.paths import project_root
from evidence_pipeline.relation_evidence import parse_relation_args
from evidence_pipeline.schema import make_event

DEFAULT_XCLIP_DIR = project_root() / "model" / "xclip-base-patch16-zero-shot"
DEFAULT_HF_ID = "microsoft/xclip-base-patch16-zero-shot"

# Opposite verbs for a soft contrastive score (yes phrase vs no phrase).
_OPPOSITE_VERB: dict[str, str] = {
    "hold": "release",
    "carry": "drop",
    "grab": "release",
    "touch": "leave",
    "shake": "leave",
    "hug": "leave",
    "pet": "leave",
    "beat": "leave",
    "lick": "leave",
    "play": "leave",
    "leave": "hold",
    "drop": "hold",
    "release": "hold",
}

# Progressive forms used in CLIP-style prompts.
_PROGRESSIVE: dict[str, str] = {
    "hold": "holding",
    "carry": "carrying",
    "grab": "grabbing",
    "touch": "touching",
    "shake": "shaking",
    "hug": "hugging",
    "pet": "petting",
    "beat": "beating",
    "lick": "licking",
    "play": "playing",
    "leave": "leaving",
    "drop": "dropping",
    "release": "releasing",
}

_MODEL = None
_PROCESSOR = None
_MODEL_DEVICE: str | None = None
_MODEL_PATH: str | None = None


def xclip_is_ready(model_dir: Path | str | None = None) -> bool:
    """Return True when a local X-CLIP checkpoint directory looks complete."""
    root = Path(model_dir) if model_dir else DEFAULT_XCLIP_DIR
    if not root.is_dir():
        return False
    has_weights = any(
        (root / name).is_file()
        for name in ("model.safetensors", "pytorch_model.bin")
    )
    has_cfg = (root / "config.json").is_file()
    return has_weights and has_cfg


def _pick_device(device: str | None) -> str:
    if device:
        return device
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return "xpu"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _load_xclip(model_dir: Path | str | None, device: str | None):
    """Lazy-load X-CLIP processor/model onto device."""
    global _MODEL, _PROCESSOR, _MODEL_DEVICE, _MODEL_PATH
    from transformers import AutoModel, AutoProcessor

    target = str(Path(model_dir) if model_dir else DEFAULT_XCLIP_DIR)
    if not Path(target).is_dir() or not xclip_is_ready(target):
        target = DEFAULT_HF_ID
    want_device = _pick_device(device)
    if (
        _MODEL is not None
        and _PROCESSOR is not None
        and _MODEL_PATH == target
        and _MODEL_DEVICE == want_device
    ):
        return _PROCESSOR, _MODEL, want_device

    processor = AutoProcessor.from_pretrained(target)
    model = AutoModel.from_pretrained(target)
    model.to(want_device)
    model.eval()
    _PROCESSOR = processor
    _MODEL = model
    _MODEL_PATH = target
    _MODEL_DEVICE = want_device
    return processor, model, want_device


def _decode_rgb_frames(video_path: Path, max_frames: int = 64) -> list[Image.Image]:
    """Decode up to max_frames evenly spaced RGB frames."""
    container = av.open(str(video_path))
    frames = [frame.to_image().convert("RGB") for frame in container.decode(video=0)]
    container.close()
    if not frames:
        raise RuntimeError(f"no frames decoded from {video_path}")
    if len(frames) <= max_frames:
        return frames
    indexes = [
        round(i * (len(frames) - 1) / (max_frames - 1)) for i in range(max_frames)
    ]
    return [frames[i] for i in indexes]


def _sample_clip_frames(
    frames: list[Image.Image],
    num_frames: int,
) -> list[Image.Image]:
    """Evenly sample num_frames from a decoded frame list."""
    if not frames:
        return []
    if len(frames) >= num_frames:
        indexes = [
            round(i * (len(frames) - 1) / (num_frames - 1))
            for i in range(num_frames)
        ]
        return [frames[i] for i in indexes]
    # Pad by repeating last frame when the clip is shorter than num_frames.
    out = list(frames)
    while len(out) < num_frames:
        out.append(frames[-1])
    return out


def build_interaction_phrases(question: str) -> tuple[str | None, list[str]]:
    """Build yes/no candidate phrases from an interaction question.

    Returns:
        (verb_lemma, phrases). Empty phrases when no interaction verb.
    """
    subject, _spatial, obj, verb = parse_relation_args(question)
    if verb is None:
        return None, []
    subj = subject or "someone"
    obj_t = obj or "something"

    def _phrase(v: str) -> str:
        prog = _PROGRESSIVE.get(v, f"{v}ing")
        return f"a {subj} {prog} a {obj_t}".replace("  ", " ").strip()

    phrases = [_phrase(verb)]
    opp = _OPPOSITE_VERB.get(verb)
    if opp:
        phrases.append(_phrase(opp))
    return verb, phrases


@torch.inference_mode()
def build_events_xclip(
    video_path: Path,
    meta: dict[str, Any],
    question: str,
    *,
    conf_threshold: float = 0.0,
    model_dir: Path | str | None = None,
    device: str | None = None,
    num_frames: int | None = None,
    window_sec: float = 2.0,
    stride_sec: float = 1.0,
) -> list[dict[str, Any]]:
    """Score interaction phrases on sliding windows; return A-schema events.

    Args:
        video_path: Input clip.
        meta: preprocess.probe_video metadata.
        question: Used to gate on interaction verbs and build phrases.
        conf_threshold: Keep events with score >= threshold (0 keeps all).
        model_dir: Local X-CLIP directory; falls back to HF id if missing.
        device: Torch device override.
        num_frames: Frames per window; default follows the checkpoint config
            (32 for microsoft/xclip-base-patch16-zero-shot).
        window_sec: Temporal window length.
        stride_sec: Sliding stride.

    Returns:
        A-list events. Empty when the question has no interaction verb.
    """
    verb, phrases = build_interaction_phrases(question)
    if verb is None or not phrases:
        return []

    processor, model, device_s = _load_xclip(model_dir, device)
    cfg_frames = getattr(model.config, "num_frames", None)
    if cfg_frames is None:
        vision_cfg = getattr(model.config, "vision_config", None)
        cfg_frames = getattr(vision_cfg, "num_frames", 8) if vision_cfg else 8
    n_frames = int(num_frames) if num_frames is not None else int(cfg_frames or 8)
    frames = _decode_rgb_frames(video_path, max_frames=max(96, n_frames * 2))
    duration = float(meta.get("duration_sec") or 1.0)
    n = len(frames)
    frame_times = [i * duration / max(n - 1, 1) for i in range(n)]

    raw_events: list[dict[str, Any]] = []
    t = 0.0
    # At least one window covering the whole clip when the video is short.
    while t < duration + 1e-6:
        t_end = min(duration, t + window_sec)
        if t_end <= t:
            break
        mid_indexes = [
            min(range(n), key=lambda i: abs(frame_times[i] - ts))
            for ts in np.linspace(t, t_end, num=max(n_frames, 2))
        ]
        clip_frames = _sample_clip_frames(
            [frames[i] for i in mid_indexes],
            num_frames=n_frames,
        )
        inputs = processor(
            text=phrases,
            videos=list(clip_frames),
            return_tensors="pt",
            padding=True,
        )
        inputs = {
            k: v.to(device_s) if hasattr(v, "to") else v for k, v in inputs.items()
        }
        outputs = model(**inputs)
        # logits_per_video: [1, num_phrases]
        logits = outputs.logits_per_video[0]
        probs = torch.softmax(logits, dim=-1)
        for phrase, score_t in zip(phrases, probs):
            score = float(score_t.item())
            if score >= conf_threshold:
                raw_events.append(
                    make_event(
                        event_id="tmp",
                        action=phrase,
                        t_start_sec=float(t),
                        t_end_sec=float(t_end),
                        score=score,
                    )
                )
        if stride_sec <= 0:
            break
        t += stride_sec
        if t >= duration and t_end >= duration:
            break

    # Deduplicate: keep best score per phrase over the clip as a compact A set.
    best_by_phrase: dict[str, dict[str, Any]] = {}
    for event in raw_events:
        key = str(event["action"])
        prev = best_by_phrase.get(key)
        if prev is None or float(event["score"]) > float(prev["score"]):
            best_by_phrase[key] = event
    kept = sorted(best_by_phrase.values(), key=lambda e: -float(e["score"]))
    for index, event in enumerate(kept, start=1):
        event["event_id"] = f"a{index:04d}"
        event["method"] = "xclip_phrase"
        event["asked_verb"] = verb
    return kept


__all__ = [
    "build_events_xclip",
    "build_interaction_phrases",
    "xclip_is_ready",
    "DEFAULT_XCLIP_DIR",
]
