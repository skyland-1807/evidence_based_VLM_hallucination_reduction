# Summary: CD scheme3 — dual-box V- plus CONFLICT contrast gate.

"""Scheme 3 on dual-box baseline: keep V- construction, gate CD scoring.

If expert relation CONFLICT (agrees_with_question is False) and the contrast
term would boost yes (drop_yes - drop_no > 0), disable CD and fall back to z+.
Cache should set ``expert_agrees`` / ``expert_agrees`` via
``attach_expert_agreement``.
"""

from __future__ import annotations

from typing import Any

import torch
from PIL import Image, ImageDraw, ImageFilter

from evidence_pipeline.relation_evidence import (
    build_relation_evidence,
    classify_question_mode,
    parse_existence_object,
    parse_relation_args,
)
from evidence_pipeline.vocab_classes import synonym_overlap

SCHEME_NAME = "s3_gate"


# Tuned on 30-item calib (10 object/10 spatial/10 action, seed=20261202):
# maximize n_basic_yes + n_hall_no -> local best α=1.0, β=0.1 (β flat on grid).
DEFAULT_CD_ALPHA = 1.0
DEFAULT_CD_BETA = 0.1
_BOX_MARGIN = 0.05
# Mild blur for spatial/object when dual/entity boxes are missing (tight L3).
_L3_BLUR_RADIUS = 2.0


def classify_cd_mode(question: str) -> str:
    """Map shared question mode to CD branch; ``other`` becomes skip."""
    mode = classify_question_mode(question)
    if mode in ("spatial", "action", "object"):
        return mode
    return "skip"


def _expand_box(box: list[float], margin: float = _BOX_MARGIN) -> list[float]:
    x0, y0, x1, y1 = [float(v) for v in box]
    return [
        max(0.0, x0 - margin),
        max(0.0, y0 - margin),
        min(1.0, x1 + margin),
        min(1.0, y1 + margin),
    ]


def _mask_box_on_image(image: Image.Image, box: list[float]) -> Image.Image:
    """Gray-out a normalized xyxy region."""
    out = image.copy()
    w, h = out.size
    x0, y0, x1, y1 = _expand_box(box)
    left, top = int(x0 * w), int(y0 * h)
    right, bottom = max(left + 1, int(x1 * w)), max(top + 1, int(y1 * h))
    draw = ImageDraw.Draw(out)
    draw.rectangle([left, top, right, bottom], fill=(128, 128, 128))
    return out


def _mask_boxes_on_image(
    image: Image.Image,
    boxes: list[list[float]],
) -> Image.Image:
    """Gray-out several normalized xyxy regions on one frame."""
    out = image
    for box in boxes:
        out = _mask_box_on_image(out, box)
    return out


def _subject_match(subject: str | None, category: str) -> bool:
    if not subject:
        return False
    cat = category.lower()
    if subject.lower() in cat:
        return True
    return synonym_overlap(subject, category) > 0.0


def _best_matching_box(
    bank: dict[str, Any],
    phrase: str | None,
) -> list[float] | None:
    """Best O/T box matching one argument phrase."""
    if not phrase:
        return None
    nodes: list[tuple[float, list[float]]] = []
    for det in bank.get("O") or []:
        cat = str(det.get("category") or "")
        if not _subject_match(phrase, cat):
            continue
        box = det.get("bbox_xyxy")
        if box and len(box) == 4:
            nodes.append((float(det.get("score") or 0.0), [float(x) for x in box]))
    for track in bank.get("T") or []:
        cat = str(track.get("category") or "")
        if not _subject_match(phrase, cat):
            continue
        boxes = track.get("boxes") or []
        if not boxes:
            continue
        mid = boxes[len(boxes) // 2]
        box = mid.get("bbox_xyxy")
        if box and len(box) == 4:
            nodes.append((float(track.get("score") or 0.0), [float(x) for x in box]))
    if not nodes:
        return None
    nodes.sort(key=lambda x: x[0], reverse=True)
    return nodes[0][1]


def _best_spatial_pair_boxes(
    bank: dict[str, Any],
    question: str,
) -> tuple[list[float], list[float]] | None:
    """Return (subject_box, object_box) for spatial L1; require both.

    Prefers expert R boxes; falls back to phrase-matched O/T for each arg.
    Single-box matches are rejected so we do not fall back to subject-only wipe.
    """
    relations = list(bank.get("R") or [])
    if not relations:
        relations = build_relation_evidence(bank, question, max_relations=1)
    if relations:
        rel = relations[0]
        subj = rel.get("subject_bbox_xyxy")
        obj = rel.get("object_bbox_xyxy")
        if subj and obj and len(subj) == 4 and len(obj) == 4:
            return [float(x) for x in subj], [float(x) for x in obj]

    subject, _spatial, obj_phrase, _verb = parse_relation_args(question)
    subj_box = _best_matching_box(bank, subject)
    obj_box = _best_matching_box(bank, obj_phrase)
    if subj_box is None or obj_box is None:
        return None
    # Same physical box twice does not destroy relative geometry.
    if all(abs(a - b) < 1e-6 for a, b in zip(subj_box, obj_box)):
        return None
    return subj_box, obj_box


def _best_action_span(bank: dict[str, Any]) -> tuple[float, float] | None:
    """Best A span from expert-selected events only."""
    events = list(bank.get("A") or [])
    if not events:
        return None
    best = max(events, key=lambda e: float(e.get("score") or 0.0))
    t0 = float(best.get("t_start_sec") or 0.0)
    t1 = float(best.get("t_end_sec") or t0)
    if t1 <= t0:
        t1 = t0 + 0.1
    return t0, t1


def _best_object_box(bank: dict[str, Any], question: str) -> list[float] | None:
    """Best O/T box matching the existence entity from expert-selected bank."""
    entity = parse_existence_object(question)
    return _best_matching_box(bank, entity)


def _reverse_frame_span(
    frames: list[Image.Image],
    i0: int,
    i1: int,
) -> list[Image.Image]:
    """Reverse frames[i0:i1+1]; gray a singleton span as weak disruption."""
    out = list(frames)
    segment = out[i0 : i1 + 1]
    if len(segment) >= 2:
        out[i0 : i1 + 1] = list(reversed(segment))
    else:
        out[i0] = Image.new("RGB", out[i0].size, (128, 128, 128))
    return out


def _l3_light_blur_frames(
    frames: list[Image.Image],
) -> tuple[list[Image.Image], dict[str, Any]]:
    """Tight L3 for spatial/object: mild blur instead of center wipe."""
    blurred = [
        frame.filter(ImageFilter.GaussianBlur(radius=_L3_BLUR_RADIUS))
        for frame in frames
    ]
    return blurred, {
        "applied": True,
        "reason": "l3_light_blur",
        "cd_tier": "L3",
        "blur_radius": _L3_BLUR_RADIUS,
    }


def _l3_full_reverse_frames(
    frames: list[Image.Image],
) -> tuple[list[Image.Image] | None, dict[str, Any]]:
    """L3 action fallback: reverse the entire sampled clip."""
    n = len(frames)
    if n < 2:
        return None, {"applied": False, "reason": "too_few_frames", "cd_tier": "L3"}
    out = _reverse_frame_span(frames, 0, n - 1)
    return out, {
        "applied": True,
        "frame_span": [0, n - 1],
        "reason": "l3_full_reverse",
        "cd_tier": "L3",
    }


def build_counterfactual_frames(
    frames: list[Image.Image],
    *,
    bank: dict[str, Any],
    question: str,
    duration_sec: float,
) -> tuple[list[Image.Image] | None, dict[str, Any]]:
    """Construct V- with L1 expert guidance, else tightened L3 fallback.

    Spatial L1 requires both subject and object boxes. Missing pair → light
    blur L3 (no center wipe). Prefix may stay silent while CD still runs.
    """
    question_mode = classify_question_mode(question)
    mode = classify_cd_mode(question)
    meta: dict[str, Any] = {
        "question_mode": question_mode,
        "cd_mode": mode,
        "applied": False,
        "reason": "",
        "cd_tier": "",
    }
    if mode == "skip":
        meta["reason"] = "question_mode_not_cd"
        return None, meta

    if mode == "spatial":
        pair = _best_spatial_pair_boxes(bank, question)
        if pair is not None:
            subj_box, obj_box = pair
            boxes = [subj_box, obj_box]
            masked = [_mask_boxes_on_image(frame, boxes) for frame in frames]
            meta.update(
                {
                    "applied": True,
                    "mask_box": subj_box,
                    "mask_boxes": boxes,
                    "reason": "mask_subject_object_boxes",
                    "cd_tier": "L1",
                }
            )
            return masked, meta
        masked, l3_meta = _l3_light_blur_frames(frames)
        meta.update(l3_meta)
        return masked, meta

    if mode == "object":
        box = _best_object_box(bank, question)
        if box is not None:
            masked = [_mask_box_on_image(frame, box) for frame in frames]
            meta.update(
                {
                    "applied": True,
                    "mask_box": box,
                    "reason": "mask_object_box",
                    "cd_tier": "L1",
                }
            )
            return masked, meta
        masked, l3_meta = _l3_light_blur_frames(frames)
        meta.update(l3_meta)
        return masked, meta

    # action — L1 window reverse, else L3 full-clip reverse.
    span = _best_action_span(bank)
    n = len(frames)
    if span is not None and n >= 2:
        t0, t1 = span
        duration = max(float(duration_sec), 1e-3)
        i0 = max(0, min(n - 1, int(round(t0 / duration * (n - 1)))))
        i1 = max(0, min(n - 1, int(round(t1 / duration * (n - 1)))))
        if i1 < i0:
            i0, i1 = i1, i0
        out = _reverse_frame_span(frames, i0, i1)
        meta.update(
            {
                "applied": True,
                "action_span_sec": [t0, t1],
                "frame_span": [i0, i1],
                "reason": "reverse_action_window",
                "cd_tier": "L1",
            }
        )
        return out, meta

    out, l3_meta = _l3_full_reverse_frames(frames)
    meta.update(l3_meta)
    return out, meta


def _next_token_logits(
    *,
    model,
    processor,
    device: str,
    frames: list[Image.Image],
    source_fps: float,
    prompt: str,
    max_pixels: int,
) -> torch.Tensor:
    """Return vocabulary logits for the next token after ``prompt``."""
    from common.qwen_vl_infer import build_messages
    from qwen_vl_utils import process_vision_info

    messages = build_messages(
        frames,
        source_fps,
        prompt,
        max_pixels=max_pixels,
        answer_instruction="",
    )
    prompt_text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    image_inputs, video_inputs, video_kwargs = process_vision_info(
        messages, return_video_kwargs=True
    )
    fps = video_kwargs.get("fps", source_fps)
    if isinstance(fps, (list, tuple)):
        fps = fps[0] if fps else source_fps
    inputs = processor(
        text=[prompt_text],
        images=image_inputs,
        videos=video_inputs,
        fps=float(fps),
        padding=True,
        return_tensors="pt",
    )
    inputs = inputs.to(device)
    with torch.inference_mode():
        outputs = model(**inputs)
        logits = outputs.logits[0, -1, :].float().detach().cpu()
    del inputs, outputs
    return logits


def _yes_no_token_ids(processor) -> tuple[list[int], list[int]]:
    """Collect likely first-token ids for yes/no (case variants)."""
    tokenizer = processor.tokenizer
    yes_ids: list[int] = []
    no_ids: list[int] = []
    for text in ("yes", "Yes", "YES"):
        ids = tokenizer.encode(text, add_special_tokens=False)
        if ids:
            yes_ids.append(int(ids[0]))
    for text in ("no", "No", "NO"):
        ids = tokenizer.encode(text, add_special_tokens=False)
        if ids:
            no_ids.append(int(ids[0]))
    # Deduplicate while preserving order.
    yes_ids = list(dict.fromkeys(yes_ids))
    no_ids = list(dict.fromkeys(no_ids))
    if not yes_ids or not no_ids:
        raise RuntimeError("failed to resolve yes/no token ids from tokenizer")
    return yes_ids, no_ids


def extract_yes_no_logit_cache(
    *,
    model,
    processor,
    device: str,
    frames_pos: list[Image.Image],
    frames_neg: list[Image.Image],
    source_fps: float,
    prompt: str,
    max_pixels: int,
) -> dict[str, float]:
    """Run V / V- once and keep scalars needed to rescore any (α, β)."""
    z_pos = _next_token_logits(
        model=model,
        processor=processor,
        device=device,
        frames=frames_pos,
        source_fps=source_fps,
        prompt=prompt,
        max_pixels=max_pixels,
    )
    z_neg = _next_token_logits(
        model=model,
        processor=processor,
        device=device,
        frames=frames_neg,
        source_fps=source_fps,
        prompt=prompt,
        max_pixels=max_pixels,
    )
    yes_ids, no_ids = _yes_no_token_ids(processor)

    def _best(ids: list[int], source: torch.Tensor) -> float:
        return float(max(source[i].item() for i in ids))

    return {
        "yes_logit_pos": _best(yes_ids, z_pos),
        "no_logit_pos": _best(no_ids, z_pos),
        "yes_logit_neg": _best(yes_ids, z_neg),
        "no_logit_neg": _best(no_ids, z_neg),
        "max_logit_pos": float(z_pos.max().item()),
    }


def relation_agreement(
    bank: dict[str, Any],
    question: str,
) -> bool | None:
    """Return expert agrees_with_question (True/False) or None if no R."""
    relations = list(bank.get("R") or [])
    if not relations:
        relations = build_relation_evidence(bank, question, max_relations=1)
    if not relations:
        return None
    agrees = relations[0].get("agrees_with_question")
    if agrees is True:
        return True
    if agrees is False:
        return False
    return None


def attach_expert_agreement(
    cache: dict[str, Any],
    bank: dict[str, Any],
    question: str,
) -> dict[str, Any]:
    """Write expert_agrees into a logit cache dict for gated scoring."""
    agrees = relation_agreement(bank, question)
    cache = dict(cache)
    cache["expert_agrees"] = agrees
    return cache


def score_cached_yes_no(
    cache: dict[str, Any],
    *,
    alpha: float = DEFAULT_CD_ALPHA,
    beta: float = DEFAULT_CD_BETA,
) -> dict[str, Any]:
    """CD score with scheme3 CONFLICT gate on top of β plausibility gate.

    When expert_agrees is False and contrast would boost yes, fall back to z+.
    """
    yes_pos = float(cache["yes_logit_pos"])
    no_pos = float(cache["no_logit_pos"])
    yes_neg = float(cache["yes_logit_neg"])
    no_neg = float(cache["no_logit_neg"])
    max_pos = float(cache["max_logit_pos"])
    thr = float(beta) * max_pos
    contrast = (yes_pos - yes_neg) - (no_pos - no_neg)
    expert_agrees = cache.get("expert_agrees")

    # Scheme3: CONFLICT + yes-boosting contrast → disable CD.
    if expert_agrees is False and contrast > 0.0:
        pred = "yes" if yes_pos >= no_pos else "no"
        return {
            "pred": pred,
            "yes_logit_pos": yes_pos,
            "no_logit_pos": no_pos,
            "yes_logit_cd": yes_pos,
            "no_logit_cd": no_pos,
            "alpha": float(alpha),
            "beta": float(beta),
            "gate_threshold": thr,
            "contrast": contrast,
            "expert_agrees": expert_agrees,
            "cd_disabled": True,
            "gate_reason": "conflict_positive_contrast",
            "scheme": SCHEME_NAME,
        }

    def _cd(pos: float, neg: float) -> float:
        if pos < thr:
            return float("-inf")
        return (1.0 + float(alpha)) * pos - float(alpha) * neg

    yes_cd = _cd(yes_pos, yes_neg)
    no_cd = _cd(no_pos, no_neg)
    if yes_cd == float("-inf") and no_cd == float("-inf"):
        pred = "yes" if yes_pos >= no_pos else "no"
    else:
        pred = "yes" if yes_cd >= no_cd else "no"
    return {
        "pred": pred,
        "yes_logit_pos": yes_pos,
        "no_logit_pos": no_pos,
        "yes_logit_cd": yes_cd if yes_cd != float("-inf") else None,
        "no_logit_cd": no_cd if no_cd != float("-inf") else None,
        "alpha": float(alpha),
        "beta": float(beta),
        "gate_threshold": thr,
        "contrast": contrast,
        "expert_agrees": expert_agrees,
        "cd_disabled": False,
        "gate_reason": "",
        "scheme": SCHEME_NAME,
    }


def score_yes_no_contrastive(
    *,
    model,
    processor,
    device: str,
    frames_pos: list[Image.Image],
    frames_neg: list[Image.Image],
    source_fps: float,
    prompt: str,
    max_pixels: int,
    alpha: float = DEFAULT_CD_ALPHA,
    beta: float = DEFAULT_CD_BETA,
) -> dict[str, Any]:
    """Contrast next-token logits on V vs V- and pick yes/no.

    Uses z = (1+α)z+ − α z− with β·max(z+) plausibility gate (VCD/TCD style).
    """
    cache = extract_yes_no_logit_cache(
        model=model,
        processor=processor,
        device=device,
        frames_pos=frames_pos,
        frames_neg=frames_neg,
        source_fps=source_fps,
        prompt=prompt,
        max_pixels=max_pixels,
    )
    return score_cached_yes_no(cache, alpha=alpha, beta=beta)
