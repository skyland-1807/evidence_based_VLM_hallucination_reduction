# Summary: CD scheme2-asymm — flip only on CONFLICT; protect SUPPORT with z+.

"""Asymmetric fix for scheme2's shared-V- pair damage.

Problem: the same axis-flip V- pushes both basic and hall toward ``no``.
Fix (expert-conditioned, not branch-label-conditioned):
  - CONFLICT (agrees_with_question=False): keep scheme2 axis flip / swap
    to suppress false yes (hallucination-oriented).
  - SUPPORT (agrees_with_question=True): skip CD (return no V-); caller
    uses z+ only so true yes is not contrast-punished.
  - Unknown agreement: if boxes exist, mild dual-box mask; else light blur.

Inference never needs basic/hall labels—only expert R agreement.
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
    parse_spatial_predicate,
)
from evidence_pipeline.vocab_classes import synonym_overlap

SCHEME_NAME = "s2_asymm"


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


_HORIZONTAL_PREDS = frozenset({"left_of", "right_of"})
_VERTICAL_PREDS = frozenset(
    {
        "above",
        "beneath",
        "in_front_of",
        "behind",
        "toward",
        "away_from",
    }
)


def _union_box(box_a: list[float], box_b: list[float]) -> list[float]:
    return [
        min(box_a[0], box_b[0]),
        min(box_a[1], box_b[1]),
        max(box_a[2], box_b[2]),
        max(box_a[3], box_b[3]),
    ]


def _pixel_box(
    image: Image.Image,
    box: list[float],
    *,
    margin: float = 0.02,
) -> tuple[int, int, int, int]:
    w, h = image.size
    x0, y0, x1, y1 = _expand_box(box, margin=margin)
    left, top = int(x0 * w), int(y0 * h)
    right, bottom = max(left + 1, int(x1 * w)), max(top + 1, int(y1 * h))
    right = min(w, right)
    bottom = min(h, bottom)
    return left, top, right, bottom


def _flip_roi_on_image(
    image: Image.Image,
    box: list[float],
    *,
    horizontal: bool,
) -> Image.Image:
    """Flip pixels inside the normalized ROI in-place on a copy."""
    out = image.copy()
    left, top, right, bottom = _pixel_box(out, box)
    crop = out.crop((left, top, right, bottom))
    crop = crop.transpose(
        Image.Transpose.FLIP_LEFT_RIGHT
        if horizontal
        else Image.Transpose.FLIP_TOP_BOTTOM
    )
    out.paste(crop, (left, top))
    return out


def _swap_box_patches(
    image: Image.Image,
    box_a: list[float],
    box_b: list[float],
) -> Image.Image:
    """Swap appearance of two boxes (resized to each other's geometry)."""
    out = image.copy()
    a = _pixel_box(out, box_a)
    b = _pixel_box(out, box_b)
    patch_a = out.crop(a)
    patch_b = out.crop(b)
    # Resize so each destination slot is filled.
    patch_a_to_b = patch_a.resize((b[2] - b[0], b[3] - b[1]), Image.Resampling.BILINEAR)
    patch_b_to_a = patch_b.resize((a[2] - a[0], a[3] - a[1]), Image.Resampling.BILINEAR)
    out.paste(patch_b_to_a, (a[0], a[1]))
    out.paste(patch_a_to_b, (b[0], b[1]))
    return out


def _relation_agreement(
    bank: dict[str, Any],
    question: str,
) -> tuple[bool | None, dict[str, Any] | None]:
    """Return (agrees_with_question, best R row)."""
    relations = list(bank.get("R") or [])
    if not relations:
        relations = build_relation_evidence(bank, question, max_relations=1)
    if not relations:
        return None, None
    rel = relations[0]
    agrees = rel.get("agrees_with_question")
    if agrees is True:
        return True, rel
    if agrees is False:
        return False, rel
    return None, rel


def _spatial_axis_counterfactual(
    frames: list[Image.Image],
    *,
    subj_box: list[float],
    obj_box: list[float],
    question: str,
) -> tuple[list[Image.Image], dict[str, Any]]:
    """Build predicate-aware V- from a subject/object box pair (CONFLICT path)."""
    pred = parse_spatial_predicate(question)
    union = _union_box(subj_box, obj_box)
    if pred in _HORIZONTAL_PREDS:
        out = [_flip_roi_on_image(f, union, horizontal=True) for f in frames]
        reason = "flip_union_horizontal"
    elif pred in _VERTICAL_PREDS:
        out = [_flip_roi_on_image(f, union, horizontal=False) for f in frames]
        reason = "flip_union_vertical"
    else:
        out = [_swap_box_patches(f, subj_box, obj_box) for f in frames]
        reason = "swap_subject_object_patches"
    return out, {
        "applied": True,
        "mask_box": subj_box,
        "mask_boxes": [subj_box, obj_box],
        "union_box": union,
        "asked_predicate": pred,
        "reason": reason,
        "cd_tier": "L1",
        "scheme": SCHEME_NAME,
        "vminus_policy": "conflict_flip",
    }


def _spatial_support_protect_meta(
    *,
    subj_box: list[float] | None,
    obj_box: list[float] | None,
    question: str,
) -> dict[str, Any]:
    """Meta when SUPPORT: skip CD so z+ is not contrast-penalized."""
    pred = parse_spatial_predicate(question)
    boxes = [b for b in (subj_box, obj_box) if b is not None]
    return {
        "applied": False,
        "reason": "skip_cd_support_protect",
        "cd_tier": "skip",
        "scheme": SCHEME_NAME,
        "vminus_policy": "support_z_plus_only",
        "asked_predicate": pred,
        "mask_boxes": boxes,
    }


def _spatial_dual_mask_frames(
    frames: list[Image.Image],
    *,
    subj_box: list[float],
    obj_box: list[float],
) -> tuple[list[Image.Image], dict[str, Any]]:
    """Mild unknown-agreement path: mask both boxes (dual-box baseline)."""
    boxes = [subj_box, obj_box]
    masked = [_mask_boxes_on_image(frame, boxes) for frame in frames]
    return masked, {
        "applied": True,
        "mask_box": subj_box,
        "mask_boxes": boxes,
        "reason": "mask_subject_object_boxes",
        "cd_tier": "L1",
        "scheme": SCHEME_NAME,
        "vminus_policy": "unknown_dual_mask",
    }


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
        "scheme": SCHEME_NAME,
    }


def _l3_full_reverse_frames(
    frames: list[Image.Image],
) -> tuple[list[Image.Image] | None, dict[str, Any]]:
    """L3 action fallback: reverse the entire sampled clip."""
    n = len(frames)
    if n < 2:
        return None, {
            "applied": False,
            "reason": "too_few_frames",
            "cd_tier": "L3",
            "scheme": SCHEME_NAME,
        }
    out = _reverse_frame_span(frames, 0, n - 1)
    return out, {
        "applied": True,
        "frame_span": [0, n - 1],
        "reason": "l3_full_reverse",
        "cd_tier": "L3",
        "scheme": SCHEME_NAME,
    }


def build_counterfactual_frames(
    frames: list[Image.Image],
    *,
    bank: dict[str, Any],
    question: str,
    duration_sec: float,
) -> tuple[list[Image.Image] | None, dict[str, Any]]:
    """Asymmetric scheme2: flip on CONFLICT, skip CD on SUPPORT."""
    question_mode = classify_question_mode(question)
    mode = classify_cd_mode(question)
    meta: dict[str, Any] = {
        "question_mode": question_mode,
        "cd_mode": mode,
        "applied": False,
        "reason": "",
        "cd_tier": "",
        "scheme": SCHEME_NAME,
    }
    if mode == "skip":
        meta["reason"] = "question_mode_not_cd"
        return None, meta

    if mode == "spatial":
        agrees, _rel = _relation_agreement(bank, question)
        pair = _best_spatial_pair_boxes(bank, question)
        meta["expert_agrees"] = agrees

        # SUPPORT: do not run contrast — protects true yes (typical basic).
        if agrees is True:
            subj_box = pair[0] if pair else None
            obj_box = pair[1] if pair else None
            meta.update(
                _spatial_support_protect_meta(
                    subj_box=subj_box,
                    obj_box=obj_box,
                    question=question,
                )
            )
            return None, meta

        # CONFLICT: scheme2 geometry flip/swap to suppress false yes.
        if agrees is False and pair is not None:
            subj_box, obj_box = pair
            out, l1_meta = _spatial_axis_counterfactual(
                frames,
                subj_box=subj_box,
                obj_box=obj_box,
                question=question,
            )
            meta.update(l1_meta)
            return out, meta

        # Unknown agreement: dual-box mask if possible, else light blur.
        if pair is not None:
            subj_box, obj_box = pair
            out, l1_meta = _spatial_dual_mask_frames(
                frames, subj_box=subj_box, obj_box=obj_box
            )
            meta.update(l1_meta)
            return out, meta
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


def score_cached_yes_no(
    cache: dict[str, float],
    *,
    alpha: float = DEFAULT_CD_ALPHA,
    beta: float = DEFAULT_CD_BETA,
) -> dict[str, Any]:
    """Apply CD formula on cached yes/no logits (no model forward).

    Gate approximates full-vocab β·max(z+): a yes/no token is kept only when
    its positive logit is >= thr; otherwise it is treated as -inf.
    """
    yes_pos = float(cache["yes_logit_pos"])
    no_pos = float(cache["no_logit_pos"])
    yes_neg = float(cache["yes_logit_neg"])
    no_neg = float(cache["no_logit_neg"])
    max_pos = float(cache["max_logit_pos"])
    thr = float(beta) * max_pos

    def _cd(pos: float, neg: float) -> float:
        if pos < thr:
            return float("-inf")
        return (1.0 + float(alpha)) * pos - float(alpha) * neg

    yes_cd = _cd(yes_pos, yes_neg)
    no_cd = _cd(no_pos, no_neg)
    if yes_cd == float("-inf") and no_cd == float("-inf"):
        # Both gated out: fall back to positive-branch comparison.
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
