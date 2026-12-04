# Summary: Claim-level advice scores and tier hints for pair-contrast prefixes.

"""Signed advice score for a yes/no claim against a shared evidence bank.

advice_score = S_yes - S_no, where:
- S_yes: argument hits (best-per-slot, saturated) + agreeing geometry + A yes-phrase.
- S_no: opposing geometry, calibrated absence, and A opposite-phrase.
- Empty bank -> 0 (tier none). Unrelated boxes never subtract.

Tiers (shown to the VLM; raw score is for calibration only):
  strong_yes / weak_yes / none / weak_no / strong_no
none and near-zero scores mean: rely on the video.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from evidence_pipeline.detect_xclip import build_interaction_phrases
from evidence_pipeline.relation_evidence import (
    _normalize_phrase,
    _split_alt_phrases,
    build_relation_evidence,
    classify_question_mode,
    parse_relation_args,
)
from evidence_pipeline.vocab_classes import synonym_overlap

# Argument hit gates (detector score).
TAU_HIT = 0.15
TAU_ARG_SUPPORT = 0.30
# Conservative floor for X-CLIP phrase events entering advice.
TAU_ACT_ADVICE = 0.5

# Advice-score weights (counts of raw boxes are not used directly).
W_ARG = 1.0
W_GEO = 0.85
# Spatial questions: down-weight entity names, up-weight geometry.
# Tuned by grid search on direction items (see grid_spatial_advice_weights.py).
W_ARG_SPATIAL = 0.5
W_GEO_SPATIAL = 1.5
W_ABSENCE = 0.55
W_A = 0.9
# Tiny saturated bonus for multiple distinct matching categories (not raw O size).
W_DIVERSITY = 0.08
DIVERSITY_CAP = 0.15


def set_spatial_advice_weights(*, w_arg: float, w_geo: float) -> None:
    """Update spatial-question advice weights (for grid search / calibration)."""
    global W_ARG_SPATIAL, W_GEO_SPATIAL
    if w_arg < 0.0 or w_geo < 0.0:
        raise ValueError("spatial weights must be >= 0")
    W_ARG_SPATIAL = float(w_arg)
    W_GEO_SPATIAL = float(w_geo)


def get_spatial_advice_weights() -> dict[str, float]:
    """Return active spatial W_ARG / W_GEO."""
    return {"W_ARG_SPATIAL": float(W_ARG_SPATIAL), "W_GEO_SPATIAL": float(W_GEO_SPATIAL)}

# Default tier cuts on |advice_score|. Tunable via set_tier_thresholds / JSON.
# |s| < TIER_WEAK -> none (look at video).
DEFAULT_TIER_THRESHOLDS: dict[str, float] = {
    "weak": 0.35,
    "strong": 0.75,
}

_TIER_THRESHOLDS: dict[str, float] = dict(DEFAULT_TIER_THRESHOLDS)

_TIER_NAMES = (
    "strong_yes",
    "weak_yes",
    "none",
    "weak_no",
    "strong_no",
)

_EXIST_RE = re.compile(
    r"^(?:is|are)\s+there\s+(.+)$",
    flags=re.IGNORECASE,
)


def get_tier_thresholds() -> dict[str, float]:
    """Return a copy of active weak/strong advice-score cuts."""
    return dict(_TIER_THRESHOLDS)


def set_tier_thresholds(*, weak: float, strong: float) -> None:
    """Update in-memory tier cuts (strong must be > weak > 0)."""
    if weak <= 0.0 or strong <= weak:
        raise ValueError(f"need 0 < weak < strong, got weak={weak}, strong={strong}")
    _TIER_THRESHOLDS["weak"] = float(weak)
    _TIER_THRESHOLDS["strong"] = float(strong)


def load_tier_thresholds(path: Path | str) -> dict[str, float]:
    """Load tier cuts from JSON and apply them."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    weak = float(data["weak"])
    strong = float(data["strong"])
    set_tier_thresholds(weak=weak, strong=strong)
    return get_tier_thresholds()


def save_tier_thresholds(path: Path | str, thresholds: dict[str, float] | None = None) -> None:
    """Persist active (or provided) tier cuts."""
    payload = dict(thresholds or _TIER_THRESHOLDS)
    Path(path).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def assign_tier(advice_score: float, thresholds: dict[str, float] | None = None) -> str:
    """Map signed advice_score to one of five semantic tiers."""
    cuts = thresholds or _TIER_THRESHOLDS
    weak = float(cuts["weak"])
    strong = float(cuts["strong"])
    s = float(advice_score)
    if s >= strong:
        return "strong_yes"
    if s >= weak:
        return "weak_yes"
    if s <= -strong:
        return "strong_no"
    if s <= -weak:
        return "weak_no"
    return "none"


def claim_arguments(question: str) -> list[str]:
    """Extract claim arguments for evidence matching (existence or S/O)."""
    text = question.strip()
    text = re.sub(r"[?\s]+$", "", text)
    text = re.sub(r"\s+in\s+the\s+video$", "", text, flags=re.I)

    exist = _EXIST_RE.match(text)
    if exist:
        phrase = _normalize_phrase(exist.group(1))
        return _split_alt_phrases(phrase) if phrase else []

    subject, _spatial, obj, _verb = parse_relation_args(question)
    args: list[str] = []
    for raw in (subject, obj):
        if not raw:
            continue
        args.extend(_split_alt_phrases(raw))
    seen: set[str] = set()
    out: list[str] = []
    for arg in args:
        if arg and arg not in seen:
            seen.add(arg)
            out.append(arg)
    return out


def _nodes_from_bank(bank: dict[str, Any]) -> list[dict[str, Any]]:
    nodes: list[dict[str, Any]] = []
    for det in bank.get("O") or []:
        nodes.append(
            {
                "category": str(det.get("category", "")),
                "score": float(det.get("score", 0.0)),
            }
        )
    for track in bank.get("T") or []:
        nodes.append(
            {
                "category": str(track.get("category", "")),
                "score": float(track.get("score", 0.0)),
            }
        )
    return nodes


def _best_arg_hit(arg: str, nodes: list[dict[str, Any]]) -> float:
    """Best detector score among nodes matching arg (0 if none)."""
    best = 0.0
    for node in nodes:
        overlap = synonym_overlap(arg, node["category"], seed_phrases=[arg])
        if overlap <= 0.0:
            continue
        score = float(node["score"])
        if score >= TAU_HIT:
            best = max(best, score)
    return best


def _matching_category_count(args: list[str], nodes: list[dict[str, Any]]) -> int:
    """Count distinct categories that match any arg (diversity, not raw O size)."""
    cats: set[str] = set()
    for node in nodes:
        cat = str(node["category"])
        if float(node["score"]) < TAU_HIT:
            continue
        for arg in args:
            if synonym_overlap(arg, cat, seed_phrases=[arg]) > 0.0:
                cats.add(cat)
                break
    return len(cats)


def _geometry_signal(bank: dict[str, Any], question: str) -> tuple[str, float]:
    """Return geometry label in {SUPPORT, CONFLICT, UNKNOWN, none} and score."""
    relations = build_relation_evidence(bank, question)
    if not relations:
        return "none", 0.0
    rel = relations[0]
    agrees = rel.get("agrees_with_question")
    score = float(rel.get("score", 0.0))
    if agrees is True:
        return "SUPPORT", score
    if agrees is False:
        return "CONFLICT", score
    return "UNKNOWN", score


def _action_yes_no(
    bank: dict[str, Any],
    question: str,
    *,
    tau_act: float = TAU_ACT_ADVICE,
) -> tuple[float, float, int]:
    """Map X-CLIP A phrases to (S_yes_a, S_no_a, num_kept_events).

    Only phrases at/above tau_act contribute. Asked-verb phrase feeds S_yes;
    opposite-verb phrase feeds S_no. Unrelated actions are ignored.
    """
    _verb, phrases = build_interaction_phrases(question)
    if not phrases:
        return 0.0, 0.0, 0
    yes_phrase = phrases[0]
    no_phrase = phrases[1] if len(phrases) > 1 else None
    best: dict[str, float] = {}
    for event in bank.get("A") or []:
        score = float(event.get("score", 0.0))
        if score < tau_act:
            continue
        action = str(event.get("action", "")).strip()
        if not action:
            continue
        best[action] = max(best.get(action, 0.0), score)
    s_yes_a = W_A * best.get(yes_phrase, 0.0)
    s_no_a = W_A * best.get(no_phrase, 0.0) if no_phrase else 0.0
    return float(s_yes_a), float(s_no_a), len(best)


def _slot_hits_for_question(
    question: str,
    nodes: list[dict[str, Any]],
) -> tuple[bool, list[float], list[str]]:
    """Return (exist_mode, per-slot best hits, flat args)."""
    text = re.sub(
        r"\s+in\s+the\s+video$",
        "",
        re.sub(r"[?\s]+$", "", question.strip()),
        flags=re.I,
    )
    exist_mode = bool(_EXIST_RE.match(text))
    args = claim_arguments(question)

    if exist_mode:
        best = max((_best_arg_hit(a, nodes) for a in args), default=0.0)
        return True, ([best] if args else []), args

    subject, _spatial, obj, _verb = parse_relation_args(question)
    slots: list[list[str]] = []
    if subject:
        slots.append(_split_alt_phrases(subject))
    if obj:
        slots.append(_split_alt_phrases(obj))
    if not slots and args:
        slots = [[a] for a in args]
    confs = [
        max((_best_arg_hit(a, nodes) for a in slot), default=0.0) for slot in slots
    ]
    return False, confs, args


def summarize_claim_support(
    bank: dict[str, Any],
    question: str,
    *,
    thresholds: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Compute signed advice_score and semantic tier for one claim.

    Args:
        bank: Denoised evidence bank with O/T; R rebuilt as auxiliary.
        question: Claim text to score.
        thresholds: Optional weak/strong cuts; default uses active module cuts.

    Returns:
        Dict with advice_score, tier, S_yes, S_no, and debug fields. Raw numeric
        score is for calibration; prompts should expose tier only.
    """
    nodes = _nodes_from_bank(bank)
    exist_mode, confs, args = _slot_hits_for_question(question, nodes)
    geo_label, geo_score = _geometry_signal(bank, question)
    n_o = len(bank.get("O") or [])
    n_t = len(bank.get("T") or [])
    n_a = len(bank.get("A") or [])
    has_any_box = (n_o + n_t) > 0
    s_yes_a, s_no_a, n_a_used = _action_yes_no(bank, question)
    empty_bank = (
        (not has_any_box)
        and geo_label == "none"
        and n_a_used == 0
        and n_a == 0
    )
    # Same gate as contrastive decoding (spatial > action > other).
    q_mode = classify_question_mode(question)
    spatial_q = q_mode == "spatial"

    if empty_bank:
        return {
            "advice_score": 0.0,
            "tier": "none",
            "S_yes": 0.0,
            "S_no": 0.0,
            "S_yes_arg": 0.0,
            "S_yes_geo": 0.0,
            "S_yes_a": 0.0,
            "S_no_geo": 0.0,
            "S_no_absence": 0.0,
            "S_no_a": 0.0,
            "geometry": geo_label,
            "arg_cover": 0.0,
            "num_O": n_o,
            "num_T": n_t,
            "num_A": 0,
            "num_R": 0,
            "args": list(args),
            # Backward-compatible aliases used by older probe/eval prints.
            "support_score": 0.0,
            "relation": "none",
            "status": "absent",
            "question_mode": q_mode,
            "spatial_question": bool(spatial_q),
        }

    n_slots = len(confs) if confs else 0
    hit_vals = [c for c in confs if c >= TAU_HIT]
    cover = (len(hit_vals) / n_slots) if n_slots else 0.0
    # Best-per-slot only: average hit strength among slots (misses count as 0).
    mean_slot = (sum(min(c, 1.0) for c in confs) / n_slots) if n_slots else 0.0
    # Diversity bonus uses distinct matching categories, not raw detection count.
    n_div = _matching_category_count(args, nodes) if args else 0
    diversity = min(DIVERSITY_CAP, W_DIVERSITY * max(0, n_div - 1))
    w_arg = W_ARG_SPATIAL if spatial_q else W_ARG
    w_geo = W_GEO_SPATIAL if spatial_q else W_GEO

    s_yes_arg = 0.0
    if hit_vals:
        # Require support-strength on average for full arg credit.
        strength = mean_slot
        if mean_slot >= TAU_ARG_SUPPORT:
            s_yes_arg = w_arg * (0.65 * cover + 0.35 * strength) + diversity
        elif mean_slot >= TAU_HIT:
            s_yes_arg = w_arg * 0.45 * (0.5 * cover + 0.5 * strength)

    s_yes_geo = 0.0
    s_no_geo = 0.0
    # Geometry only when at least one arg slot is present (entity grounded).
    # Same-entity left/right equivalence stays in geometry_supports_spatial.
    if cover > 0.0 and geo_label == "SUPPORT":
        s_yes_geo = w_geo * (0.55 + 0.45 * min(geo_score, 1.0))
    elif cover > 0.0 and geo_label == "CONFLICT":
        s_no_geo = w_geo * (0.55 + 0.45 * min(geo_score, 1.0))

    # Calibrated absence: healthy bank + parsed args + zero hits => soft No.
    s_no_absence = 0.0
    if args and has_any_box and cover <= 0.0:
        s_no_absence = W_ABSENCE

    s_yes = float(s_yes_arg + s_yes_geo + s_yes_a)
    s_no = float(s_no_geo + s_no_absence + s_no_a)
    advice = float(s_yes - s_no)
    tier = assign_tier(advice, thresholds=thresholds)

    # Legacy status for logs: present/weak/absent from |advice|.
    weak_cut = float((thresholds or _TIER_THRESHOLDS)["weak"])
    strong_cut = float((thresholds or _TIER_THRESHOLDS)["strong"])
    abs_s = abs(advice)
    if abs_s >= strong_cut:
        status = "present"
    elif abs_s >= weak_cut:
        status = "weak"
    else:
        status = "absent"

    return {
        "advice_score": float(round(advice, 3)),
        "tier": tier,
        "S_yes": float(round(s_yes, 3)),
        "S_no": float(round(s_no, 3)),
        "S_yes_arg": float(round(s_yes_arg, 3)),
        "S_yes_geo": float(round(s_yes_geo, 3)),
        "S_yes_a": float(round(s_yes_a, 3)),
        "S_no_geo": float(round(s_no_geo, 3)),
        "S_no_absence": float(round(s_no_absence, 3)),
        "S_no_a": float(round(s_no_a, 3)),
        "geometry": geo_label,
        "arg_cover": float(round(cover, 3)),
        "num_O": n_o,
        "num_T": n_t,
        "num_A": int(n_a_used),
        "num_R": 0 if geo_label == "none" else 1,
        "args": list(args),
        "support_score": float(round(advice, 3)),
        "relation": tier,
        "status": status,
        "question_mode": q_mode,
        "spatial_question": bool(spatial_q),
        "weights": {
            "W_ARG": float(w_arg),
            "W_GEO": float(w_geo),
            "W_ABSENCE": float(W_ABSENCE),
            "W_A": float(W_A),
            "spatial_mode": bool(spatial_q),
        },
    }


def format_claim_contrast_line(label: str, support: dict[str, Any]) -> str:
    """One prompt line for a claim; exposes tier name, not raw advice_score."""
    tier = str(support.get("tier") or support.get("relation") or "none")
    return (
        f"Claim ({label}): advice={tier} "
        f"geometry={support.get('geometry', 'none')} "
        f"cover={float(support.get('arg_cover', 0.0)):.2f} "
        f"O={int(support.get('num_O', 0))} "
        f"A={int(support.get('num_A', 0))} "
        f"R={int(support.get('num_R', 0))}"
    )
