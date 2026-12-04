# Summary: Denoise and question-conditioned Top-K over O / T / A evidence.

"""Aggregate, denoise, and select evidence with fixed smoke thresholds.

Thresholds are intentional placeholders. Replace them with validation-set
search before reporting paper numbers. Constraints follow thesis (3-5)–(3-8).
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Iterable

from evidence_pipeline.vocab_classes import synonym_overlap


# Smoke / grid defaults. top_k caps selected |O|+|T|+|A|+|R|.
TAU_OBJ = 0.30
TAU_TRACK = 0.30
TAU_ACT = 0.15
TAU_DUR = 0.0  # short VideoHallucer clips; raise on longer videos
TAU_EVENT_IOU = 0.7  # merge same/near actions above this temporal IoU
TOP_K = 10
TAU_SEL = 0.05


def _temporal_iou(a0: float, a1: float, b0: float, b1: float) -> float:
    inter = max(0.0, min(a1, b1) - max(a0, b0))
    if inter <= 0.0:
        return 0.0
    union = max(a1, b1) - min(a0, b0)
    return inter / union if union > 0 else 0.0


def _merge_events(events: list[dict[str, Any]], iou_thr: float) -> list[dict[str, Any]]:
    """Merge high-overlap same-action intervals (thesis eq. 3-8 style)."""
    if not events:
        return []
    ordered = sorted(events, key=lambda e: float(e.get("score", 0.0)), reverse=True)
    merged: list[dict[str, Any]] = []
    for event in ordered:
        absorbed = False
        for kept in merged:
            if kept["action"] != event["action"]:
                continue
            iou = _temporal_iou(
                float(kept["t_start_sec"]),
                float(kept["t_end_sec"]),
                float(event["t_start_sec"]),
                float(event["t_end_sec"]),
            )
            if iou >= iou_thr:
                kept["t_start_sec"] = min(
                    float(kept["t_start_sec"]), float(event["t_start_sec"])
                )
                kept["t_end_sec"] = max(
                    float(kept["t_end_sec"]), float(event["t_end_sec"])
                )
                kept["duration_sec"] = float(kept["t_end_sec"] - kept["t_start_sec"])
                kept["score"] = max(float(kept["score"]), float(event["score"]))
                absorbed = True
                break
        if not absorbed:
            merged.append(deepcopy(event))
    merged.sort(key=lambda e: (e["t_start_sec"], -e["score"]))
    for index, event in enumerate(merged, start=1):
        event["event_id"] = f"a{index:04d}"
    return merged


def denoise_evidence(
    raw_bank: dict[str, Any],
    *,
    tau_obj: float = TAU_OBJ,
    tau_track: float = TAU_TRACK,
    tau_act: float = TAU_ACT,
    tau_dur: float = TAU_DUR,
    tau_event_iou: float = TAU_EVENT_IOU,
) -> dict[str, Any]:
    """Drop weak O/T/A items and merge overlapping same-action events."""
    cleaned = deepcopy(raw_bank)

    kept_o = []
    for det in cleaned.get("O", []):
        if float(det.get("score", 0.0)) >= tau_obj:
            item = deepcopy(det)
            item["kept"] = True
            kept_o.append(item)
    cleaned["O"] = kept_o

    kept_t = []
    for track in cleaned.get("T", []):
        dur = float(track.get("duration_sec", 0.0))
        score = float(track.get("score", 0.0))
        if dur + 1e-6 >= tau_dur and score >= tau_track:
            item = deepcopy(track)
            item["kept"] = True
            kept_t.append(item)
    cleaned["T"] = kept_t

    kept_a = []
    for event in cleaned.get("A", []):
        if float(event.get("score", 0.0)) >= tau_act:
            item = deepcopy(event)
            item["kept"] = True
            kept_a.append(item)
    cleaned["A"] = _merge_events(kept_a, tau_event_iou)
    # R is question-constrained and already sparse; keep as-is after rebuild below.
    cleaned["R"] = list(cleaned.get("R") or [])

    cleaned["denoise"] = {
        "tau_obj": tau_obj,
        "tau_track": tau_track,
        "tau_act": tau_act,
        "tau_dur": tau_dur,
        "tau_event_iou": tau_event_iou,
        "kept_objects": len(cleaned["O"]),
        "kept_tracks": len(cleaned["T"]),
        "kept_events": len(cleaned["A"]),
        "kept_relations": len(cleaned["R"]),
    }
    return cleaned


# Back-compat alias used by older smoke code.
def denoise_objects(raw_bank: dict[str, Any], tau_obj: float = TAU_OBJ) -> dict[str, Any]:
    """Deprecated alias for denoise_evidence (object threshold only)."""
    return denoise_evidence(raw_bank, tau_obj=tau_obj)


def _seed_phrases_from_vocab(vocab: dict[str, Any] | None) -> list[str]:
    if not vocab:
        return []
    seeds = vocab.get("seed_phrases") or []
    return [str(s) for s in seeds]


def score_object_for_question(
    det: dict[str, Any],
    question: str,
    *,
    seed_phrases: Iterable[str] | None = None,
) -> float:
    """Synonym-aware overlap + detector confidence + box area."""
    overlap = synonym_overlap(
        question, str(det.get("category", "")), seed_phrases=seed_phrases
    )
    conf = float(det.get("score", 0.0))
    box = det.get("bbox_xyxy", [0, 0, 0, 0])
    area = max(0.0, (box[2] - box[0]) * (box[3] - box[1]))
    return 2.0 * overlap + 1.0 * conf + 0.2 * area


def score_track_for_question(
    track: dict[str, Any],
    question: str,
    *,
    seed_phrases: Iterable[str] | None = None,
) -> float:
    """Prefer question-matched categories and longer / confident tracks."""
    overlap = synonym_overlap(
        question, str(track.get("category", "")), seed_phrases=seed_phrases
    )
    conf = float(track.get("score", 0.0))
    dur = float(track.get("duration_sec", 0.0))
    return 2.0 * overlap + 1.0 * conf + 0.5 * dur


def score_event_for_question(
    event: dict[str, Any],
    question: str,
    *,
    seed_phrases: Iterable[str] | None = None,
) -> float:
    """Prefer question-matched action names and confident intervals."""
    overlap = synonym_overlap(
        question, str(event.get("action", "")), seed_phrases=seed_phrases
    )
    conf = float(event.get("score", 0.0))
    dur = float(event.get("duration_sec", 0.0))
    return 2.5 * overlap + 1.0 * conf + 0.2 * dur


def _assign_tiers(items: list[dict[str, Any]]) -> None:
    if not items:
        return
    cut = max(1, len(items) // 2)
    for index, item in enumerate(items):
        item["tier"] = "H" if index < cut else "M"


def score_relation_for_question(rel: dict[str, Any], question: str) -> float:
    """Prefer relations that address the asked spatial predicate."""
    conf = float(rel.get("score", 0.0))
    bonus = 0.0
    if rel.get("agrees_with_question") is True:
        bonus += 2.0
    elif rel.get("agrees_with_question") is False:
        # Still highly useful for hallucination / contradiction cases.
        bonus += 1.5
    if rel.get("asked_predicate"):
        bonus += 1.0
    return 3.0 + conf + bonus


def select_for_question(
    clean_bank: dict[str, Any],
    question: str,
    top_k: int = TOP_K,
    tau_sel: float = TAU_SEL,
    vocab: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Question-conditioned Top-K over O/T/A, with R reserved first.

    Overlap uses synonym-family matching (plus vocab seed_phrases when present).
    Relation rows are kept preferentially within the top_k budget.
    """
    selected = deepcopy(clean_bank)
    seed_phrases = _seed_phrases_from_vocab(vocab or selected.get("vocab"))

    # Rebuild R from the denoised O/T so geometry uses filtered boxes.
    from evidence_pipeline.relation_evidence import build_relation_evidence

    relations = build_relation_evidence(selected, question)
    kept_r: list[dict[str, Any]] = []
    for rel in relations:
        score = score_relation_for_question(rel, question)
        if score >= tau_sel:
            item = deepcopy(rel)
            item["score_S"] = float(score)
            item["tier"] = "H"
            kept_r.append(item)
    # Reserve relation slots inside top_k.
    r_budget = min(len(kept_r), max(1, top_k // 4)) if kept_r else 0
    kept_r = kept_r[:r_budget]
    rest_k = max(0, top_k - len(kept_r))

    pool: list[tuple[float, str, dict[str, Any]]] = []
    for det in selected.get("O", []):
        score = score_object_for_question(det, question, seed_phrases=seed_phrases)
        if score >= tau_sel:
            item = deepcopy(det)
            item["score_S"] = float(score)
            pool.append((score, "O", item))
    for track in selected.get("T", []):
        score = score_track_for_question(track, question, seed_phrases=seed_phrases)
        if score >= tau_sel:
            item = deepcopy(track)
            item["score_S"] = float(score)
            pool.append((score, "T", item))
    for event in selected.get("A", []):
        score = score_event_for_question(event, question, seed_phrases=seed_phrases)
        if score >= tau_sel:
            item = deepcopy(event)
            item["score_S"] = float(score)
            pool.append((score, "A", item))

    pool.sort(key=lambda row: row[0], reverse=True)
    chosen = pool[:rest_k]
    selected["O"] = [item for _, kind, item in chosen if kind == "O"]
    selected["T"] = [item for _, kind, item in chosen if kind == "T"]
    selected["A"] = [item for _, kind, item in chosen if kind == "A"]
    selected["R"] = kept_r
    _assign_tiers(selected["O"])
    _assign_tiers(selected["T"])
    _assign_tiers(selected["A"])
    selected["selection"] = {
        "top_k": top_k,
        "tau_sel": tau_sel,
        "question": question,
        "selected_objects": len(selected["O"]),
        "selected_tracks": len(selected["T"]),
        "selected_events": len(selected["A"]),
        "selected_relations": len(selected["R"]),
        "overlap": "synonym_family",
    }
    return selected
