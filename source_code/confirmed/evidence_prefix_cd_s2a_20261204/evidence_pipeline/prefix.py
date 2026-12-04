# Summary: Render selected O/T/A evidence into a natural-language prefix.

"""Build the thesis-style evidence prefix from selected evidence items."""

from __future__ import annotations

from typing import Any

from evidence_pipeline.pair_contrast import format_claim_contrast_line


POLICY_BLOCK = (
    "[Policy]\n"
    "Clues below are auto-extracted (H/M/L).\n"
    "Use H/M clues to locate objects/times; do not copy L or conflicting clues.\n"
    "Claim advice tiers are soft hints from detectors (not final answers):\n"
    "strong_yes/weak_yes: evidence leans toward yes; "
    "strong_no/weak_no: evidence leans toward no; "
    "none: evidence missing or too weak — rely on the video.\n"
    "If [Pair Evidence Contrast] is present, treat advice tiers as hints only; "
    "answer the asked question independently with yes or no.\n"
    "For spatial / direction questions (above/below, left/right, front/behind, "
    "toward/away, etc.), pay extra attention to object positions and "
    "center-point clues; entity names alone do not prove a direction claim.\n"
    "Do not invent facts unsupported by video and clues."
)


def _box_center(box: list[float]) -> tuple[float, float]:
    """Return normalized center (cx, cy) of an xyxy box."""
    return (
        0.5 * (float(box[0]) + float(box[2])),
        0.5 * (float(box[1]) + float(box[3])),
    )


def _fmt_center(box: list[float]) -> str:
    """Format box as center point only (no full bbox in the prompt)."""
    cx, cy = _box_center(box)
    return f"center=({cx:.2f}, {cy:.2f})"


def _median_box(track: dict[str, Any]) -> list[float]:
    boxes = track.get("boxes") or []
    if not boxes:
        return [0.0, 0.0, 0.0, 0.0]
    mid = boxes[len(boxes) // 2]
    return [float(x) for x in mid["bbox_xyxy"]]


def _region_word(box: list[float]) -> str:
    cx, cy = _box_center(box)
    horiz = "left" if cx < 0.33 else "right" if cx > 0.66 else "center"
    vert = "top" if cy < 0.33 else "bottom" if cy > 0.66 else "middle"
    return f"{vert}-{horiz}"


def render_evidence_lines(
    selected_bank: dict[str, Any],
) -> tuple[list[str], list[str]]:
    """Split selected O/T/A into high and medium prefix lines."""
    high: list[str] = []
    medium: list[str] = []

    def _push(tier: str, line: str) -> None:
        if str(tier).upper() == "H":
            high.append(line)
        else:
            medium.append(line)

    for det in selected_bank.get("O", []):
        tier = str(det.get("tier", "M")).upper()
        line = (
            f"O t={float(det['timestamp_sec']):.1f}s | {det['category']} | "
            f"{_fmt_center(det['bbox_xyxy'])} | {tier}"
        )
        _push(tier, line)

    for track in selected_bank.get("T", []):
        tier = str(track.get("tier", "M")).upper()
        box = _median_box(track)
        line = (
            f"T {track['track_id']} {track['category']} "
            f"t={float(track['t_start_sec']):.1f}-{float(track['t_end_sec']):.1f}s | "
            f"{_region_word(box)} {_fmt_center(box)} | {tier}"
        )
        _push(tier, line)

    for event in selected_bank.get("A", []):
        tier = str(event.get("tier", "M")).upper()
        line = (
            f"A {event['action']} "
            f"t={float(event['t_start_sec']):.1f}-{float(event['t_end_sec']):.1f}s | "
            f"p={float(event['score']):.2f} | {tier}"
        )
        _push(tier, line)

    return high, medium


def render_relation_lines(selected_bank: dict[str, Any]) -> list[str]:
    """Format compact R rows with SUPPORT / CONFLICT / UNKNOWN vs the question."""
    lines: list[str] = []
    for rel in selected_bank.get("R", []):
        asked = rel.get("asked_predicate") or "none"
        inferred = rel.get("inferred_predicate")
        agrees = rel.get("agrees_with_question")
        if agrees is True:
            verdict = "SUPPORT"
        elif agrees is False:
            verdict = "CONFLICT"
        else:
            verdict = "UNKNOWN"
        verb = rel.get("interaction_verb") or "none"
        need = rel.get("verb_need") or "none"
        # Short fields only; no natural-language expansion.
        lines.append(
            f"R {rel.get('subject_category')} {inferred} "
            f"{rel.get('object_category')} | asked={asked} | "
            f"verb={verb} | need={need} | {verdict} | "
            f"t={float(rel.get('timestamp_sec', 0.0)):.1f}s | H"
        )
    return lines


def build_prefix(selected_bank: dict[str, Any], question: str) -> str:
    """Assemble Policy + Relation + Global/Detail evidence + Question."""
    high, medium = render_evidence_lines(selected_bank)
    relation_lines = render_relation_lines(selected_bank)
    parts = [POLICY_BLOCK, "", "[Relation Evidence]"]
    if relation_lines:
        parts.extend(relation_lines)
    else:
        parts.append("(none)")
    parts.extend(["", "[Global Evidence]"])
    if high:
        parts.extend(high)
    else:
        parts.append("(none)")
    parts.extend(["", "[Detail Evidence]"])
    if medium:
        parts.extend(medium)
    else:
        parts.append("(none)")
    parts.extend(["", "[Question]", question.strip()])
    return "\n".join(parts)


def build_pair_contrast_prefix(
    shared_bank: dict[str, Any],
    *,
    support_basic: dict[str, Any],
    support_hall: dict[str, Any],
    question: str,
    question_basic: str,
    question_hall: str,
) -> str:
    """Build a pair-contrastive prefix; VLM still answers only `question`.

    Shared O/T/A lines come from video-level clues. Claim support lines are
    soft hints only and must not be treated as final labels.
    """
    high, medium = render_evidence_lines(shared_bank)
    parts = [
        POLICY_BLOCK,
        "",
        "[Pair Evidence Contrast]",
        "Video-level clues are shared. Claim advice tiers use argument hits "
        "minus opposing geometry / calibrated absence; raw scores are hidden. "
        "Object clues show center points (not full boxes). "
        "For direction/spatial claims, prioritize position over entity names.",
        f"Claim A text: {question_basic.strip()}",
        format_claim_contrast_line("A/basic", support_basic),
        f"Claim B text: {question_hall.strip()}",
        format_claim_contrast_line("B/hallucination", support_hall),
        "Use relative advice as a hint only. If advice=none, trust the video. "
        "Answer the asked question independently with yes or no. "
        "Do not force opposite answers.",
        "",
        "[Shared Global Evidence]",
    ]
    if high:
        parts.extend(high)
    else:
        parts.append("(none)")
    parts.extend(["", "[Shared Detail Evidence]"])
    if medium:
        parts.extend(medium)
    else:
        parts.append("(none)")
    parts.extend(["", "[Question]", question.strip()])
    return "\n".join(parts)
