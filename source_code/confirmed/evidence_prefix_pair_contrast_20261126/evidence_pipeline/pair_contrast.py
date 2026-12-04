# Summary: Claim-level support summaries for pair-contrastive evidence prefixes.

"""Score how strongly shared video evidence supports a yes/no claim.

Used only to render soft contrast hints for the VLM. Never writes final answers.
"""

from __future__ import annotations

from typing import Any


def summarize_claim_support(selected_bank: dict[str, Any]) -> dict[str, Any]:
    """Summarize support for the claim that selected_bank was built against.

    Args:
        selected_bank: Output of select_for_question for one claim.

    Returns:
        Dict with status in {present, weak, absent}, support_score, relation,
        and light counts for logging / prompt rendering.
    """
    relations = list(selected_bank.get("R") or [])
    objects = list(selected_bank.get("O") or [])
    tracks = list(selected_bank.get("T") or [])

    relation = "none"
    rel_score = 0.0
    for rel in relations:
        agrees = rel.get("agrees_with_question")
        score = float(rel.get("score_S", rel.get("score", 0.0)))
        if agrees is True:
            relation = "SUPPORT"
            rel_score = max(rel_score, score)
        elif agrees is False and relation != "SUPPORT":
            relation = "CONFLICT"
            rel_score = max(rel_score, score)
        elif relation == "none":
            relation = "UNKNOWN"
            rel_score = max(rel_score, score)

    ot_scores = [
        float(item.get("score_S", item.get("score", 0.0)))
        for item in objects + tracks
    ]
    best_ot = max(ot_scores) if ot_scores else 0.0

    # Affirmation strength for the stated claim (not raw clue volume).
    if relation == "SUPPORT":
        support_score = 2.0 + 0.25 * rel_score + 0.1 * best_ot
    elif relation == "CONFLICT":
        # Geometry exists but argues against affirming the claim wording.
        support_score = 0.25 + 0.05 * best_ot
    elif relation == "UNKNOWN":
        support_score = 0.6 + 0.1 * rel_score + 0.1 * best_ot
    else:
        support_score = 0.15 * len(objects) + 0.1 * best_ot

    if relation == "SUPPORT" or support_score >= 2.0:
        status = "present"
    elif support_score >= 0.8 or relations or objects:
        status = "weak"
    else:
        status = "absent"

    return {
        "status": status,
        "support_score": float(round(support_score, 3)),
        "relation": relation,
        "num_O": len(objects),
        "num_T": len(tracks),
        "num_R": len(relations),
    }


def format_claim_contrast_line(label: str, support: dict[str, Any]) -> str:
    """One prompt line for a claim's support summary."""
    return (
        f"Claim ({label}): status={support.get('status')} "
        f"score={float(support.get('support_score', 0.0)):.2f} "
        f"relation={support.get('relation')} "
        f"O={int(support.get('num_O', 0))} "
        f"R={int(support.get('num_R', 0))}"
    )
