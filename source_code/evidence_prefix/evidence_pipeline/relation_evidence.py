# Summary: Lightweight pairwise geometric relation clues from O/T boxes.

"""Build R evidence: question-constrained subject/object pairs + 2D geometry.

Spatial predicates outrank interaction verbs when both appear. Interaction
verbs alone (carry/hold/...) use a small lexicon to map geometry to
SUPPORT/CONFLICT via need=near|away. Pairing is score-based category match
only (no hard person-object filter).
"""

from __future__ import annotations

import re
from typing import Any

from evidence_pipeline.vocab_classes import expand_with_synonyms, synonym_overlap


# Question wording -> canonical geometric predicate (highest priority).
# Longer / more specific phrases must come before bare tokens (front, back).
_PREDICATE_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bin\s*front\s+of\b|\bfront\s+of\b|\binfront\b", re.I), "in_front_of"),
    (re.compile(r"\bbehind\b|\bback\s+of\b", re.I), "behind"),
    (re.compile(r"\bbeneath\b|\bunder\b|\bbelow\b", re.I), "beneath"),
    (re.compile(r"\babove\b|\bover\b", re.I), "above"),
    (re.compile(r"\bnext\s+to\b|\bbeside\b|\bnear\b", re.I), "next_to"),
    # "far from" / "far away" / bare "away" all map to away_from.
    (re.compile(r"\bfar\s+from\b|\bfar\s+away\b|\baway\b", re.I), "away_from"),
    (re.compile(r"\btoward(?:s)?\b", re.I), "toward"),
    (re.compile(r"\bleft\b", re.I), "left_of"),
    (re.compile(r"\bright\b", re.I), "right_of"),
    # Dataset shorthand: "run front a monkey", "jump back a monkey".
    (re.compile(r"\bfront\b", re.I), "in_front_of"),
    (re.compile(r"\bback(?:\s+to)?\b", re.I), "behind"),
)

_OPPOSITE = {
    "in_front_of": "behind",
    "behind": "in_front_of",
    "beneath": "above",
    "above": "beneath",
    "left_of": "right_of",
    "right_of": "left_of",
    "next_to": "away_from",
    "away_from": "next_to",
    "toward": "away_from",
}

# Interaction verb -> geometric need. Used only when no spatial predicate.
# need=near: close boxes SUPPORT yes; away CONFLICT.
# need=away: away/far SUPPORT yes; sustained near CONFLICT.
_INTERACTION_VERBS: dict[str, str] = {
    "carry": "near",
    "hold": "near",
    "grab": "near",
    "touch": "near",
    "shake": "near",
    "hug": "near",
    "pet": "near",
    "beat": "near",
    "lick": "near",
    "play": "near",
    "leave": "away",
    "drop": "away",
    "release": "away",
}

_VERB_LEMMA = {
    "carries": "carry",
    "carrying": "carry",
    "holds": "hold",
    "holding": "hold",
    "grabs": "grab",
    "grabbing": "grab",
    "touches": "touch",
    "touching": "touch",
    "shakes": "shake",
    "shaking": "shake",
    "plays": "play",
    "playing": "play",
    "leaves": "leave",
    "leaving": "leave",
    "drops": "drop",
    "dropping": "drop",
    "releases": "release",
    "releasing": "release",
    "hugs": "hug",
    "hugging": "hug",
    "pets": "pet",
    "petting": "pet",
    "beats": "beat",
    "beating": "beat",
    "licks": "lick",
    "licking": "lick",
}

_NEAR_GEOS = frozenset(
    {"next_to", "left_of", "right_of", "in_front_of", "behind", "above", "beneath"}
)
_AWAY_GEOS = frozenset({"away_from"})

_PRED_SPAN = re.compile(
    r"\bin\s*front\s+of\b|\bfront\s+of\b|\binfront\b|\bbehind\b|\bback\s+of\b|"
    r"\bbeneath\b|\bunder\b|\bbelow\b|\babove\b|\bover\b|"
    r"\bnext\s+to\b|\bbeside\b|\bnear\b|"
    r"\bfar\s+from\b|\bfar\s+away(?:\s+of)?\b|\baway(?:\s+from)?\b|"
    r"\btoward(?:s)?\b|\bleft\b|\bright\b|\bfront\b|\bback(?:\s+to)?\b",
    re.I,
)

_POSTURE_VERBS = (
    r"sit|sits|sitting|stand|stands|standing|run|runs|running|"
    r"walk|walks|walking|lie|lies|lying|jump|jumps|jumping|"
    r"lean|leans|leaning|slouch|slouches|slouching|move|moves|moving|"
    r"follow|follows|following"
)


def parse_spatial_predicate(question: str) -> str | None:
    """Return canonical spatial predicate if present (outranks interaction verbs)."""
    for pattern, name in _PREDICATE_PATTERNS:
        if pattern.search(question):
            return name
    return None


def parse_interaction_verb(question: str) -> str | None:
    """Return lemma of a lexicon interaction verb, if any."""
    tokens = re.findall(r"[a-z]+", question.lower())
    for tok in tokens:
        lemma = _VERB_LEMMA.get(tok, tok)
        if lemma in _INTERACTION_VERBS:
            return lemma
    return None


def _normalize_phrase(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9\s\-_/]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"^(a|an|the)\s+", "", text)
    return text


def parse_relation_args(
    question: str,
) -> tuple[str | None, str | None, str | None, str | None]:
    """Extract (subject, spatial_pred, object, interaction_verb).

    Spatial predicate is preferred for SUPPORT/CONFLICT when present.
    Interaction verb is recorded always when found; it drives geometry
    entailment only when spatial_pred is None.
    """
    spatial = parse_spatial_predicate(question)
    verb = parse_interaction_verb(question)
    text = question.strip()
    text = re.sub(r"[?\s]+$", "", text)
    text = re.sub(r"\s+in\s+the\s+video$", "", text, flags=re.I)

    subject = None
    obj = None
    if spatial is not None:
        match = _PRED_SPAN.search(text)
        if match:
            left = text[: match.start()]
            right = text[match.end() :]
            left = re.sub(
                r"^(is|are|does|do|did|was|were)\s+", "", left, flags=re.I
            ).strip()
            left = re.sub(
                rf"\b({_POSTURE_VERBS}|hold|holds|holding|carry|carries|carrying|"
                r"leave|leaves|leaving|grab|grabs|grabbing|watch|watches|watching|"
                r"play|plays|playing|shake|shakes|shaking|touch|touches|touching)\b\s*$",
                "",
                left,
                flags=re.I,
            ).strip()
            # Strip leading space then peel stacked prepositions/articles
            # ("right to an elephant" -> object "elephant").
            right = right.strip()
            for _ in range(3):
                nxt = re.sub(
                    r"^(of|from|to|a|an|the|with)\s+", "", right, flags=re.I
                ).strip()
                if nxt == right:
                    break
                right = nxt
            subject = _normalize_phrase(left) or None
            obj = _normalize_phrase(right) or None

    if subject is None or obj is None:
        verb_alt = verb or "hold|carry|grab|leave|play|shake|touch|watch|drop|release"
        if isinstance(verb_alt, str) and "|" not in verb_alt:
            verb_pat = verb_alt
        else:
            verb_pat = (
                r"hold|carry|grab|leave|play|shake|touch|watch|drop|release|"
                r"sit|stand|run|walk|lie|jump|slouch|lean|move|follow|beat|lick|point"
            )
        m = re.match(
            rf"^(?:does|do|is|are)\s+(.+?)\s+(?:{verb_pat})\w*\s+(?:with\s+)?(.+)$",
            text,
            flags=re.I,
        )
        if m:
            subject = subject or _normalize_phrase(m.group(1)) or None
            obj = obj or _normalize_phrase(m.group(2)) or None

    return subject, spatial, obj, verb


_EXISTENCE_RE = re.compile(
    r"^is\s+there\s+(?:an?\s+|the\s+)?(.+?)\s+in\s+the\s+video",
    re.I,
)


def parse_existence_object(question: str) -> str | None:
    """Return the asked entity for ``Is there a X in the video?`` claims."""
    match = _EXISTENCE_RE.match(question.strip())
    if not match:
        return None
    return _normalize_phrase(match.group(1)) or None


def classify_question_mode(question: str) -> str:
    """Shared question-type gate for NL prefix advice and contrastive decoding.

    Priority: spatial predicate > interaction verb > existence object >
    other. Temporal contrast is not designed yet and stays in ``other``
    (prefix may still emit weak advice; CD must skip).

    Returns:
        One of ``spatial``, ``action``, ``object``, ``other``.
    """
    _subject, spatial, _obj, verb = parse_relation_args(question)
    if spatial is not None:
        return "spatial"
    if verb is not None:
        return "action"
    if parse_existence_object(question) is not None:
        return "object"
    return "other"


def _box_center(box: list[float]) -> tuple[float, float]:
    return 0.5 * (box[0] + box[2]), 0.5 * (box[1] + box[3])


def _box_area(box: list[float]) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def _center_dist(a: list[float], b: list[float]) -> float:
    ca, cb = _box_center(a), _box_center(b)
    return ((ca[0] - cb[0]) ** 2 + (ca[1] - cb[1]) ** 2) ** 0.5


def _box_diag(box: list[float]) -> float:
    return ((box[2] - box[0]) ** 2 + (box[3] - box[1]) ** 2) ** 0.5


def _intersection_area(a: list[float], b: list[float]) -> float:
    x0 = max(a[0], b[0])
    y0 = max(a[1], b[1])
    x1 = min(a[2], b[2])
    y1 = min(a[3], b[3])
    return max(0.0, x1 - x0) * max(0.0, y1 - y0)


def _box_gap(a: list[float], b: list[float]) -> float:
    """Axis-aligned gap between boxes; 0 if they overlap."""
    dx_gap = max(0.0, a[0] - b[2], b[0] - a[2])
    dy_gap = max(0.0, a[1] - b[3], b[1] - a[3])
    if dx_gap == 0.0 and dy_gap == 0.0:
        return 0.0
    return (dx_gap * dx_gap + dy_gap * dy_gap) ** 0.5


def infer_geometry_predicate(
    box_a: list[float],
    box_b: list[float],
    *,
    asked_predicate: str | None = None,
    axis_margin: float = 0.05,
    near_thresh: float = 0.60,
    away_thresh: float = 0.75,
) -> str:
    """Infer where A is relative to B using 2D box heuristics.

    When ``asked_predicate`` is set, prefer the axis that matches the question
    (vertical for above/beneath, horizontal for left/right, depth proxy for
    front/behind, distance for next_to / away_from / toward). Image y grows
    downward, so larger center-y means beneath.

    Vertical "on / above furniture" uses containment and support-surface cues
    before raw center comparison, because large base boxes pull the center up.
    Near/away uses center distance, box gap, and size-relative scale.
    """
    ca = _box_center(box_a)
    cb = _box_center(box_b)
    dx = ca[0] - cb[0]
    dy = ca[1] - cb[1]
    dist = (dx * dx + dy * dy) ** 0.5
    area_a = _box_area(box_a)
    area_b = _box_area(box_b)
    inter = _intersection_area(box_a, box_b)
    gap = _box_gap(box_a, box_b)
    asked = asked_predicate

    def _horizontal() -> str | None:
        if abs(dx) >= axis_margin:
            return "right_of" if dx > 0 else "left_of"
        return None

    def _vertical_above_beneath() -> str | None:
        # On-top / contained-in-base: "cat on sofa", "bag on couch".
        # If A is mostly inside B, treat as above (resting on the base object).
        if area_a > 1e-9 and inter / area_a >= 0.50:
            return "above"
        # Support surface: A sits on / just above B's top with x overlap.
        x_overlap = max(0.0, min(box_a[2], box_b[2]) - max(box_a[0], box_b[0]))
        if x_overlap > 0.0:
            if box_a[3] <= box_b[1] + 0.08 and box_a[1] < box_b[3]:
                return "above"
            if box_b[3] <= box_a[1] + 0.08 and box_b[1] < box_a[3]:
                return "beneath"

        # Clear center separation (only when not heavily nested).
        nested = (
            (area_a > 1e-9 and inter / area_a >= 0.30)
            or (area_b > 1e-9 and inter / area_b >= 0.30)
        )
        if abs(dy) >= axis_margin and not nested:
            return "beneath" if dy > 0 else "above"
        if abs(dy) >= axis_margin and nested:
            # Nested but centers disagree mildly: prefer above for smaller-in-larger.
            if area_a <= area_b:
                return "above"
            return "beneath" if dy > 0 else "above"

        # Top-edge fallback only when boxes barely overlap (avoid sofa-backrest trap).
        if inter <= 1e-9 and abs(box_a[1] - box_b[1]) >= axis_margin:
            return "beneath" if box_a[1] > box_b[1] else "above"
        return None

    def _depth_front_behind() -> str | None:
        # 2D proxy: lower on the image plane ≈ closer / in front.
        if abs(dy) >= axis_margin:
            return "in_front_of" if dy > 0 else "behind"
        if abs(box_a[3] - box_b[3]) >= axis_margin:
            return "in_front_of" if box_a[3] > box_b[3] else "behind"
        return None

    def _distance_near_away() -> str:
        # Size-aware: large furniture makes absolute center distance look "far".
        scale = max(0.20, 0.5 * (_box_diag(box_a) + _box_diag(box_b)))
        rel = dist / scale
        if gap <= 0.05 or dist <= near_thresh or rel <= 1.50:
            return "next_to"
        if gap >= 0.28 and dist >= away_thresh and rel >= 1.80:
            return "away_from"
        # Mid-range indoor pairs: prefer near unless clearly separated.
        if dist < 0.70 or rel < 1.70 or gap < 0.18:
            return "next_to"
        return "away_from"

    if asked in ("above", "beneath"):
        vert = _vertical_above_beneath()
        if vert is not None:
            return vert
        horiz = _horizontal()
        if horiz is not None:
            return horiz
        return _distance_near_away()

    if asked in ("left_of", "right_of"):
        horiz = _horizontal()
        if horiz is not None:
            return horiz
        vert = _vertical_above_beneath()
        if vert is not None:
            return vert
        return _distance_near_away()

    if asked in ("in_front_of", "behind"):
        depth = _depth_front_behind()
        if depth is not None:
            return depth
        horiz = _horizontal()
        if horiz is not None:
            return horiz
        return _distance_near_away()

    if asked in ("next_to", "away_from", "toward"):
        return _distance_near_away()

    # No asked axis: dominant-axis fallback (legacy behavior).
    if abs(dx) >= abs(dy) and abs(dx) >= axis_margin:
        return "right_of" if dx > 0 else "left_of"
    if abs(dy) > abs(dx) and abs(dy) >= axis_margin:
        return "in_front_of" if dy > 0 else "behind"
    if abs(box_a[3] - box_b[3]) >= axis_margin:
        return "in_front_of" if box_a[3] > box_b[3] else "behind"
    if abs(box_a[1] - box_b[1]) >= axis_margin:
        return "beneath" if box_a[1] > box_b[1] else "above"
    return _distance_near_away()


def geometry_supports_spatial(
    asked: str | None,
    inferred: str,
    *,
    same_entity_family: bool = False,
) -> bool | None:
    """Whether inferred geometry agrees with an asked spatial predicate.

    When subject/object are the same entity family (e.g. zebra–zebra), swapping
    which instance is labeled subject flips left/right (and front/behind,
    above/beneath). In that case either direction SUPPORTS the claim.
    """
    if asked is None:
        return None
    if asked == "toward":
        # Toward ≈ not away; near-side geos count as approaching-ish.
        if inferred in _AWAY_GEOS:
            return False
        if inferred in _NEAR_GEOS:
            return True
        return None
    if asked == "away_from":
        if inferred in _AWAY_GEOS:
            return True
        if inferred in _NEAR_GEOS:
            return False
        return None
    if asked == "next_to":
        if inferred in _NEAR_GEOS or inferred == "next_to":
            return True
        if inferred in _AWAY_GEOS:
            return False
        return None
    if inferred == asked:
        return True
    if _OPPOSITE.get(asked) == inferred:
        # Same-type pair: "A left of A" is true for either lateral ordering.
        if same_entity_family and asked in _OPPOSITE:
            return True
        return False
    return None


def geometry_supports_interaction(
    verb: str | None,
    inferred: str,
    *,
    box_a: list[float] | None = None,
    box_b: list[float] | None = None,
    near_thresh: float = 0.60,
) -> tuple[str | None, bool | None]:
    """Map interaction verb + geometry to (need, agrees).

    Returns:
        need in {near, away, None}, agrees True/False/None.
    """
    if verb is None or verb not in _INTERACTION_VERBS:
        return None, None
    need = _INTERACTION_VERBS[verb]
    near = inferred in _NEAR_GEOS or (
        box_a is not None
        and box_b is not None
        and _center_dist(box_a, box_b) <= near_thresh
    )
    away = inferred in _AWAY_GEOS or (
        box_a is not None
        and box_b is not None
        and _center_dist(box_a, box_b) > near_thresh * 1.5
    )
    if need == "near":
        if near:
            return need, True
        if away:
            return need, False
        return need, None
    # need == away
    if away:
        return need, True
    if near:
        return need, False
    return need, None


# Soft bridge so baby/child/adult/person detections can pair across NP wording.
_AGENT_BRIDGE = frozenset(
    expand_with_synonyms(["person", "adult", "child", "baby", "human", "kid"])
)


def _split_alt_phrases(phrase: str) -> list[str]:
    """Expand slash alternatives: \"ball/sports ball\" -> [full, ball, sports ball]."""
    phrase = _normalize_phrase(phrase)
    if not phrase:
        return []
    out = [phrase]
    if "/" in phrase:
        for part in phrase.split("/"):
            part = _normalize_phrase(part)
            if part and part not in out:
                out.append(part)
    return out


def _category_match(
    category: str,
    phrase: str,
    seed_phrases: list[str] | None = None,
) -> float:
    """Match detector category to an argument phrase (no global vocab leak)."""
    if not phrase:
        return 0.0
    cands = _split_alt_phrases(phrase)
    phrase_exp = set()
    for cand in cands:
        phrase_exp.update(expand_with_synonyms([cand]))
        phrase_exp.add(cand)
    # Related vocab seeds only when they share expansion with the argument.
    if seed_phrases:
        for raw in seed_phrases:
            seed = _normalize_phrase(str(raw))
            if not seed:
                continue
            seed_exp = set(expand_with_synonyms([seed])) | {seed}
            if phrase_exp & seed_exp:
                cands.append(seed)
    best = 0.0
    for cand in cands:
        best = max(
            best, synonym_overlap(cand, category, seed_phrases=[cand])
        )
    cat_norm = _normalize_phrase(category)
    # Agent bridge: \"baby\" question arg may be detected as child/person.
    if best <= 0.0 and cat_norm in _AGENT_BRIDGE and phrase_exp & _AGENT_BRIDGE:
        best = 0.8
    return best


def _candidate_nodes_from_tracks(
    tracks: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    nodes = []
    for track in tracks:
        boxes = track.get("boxes") or []
        if not boxes:
            continue
        mid = boxes[len(boxes) // 2]
        nodes.append(
            {
                "source": "T",
                "track_id": track.get("track_id"),
                "det_id": mid.get("det_id"),
                "category": track.get("category"),
                "bbox_xyxy": [float(x) for x in mid["bbox_xyxy"]],
                "score": float(track.get("score", mid.get("score", 0.0))),
                "timestamp_sec": float(
                    mid.get("timestamp_sec", track.get("t_start_sec", 0.0))
                ),
            }
        )
    return nodes


def _candidate_nodes_from_dets(
    detections: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    nodes = []
    for det in detections:
        nodes.append(
            {
                "source": "O",
                "track_id": None,
                "det_id": det.get("det_id"),
                "category": det.get("category"),
                "bbox_xyxy": [float(x) for x in det["bbox_xyxy"]],
                "score": float(det.get("score", 0.0)),
                "timestamp_sec": float(det.get("timestamp_sec", 0.0)),
            }
        )
    return nodes


def _iou(a: list[float], b: list[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    union = _box_area(a) + _box_area(b) - inter
    return inter / union if union > 0 else 0.0


def _pick_best_pair(
    nodes: list[dict[str, Any]],
    subject: str,
    obj: str,
    seed_phrases: list[str] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]] | None:
    """Pick highest-scoring subject/object nodes by category match only."""
    subj_exp = set()
    for p in _split_alt_phrases(subject):
        subj_exp.update(expand_with_synonyms([p]))
    obj_exp = set()
    for p in _split_alt_phrases(obj):
        obj_exp.update(expand_with_synonyms([p]))
    same_family = bool(subj_exp & obj_exp)

    scored_s = []
    scored_o = []
    for node in nodes:
        cat = str(node.get("category", ""))
        ms = _category_match(cat, subject, seed_phrases)
        mo = _category_match(cat, obj, seed_phrases)
        if ms > 0:
            scored_s.append((ms + 0.5 * float(node["score"]), node))
        if mo > 0:
            scored_o.append((mo + 0.5 * float(node["score"]), node))

    scored_s.sort(key=lambda x: x[0], reverse=True)
    scored_o.sort(key=lambda x: x[0], reverse=True)
    if not scored_s or not scored_o:
        return None

    best = None
    best_score = -1.0
    for s_score, s_node in scored_s[:8]:
        for o_score, o_node in scored_o[:8]:
            if s_node is o_node:
                continue
            if s_node.get("det_id") and s_node.get("det_id") == o_node.get("det_id"):
                continue
            if s_node.get("track_id") and s_node.get("track_id") == o_node.get("track_id"):
                continue
            if same_family:
                if _iou(s_node["bbox_xyxy"], o_node["bbox_xyxy"]) > 0.7:
                    continue
            pair_score = s_score + o_score
            if pair_score > best_score:
                best_score = pair_score
                best = (s_node, o_node)
    return best


def build_relation_evidence(
    bank: dict[str, Any],
    question: str,
    *,
    prefer_tracks: bool = True,
    max_relations: int = 2,
) -> list[dict[str, Any]]:
    """Create R items for one question from O/T already in the bank."""
    subject, spatial, obj, verb = parse_relation_args(question)
    if subject is None or obj is None:
        return []

    nodes: list[dict[str, Any]] = []
    if prefer_tracks:
        nodes.extend(_candidate_nodes_from_tracks(bank.get("T") or []))
    if len(nodes) < 2:
        nodes.extend(_candidate_nodes_from_dets(bank.get("O") or []))
    # Always merge O as backup for person-object when tracks are sparse/wrong.
    if prefer_tracks:
        seen = {(n.get("track_id"), n.get("det_id"), n.get("category")) for n in nodes}
        for node in _candidate_nodes_from_dets(bank.get("O") or []):
            key = (node.get("track_id"), node.get("det_id"), node.get("category"))
            if key not in seen:
                nodes.append(node)
    if len(nodes) < 2:
        return []

    vocab = bank.get("vocab") or {}
    seeds = [str(s) for s in (vocab.get("seed_phrases") or [])]
    pair = _pick_best_pair(nodes, subject, obj, seed_phrases=seeds)
    if pair is None:
        return []
    node_a, node_b = pair
    inferred = infer_geometry_predicate(
        node_a["bbox_xyxy"],
        node_b["bbox_xyxy"],
        asked_predicate=spatial,
    )

    subj_exp: set[str] = set()
    for p in _split_alt_phrases(subject):
        subj_exp.update(expand_with_synonyms([p]))
        subj_exp.add(p)
    obj_exp: set[str] = set()
    for p in _split_alt_phrases(obj):
        obj_exp.update(expand_with_synonyms([p]))
        obj_exp.add(p)
    same_family = bool(subj_exp & obj_exp)

    # Priority: spatial predicate > interaction verb alone.
    need = None
    if spatial is not None:
        agrees = geometry_supports_spatial(
            spatial, inferred, same_entity_family=same_family
        )
        mode = "spatial"
    else:
        need, agrees = geometry_supports_interaction(
            verb,
            inferred,
            box_a=node_a["bbox_xyxy"],
            box_b=node_b["bbox_xyxy"],
        )
        mode = "interaction" if verb else "geometry_only"

    score = 0.5 * (float(node_a["score"]) + float(node_b["score"]))
    if agrees is True:
        score += 0.4
    elif agrees is False:
        score += 0.2

    rel = {
        "rel_id": "r0001",
        "subject": subject,
        "object": obj,
        "subject_category": node_a["category"],
        "object_category": node_b["category"],
        "asked_predicate": spatial,
        "interaction_verb": verb,
        "verb_need": need,
        "relation_mode": mode,
        "inferred_predicate": inferred,
        "agrees_with_question": agrees,
        "score": float(min(score, 1.0)),
        "timestamp_sec": float(
            0.5 * (node_a["timestamp_sec"] + node_b["timestamp_sec"])
        ),
        "subject_bbox_xyxy": node_a["bbox_xyxy"],
        "object_bbox_xyxy": node_b["bbox_xyxy"],
        "subject_ref": node_a.get("track_id") or node_a.get("det_id"),
        "object_ref": node_b.get("track_id") or node_b.get("det_id"),
        "method": "box_geometry_v1",
    }
    return [rel][:max_relations]


def attach_relations(bank: dict[str, Any], question: str) -> dict[str, Any]:
    """Write R into bank in-place and return bank."""
    relations = build_relation_evidence(bank, question)
    bank["R"] = relations
    experts = bank.setdefault("experts", {})
    experts["relation"] = "box_geometry_v1"
    notes = str(bank.get("notes", ""))
    bank["notes"] = notes + f"; relations={len(relations)}"
    return bank
