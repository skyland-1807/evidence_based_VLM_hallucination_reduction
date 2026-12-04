# Summary: Build YOLO-World class lists via NP extraction and synonym expansion.

"""Question-conditioned open-vocabulary classes for object detection.

Primary path: DeepSeek extracts visual noun phrases from the question.
Fallback path: local article/noun heuristics when the API is unavailable.
Both paths expand phrases with a hand-maintained synonym table so near-
paraphrases (baby/infant, couch/sofa) stay detectable.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Iterable

from common.paths import project_root


API_KEY_PATH = project_root() / "API_KEY" / "key.txt"
DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEEPSEEK_MODEL = "deepseek-chat"

# Each frozenset is one synonym family. Matching any member expands to all.
SYNONYM_SETS: tuple[frozenset[str], ...] = (
    frozenset(
        {
            "person",
            "man",
            "woman",
            "human",
            "people",
            "someone",
            "somebody",
            "adult",
            "grown-up",
        }
    ),
    frozenset({"baby", "infant", "toddler", "newborn"}),
    frozenset({"child", "kid", "boy", "girl", "children"}),
    frozenset({"doll", "toy doll", "figurine"}),
    frozenset({"toy", "plaything"}),
    frozenset({"couch", "sofa", "settee"}),
    frozenset({"chair", "seat", "armchair"}),
    frozenset({"table", "desk"}),
    frozenset({"bed", "mattress"}),
    frozenset({"tv", "television", "monitor", "screen"}),
    frozenset({"phone", "cellphone", "mobile phone", "smartphone", "mobile"}),
    frozenset({"laptop", "notebook computer", "computer"}),
    frozenset({"car", "automobile", "vehicle"}),
    frozenset({"bike", "bicycle", "cycle"}),
    frozenset({"motorcycle", "motorbike", "scooter"}),
    frozenset({"bus", "coach"}),
    frozenset({"truck", "lorry", "van"}),
    frozenset({"boat", "ship", "vessel"}),
    frozenset({"dog", "puppy", "canine"}),
    frozenset({"cat", "kitten", "feline"}),
    frozenset({"bird", "avian"}),
    frozenset({"ball", "soccer ball", "football", "basketball", "sports ball"}),
    frozenset({"bat", "baseball bat", "cricket bat"}),
    frozenset({"guitar", "electric guitar", "acoustic guitar"}),
    frozenset({"hamster", "rat", "mouse", "rodent"}),
    frozenset({"bottle", "water bottle", "flask"}),
    frozenset({"cup", "mug", "glass"}),
    frozenset({"bowl", "dish"}),
    frozenset({"book", "notebook", "magazine"}),
    frozenset({"bag", "backpack", "handbag", "purse", "suitcase"}),
    frozenset({"umbrella", "parasol"}),
    frozenset({"hat", "cap", "helmet"}),
    frozenset({"shoe", "shoes", "boot", "boots", "sneaker", "sneakers"}),
    frozenset({"food", "meal", "snack"}),
    frozenset({"apple", "banana", "orange", "fruit"}),
    frozenset({"cake", "pastry", "dessert"}),
    frozenset({"pizza", "sandwich", "burger", "hamburger"}),
    frozenset({"knife", "fork", "spoon", "utensil"}),
    frozenset({"tree", "plant", "flower"}),
    frozenset({"water", "river", "lake", "ocean", "sea", "pool"}),
    frozenset({"road", "street", "highway", "path"}),
    frozenset({"building", "house", "home", "apartment"}),
    frozenset({"door", "gate", "entrance"}),
    frozenset({"window", "windows"}),
    frozenset({"baby seat", "car seat", "child seat", "infant seat"}),
)

_STOPWORDS = frozenset(
    {
        "is",
        "are",
        "was",
        "were",
        "the",
        "a",
        "an",
        "any",
        "in",
        "on",
        "of",
        "to",
        "and",
        "or",
        "there",
        "this",
        "that",
        "these",
        "those",
        "video",
        "clip",
        "scene",
        "image",
        "picture",
        "what",
        "who",
        "where",
        "when",
        "how",
        "which",
        "does",
        "do",
        "did",
        "with",
        "from",
        "into",
        "for",
        "at",
        "by",
        "about",
        "above",
        "below",
        "over",
        "under",
        "between",
        "can",
        "could",
        "would",
        "should",
        "will",
        "being",
        "been",
        "be",
        "have",
        "has",
        "had",
        "not",
        "no",
        "yes",
        "only",
        "also",
        "just",
        "please",
        "show",
        "seen",
        "visible",
        "appearing",
        "appear",
        "appears",
    }
)

_EXTRACT_SYSTEM = (
    "You extract concrete visual object categories for an open-vocabulary "
    "object detector that will run on a video frame. "
    "Return only objects or entities that could appear as bounding boxes. "
    "Do not return abstract nouns, verbs, attributes, or scene labels."
)

_EXTRACT_USER = (
    "Question: {question}\n\n"
    "List noun phrases naming visual objects the detector should look for. "
    "Include multi-word phrases when needed (e.g. \"baby seat\"). "
    "Also include short synonyms that a detector vocabulary might use. "
    "Reply with a JSON array of lowercase English strings only. "
    "Example: [\"baby\", \"infant\", \"child\"]"
)


def load_api_key(path: Path = API_KEY_PATH) -> str:
    """Read the DeepSeek key from the local text file."""
    if not path.is_file():
        raise FileNotFoundError(f"API key file not found: {path}")
    key = path.read_text(encoding="utf-8").strip()
    if not key:
        raise ValueError(f"API key file is empty: {path}")
    return key


def _normalize_phrase(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9\s\-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"^(a|an|the)\s+", "", text)
    return text


def _dedupe(phrases: Iterable[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for raw in phrases:
        phrase = _normalize_phrase(str(raw))
        if not phrase or phrase in _STOPWORDS:
            continue
        if phrase in seen:
            continue
        seen.add(phrase)
        out.append(phrase)
    return out


def expand_with_synonyms(phrases: Iterable[str]) -> list[str]:
    """Add synonym-family members and single-token heads of multi-word phrases."""
    seeds = _dedupe(phrases)
    expanded: list[str] = []
    seen: set[str] = set()

    def _add(term: str) -> None:
        term = _normalize_phrase(term)
        if not term or term in seen or term in _STOPWORDS:
            return
        seen.add(term)
        expanded.append(term)

    for phrase in seeds:
        _add(phrase)
        parts = phrase.split()
        if len(parts) > 1:
            for part in parts:
                if part not in _STOPWORDS and len(part) > 2:
                    _add(part)

    # Second pass: close under synonym sets (may unlock more families).
    changed = True
    while changed:
        changed = False
        current = list(seen)
        for term in current:
            for family in SYNONYM_SETS:
                if term in family:
                    for member in family:
                        before = len(seen)
                        _add(member)
                        if len(seen) > before:
                            changed = True
    return expanded


def synonym_overlap(
    question: str,
    label: str,
    *,
    seed_phrases: Iterable[str] | None = None,
    exact_weight: float = 1.0,
    synonym_weight: float = 0.75,
) -> float:
    """Score label–question match via exact tokens then synonym-family closure.

    Reuses SYNONYM_SETS through expand_with_synonyms. Question-side bags also
    include optional detector seed_phrases so DeepSeek NPs (e.g. baby + child)
    can bridge families that the hand table keeps separate.

    Args:
        question: Natural-language question.
        label: Detector category or action name.
        seed_phrases: Optional NP seeds from vocab extraction.
        exact_weight: Weight when any content token matches exactly.
        synonym_weight: Weight when only synonym-family closures intersect.

    Returns:
        exact_weight, synonym_weight, or 0.0.
    """
    label_norm = _normalize_phrase(label)
    if not label_norm:
        return 0.0

    q_tokens = {
        tok
        for tok in re.findall(r"[a-z0-9]+", question.lower())
        if tok not in _STOPWORDS and len(tok) > 1
    }
    label_tokens = {
        tok
        for tok in re.findall(r"[a-z0-9]+", label_norm)
        if tok not in _STOPWORDS and len(tok) > 1
    }
    if label_norm in {_normalize_phrase(p) for p in (seed_phrases or [])}:
        return float(exact_weight)
    if q_tokens and label_tokens and (q_tokens & label_tokens):
        return float(exact_weight)
    # Whole multi-word label mentioned in the question string.
    if label_norm in _normalize_phrase(question):
        return float(exact_weight)

    q_side = list(q_tokens)
    if seed_phrases:
        q_side.extend(str(p) for p in seed_phrases)
    q_exp = set(expand_with_synonyms(q_side))
    c_exp = set(expand_with_synonyms([label_norm, *label_tokens]))
    if q_exp & c_exp:
        return float(synonym_weight)
    return 0.0


def extract_noun_phrases_local(question: str) -> list[str]:
    """Heuristic NP extraction for yes/no video questions without an LLM.

    Covers patterns such as \"Is there a baby seat in the video?\".
    """
    text = question.lower().strip()
    text = re.sub(r"[^\w\s\-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    phrases: list[str] = []
    # Article + up to 4 content tokens before a preposition / sentence end.
    pattern = re.compile(
        r"\b(?:a|an|the|any|some)\s+"
        r"((?:[a-z0-9]+(?:\s+[a-z0-9]+){0,3}))"
        r"(?=\s+(?:in|on|of|from|with|at|near|inside|outside|behind|under|over|during|while|and|or|to|for|by)\b|[?.!]|$)"
    )
    for match in pattern.finditer(text):
        candidate = match.group(1).strip()
        tokens = [tok for tok in candidate.split() if tok not in _STOPWORDS]
        if tokens:
            phrases.append(" ".join(tokens))

    # Fallback: content tokens that are not stopwords.
    if not phrases:
        tokens = [
            tok
            for tok in re.findall(r"[a-z0-9]+", text)
            if tok not in _STOPWORDS and len(tok) > 2
        ]
        phrases.extend(tokens)

    return _dedupe(phrases)


def _parse_phrase_list(text: str) -> list[str]:
    cleaned = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", cleaned, flags=re.S)
    if fence:
        cleaned = fence.group(1).strip()
    match = re.search(r"\[.*\]", cleaned, flags=re.S)
    if match:
        cleaned = match.group(0)
    try:
        value = json.loads(cleaned)
    except json.JSONDecodeError:
        value = json.loads(cleaned.replace("'", '"'))
    if not isinstance(value, list):
        raise ValueError(f"expected a JSON list, got: {text!r}")
    return _dedupe(value)


def extract_noun_phrases_deepseek(
    question: str,
    *,
    api_key_path: Path = API_KEY_PATH,
    model: str = DEEPSEEK_MODEL,
) -> list[str]:
    """Ask DeepSeek for visual noun phrases present in the question."""
    from openai import OpenAI

    client = OpenAI(api_key=load_api_key(api_key_path), base_url=DEEPSEEK_BASE_URL)
    response = client.chat.completions.create(
        model=model,
        temperature=0.0,
        messages=[
            {"role": "system", "content": _EXTRACT_SYSTEM},
            {
                "role": "user",
                "content": _EXTRACT_USER.format(question=question.strip()),
            },
        ],
    )
    content = response.choices[0].message.content or ""
    phrases = _parse_phrase_list(content)
    if not phrases:
        raise ValueError(f"DeepSeek returned no noun phrases for: {question!r}")
    return phrases


@lru_cache(maxsize=256)
def _cached_deepseek_phrases(question: str) -> tuple[str, ...]:
    return tuple(extract_noun_phrases_deepseek(question))


def classes_from_question(
    question: str,
    *,
    use_llm: bool = True,
    api_key_path: Path = API_KEY_PATH,
) -> list[str]:
    """Build the YOLO-World class list for one question.

    Args:
        question: Natural-language video question.
        use_llm: If True, try DeepSeek NP extraction first.
        api_key_path: Path to the DeepSeek key file.

    Returns:
        Deduplicated class names after synonym expansion.

    Notes:
        Falls back to local NP heuristics if the LLM path fails or is disabled.
        Always keeps at least \"person\" so set_classes is never empty.
    """
    phrases: list[str] = []
    source = "local"
    if use_llm:
        try:
            # Refresh cache key path by calling uncached helper when path differs.
            if Path(api_key_path) == API_KEY_PATH:
                phrases = list(_cached_deepseek_phrases(question.strip()))
            else:
                phrases = extract_noun_phrases_deepseek(
                    question, api_key_path=Path(api_key_path)
                )
            source = "deepseek"
        except Exception as exc:  # noqa: BLE001 - intentional soft fallback
            print(f"[vocab] DeepSeek NP extraction failed ({exc}); using local heuristics")
            phrases = extract_noun_phrases_local(question)
            source = "local_fallback"
    else:
        phrases = extract_noun_phrases_local(question)

    # Method 1: always inject parsed subject/object args into the open vocab.
    forced = _forced_argument_phrases(question)
    if forced:
        phrases = list(phrases) + forced
        source = f"{source}+forced_args"

    classes = expand_with_synonyms(phrases)
    if not classes:
        classes = ["person"]
    # Attach source marker for callers that log notes; strip before set_classes.
    classes_from_question.last_source = source  # type: ignore[attr-defined]
    classes_from_question.last_phrases = list(phrases)  # type: ignore[attr-defined]
    classes_from_question.last_forced = list(forced)  # type: ignore[attr-defined]
    return classes


def _forced_argument_phrases(question: str) -> list[str]:
    """Force subject/object NPs from the question into detector classes.

    Ensures objects like \"bat\" / \"ball\" are in YOLO-World set_classes even
    when DeepSeek NP extraction omits them.
    """
    # Lazy import avoids circular dependency at module load time.
    from evidence_pipeline.relation_evidence import (
        _split_alt_phrases,
        parse_relation_args,
    )

    subject, _spatial, obj, _verb = parse_relation_args(question)
    forced: list[str] = []
    for arg in (subject, obj):
        if not arg:
            continue
        forced.extend(_split_alt_phrases(arg))
    return _dedupe(forced)


classes_from_question.last_source = "unset"  # type: ignore[attr-defined]
classes_from_question.last_phrases = []  # type: ignore[attr-defined]
classes_from_question.last_forced = []  # type: ignore[attr-defined]
