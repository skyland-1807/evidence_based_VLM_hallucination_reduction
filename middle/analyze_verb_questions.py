# Summary: Inventory verb questions in the 200q evidence-prefix eval.
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(r"E:/Essay")
records = json.loads(
    (ROOT / "temp/evidence_prefix_eval_200q/results.json").read_text(encoding="utf-8")
)["records"]
items = json.loads(
    (
        ROOT / "dataset/VideoHallucer/object_relation/object_relation.json"
    ).read_text(encoding="utf-8")
)

# Main lexical verb after Does/Do/Is...; capture progressive/base forms.
VERB_RE = re.compile(
    r"^(?:does|do|did|is|are)\s+(?:(?:a|an|the)\s+)?(?:[\w/\-]+(?:\s+[\w/\-]+){0,4}?)\s+"
    r"(?P<verb>carry|carries|carrying|hold|holds|holding|grab|grabs|grabbing|"
    r"leave|leaves|leaving|drop|drops|dropping|shake|shakes|shaking|"
    r"watch|watches|watching|look|looks|looking|play|plays|playing|"
    r"sit|sits|sitting|stand|stands|standing|run|runs|running|"
    r"walk|walks|walking|lie|lies|lying|jump|jumps|jumping|"
    r"lean|leans|leaning|slouch|slouches|slouching|follow|follows|following|"
    r"ignore|ignores|ignoring|move|moves|moving|hug|hugs|hugging|"
    r"touch|touches|touching|kick|kicks|kicking|throw|throws|throwing|"
    r"push|pushes|pushing|pull|pulls|pulling|ride|rides|riding|"
    r"eat|eats|eating|drink|drinks|drinking|wear|wears|wearing|"
    r"chase|chases|chasing|hit|hits|hitting|pet|pets|petting|"
    r"feed|feeds|feeding|kiss|kisses|kissing|wave|waves|waving|"
    r"point|points|pointing|open|opens|opening|close|closes|closing|"
    r"pick|picks|picking|put|puts|putting|take|takes|taking|"
    r"give|gives|giving|catch|catches|catching|"
    r"[\w]+)\b",
    re.I,
)

# Broader: any Does-question, extract token after NP-ish span.
DOES_RE = re.compile(
    r"^(?:does|do)\s+(.+?)\s+"
    r"(?P<verb>[a-z]+)(?:\s|$)",
    re.I,
)


def normalize_verb(v: str) -> str:
    v = v.lower()
    mapping = {
        "carries": "carry",
        "carrying": "carry",
        "holds": "hold",
        "holding": "hold",
        "grabs": "grab",
        "grabbing": "grab",
        "leaves": "leave",
        "leaving": "leave",
        "drops": "drop",
        "dropping": "drop",
        "shakes": "shake",
        "shaking": "shake",
        "watches": "watch",
        "watching": "watch",
        "looks": "look",
        "looking": "look",
        "plays": "play",
        "playing": "play",
        "sits": "sit",
        "sitting": "sit",
        "stands": "stand",
        "standing": "stand",
        "runs": "run",
        "running": "run",
        "walks": "walk",
        "walking": "walk",
        "lies": "lie",
        "lying": "lie",
        "jumps": "jump",
        "jumping": "jump",
        "leans": "lean",
        "leaning": "lean",
        "slouches": "slouch",
        "slouching": "slouch",
        "follows": "follow",
        "following": "follow",
        "ignores": "ignore",
        "ignoring": "ignore",
        "moves": "move",
        "moving": "move",
    }
    return mapping.get(v, v)


def extract_verb(question: str) -> str | None:
    q = question.strip()
    # Prefer Does/Do questions as verb-centric.
    m = re.match(
        r"^(?:does|do)\s+(?:an?\s+|the\s+)?(.+)$", q, flags=re.I
    )
    if not m:
        return None
    rest = m.group(1)
    # Remove trailing "in the video?"
    rest = re.sub(r"\s+in\s+the\s+video\??$", "", rest, flags=re.I)
    # Known multiword / particle verbs later; first find first content verb-like token
    # after subject NP: take tokens, skip until verb candidate from list or first verbish.
    tokens = rest.split()
    # subject can be multiword; find first token in VERB_LEX or after 1-4 tokens
    VERB_LEX = {
        "carry",
        "carries",
        "carrying",
        "hold",
        "holds",
        "holding",
        "grab",
        "grabs",
        "grabbing",
        "leave",
        "leaves",
        "leaving",
        "drop",
        "drops",
        "shake",
        "shakes",
        "shaking",
        "watch",
        "watches",
        "watching",
        "look",
        "looks",
        "looking",
        "play",
        "plays",
        "playing",
        "sit",
        "sits",
        "sitting",
        "stand",
        "stands",
        "standing",
        "run",
        "runs",
        "running",
        "walk",
        "walks",
        "walking",
        "lie",
        "lies",
        "lying",
        "jump",
        "jumps",
        "jumping",
        "lean",
        "leans",
        "leaning",
        "slouch",
        "slouches",
        "slouching",
        "follow",
        "follows",
        "following",
        "ignore",
        "ignores",
        "ignoring",
        "move",
        "moves",
        "moving",
        "hug",
        "touch",
        "kick",
        "throw",
        "push",
        "pull",
        "ride",
        "chase",
        "hit",
        "pet",
        "feed",
        "kiss",
        "wave",
        "point",
        "pick",
        "put",
        "take",
        "give",
        "catch",
    }
    for i, tok in enumerate(tokens):
        clean = re.sub(r"[^a-z]", "", tok.lower())
        if clean in VERB_LEX:
            return normalize_verb(clean)
    # fallback: second token often verb if subject is one word
    if len(tokens) >= 2:
        return normalize_verb(re.sub(r"[^a-z]", "", tokens[1].lower()))
    return None


# Spatial cue in question (separate from pure interaction)
SPATIAL_RE = re.compile(
    r"\b(left|right|front|behind|back|above|beneath|under|next|near|away|toward|towards)\b",
    re.I,
)

verb_rows = []
for r in records:
    q = r["question"]
    # Verb questions: start with Does/Do (Is-there / Is-a usually existence/spatial)
    if not re.match(r"^(?:does|do)\b", q, flags=re.I):
        continue
    verb = extract_verb(q)
    dtype = items[r["item_index"]].get("type", "unknown")
    spatial = bool(SPATIAL_RE.search(q))
    verb_rows.append(
        {
            **r,
            "verb": verb or "UNKNOWN",
            "dtype": dtype,
            "has_spatial_cue": spatial,
        }
    )

print(f"Does/Do questions: {len(verb_rows)} / {len(records)}")
print(f"unique verbs: {len(set(r['verb'] for r in verb_rows))}")

print("\n=== verb frequency (all Does/Do) ===")
for verb, n in Counter(r["verb"] for r in verb_rows).most_common():
    subset = [r for r in verb_rows if r["verb"] == verb]
    ok = sum(1 for r in subset if r.get("correct"))
    spa = sum(1 for r in subset if r["has_spatial_cue"])
    print(
        f"  {verb:12s} n={n:2d} acc={ok}/{n}={ok/n:.2f} "
        f"spatial_cue={spa} non_spatial={n-spa}"
    )

print("\n=== by type among Does/Do ===")
for t, n in Counter(r["dtype"] for r in verb_rows).most_common():
    ok = sum(1 for r in verb_rows if r["dtype"] == t and r.get("correct"))
    print(f"  {t}: {ok}/{n}={ok/n:.2f}")

print("\n=== wrong Does/Do by verb ===")
wrongs = [r for r in verb_rows if not r.get("correct")]
for verb, n in Counter(r["verb"] for r in wrongs).most_common():
    print(f"  {verb}: {n}")
    for r in wrongs:
        if r["verb"] != verb:
            continue
        spa = "SPA" if r["has_spatial_cue"] else "INT"
        print(
            f"    item{r['item_index']:03d} {r['branch'][:5]} {spa} "
            f"pred={r['llm_answer']} gold={r['correct_answer']} | {r['question']}"
        )

# Propose families for entailment table
print("\n=== suggested verb families for geometry bridge ===")
families = {
    "contact_hold": {"carry", "hold", "grab", "hug", "touch", "pet", "kiss"},
    "contact_hit": {"hit", "kick", "catch", "throw", "push", "pull"},
    "proximity_play": {"play"},
    "attention": {"watch", "look", "ignore"},
    "motion_path": {"walk", "run", "jump", "move", "follow", "chase"},
    "posture_spatial": {"sit", "stand", "lie", "lean", "slouch"},
    "separation": {"leave", "drop"},
}
seen = set(r["verb"] for r in verb_rows)
for fam, members in families.items():
    hit = sorted(seen & members)
    if hit:
        print(f"  {fam}: {hit}")
unmapped = sorted(seen - set().union(*families.values()) - {"UNKNOWN"})
print(f"  unmapped_in_sample: {unmapped}")

# Save compact inventory
out = {
    "n_does_questions": len(verb_rows),
    "verb_counts": Counter(r["verb"] for r in verb_rows),
    "wrong_by_verb": Counter(r["verb"] for r in wrongs),
    "rows": [
        {
            "item_index": r["item_index"],
            "branch": r["branch"],
            "verb": r["verb"],
            "has_spatial_cue": r["has_spatial_cue"],
            "dtype": r["dtype"],
            "correct": r["correct"],
            "pred": r["llm_answer"],
            "gold": r["correct_answer"],
            "question": r["question"],
        }
        for r in verb_rows
    ],
}
# Counter not json serializable
out["verb_counts"] = dict(out["verb_counts"])
out["wrong_by_verb"] = dict(out["wrong_by_verb"])
(ROOT / "temp/verb_question_inventory.json").write_text(
    json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
)
print("\nwrote temp/verb_question_inventory.json")
