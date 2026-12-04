# Summary: Analyze wrong answers from evidence-prefix 200q eval.
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(r"E:/Essay")
data = json.loads(
    (ROOT / "temp/evidence_prefix_eval_200q/results.json").read_text(encoding="utf-8")
)
items = json.loads(
    (
        ROOT / "dataset/VideoHallucer/object_relation/object_relation.json"
    ).read_text(encoding="utf-8")
)
records = data["records"]
wrong = [r for r in records if not r.get("correct")]
print("wrong", len(wrong), "/", len(records))

for r in wrong:
    r["dtype"] = items[r["item_index"]].get("type", "unknown")

print("\n=== by dataset type ===")
for key, value in Counter(r["dtype"] for r in wrong).most_common():
    total_type = sum(
        1 for r in records if items[r["item_index"]].get("type") == key
    )
    print(f"  {key}: wrong={value} / typed_q={total_type} rate={value / total_type:.3f}")

print("\n=== by branch ===")
for key, value in Counter(r["branch"] for r in wrong).most_common():
    print(f"  {key}: {value}")

print("\n=== pred/gold pattern ===")
for key, value in Counter(
    (r["llm_answer"], r["correct_answer"]) for r in wrong
).most_common():
    print(f"  pred={key[0]} gold={key[1]}: {value}")


def q_kind(question: str) -> str:
    text = question.lower()
    if text.startswith("is there"):
        return "existence_is_there"
    if text.startswith("is a ") or text.startswith("is an "):
        return "comparative_is_a"
    if text.startswith("does "):
        return "relation_does"
    return "other"


print("\n=== by question form ===")
for key, value in Counter(q_kind(r["question"]) for r in wrong).most_common():
    total = sum(1 for r in records if q_kind(r["question"]) == key)
    print(f"  {key}: wrong={value} / n={total} rate={value / total:.3f}")

print("\n=== vs baseline on wrong ===")
print(
    "  also wrong in baseline:",
    sum(1 for r in wrong if r.get("baseline_correct") is False),
)
print(
    "  baseline was correct (we broke):",
    sum(1 for r in wrong if r.get("baseline_correct") is True),
)

print("\n=== evidence on wrong ===")
empty = sum(
    1
    for r in wrong
    if r["num_selected_O"] + r["num_selected_T"] + r["num_selected_A"] == 0
)
print("  empty selected evidence:", empty)
print(
    "  mean selected O/T:",
    round(sum(r["num_selected_O"] for r in wrong) / len(wrong), 2),
    round(sum(r["num_selected_T"] for r in wrong) / len(wrong), 2),
)

pairs: dict[int, dict] = defaultdict(dict)
for r in records:
    pairs[r["item_index"]][r["branch"]] = r
fail_modes: Counter[str] = Counter()
for branches in pairs.values():
    if "basic" not in branches or "hallucination" not in branches:
        continue
    basic_ok = bool(branches["basic"].get("correct"))
    hall_ok = bool(branches["hallucination"].get("correct"))
    if basic_ok and hall_ok:
        fail_modes["both_ok"] += 1
    elif basic_ok and not hall_ok:
        fail_modes["only_hall_wrong"] += 1
    elif (not basic_ok) and hall_ok:
        fail_modes["only_basic_wrong"] += 1
    else:
        fail_modes["both_wrong"] += 1
print("\n=== pair failure mode ===")
for key, value in fail_modes.most_common():
    print(f"  {key}: {value}")

hall_wrong = [r for r in wrong if r["branch"] == "hallucination"]
print("\n=== hall wrong detail ===")
print(
    "  pred yes (false alarm):",
    sum(1 for r in hall_wrong if r["llm_answer"] == "yes"),
)
print(
    "  pred no (miss):",
    sum(1 for r in hall_wrong if r["llm_answer"] == "no"),
)

basic_wrong = [r for r in wrong if r["branch"] == "basic"]
print("\n=== basic wrong detail ===")
print(
    "  pred no (miss):",
    sum(1 for r in basic_wrong if r["llm_answer"] == "no"),
)
print(
    "  pred yes (should be no? rare):",
    sum(1 for r in basic_wrong if r["llm_answer"] == "yes"),
)

print("\n=== wrong list by type ===")
by_type: dict[str, list] = defaultdict(list)
for r in wrong:
    by_type[r["dtype"]].append(r)
for dtype, rows in sorted(by_type.items(), key=lambda x: -len(x[1])):
    print(f"\n[{dtype}] n={len(rows)}")
    for r in rows:
        mark = "BREAK" if r.get("baseline_correct") else "BOTH_WRONG"
        q = r["question"][:100]
        print(
            f"  item{r['item_index']:03d} {r['branch'][:5]} "
            f"pred={r['llm_answer']} gold={r['correct_answer']} "
            f"O={r['num_selected_O']} {mark} | {q}"
        )
