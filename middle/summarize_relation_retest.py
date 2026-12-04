# Summary: Print fixed vs still-wrong rows from relation retest.
import json
from pathlib import Path

d = json.loads(
    Path(r"E:/Essay/temp/evidence_prefix_relation_retest/relation_retest_results.json")
    .read_text(encoding="utf-8")
)
rows = d["rows"]
print("summary", d["summary"])
fixed = [r for r in rows if r["new_correct"]]
still = [r for r in rows if not r["new_correct"]]
print("\nFIXED", len(fixed))
for r in fixed:
    q = r["question"][:80]
    print(
        f"  item{r['item_index']:03d} {r['branch'][:5]} "
        f"{r['old_pred']}->{r['new_pred']} R={r['num_R']} | {q}"
    )
    if r["R"]:
        print(
            "   ",
            r["R"][0].get("inferred_predicate"),
            "agrees",
            r["R"][0].get("agrees_with_question"),
        )
print("\nSTILL WRONG", len(still))
for r in still:
    q = r["question"][:80]
    print(
        f"  item{r['item_index']:03d} {r['branch'][:5]} "
        f"pred={r['new_pred']} gold={r['gold']} R={r['num_R']} | {q}"
    )
    if r["R"]:
        print(
            "   ",
            r["R"][0].get("inferred_predicate"),
            "asked",
            r["R"][0].get("asked_predicate"),
            "agrees",
            r["R"][0].get("agrees_with_question"),
        )
print(
    "\nR coverage: with_R",
    sum(1 for r in rows if r["num_R"] > 0),
    "no_R",
    sum(1 for r in rows if r["num_R"] == 0),
)
