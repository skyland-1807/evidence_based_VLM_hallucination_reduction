# Summary: Compare nopair verb retest to topk10 and verb_v2.
import json
from pathlib import Path

new = json.loads(
    Path(
        r"E:/Essay/temp/evidence_prefix_relation_retest_verb_nopair/relation_retest_results.json"
    ).read_text(encoding="utf-8")
)
topk10 = json.loads(
    Path(
        r"E:/Essay/temp/evidence_prefix_relation_retest_topk10/relation_retest_results.json"
    ).read_text(encoding="utf-8")
)
v2 = json.loads(
    Path(
        r"E:/Essay/temp/evidence_prefix_relation_retest_verb_v2/relation_retest_results.json"
    ).read_text(encoding="utf-8")
)
print("topk10", topk10["summary"])
print("verb+pair", v2["summary"])
print("verb nopair", new["summary"])
print("\nFIXED:")
for r in new["rows"]:
    if not r["new_correct"]:
        continue
    rel = (r.get("R") or [{}])[0]
    print(
        f"  item{r['item_index']:03d} {r['branch'][:5]} "
        f"{r['old_pred']}->{r['new_pred']} R={r['num_R']} "
        f"verb={rel.get('interaction_verb')} need={rel.get('verb_need')} "
        f"geo={rel.get('inferred_predicate')} agrees={rel.get('agrees_with_question')} "
        f"| {rel.get('subject_category')}-{rel.get('object_category')}"
    )
    print("   ", r["question"][:80])
print("\ncarry/hold/grab:")
for key in [(52, "basic"), (64, "basic"), (61, "basic"), (85, "basic")]:
    r = next(x for x in new["rows"] if (x["item_index"], x["branch"]) == key)
    print(
        f"  {key} ok={r['new_correct']} pred={r['new_pred']} R={r['num_R']}",
        (r.get("R") or [{}])[0].get("subject_category"),
        (r.get("R") or [{}])[0].get("object_category"),
        (r.get("R") or [{}])[0].get("interaction_verb"),
        (r.get("R") or [{}])[0].get("agrees_with_question"),
    )
