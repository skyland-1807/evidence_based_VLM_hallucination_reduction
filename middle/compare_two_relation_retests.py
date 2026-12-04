# Summary: Compare first R retest vs topk10+policy retest.
import json
from pathlib import Path

old = json.loads(
    Path(r"E:/Essay/temp/evidence_prefix_relation_retest/relation_retest_results.json")
    .read_text(encoding="utf-8")
)
new = json.loads(
    Path(
        r"E:/Essay/temp/evidence_prefix_relation_retest_topk10/relation_retest_results.json"
    ).read_text(encoding="utf-8")
)
print("prev", old["summary"])
print("now ", new["summary"])
old_map = {(r["item_index"], r["branch"]): r for r in old["rows"]}
new_map = {(r["item_index"], r["branch"]): r for r in new["rows"]}
gained = []
lost = []
both_ok = []
both_bad = []
for key, nr in new_map.items():
    o = old_map[key]
    if (not o["new_correct"]) and nr["new_correct"]:
        gained.append(nr)
    elif o["new_correct"] and (not nr["new_correct"]):
        lost.append(nr)
    elif o["new_correct"] and nr["new_correct"]:
        both_ok.append(nr)
    else:
        both_bad.append(nr)
print(f"\nboth_ok={len(both_ok)} gained={len(gained)} lost={len(lost)} both_bad={len(both_bad)}")
print("\nGAINED")
for r in gained:
    print(f"  item{r['item_index']:03d} {r['branch']} {r['question'][:70]}")
    if r["R"]:
        print("   ", r["R"][0].get("inferred_predicate"), r["R"][0].get("agrees_with_question"))
print("\nLOST")
for r in lost:
    print(f"  item{r['item_index']:03d} {r['branch']} {r['question'][:70]}")
print("\nNOW FIXED")
for r in new["rows"]:
    if r["new_correct"]:
        print(
            f"  item{r['item_index']:03d} {r['branch'][:5]} "
            f"{r['old_pred']}->{r['new_pred']} R={r['num_R']} | {r['question'][:70]}"
        )
