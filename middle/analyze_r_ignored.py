# Summary: Cases where R implies an answer but the model disagrees.
import json
from pathlib import Path

rows = json.loads(
    Path(r"E:/Essay/temp/evidence_prefix_relation_retest/relation_retest_results.json")
    .read_text(encoding="utf-8")
)["rows"]

print("=== still wrong with R ===")
ignore_correct_r = 0
for r in rows:
    if r["new_correct"] or r["num_R"] == 0:
        continue
    rel = r["R"][0]
    asked = rel.get("asked_predicate")
    inferred = rel.get("inferred_predicate")
    agrees = rel.get("agrees_with_question")
    gold = r["gold"]
    implied = None
    if asked is not None and agrees is True:
        implied = "yes"
    elif asked is not None and agrees is False:
        implied = "no"
    flag = ""
    if implied is not None and implied == gold and r["new_pred"] != gold:
        flag = "IGNORE_CORRECT_R"
        ignore_correct_r += 1
    print(
        f"item{r['item_index']:03d} {r['branch'][:5]} gold={gold} "
        f"pred={r['new_pred']} R_implies={implied} "
        f"asked={asked} inf={inferred} agrees={agrees} {flag}"
    )
    print(" ", r["question"][:100])

print("\nIGNORE_CORRECT_R count:", ignore_correct_r)
