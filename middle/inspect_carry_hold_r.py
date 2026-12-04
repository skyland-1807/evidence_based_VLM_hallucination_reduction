# Summary: Inspect R clues for carry/hold failure cases.
import json
from pathlib import Path

rows = json.loads(
    Path(
        r"E:/Essay/temp/evidence_prefix_relation_retest_topk10/relation_retest_results.json"
    ).read_text(encoding="utf-8")
)["rows"]
for r in rows:
    if r["item_index"] in (52, 64) or "carry" in r["question"] or "hold the bat" in r["question"]:
        print("=" * 60)
        print(r["item_index"], r["branch"], r["question"])
        print("gold", r["gold"], "pred", r["new_pred"], "num_R", r["num_R"])
        for rel in r.get("R") or []:
            print(json.dumps(rel, ensure_ascii=False, indent=2))
