# Summary: Compare hold/grab R clues across retest rounds.
import json
from pathlib import Path

rounds = {
    "topk10": Path(
        r"E:/Essay/temp/evidence_prefix_relation_retest_topk10/relation_retest_results.json"
    ),
    "verb_v2_pair": Path(
        r"E:/Essay/temp/evidence_prefix_relation_retest_verb_v2/relation_retest_results.json"
    ),
    "verb_nopair": Path(
        r"E:/Essay/temp/evidence_prefix_relation_retest_verb_nopair/relation_retest_results.json"
    ),
}
keys = [(64, "basic"), (61, "basic"), (85, "basic"), (52, "basic"), (80, "basic")]
for name, path in rounds.items():
    data = json.loads(path.read_text(encoding="utf-8"))
    print("=" * 70)
    print(name, "fixed", data["summary"]["fixed"], "with_R", data["summary"]["with_relation_clue"])
    for item_index, branch in keys:
        row = next(
            r
            for r in data["rows"]
            if r["item_index"] == item_index and r["branch"] == branch
        )
        rel = (row.get("R") or [None])[0]
        print(f"\n  item{item_index:03d} {branch} ok={row['new_correct']} R={row['num_R']}")
        print("   Q:", row["question"])
        if not rel:
            print("   REL: (none)")
            continue
        print(
            "   REL:",
            f"{rel.get('subject')}[{rel.get('subject_category')}] "
            f"{rel.get('inferred_predicate')} "
            f"{rel.get('object')}[{rel.get('object_category')}] "
            f"asked={rel.get('asked_predicate')} "
            f"verb={rel.get('interaction_verb')} need={rel.get('verb_need')} "
            f"agrees={rel.get('agrees_with_question')}",
        )
