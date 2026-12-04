# Summary: Summarize verb-lexicon relation retest vs prior topk10 run.
import json
from pathlib import Path

new = json.loads(
    Path(
        r"E:/Essay/temp/evidence_prefix_relation_retest_verb_v2/relation_retest_results.json"
    ).read_text(encoding="utf-8")
)
prev = json.loads(
    Path(
        r"E:/Essay/temp/evidence_prefix_relation_retest_topk10/relation_retest_results.json"
    ).read_text(encoding="utf-8")
)
print("prev", prev["summary"])
print("now ", new["summary"])
prev_map = {(r["item_index"], r["branch"]): r for r in prev["rows"]}
print("\nFIXED now:")
for r in new["rows"]:
    if not r["new_correct"]:
        continue
    rel = (r.get("R") or [{}])[0]
    print(
        f"  item{r['item_index']:03d} {r['branch'][:5]} "
        f"{r['old_pred']}->{r['new_pred']} | verb={rel.get('interaction_verb')} "
        f"need={rel.get('verb_need')} geo={rel.get('inferred_predicate')} "
        f"agrees={rel.get('agrees_with_question')} "
        f"pair={rel.get('subject_category')}-{rel.get('object_category')}"
    )
    print("   ", r["question"][:80])

print("\nSTILL WRONG interaction-like:")
for r in new["rows"]:
    if r["new_correct"]:
        continue
    rel = (r.get("R") or [None])[0]
    q = r["question"]
    if rel is None:
        print(f"  item{r['item_index']:03d} R=0 | {q[:80]}")
        continue
    print(
        f"  item{r['item_index']:03d} {r['branch'][:5]} pred={r['new_pred']} gold={r['gold']} "
        f"| verb={rel.get('interaction_verb')} need={rel.get('verb_need')} "
        f"geo={rel.get('inferred_predicate')} agrees={rel.get('agrees_with_question')} "
        f"| {rel.get('subject_category')}-{rel.get('object_category')} | {q[:60]}"
    )

# key cases
print("\nKEY cases carry/hold/grab vs prev:")
for key in [(52, "basic"), (64, "basic"), (61, "basic"), (85, "basic")]:
    n = next(r for r in new["rows"] if (r["item_index"], r["branch"]) == key)
    p = prev_map.get(key)
    print(
        f"  {key}: prev_ok={p['new_correct'] if p else None} now_ok={n['new_correct']} "
        f"pred {n['old_pred']}->{n['new_pred']}"
    )
    if n.get("R"):
        print("   ", json.dumps({k: n["R"][0].get(k) for k in [
            "subject_category","object_category","interaction_verb","verb_need",
            "inferred_predicate","agrees_with_question","asked_predicate"
        ]}, ensure_ascii=False))
