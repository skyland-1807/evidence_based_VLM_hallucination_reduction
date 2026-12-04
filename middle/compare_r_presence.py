# Summary: Compare R presence between topk10 (7 fixed) and current nopair run.
import json
from pathlib import Path

topk = json.loads(
    Path(
        r"E:/Essay/temp/evidence_prefix_relation_retest_topk10/relation_retest_results.json"
    ).read_text(encoding="utf-8")
)
nopair = json.loads(
    Path(
        r"E:/Essay/temp/evidence_prefix_relation_retest_verb_nopair/relation_retest_results.json"
    ).read_text(encoding="utf-8")
)
v2 = json.loads(
    Path(
        r"E:/Essay/temp/evidence_prefix_relation_retest_verb_v2/relation_retest_results.json"
    ).read_text(encoding="utf-8")
)

def idx(rows):
    return {(r["item_index"], r["branch"]): r for r in rows}

t, n, v = idx(topk["rows"]), idx(nopair["rows"]), idx(v2["rows"])
keys = sorted(t.keys())

print("=== carry / hold / grab detail ===")
for key in [(52, "basic"), (64, "basic"), (61, "basic"), (85, "basic")]:
    for name, m in [("topk10", t), ("verb+pair", v), ("verb_nopair", n)]:
        r = m[key]
        rel = (r.get("R") or [None])[0]
        print(
            f"{key} {name}: ok={r['new_correct']} R={r['num_R']} "
            f"pred={r['new_pred']}"
        )
        if rel:
            print(
                "   ",
                {
                    "subj": rel.get("subject_category"),
                    "obj": rel.get("object_category"),
                    "geo": rel.get("inferred_predicate"),
                    "asked": rel.get("asked_predicate"),
                    "verb": rel.get("interaction_verb"),
                    "need": rel.get("verb_need"),
                    "agrees": rel.get("agrees_with_question"),
                },
            )
    print()

print("=== R lost: had R in topk10, R=0 now (nopair) ===")
lost = []
gained = []
kept = []
for k in keys:
    tr, nr = t[k], n[k]
    if tr["num_R"] > 0 and nr["num_R"] == 0:
        lost.append((k, tr, nr))
    elif tr["num_R"] == 0 and nr["num_R"] > 0:
        gained.append((k, tr, nr))
    elif tr["num_R"] > 0 and nr["num_R"] > 0:
        kept.append(k)

print(f"lost={len(lost)} gained={len(gained)} kept_both={len(kept)}")
for k, tr, nr in lost:
    print(f"  item{k[0]:03d} {k[1]} | {tr['question'][:70]}")
    rel = tr["R"][0]
    print(
        f"    was: {rel.get('subject_category')}-{rel.get('object_category')} "
        f"geo={rel.get('inferred_predicate')} asked={rel.get('asked_predicate')}"
    )

print("\n=== fixed in topk10 but wrong in nopair ===")
for k in keys:
    if t[k]["new_correct"] and not n[k]["new_correct"]:
        print(
            f"  item{k[0]:03d} {k[1]} R {t[k]['num_R']}->{n[k]['num_R']} | "
            f"{t[k]['question'][:70]}"
        )

print("\n=== wrong in topk10 but fixed in nopair ===")
for k in keys:
    if (not t[k]["new_correct"]) and n[k]["new_correct"]:
        print(
            f"  item{k[0]:03d} {k[1]} R {t[k]['num_R']}->{n[k]['num_R']} | "
            f"{t[k]['question'][:70]}"
        )
