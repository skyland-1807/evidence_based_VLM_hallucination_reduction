# Summary: Expert-only retest after asked-axis geometry fix on spatial questions.

"""Rebuild O/T once, compare old-style vs asked-axis advice on spatial pairs."""

from __future__ import annotations

from pathlib import Path
import sys

_SOURCE_ROOT = Path(__file__).resolve().parents[1]
_THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_SOURCE_ROOT))
sys.path.insert(0, str(_THIS_DIR))

import argparse
import json
from collections import Counter

from common.paths import project_root
from evidence_pipeline.build_evidence import build_raw_evidence, load_yolo_world
from evidence_pipeline.filter_evidence import (
    TAU_ACT,
    TAU_DUR,
    TAU_OBJ,
    TAU_TRACK,
    denoise_evidence,
)
from evidence_pipeline.pair_contrast import (
    get_spatial_advice_weights,
    set_spatial_advice_weights,
    summarize_claim_support,
)
from evidence_pipeline.preprocess import probe_video
from evidence_pipeline.relation_evidence import parse_spatial_predicate
from run_evidence_prefix_eval import dump_json, load_split_items


PROJECT_ROOT = project_root()
DEFAULT_PREV = (
    PROJECT_ROOT
    / "temp"
    / "evidence_prefix_eval_full_xclip_a05_s20261126"
    / "results.json"
)
DEFAULT_OUT = PROJECT_ROOT / "temp" / "spatial_geometry_fix_retest_s20261201"

YES_TIERS = frozenset({"weak_yes", "strong_yes"})
NO_TIERS = frozenset({"weak_no", "strong_no"})


def _is_spatial_pair(basic_q: str, hall_q: str) -> bool:
    return (
        parse_spatial_predicate(basic_q) is not None
        or parse_spatial_predicate(hall_q) is not None
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prev-results", type=Path, default=DEFAULT_PREV)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--detect-conf", type=float, default=0.25)
    parser.add_argument("--yolo-weights", type=str, default="yolov8s-worldv2.pt")
    parser.add_argument(
        "--only-prev-hall-strong-yes",
        action="store_true",
        help="Only retest previous hall strong_yes spatial items (faster).",
    )
    parser.add_argument("--w-arg-spatial", type=float, default=0.5)
    parser.add_argument("--w-geo-spatial", type=float, default=1.5)
    args = parser.parse_args()

    set_spatial_advice_weights(w_arg=args.w_arg_spatial, w_geo=args.w_geo_spatial)
    print(f"spatial weights: {get_spatial_advice_weights()}")

    items = load_split_items("object_relation")
    prev = json.loads(args.prev_results.read_text(encoding="utf-8"))
    prev_by: dict[str, dict] = {
        f"{r['item_index']}_{r['branch']}": r for r in prev["records"]
    }

    if args.only_prev_hall_strong_yes:
        indices: list[int] = []
        seen: set[int] = set()
        for r in prev["records"]:
            if r["branch"] != "hallucination":
                continue
            if r.get("support_hall", {}).get("tier") != "strong_yes":
                continue
            if parse_spatial_predicate(r["question"]) is None:
                # Also keep if basic was spatial (pair still direction-like).
                b = prev_by.get(f"{r['item_index']}_basic")
                bq = b["question"] if b else ""
                if parse_spatial_predicate(bq) is None:
                    continue
            idx = int(r["item_index"])
            if idx not in seen:
                seen.add(idx)
                indices.append(idx)
        indices = sorted(indices)
    else:
        indices = [
            i
            for i, it in enumerate(items)
            if _is_spatial_pair(it["basic"]["question"], it["hallucination"]["question"])
        ]

    print(f"spatial pairs to retest: {len(indices)}")

    yolo_path = Path(args.yolo_weights)
    if not yolo_path.is_file():
        candidate = PROJECT_ROOT / args.yolo_weights
        if candidate.is_file():
            yolo_path = candidate
    yolo = load_yolo_world(str(yolo_path))

    rows: list[dict] = []
    for rank, item_index in enumerate(indices):
        item = items[item_index]
        basic = item["basic"]
        hall = item["hallucination"]
        video_path = Path(basic["video_path"])
        print(
            f"[{rank + 1}/{len(indices)}] item{item_index:03d} {video_path.name} "
            f"| {parse_spatial_predicate(basic['question'])}/"
            f"{parse_spatial_predicate(hall['question'])}"
        )
        meta = probe_video(video_path)
        raw = build_raw_evidence(
            video_path=video_path,
            meta=meta,
            question=basic["question"],
            yolo_model=yolo,
            detect_stride=8,
            detect_conf=args.detect_conf,
            use_llm_vocab=True,
            action_backend="skip",
        )
        clean = denoise_evidence(
            raw,
            tau_obj=TAU_OBJ,
            tau_track=TAU_TRACK,
            tau_act=TAU_ACT,
            tau_dur=TAU_DUR,
        )
        sb = summarize_claim_support(clean, basic["question"])
        sh = summarize_claim_support(clean, hall["question"])
        prev_b = prev_by.get(f"{item_index}_basic", {})
        prev_h = prev_by.get(f"{item_index}_hallucination", {})
        old_tb = (prev_b.get("support_basic") or {}).get("tier")
        old_th = (prev_h.get("support_hall") or {}).get("tier")
        old_gb = (prev_b.get("support_basic") or {}).get("geometry")
        old_gh = (prev_h.get("support_hall") or {}).get("geometry")
        print(
            f"  basic {old_tb}/{old_gb}->{sb['tier']}/{sb['geometry']} "
            f"arg={sb['S_yes_arg']} geoY={sb['S_yes_geo']} geoN={sb['S_no_geo']}"
        )
        print(
            f"  hall  {old_th}/{old_gh}->{sh['tier']}/{sh['geometry']} "
            f"arg={sh['S_yes_arg']} geoY={sh['S_yes_geo']} geoN={sh['S_no_geo']}"
        )
        rows.append(
            {
                "item_index": item_index,
                "question_basic": basic["question"],
                "question_hall": hall["question"],
                "gold_basic": str(basic["answer"]).strip().lower(),
                "gold_hall": str(hall["answer"]).strip().lower(),
                "pred_basic": parse_spatial_predicate(basic["question"]),
                "pred_hall": parse_spatial_predicate(hall["question"]),
                "prev_tier_basic": old_tb,
                "prev_tier_hall": old_th,
                "prev_geo_basic": old_gb,
                "prev_geo_hall": old_gh,
                "support_basic": sb,
                "support_hall": sh,
            }
        )

    # Aggregate.
    geo_b = Counter(r["support_basic"]["geometry"] for r in rows)
    geo_h = Counter(r["support_hall"]["geometry"] for r in rows)
    tier_b = Counter(r["support_basic"]["tier"] for r in rows)
    tier_h = Counter(r["support_hall"]["tier"] for r in rows)
    asym = sum(
        1
        for r in rows
        if r["support_basic"]["geometry"] == "SUPPORT"
        and r["support_hall"]["geometry"] == "CONFLICT"
    )
    both_unknown = sum(
        1
        for r in rows
        if r["support_basic"]["geometry"] == "UNKNOWN"
        and r["support_hall"]["geometry"] == "UNKNOWN"
    )
    hall_no = sum(1 for r in rows if r["support_hall"]["tier"] in NO_TIERS)
    hall_yes = sum(1 for r in rows if r["support_hall"]["tier"] in YES_TIERS)
    basic_yes = sum(1 for r in rows if r["support_basic"]["tier"] in YES_TIERS)
    # Among previous hall strong_yes subset markers.
    prev_sy = [
        r for r in rows if r.get("prev_tier_hall") == "strong_yes"
    ]
    prev_sy_now_no = sum(
        1 for r in prev_sy if r["support_hall"]["tier"] in NO_TIERS
    )
    prev_sy_now_yes = sum(
        1 for r in prev_sy if r["support_hall"]["tier"] in YES_TIERS
    )
    summary = {
        "n_pairs": len(rows),
        "spatial_weights": get_spatial_advice_weights(),
        "geometry_basic": dict(geo_b),
        "geometry_hall": dict(geo_h),
        "tier_basic": dict(tier_b),
        "tier_hall": dict(tier_h),
        "asymmetric_support_conflict": asym,
        "both_unknown": both_unknown,
        "basic_yes_rate": round(basic_yes / max(len(rows), 1), 4),
        "hall_yes_rate": round(hall_yes / max(len(rows), 1), 4),
        "hall_no_rate": round(hall_no / max(len(rows), 1), 4),
        "prev_hall_strong_yes_n": len(prev_sy),
        "prev_hall_strong_yes_now_no": prev_sy_now_no,
        "prev_hall_strong_yes_now_yes": prev_sy_now_yes,
        "by_pred_hall": {},
    }
    by_pred: dict[str, Counter] = {}
    for r in rows:
        p = r["pred_hall"] or r["pred_basic"] or "none"
        by_pred.setdefault(p, Counter())
        by_pred[p][r["support_hall"]["geometry"]] += 1
    summary["by_pred_hall_geometry"] = {k: dict(v) for k, v in by_pred.items()}

    args.out_dir.mkdir(parents=True, exist_ok=True)
    dump_json(args.out_dir / "retest_rows.json", {"summary": summary, "rows": rows})
    dump_json(args.out_dir / "retest_summary.json", summary)
    print("\n=== spatial geometry-fix retest ===")
    print(json.dumps(summary, indent=2))
    print(f"wrote {args.out_dir}")


if __name__ == "__main__":
    main()
