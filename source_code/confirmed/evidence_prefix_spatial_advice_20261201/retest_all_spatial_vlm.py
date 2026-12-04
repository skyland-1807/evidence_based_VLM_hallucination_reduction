# Summary: VLM retest of all spatial object_relation pairs after geometry fixes.

"""Run pair-contrast VLM on every spatial pair; compare to a previous results.json."""

from __future__ import annotations

from pathlib import Path
import sys

_SOURCE_ROOT = Path(__file__).resolve().parents[1]
_THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_SOURCE_ROOT))
sys.path.insert(0, str(_THIS_DIR))

import argparse
import json
from datetime import datetime, timezone

from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from common.paths import project_root
from evidence_pipeline.build_evidence import load_yolo_world
from evidence_pipeline.pair_contrast import (
    TAU_ACT_ADVICE,
    get_spatial_advice_weights,
    get_tier_thresholds,
    set_spatial_advice_weights,
)
from evidence_pipeline.relation_evidence import parse_spatial_predicate
from run_evidence_prefix_eval import (
    BRANCHES,
    MODEL_DIR,
    baseline_lookup,
    choose_device,
    dump_json,
    load_json,
    load_split_items,
    run_pair,
    summarize,
)


PROJECT_ROOT = project_root()
DEFAULT_PREV = (
    PROJECT_ROOT
    / "temp"
    / "evidence_prefix_eval_full_xclip_a05_s20261126"
    / "results.json"
)
DEFAULT_BASELINE = (
    PROJECT_ROOT
    / "result"
    / "video_hallucer"
    / "object_relation"
    / "baseline_qwen2.5_3B_f32_p307200.json"
)
DEFAULT_OUT = PROJECT_ROOT / "temp" / "spatial_all_vlm_retest_s20261201"


def _spatial_indices(items: list[dict]) -> list[int]:
    out: list[int] = []
    for i, it in enumerate(items):
        qb = it["basic"]["question"]
        qh = it["hallucination"]["question"]
        if parse_spatial_predicate(qb) or parse_spatial_predicate(qh):
            out.append(i)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prev-results", type=Path, default=DEFAULT_PREV)
    parser.add_argument("--baseline-json", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--detect-conf", type=float, default=0.25)
    parser.add_argument("--yolo-weights", type=str, default="yolov8s-worldv2.pt")
    parser.add_argument("--action-backend", type=str, default="xclip")
    parser.add_argument("--action-conf", type=float, default=TAU_ACT_ADVICE)
    parser.add_argument("--tau-act", type=float, default=TAU_ACT_ADVICE)
    parser.add_argument("--w-arg-spatial", type=float, default=0.5)
    parser.add_argument("--w-geo-spatial", type=float, default=1.5)
    args = parser.parse_args()

    set_spatial_advice_weights(w_arg=args.w_arg_spatial, w_geo=args.w_geo_spatial)
    print(f"spatial weights: {get_spatial_advice_weights()}")
    print(f"tier cuts: {get_tier_thresholds()}")

    items = load_split_items("object_relation")
    indices = _spatial_indices(items)
    print(f"spatial pairs: {len(indices)}")

    prev = json.loads(args.prev_results.read_text(encoding="utf-8"))
    prev_by: dict[str, dict] = {
        f"{r['item_index']}_{r['branch']}": r for r in prev["records"]
    }
    baseline_map = baseline_lookup(load_json(args.baseline_json))

    device, dtype = choose_device()
    yolo_path = Path(args.yolo_weights)
    if not yolo_path.is_file():
        candidate = PROJECT_ROOT / args.yolo_weights
        if candidate.is_file():
            yolo_path = candidate
    yolo_model = load_yolo_world(str(yolo_path))
    processor = AutoProcessor.from_pretrained(str(MODEL_DIR), trust_remote_code=True)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        str(MODEL_DIR),
        torch_dtype=dtype,
        trust_remote_code=True,
    ).to(device)
    model.eval()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = args.out_dir / "checkpoint.json"
    done: dict[str, dict] = {}
    if ckpt_path.is_file():
        prev_ckpt = load_json(ckpt_path)
        for row in prev_ckpt.get("records", []):
            done[f"{row['item_index']}_{row['branch']}"] = row
        print(f"resuming {len(done)} rows from {ckpt_path}")

    frame_cache: dict[str, tuple[list, float]] = {}
    records: list[dict] = []
    for rank, item_index in enumerate(indices):
        keys = {b: f"{item_index}_{b}" for b in BRANCHES}
        if all(k in done for k in keys.values()):
            for b in BRANCHES:
                records.append(done[keys[b]])
            print(f"[{rank + 1}/{len(indices)}] item{item_index:03d} skip checkpoint")
            continue

        item = items[item_index]
        basic = item["basic"]
        hall = item["hallucination"]
        print(f"\n[{rank + 1}/{len(indices)}] item{item_index:03d}")
        print(f"  basic: {basic['question']}")
        print(f"  hall:  {hall['question']}")
        pair_results = run_pair(
            model=model,
            processor=processor,
            device=device,
            yolo_model=yolo_model,
            video_path=Path(basic["video_path"]),
            question_basic=basic["question"],
            answer_basic=basic["answer"],
            question_hall=hall["question"],
            answer_hall=hall["answer"],
            detect_stride=8,
            detect_conf=args.detect_conf,
            use_llm_vocab=True,
            action_backend=args.action_backend,
            frame_cache=frame_cache,
            action_conf=args.action_conf,
            tau_act=args.tau_act,
        )
        for branch in BRANCHES:
            result = pair_results[branch]
            result["item_index"] = item_index
            result["branch"] = branch
            result["sample_rank"] = rank
            key = keys[branch]
            old = prev_by.get(key)
            if old:
                result["prev_llm_answer"] = old.get("llm_answer")
                result["prev_correct"] = old.get("correct")
                old_sup = old.get(
                    "support_basic" if branch == "basic" else "support_hall", {}
                )
                result["prev_tier"] = old_sup.get("tier")
                result["prev_geometry"] = old_sup.get("geometry")
            records.append(result)
            done[key] = result
            support = result[
                "support_basic" if branch == "basic" else "support_hall"
            ]
            print(
                f"  [{branch}] pred={result['llm_answer']} gold={result['correct_answer']} "
                f"ok={result['correct']} (prev={result.get('prev_llm_answer')}/"
                f"{result.get('prev_correct')}) "
                f"tier={support.get('tier')}←{result.get('prev_tier')} "
                f"geo={support.get('geometry')}←{result.get('prev_geometry')}"
            )
        dump_json(
            ckpt_path,
            {
                "updated_at": datetime.now(timezone.utc).isoformat(),
                "selected_indices": indices,
                "spatial_weights": get_spatial_advice_weights(),
                "records": list(done.values()),
            },
        )

    metrics = summarize(records, baseline_map)

    def _branch_stats(branch: str) -> dict:
        rows = [r for r in records if r["branch"] == branch]
        n = len(rows) or 1
        ok = sum(1 for r in rows if r.get("correct"))
        ok_prev = sum(1 for r in rows if r.get("prev_correct"))
        fixed = sum(
            1 for r in rows if r.get("correct") and r.get("prev_correct") is False
        )
        broken = sum(
            1
            for r in rows
            if (not r.get("correct")) and r.get("prev_correct") is True
        )
        return {
            "n": len(rows),
            "acc_new": round(ok / n, 4),
            "acc_prev": round(ok_prev / n, 4),
            "fixed": fixed,
            "broken": broken,
            "net": fixed - broken,
        }

    comparison = {
        "n_pairs": len(indices),
        "spatial_weights": get_spatial_advice_weights(),
        "basic": _branch_stats("basic"),
        "hallucination": _branch_stats("hallucination"),
        "question": {
            "n": len(records),
            "acc_new": round(
                sum(1 for r in records if r.get("correct")) / max(len(records), 1), 4
            ),
            "acc_prev": round(
                sum(1 for r in records if r.get("prev_correct"))
                / max(len(records), 1),
                4,
            ),
        },
        "both_correct_new": sum(
            1
            for i in indices
            if done.get(f"{i}_basic", {}).get("correct")
            and done.get(f"{i}_hallucination", {}).get("correct")
        ),
        "both_correct_prev": sum(
            1
            for i in indices
            if prev_by.get(f"{i}_basic", {}).get("correct")
            and prev_by.get(f"{i}_hallucination", {}).get("correct")
        ),
    }
    # Expert geometry asymmetry on this run.
    asym = 0
    hall_no_tier = 0
    for i in indices:
        sb = done.get(f"{i}_basic", {}).get("support_basic") or {}
        sh = done.get(f"{i}_hallucination", {}).get("support_hall") or {}
        if sb.get("geometry") == "SUPPORT" and sh.get("geometry") == "CONFLICT":
            asym += 1
        if sh.get("tier") in {"weak_no", "strong_no"}:
            hall_no_tier += 1
    comparison["expert_support_conflict_pairs"] = asym
    comparison["expert_hall_no_tier"] = hall_no_tier

    payload = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "selected_indices": indices,
        "spatial_weights": get_spatial_advice_weights(),
        "thresholds": {"advice_tier": get_tier_thresholds()},
        "action_backend": args.action_backend,
        "prev_results": str(args.prev_results),
        "metrics": metrics,
        "comparison_vs_prev": comparison,
        "records": records,
    }
    dump_json(args.out_dir / "results.json", payload)
    dump_json(args.out_dir / "comparison_vs_prev.json", comparison)
    print("\n=== all-spatial VLM retest ===")
    print(json.dumps(comparison, indent=2))
    print(f"wrote {args.out_dir / 'results.json'}")


if __name__ == "__main__":
    main()
