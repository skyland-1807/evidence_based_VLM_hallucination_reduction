# Summary: Retest hall strong_yes spatial items with VLM under new spatial weights.

"""Run pair-contrast VLM only on previous hall strong_yes direction questions."""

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
    choose_device,
    dump_json,
    load_json,
    load_split_items,
    run_pair,
    summarize,
    baseline_lookup,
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
DEFAULT_OUT = PROJECT_ROOT / "temp" / "spatial_hall_sy_retest_s20261201"
DEFAULT_GRID = PROJECT_ROOT / "temp" / "spatial_weight_grid_s20261201" / "grid_results.json"


def _spatial_hall_strong_yes_indices(prev_path: Path) -> list[int]:
    prev = json.loads(prev_path.read_text(encoding="utf-8"))
    by: dict[int, dict] = {}
    for r in prev["records"]:
        by.setdefault(int(r["item_index"]), {})[r["branch"]] = r
    out: list[int] = []
    for idx, brs in by.items():
        rh = brs.get("hallucination")
        if not rh:
            continue
        if rh.get("support_hall", {}).get("tier") != "strong_yes":
            continue
        if parse_spatial_predicate(rh["question"]) is None:
            continue
        out.append(idx)
    return sorted(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prev-results", type=Path, default=DEFAULT_PREV)
    parser.add_argument("--baseline-json", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--grid-results", type=Path, default=DEFAULT_GRID)
    parser.add_argument("--detect-conf", type=float, default=0.25)
    parser.add_argument("--yolo-weights", type=str, default="yolov8s-worldv2.pt")
    parser.add_argument("--action-backend", type=str, default="xclip")
    parser.add_argument("--action-conf", type=float, default=TAU_ACT_ADVICE)
    parser.add_argument("--tau-act", type=float, default=TAU_ACT_ADVICE)
    parser.add_argument(
        "--w-arg-spatial",
        type=float,
        default=None,
        help="Override W_ARG_SPATIAL (else read from grid best / defaults).",
    )
    parser.add_argument("--w-geo-spatial", type=float, default=None)
    parser.add_argument(
        "--item-indices",
        type=int,
        nargs="+",
        default=None,
        help="Optional explicit item list; default = prev hall strong_yes spatial.",
    )
    args = parser.parse_args()

    if args.w_arg_spatial is not None and args.w_geo_spatial is not None:
        set_spatial_advice_weights(
            w_arg=args.w_arg_spatial, w_geo=args.w_geo_spatial
        )
    elif args.grid_results.is_file():
        grid = json.loads(args.grid_results.read_text(encoding="utf-8"))
        best = grid["best"]
        set_spatial_advice_weights(
            w_arg=float(best["W_ARG_SPATIAL"]),
            w_geo=float(best["W_GEO_SPATIAL"]),
        )
        print(f"loaded best spatial weights from {args.grid_results}")
    print(f"spatial weights: {get_spatial_advice_weights()}")
    print(f"tier cuts: {get_tier_thresholds()}")

    indices = args.item_indices or _spatial_hall_strong_yes_indices(args.prev_results)
    print(f"retest items ({len(indices)}): {indices}")

    prev = json.loads(args.prev_results.read_text(encoding="utf-8"))
    prev_by: dict[str, dict] = {
        f"{r['item_index']}_{r['branch']}": r for r in prev["records"]
    }

    items = load_split_items("object_relation")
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
            # Attach previous VLM / tier for comparison.
            old = prev_by.get(key)
            if old:
                result["prev_llm_answer"] = old.get("llm_answer")
                result["prev_correct"] = old.get("correct")
                old_sup = old.get(
                    "support_basic" if branch == "basic" else "support_hall", {}
                )
                result["prev_tier"] = old_sup.get("tier")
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
                f"geo={support.get('geometry')}"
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
    # Focused hall-branch comparison vs previous run.
    hall_rows = [r for r in records if r["branch"] == "hallucination"]
    n_hall = len(hall_rows) or 1
    hall_ok = sum(1 for r in hall_rows if r.get("correct"))
    hall_ok_prev = sum(1 for r in hall_rows if r.get("prev_correct"))
    fixed = sum(
        1
        for r in hall_rows
        if r.get("correct") and r.get("prev_correct") is False
    )
    broken = sum(
        1
        for r in hall_rows
        if (not r.get("correct")) and r.get("prev_correct") is True
    )
    tier_left_yes = sum(
        1
        for r in hall_rows
        if r.get("prev_tier") in {"weak_yes", "strong_yes"}
        and (r.get("support_hall") or {}).get("tier")
        not in {"weak_yes", "strong_yes"}
    )
    comparison = {
        "n_hall": len(hall_rows),
        "hall_acc_new": round(hall_ok / n_hall, 4),
        "hall_acc_prev": round(hall_ok_prev / n_hall, 4),
        "hall_fixed": fixed,
        "hall_broken": broken,
        "hall_net": fixed - broken,
        "tier_left_yes_count": tier_left_yes,
        "spatial_weights": get_spatial_advice_weights(),
    }
    payload = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "selected_indices": indices,
        "spatial_weights": get_spatial_advice_weights(),
        "thresholds": {"advice_tier": get_tier_thresholds()},
        "action_backend": args.action_backend,
        "metrics": metrics,
        "comparison_vs_prev": comparison,
        "records": records,
    }
    dump_json(args.out_dir / "results.json", payload)
    dump_json(args.out_dir / "comparison_vs_prev.json", comparison)
    print("\n=== spatial hall strong_yes retest ===")
    print(json.dumps(comparison, indent=2))
    print(f"wrote {args.out_dir / 'results.json'}")


if __name__ == "__main__":
    main()
