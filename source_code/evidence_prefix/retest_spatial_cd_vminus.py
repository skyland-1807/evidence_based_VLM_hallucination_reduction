# Summary: Retest spatial calib items after dual-box V- + tight L3 blur.

"""Rebuild CD logits for spatial calibration items and compare to prior run."""

from __future__ import annotations

from pathlib import Path
import sys

_SOURCE_ROOT = Path(__file__).resolve().parents[1]
_THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_SOURCE_ROOT))
sys.path.insert(0, str(_THIS_DIR))

import argparse
import gc
from typing import Any

from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from common.paths import project_root
from common.qwen_vl_infer import MODEL_DIR, choose_device
from evidence_pipeline.build_evidence import load_yolo_world
from evidence_pipeline.contrastive_decode import DEFAULT_CD_ALPHA, DEFAULT_CD_BETA
from evidence_pipeline.pair_contrast import TAU_ACT_ADVICE
from grid_cd_alpha_beta import build_logit_caches, evaluate_params, select_calib_indices
from run_evidence_prefix_eval import dump_json, load_json, load_split_items


PROJECT_ROOT = project_root()
PREV_ANALYSIS = (
    PROJECT_ROOT
    / "temp"
    / "cd_alpha_beta_grid_l3_s20261202"
    / "cd_vs_baseline_error_analysis.json"
)
DEFAULT_OUT = PROJECT_ROOT / "temp" / "spatial_cd_dualbox_retest_s20261202"


def _contrast_from_logits(logits: dict[str, float] | None) -> dict[str, float] | None:
    if not logits:
        return None
    yp = float(logits["yes_logit_pos"])
    np_ = float(logits["no_logit_pos"])
    yn = float(logits["yes_logit_neg"])
    nn = float(logits["no_logit_neg"])
    drop_y = yp - yn
    drop_n = np_ - nn
    return {
        "drop_yes": drop_y,
        "drop_no": drop_n,
        "contrast": drop_y - drop_n,
        "d_pos": yp - np_,
        "yes_cd": (1.0 + DEFAULT_CD_ALPHA) * yp - DEFAULT_CD_ALPHA * yn,
        "no_cd": (1.0 + DEFAULT_CD_ALPHA) * np_ - DEFAULT_CD_ALPHA * nn,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--yolo-weights", type=str, default="yolov8s-worldv2.pt")
    parser.add_argument("--action-backend", type=str, default="xclip")
    parser.add_argument("--detect-conf", type=float, default=0.25)
    parser.add_argument("--action-conf", type=float, default=TAU_ACT_ADVICE)
    parser.add_argument(
        "--errors-only",
        action="store_true",
        help="Only the previously failing spatial items (default: all 10 spatial).",
    )
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    items = load_split_items("object_relation")
    selected = select_calib_indices(items)
    spatial_idxs = list(selected["spatial"])
    prev = load_json(PREV_ANALYSIS) if PREV_ANALYSIS.is_file() else None
    prev_err = set()
    if prev:
        prev_err = {
            int(r["item_index"])
            for r in prev.get("cd_error_questions") or []
            if r.get("mode") == "spatial"
        }
    if args.errors_only:
        indices = sorted(prev_err) if prev_err else spatial_idxs
    else:
        indices = spatial_idxs
    mode_by_index = {i: "spatial" for i in indices}
    print(f"retest spatial indices={indices}")

    device, dtype = choose_device()
    yolo_path = Path(args.yolo_weights)
    if not yolo_path.is_file():
        for candidate in (PROJECT_ROOT / args.yolo_weights, _THIS_DIR / args.yolo_weights):
            if candidate.is_file():
                yolo_path = candidate
                break
    yolo_model = load_yolo_world(str(yolo_path))
    processor = AutoProcessor.from_pretrained(str(MODEL_DIR), trust_remote_code=True)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        str(MODEL_DIR),
        torch_dtype=dtype,
        trust_remote_code=True,
    ).to(device)
    model.eval()

    cache_path = args.out_dir / "logit_cache.json"
    # Force rebuild under new V- policy via distinct cache version path/dir.
    if cache_path.is_file():
        cache_path.unlink()
    caches = build_logit_caches(
        indices=indices,
        mode_by_index=mode_by_index,
        items=items,
        model=model,
        processor=processor,
        device=device,
        yolo_model=yolo_model,
        action_backend=args.action_backend,
        detect_conf=args.detect_conf,
        action_conf=args.action_conf,
        cache_path=cache_path,
    )
    # Patch cache version note for dual-box.
    payload = load_json(cache_path)
    payload["cache_version"] = "spatial_dualbox_l3blur_v1"
    dump_json(cache_path, payload)

    result = evaluate_params(
        caches, alpha=DEFAULT_CD_ALPHA, beta=DEFAULT_CD_BETA
    )
    prev_rows = {
        int(r["item_index"]): r
        for r in (prev.get("best_rows") or prev.get("all_pairs") or [])
        if (prev and r.get("mode") == "spatial")
    }
    # Prefer all_pairs structure if present.
    if prev and prev.get("all_pairs"):
        prev_rows = {
            int(p["item_index"]): p
            for p in prev["all_pairs"]
            if p.get("mode") == "spatial"
        }

    details: list[dict[str, Any]] = []
    for item_cache in caches:
        idx = int(item_cache["item_index"])
        row = next(r for r in result["rows"] if r["item_index"] == idx)
        basic_c = item_cache["basic"]
        hall_c = item_cache["hallucination"]
        basic_stats = _contrast_from_logits(basic_c.get("logits"))
        hall_stats = _contrast_from_logits(hall_c.get("logits"))
        prev_p = prev_rows.get(idx) or {}
        details.append(
            {
                "item_index": idx,
                "basic_q": basic_c.get("question"),
                "hall_q": hall_c.get("question"),
                "basic_pred": row["basic_pred"],
                "hall_pred": row["hall_pred"],
                "basic_ok": row["basic_pred"] == "yes",
                "hall_ok": row["hall_pred"] == "no",
                "pair_ok": row["basic_pred"] == "yes" and row["hall_pred"] == "no",
                "prev_basic": prev_p.get("cd_basic") or prev_p.get("basic_pred"),
                "prev_hall": prev_p.get("cd_hall") or prev_p.get("hall_pred"),
                "basic_meta": basic_c.get("cd_meta"),
                "hall_meta": hall_c.get("cd_meta"),
                "basic_contrast": basic_stats,
                "hall_contrast": hall_stats,
            }
        )
        print(
            f"item {idx}: basic={row['basic_pred']} hall={row['hall_pred']} "
            f"pair_ok={row['basic_pred']=='yes' and row['hall_pred']=='no'} "
            f"tiers=({(basic_c.get('cd_meta') or {}).get('reason')},"
            f"{(hall_c.get('cd_meta') or {}).get('reason')}) "
            f"hall_contrast="
            f"{None if hall_stats is None else round(hall_stats['contrast'], 3)}"
        )

    n = len(details)
    summary = {
        "alpha": DEFAULT_CD_ALPHA,
        "beta": DEFAULT_CD_BETA,
        "n_items": n,
        "n_pair_ok": sum(1 for d in details if d["pair_ok"]),
        "n_basic_ok": sum(1 for d in details if d["basic_ok"]),
        "n_hall_ok": sum(1 for d in details if d["hall_ok"]),
        "n_l1": sum(
            1
            for d in details
            if (d["basic_meta"] or {}).get("cd_tier") == "L1"
            or (d["hall_meta"] or {}).get("cd_tier") == "L1"
        ),
        "hall_contrast_positive": sum(
            1
            for d in details
            if d["hall_contrast"] and d["hall_contrast"]["contrast"] > 0.05
        ),
        "hall_contrast_negative": sum(
            1
            for d in details
            if d["hall_contrast"] and d["hall_contrast"]["contrast"] < -0.05
        ),
    }
    out = {
        "summary": summary,
        "metrics": {k: v for k, v in result.items() if k != "rows"},
        "details": details,
        "policy": "spatial L1=mask subject+object; L3=light blur",
    }
    out_path = args.out_dir / "retest_result.json"
    dump_json(out_path, out)
    print(
        f"SUMMARY pair={summary['n_pair_ok']}/{n} "
        f"hall={summary['n_hall_ok']}/{n} basic={summary['n_basic_ok']}/{n} "
        f"hall_contrast+/-="
        f"{summary['hall_contrast_negative']}/{summary['hall_contrast_positive']}"
    )
    print(f"wrote {out_path}")
    gc.collect()


if __name__ == "__main__":
    main()
