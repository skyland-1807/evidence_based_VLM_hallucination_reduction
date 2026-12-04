# Summary: Grid-search spatial W_ARG / W_GEO on a few direction items.

"""Pick spatial weight pair via expert-only advice on direction questions."""

from __future__ import annotations

from pathlib import Path
import sys

_SOURCE_ROOT = Path(__file__).resolve().parents[1]
_THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_SOURCE_ROOT))
sys.path.insert(0, str(_THIS_DIR))

import argparse
import json
from itertools import product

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
    get_tier_thresholds,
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
DEFAULT_OUT = PROJECT_ROOT / "temp" / "spatial_weight_grid_s20261201"

# Mix of SUPPORT/CONFLICT/UNKNOWN + same-entity left/right.
DEFAULT_CALIB_ITEMS = [50, 53, 60, 86, 161, 164, 191]

W_ARG_GRID = [0.20, 0.35, 0.50, 0.65, 1.00]
W_GEO_GRID = [0.85, 1.20, 1.50, 2.00]

YES_TIERS = frozenset({"weak_yes", "strong_yes"})
NO_TIERS = frozenset({"weak_no", "strong_no"})


def _score_pair(
    support_basic: dict,
    support_hall: dict,
    *,
    gold_basic: str,
    gold_hall: str,
) -> dict[str, float]:
    """Heuristic score for one pair under a weight setting.

    Prefer: basic yes-tier when gold=yes; hall no-tier / not-strong_yes when gold=no;
    reward CONFLICT→no and demote entity-only hall strong_yes.
    """
    tb = support_basic.get("tier")
    th = support_hall.get("tier")
    gb = gold_basic.strip().lower()
    gh = gold_hall.strip().lower()
    score = 0.0

    if gb == "yes":
        if tb in YES_TIERS:
            score += 2.0
            if tb == "strong_yes":
                score += 0.5
        elif tb == "none":
            score += 0.0
        else:
            score -= 1.5
    if gh == "no":
        if th in NO_TIERS:
            score += 2.5
            if th == "strong_no":
                score += 0.5
        elif th == "none":
            score += 1.0  # better than misleading yes
        elif th == "weak_yes":
            score -= 0.5
        elif th == "strong_yes":
            score -= 2.5

    if support_hall.get("geometry") == "CONFLICT" and th in NO_TIERS:
        score += 1.0
    if support_basic.get("geometry") == "SUPPORT" and tb in YES_TIERS:
        score += 0.5
    # Penalize entity-name-only hall strong_yes (geo not SUPPORT).
    if (
        th == "strong_yes"
        and gh == "no"
        and support_hall.get("geometry") not in ("SUPPORT",)
    ):
        score -= 1.0
    return {"pair_score": score, "tier_b": tb, "tier_h": th}


def build_clean_banks(
    indices: list[int],
    *,
    items: list[dict],
    yolo,
    detect_conf: float,
) -> list[dict]:
    """Detect once per item; return reusable clean banks + questions."""
    rows: list[dict] = []
    for rank, item_index in enumerate(indices):
        item = items[item_index]
        basic = item["basic"]
        hall = item["hallucination"]
        video_path = Path(basic["video_path"])
        print(f"[detect {rank + 1}/{len(indices)}] item{item_index:03d} {video_path.name}")
        meta = probe_video(video_path)
        raw = build_raw_evidence(
            video_path=video_path,
            meta=meta,
            question=basic["question"],
            yolo_model=yolo,
            detect_stride=8,
            detect_conf=detect_conf,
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
        rows.append(
            {
                "item_index": item_index,
                "video": basic["video"],
                "question_basic": basic["question"],
                "question_hall": hall["question"],
                "gold_basic": str(basic["answer"]).strip().lower(),
                "gold_hall": str(hall["answer"]).strip().lower(),
                "pred_basic": parse_spatial_predicate(basic["question"]),
                "pred_hall": parse_spatial_predicate(hall["question"]),
                "num_O": len(clean.get("O") or []),
                "clean": clean,
            }
        )
    return rows


def evaluate_weights(rows: list[dict], *, w_arg: float, w_geo: float) -> dict:
    """Summarize all calib pairs under one weight pair."""
    set_spatial_advice_weights(w_arg=w_arg, w_geo=w_geo)
    detail: list[dict] = []
    total = 0.0
    hall_strong_yes = 0
    hall_no = 0
    basic_yes = 0
    for row in rows:
        sb = summarize_claim_support(row["clean"], row["question_basic"])
        sh = summarize_claim_support(row["clean"], row["question_hall"])
        scored = _score_pair(
            sb,
            sh,
            gold_basic=row["gold_basic"],
            gold_hall=row["gold_hall"],
        )
        total += scored["pair_score"]
        if sh.get("tier") == "strong_yes":
            hall_strong_yes += 1
        if sh.get("tier") in NO_TIERS:
            hall_no += 1
        if sb.get("tier") in YES_TIERS:
            basic_yes += 1
        detail.append(
            {
                "item_index": row["item_index"],
                "pred_b": row["pred_basic"],
                "pred_h": row["pred_hall"],
                "support_basic": {
                    "tier": sb.get("tier"),
                    "advice_score": sb.get("advice_score"),
                    "S_yes_arg": sb.get("S_yes_arg"),
                    "S_yes_geo": sb.get("S_yes_geo"),
                    "S_no_geo": sb.get("S_no_geo"),
                    "geometry": sb.get("geometry"),
                    "weights": sb.get("weights"),
                },
                "support_hall": {
                    "tier": sh.get("tier"),
                    "advice_score": sh.get("advice_score"),
                    "S_yes_arg": sh.get("S_yes_arg"),
                    "S_yes_geo": sh.get("S_yes_geo"),
                    "S_no_geo": sh.get("S_no_geo"),
                    "geometry": sh.get("geometry"),
                    "weights": sh.get("weights"),
                },
                "pair_score": scored["pair_score"],
            }
        )
    n = max(len(rows), 1)
    return {
        "W_ARG_SPATIAL": w_arg,
        "W_GEO_SPATIAL": w_geo,
        "total_score": round(total, 3),
        "mean_score": round(total / n, 3),
        "basic_yes_rate": round(basic_yes / n, 3),
        "hall_no_rate": round(hall_no / n, 3),
        "hall_strong_yes_count": hall_strong_yes,
        "detail": detail,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prev-results", type=Path, default=DEFAULT_PREV)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--detect-conf", type=float, default=0.25)
    parser.add_argument("--yolo-weights", type=str, default="yolov8s-worldv2.pt")
    parser.add_argument(
        "--calib-items",
        type=int,
        nargs="+",
        default=DEFAULT_CALIB_ITEMS,
        help="Item indices used for grid search.",
    )
    parser.add_argument(
        "--retest-hall-strong-yes-spatial",
        action="store_true",
        help="After picking best weights, retest all prev hall strong_yes spatial.",
    )
    args = parser.parse_args()

    print(f"tier cuts: {get_tier_thresholds()}")
    print(f"default spatial weights: {get_spatial_advice_weights()}")

    items = load_split_items("object_relation")
    yolo_path = Path(args.yolo_weights)
    if not yolo_path.is_file():
        candidate = PROJECT_ROOT / args.yolo_weights
        if candidate.is_file():
            yolo_path = candidate
    yolo = load_yolo_world(str(yolo_path))

    calib_rows = build_clean_banks(
        list(args.calib_items),
        items=items,
        yolo=yolo,
        detect_conf=args.detect_conf,
    )

    grid_results: list[dict] = []
    best: dict | None = None
    for w_arg, w_geo in product(W_ARG_GRID, W_GEO_GRID):
        result = evaluate_weights(calib_rows, w_arg=w_arg, w_geo=w_geo)
        slim = {k: v for k, v in result.items() if k != "detail"}
        grid_results.append(result)
        print(
            f"grid W_ARG={w_arg:.2f} W_GEO={w_geo:.2f} "
            f"score={slim['total_score']} "
            f"basic_yes={slim['basic_yes_rate']} "
            f"hall_no={slim['hall_no_rate']} "
            f"hall_strong_yes={slim['hall_strong_yes_count']}"
        )
        if best is None or (
            result["total_score"],
            -result["hall_strong_yes_count"],
            result["hall_no_rate"],
            result["basic_yes_rate"],
        ) > (
            best["total_score"],
            -best["hall_strong_yes_count"],
            best["hall_no_rate"],
            best["basic_yes_rate"],
        ):
            best = result

    assert best is not None
    best_w_arg = float(best["W_ARG_SPATIAL"])
    best_w_geo = float(best["W_GEO_SPATIAL"])
    set_spatial_advice_weights(w_arg=best_w_arg, w_geo=best_w_geo)
    print(f"\nBEST spatial weights: W_ARG={best_w_arg} W_GEO={best_w_geo}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    dump_json(
        args.out_dir / "grid_results.json",
        {
            "calib_items": list(args.calib_items),
            "W_ARG_GRID": W_ARG_GRID,
            "W_GEO_GRID": W_GEO_GRID,
            "best": {
                "W_ARG_SPATIAL": best_w_arg,
                "W_GEO_SPATIAL": best_w_geo,
                "total_score": best["total_score"],
                "mean_score": best["mean_score"],
                "basic_yes_rate": best["basic_yes_rate"],
                "hall_no_rate": best["hall_no_rate"],
                "hall_strong_yes_count": best["hall_strong_yes_count"],
                "detail": best["detail"],
            },
            "all": [{k: v for k, v in r.items() if k != "detail"} for r in grid_results],
        },
    )

    # Baseline comparison on calib with old non-spatial-like weights.
    old = evaluate_weights(calib_rows, w_arg=1.0, w_geo=0.85)
    dump_json(
        args.out_dir / "calib_old_vs_best.json",
        {
            "old_W_ARG1_GEO085": {k: v for k, v in old.items()},
            "best": {k: v for k, v in best.items()},
        },
    )

    if args.retest_hall_strong_yes_spatial:
        prev = json.loads(args.prev_results.read_text(encoding="utf-8"))
        by: dict[int, dict] = {}
        for r in prev["records"]:
            by.setdefault(int(r["item_index"]), {})[r["branch"]] = r
        spatial_sy: list[int] = []
        for idx, brs in by.items():
            rh = brs.get("hallucination")
            if not rh:
                continue
            if rh.get("support_hall", {}).get("tier") != "strong_yes":
                continue
            if parse_spatial_predicate(rh["question"]) is None:
                continue
            spatial_sy.append(idx)
        spatial_sy = sorted(spatial_sy)
        print(f"\nRetest hall strong_yes spatial items: {len(spatial_sy)}")
        retest_rows = build_clean_banks(
            spatial_sy, items=items, yolo=yolo, detect_conf=args.detect_conf
        )
        set_spatial_advice_weights(w_arg=best_w_arg, w_geo=best_w_geo)
        new_eval = evaluate_weights(
            retest_rows, w_arg=best_w_arg, w_geo=best_w_geo
        )
        set_spatial_advice_weights(w_arg=1.0, w_geo=0.85)
        old_eval = evaluate_weights(retest_rows, w_arg=1.0, w_geo=0.85)
        # Restore best for any follow-up callers in-process.
        set_spatial_advice_weights(w_arg=best_w_arg, w_geo=best_w_geo)

        improved = 0
        worsened = 0
        unchanged = 0
        flips: list[dict] = []
        for od, nd in zip(old_eval["detail"], new_eval["detail"]):
            old_th = od["support_hall"]["tier"]
            new_th = nd["support_hall"]["tier"]
            gold = next(
                r["gold_hall"] for r in retest_rows if r["item_index"] == od["item_index"]
            )
            # Improvement for gold=no: leave strong_yes / yes-tiers toward none/no.
            old_bad = old_th in YES_TIERS
            new_bad = new_th in YES_TIERS
            if old_bad and not new_bad:
                improved += 1
                status = "improved"
            elif (not old_bad) and new_bad:
                worsened += 1
                status = "worsened"
            elif old_th != new_th:
                status = "changed"
                unchanged += 1
            else:
                status = "same"
                unchanged += 1
            flips.append(
                {
                    "item_index": od["item_index"],
                    "gold_hall": gold,
                    "old_tier": old_th,
                    "new_tier": new_th,
                    "old_geo": od["support_hall"]["geometry"],
                    "new_geo": nd["support_hall"]["geometry"],
                    "old_S_yes_arg": od["support_hall"]["S_yes_arg"],
                    "new_S_yes_arg": nd["support_hall"]["S_yes_arg"],
                    "old_S_no_geo": od["support_hall"]["S_no_geo"],
                    "new_S_no_geo": nd["support_hall"]["S_no_geo"],
                    "status": status,
                }
            )

        dump_json(
            args.out_dir / "retest_hall_strong_yes_spatial.json",
            {
                "n": len(spatial_sy),
                "indices": spatial_sy,
                "best_weights": {
                    "W_ARG_SPATIAL": best_w_arg,
                    "W_GEO_SPATIAL": best_w_geo,
                },
                "old_summary": {k: v for k, v in old_eval.items() if k != "detail"},
                "new_summary": {k: v for k, v in new_eval.items() if k != "detail"},
                "improved_leave_yes_tier": improved,
                "worsened_enter_yes_tier": worsened,
                "other": unchanged,
                "flips": flips,
            },
        )
        print(
            f"retest: improved(leave yes-tier)={improved} "
            f"worsened={worsened} other={unchanged}"
        )
        print(f"wrote {args.out_dir}")


if __name__ == "__main__":
    main()
