# Summary: Expert-only probe of signed advice scores without calling the VLM.

"""Rebuild shared O/T evidence and summarize advice tiers for a fixed item set."""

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
from datetime import datetime, timezone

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
    get_tier_thresholds,
    load_tier_thresholds,
    summarize_claim_support,
)
from evidence_pipeline.preprocess import probe_video
from run_evidence_prefix_eval import dump_json, load_split_items


PROJECT_ROOT = project_root()
DEFAULT_PREV = (
    PROJECT_ROOT / "temp" / "evidence_prefix_eval_200q_pair_s20261126" / "results.json"
)
DEFAULT_OUT = PROJECT_ROOT / "temp" / "evidence_prefix_advice_probe_s20261126"

YES_TIERS = frozenset({"weak_yes", "strong_yes"})
NO_TIERS = frozenset({"weak_no", "strong_no"})


def _pct(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round(q * (len(ordered) - 1)))))
    return float(ordered[idx])


def _score_stats(values: list[float]) -> dict:
    if not values:
        return {"n": 0}
    ordered = sorted(values)
    return {
        "n": len(ordered),
        "min": round(ordered[0], 3),
        "p25": round(_pct(ordered, 0.25) or 0.0, 3),
        "p50": round(_pct(ordered, 0.50) or 0.0, 3),
        "p75": round(_pct(ordered, 0.75) or 0.0, 3),
        "max": round(ordered[-1], 3),
        "mean": round(sum(ordered) / len(ordered), 3),
    }


def build_summary(rows: list[dict], *, prev_results: Path, detect_conf: float) -> dict:
    """Aggregate advice_score / tier stats for basic vs hallucination."""
    flat: list[dict] = []
    for row in rows:
        for branch, key in (("basic", "support_basic"), ("hallucination", "support_hall")):
            support = row[key]
            flat.append(
                {
                    "item_index": row["item_index"],
                    "branch": branch,
                    "question": row[
                        "question_basic" if branch == "basic" else "question_hall"
                    ],
                    "gold": row["gold_basic" if branch == "basic" else "gold_hall"],
                    "tier": support.get("tier") or support.get("relation"),
                    "advice_score": float(
                        support.get("advice_score", support.get("support_score", 0.0))
                    ),
                    "S_yes": support.get("S_yes"),
                    "S_no": support.get("S_no"),
                    "geometry": support.get("geometry"),
                    "arg_cover": support.get("arg_cover"),
                    "num_O": support.get("num_O"),
                    "num_R": support.get("num_R"),
                    "args": support.get("args"),
                }
            )

    tier_all = Counter(r["tier"] for r in flat)
    by_branch_tier = {
        "basic": Counter(r["tier"] for r in flat if r["branch"] == "basic"),
        "hallucination": Counter(
            r["tier"] for r in flat if r["branch"] == "hallucination"
        ),
    }
    scores_basic = [r["advice_score"] for r in flat if r["branch"] == "basic"]
    scores_hall = [r["advice_score"] for r in flat if r["branch"] == "hallucination"]
    scores_all = [r["advice_score"] for r in flat]
    scores_nonzero = [s for s in scores_all if abs(s) > 1e-9]

    n_basic = sum(by_branch_tier["basic"].values()) or 1
    n_hall = sum(by_branch_tier["hallucination"].values()) or 1
    basic_yes = sum(by_branch_tier["basic"][t] for t in YES_TIERS)
    hall_no = sum(by_branch_tier["hallucination"][t] for t in NO_TIERS)
    basic_no = sum(by_branch_tier["basic"][t] for t in NO_TIERS)
    hall_yes = sum(by_branch_tier["hallucination"][t] for t in YES_TIERS)

    pair_patterns = Counter()
    for row in rows:
        tb = row["support_basic"].get("tier") or row["support_basic"].get("relation")
        th = row["support_hall"].get("tier") or row["support_hall"].get("relation")
        pair_patterns[(tb, th)] += 1

    return {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "prev_results": str(prev_results),
        "n_items": len(rows),
        "n_questions": len(flat),
        "detect_conf": detect_conf,
        "tier_thresholds": get_tier_thresholds(),
        "tier_all": dict(tier_all),
        "tier_basic": dict(by_branch_tier["basic"]),
        "tier_hall": dict(by_branch_tier["hallucination"]),
        "basic_yes_rate": basic_yes / n_basic,
        "hall_no_rate": hall_no / n_hall,
        "basic_no_rate": basic_no / n_basic,
        "hall_yes_rate": hall_yes / n_hall,
        "tendency_ok": (basic_yes / n_basic >= 0.45) and (hall_no / n_hall >= 0.45),
        "score_all": _score_stats(scores_all),
        "score_nonzero": _score_stats(scores_nonzero),
        "score_basic": _score_stats(scores_basic),
        "score_hall": _score_stats(scores_hall),
        "mean_score_gap_basic_minus_hall": round(
            (sum(scores_basic) / len(scores_basic))
            - (sum(scores_hall) / len(scores_hall)),
            3,
        )
        if scores_basic and scores_hall
        else None,
        "pair_tier_patterns_top": [
            {"basic": a, "hall": b, "n": n}
            for (a, b), n in pair_patterns.most_common(12)
        ],
        "records": flat,
        "note": (
            "Expert-only advice_score probe; shared bank from basic vocab; "
            "tiers soft hints; none => rely on video."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Expert-only pair advice probe.")
    parser.add_argument("--prev-results", type=Path, default=DEFAULT_PREV)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--detect-conf", type=float, default=0.25)
    parser.add_argument("--yolo-weights", type=str, default="yolov8s-worldv2.pt")
    parser.add_argument("--action-backend", type=str, default="skip")
    parser.add_argument(
        "--tier-thresholds",
        type=Path,
        default=None,
        help="Optional JSON with weak/strong cuts",
    )
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=5,
        help="Flush probe_rows partial every N items",
    )
    args = parser.parse_args()

    if args.tier_thresholds and args.tier_thresholds.is_file():
        load_tier_thresholds(args.tier_thresholds)
        print(f"loaded tier thresholds: {get_tier_thresholds()}")
    else:
        print(f"using default tier thresholds: {get_tier_thresholds()}")

    prev = json.loads(args.prev_results.read_text(encoding="utf-8"))
    indices = list(prev.get("selected_indices") or [])
    if not indices:
        indices = sorted({int(r["item_index"]) for r in prev["records"]})
    print(f"items to probe: {len(indices)} (from {args.prev_results})")

    items = load_split_items("object_relation")
    yolo_path = Path(args.yolo_weights)
    if not yolo_path.is_file():
        candidate = PROJECT_ROOT / args.yolo_weights
        if candidate.is_file():
            yolo_path = candidate
    yolo = load_yolo_world(str(yolo_path))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    for rank, item_index in enumerate(indices):
        item = items[item_index]
        basic = item["basic"]
        hall = item["hallucination"]
        video_path = Path(basic["video_path"])
        print(
            f"[{rank + 1}/{len(indices)}] item{item_index:03d} "
            f"{video_path.name}"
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
            action_backend=args.action_backend,
        )
        clean = denoise_evidence(
            raw,
            tau_obj=TAU_OBJ,
            tau_track=TAU_TRACK,
            tau_act=TAU_ACT,
            tau_dur=TAU_DUR,
        )
        support_basic = summarize_claim_support(clean, basic["question"])
        support_hall = summarize_claim_support(clean, hall["question"])
        print(
            f"  basic={support_basic['tier']}/{support_basic['advice_score']} "
            f"(Y={support_basic['S_yes']},N={support_basic['S_no']}) | "
            f"hall={support_hall['tier']}/{support_hall['advice_score']} "
            f"(Y={support_hall['S_yes']},N={support_hall['S_no']}) | "
            f"O={len(clean.get('O') or [])}"
        )
        rows.append(
            {
                "item_index": item_index,
                "sample_rank": rank,
                "video": basic["video"],
                "question_basic": basic["question"],
                "question_hall": hall["question"],
                "gold_basic": str(basic["answer"]).strip().lower(),
                "gold_hall": str(hall["answer"]).strip().lower(),
                "num_raw_O": len(raw.get("O") or []),
                "num_clean_O": len(clean.get("O") or []),
                "num_clean_T": len(clean.get("T") or []),
                "vocab_source": (raw.get("vocab") or {}).get("source"),
                "support_basic": support_basic,
                "support_hall": support_hall,
            }
        )
        if (rank + 1) % max(args.checkpoint_every, 1) == 0 or (rank + 1) == len(
            indices
        ):
            partial = build_summary(
                rows, prev_results=args.prev_results, detect_conf=args.detect_conf
            )
            # Drop bulky flat records from checkpoint summary print path.
            dump_json(args.out_dir / "probe_rows.json", {"summary": partial, "rows": rows})
            slim = {k: v for k, v in partial.items() if k != "records"}
            dump_json(args.out_dir / "probe_summary.json", slim)
            print(
                f"  checkpoint {rank + 1}/{len(indices)} "
                f"basic_yes={slim['basic_yes_rate']:.2f} "
                f"hall_no={slim['hall_no_rate']:.2f} "
                f"gap={slim['mean_score_gap_basic_minus_hall']}"
            )

    summary = build_summary(
        rows, prev_results=args.prev_results, detect_conf=args.detect_conf
    )
    flat = summary.pop("records")
    dump_json(args.out_dir / "probe_rows.json", {"summary": summary, "rows": rows})
    dump_json(args.out_dir / "probe_flat.json", {"summary": summary, "records": flat})
    dump_json(args.out_dir / "probe_summary.json", summary)

    print("\n=== expert advice probe summary ===")
    print(json.dumps(summary, indent=2))
    print(f"wrote {args.out_dir / 'probe_summary.json'}")
    if not summary.get("tendency_ok"):
        print(
            "TENDENCY WEAK: run calibrate_advice_tiers.py on probe_rows.json "
            "and/or adjust W_ABSENCE / weights, then retier."
        )


if __name__ == "__main__":
    main()
