# Summary: Retune advice-score tier cuts from a saved expert probe without YOLO.

"""Grid-search weak/strong thresholds so basic leans yes and hall leans no."""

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

from evidence_pipeline.pair_contrast import (
    assign_tier,
    save_tier_thresholds,
)


YES_TIERS = frozenset({"weak_yes", "strong_yes"})
NO_TIERS = frozenset({"weak_no", "strong_no"})


def _score_thresholds(rows: list[dict], weak: float, strong: float) -> dict:
    cuts = {"weak": weak, "strong": strong}
    basic_yes = basic_no = hall_yes = hall_no = basic_n = hall_n = 0
    none_n = 0
    for row in rows:
        for branch, key in (("basic", "support_basic"), ("hallucination", "support_hall")):
            support = row[key]
            score = float(support.get("advice_score", support.get("support_score", 0.0)))
            tier = assign_tier(score, thresholds=cuts)
            if branch == "basic":
                basic_n += 1
                basic_yes += int(tier in YES_TIERS)
                basic_no += int(tier in NO_TIERS)
            else:
                hall_n += 1
                hall_yes += int(tier in YES_TIERS)
                hall_no += int(tier in NO_TIERS)
            none_n += int(tier == "none")
    basic_yes_rate = basic_yes / max(basic_n, 1)
    hall_no_rate = hall_no / max(hall_n, 1)
    basic_no_rate = basic_no / max(basic_n, 1)
    hall_yes_rate = hall_yes / max(hall_n, 1)
    # Primary: basic→yes and hall→no; penalize flipped lean.
    objective = (
        basic_yes_rate
        + hall_no_rate
        - 0.75 * basic_no_rate
        - 0.75 * hall_yes_rate
    )
    return {
        "weak": weak,
        "strong": strong,
        "objective": round(objective, 4),
        "basic_yes_rate": round(basic_yes_rate, 4),
        "hall_no_rate": round(hall_no_rate, 4),
        "basic_no_rate": round(basic_no_rate, 4),
        "hall_yes_rate": round(hall_yes_rate, 4),
        "none_rate": round(none_n / max(basic_n + hall_n, 1), 4),
        "gap_basic_yes_minus_hall_yes": round(basic_yes_rate - hall_yes_rate, 4),
        "gap_hall_no_minus_basic_no": round(hall_no_rate - basic_no_rate, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate advice tier thresholds.")
    parser.add_argument(
        "--probe-rows",
        type=Path,
        required=True,
        help="probe_rows.json from run_pair_support_probe.py",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        required=True,
        help="Where to write chosen thresholds + grid summary",
    )
    parser.add_argument(
        "--min-basic-yes",
        type=float,
        default=0.45,
        help="Minimum basic yes-tier rate to accept a cut",
    )
    parser.add_argument(
        "--min-hall-no",
        type=float,
        default=0.45,
        help="Minimum hall no-tier rate to accept a cut",
    )
    parser.add_argument(
        "--max-none",
        type=float,
        default=0.70,
        help="Reject cuts that leave too many questions as none",
    )
    args = parser.parse_args()

    payload = json.loads(args.probe_rows.read_text(encoding="utf-8"))
    rows = payload["rows"]
    weak_grid = [round(x * 0.05, 2) for x in range(2, 15)]  # 0.10 .. 0.70
    strong_grid = [round(x * 0.05, 2) for x in range(4, 25)]  # 0.20 .. 1.20

    candidates: list[dict] = []
    for weak, strong in product(weak_grid, strong_grid):
        if strong <= weak + 0.049:
            continue
        metrics = _score_thresholds(rows, weak, strong)
        metrics["accepted"] = (
            metrics["basic_yes_rate"] >= args.min_basic_yes
            and metrics["hall_no_rate"] >= args.min_hall_no
            and metrics["none_rate"] <= args.max_none
        )
        candidates.append(metrics)

    accepted = [c for c in candidates if c["accepted"]]
    pool = accepted or candidates
    # Prefer clear weak/strong separation so tiers stay semantically distinct.
    pool.sort(
        key=lambda m: (
            m["objective"],
            m["gap_basic_yes_minus_hall_yes"],
            m["gap_hall_no_minus_basic_no"],
            m["strong"] - m["weak"],
            -m["none_rate"],
        ),
        reverse=True,
    )
    best = pool[0]
    thr_path = args.out_json.parent / "advice_tier_thresholds.json"
    save_tier_thresholds(thr_path, {"weak": best["weak"], "strong": best["strong"]})

    summary = {
        "n_rows": len(rows),
        "n_grid": len(candidates),
        "n_accepted": len(accepted),
        "constraints": {
            "min_basic_yes": args.min_basic_yes,
            "min_hall_no": args.min_hall_no,
            "max_none": args.max_none,
        },
        "best": best,
        "top5": pool[:5],
        "thresholds_path": str(thr_path),
        "note": (
            "Retier only; advice_score in probe_rows is unchanged. "
            "basic should lean yes-tiers; hallucination should lean no-tiers."
        ),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"wrote {args.out_json}")
    print(f"thresholds -> {thr_path}")


if __name__ == "__main__":
    main()
