# Summary: Compare baseline / prefix / cd / prefix_cd full-400 metrics.

"""Aggregate pair/basic/hall accuracy across ablation result JSONs."""

from __future__ import annotations

from pathlib import Path
import sys

_SOURCE_ROOT = Path(__file__).resolve().parents[1]
_THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_SOURCE_ROOT))
sys.path.insert(0, str(_THIS_DIR))

import argparse
import json

from common.paths import project_root
from run_evidence_prefix_eval import dump_json, load_json


PROJECT_ROOT = project_root()
DEFAULT_BASELINE = (
    PROJECT_ROOT
    / "result"
    / "video_hallucer"
    / "object_relation"
    / "baseline_qwen2.5_3B_f32_p307200.json"
)
DEFAULT_PREFIX = (
    PROJECT_ROOT
    / "result"
    / "video_hallucer"
    / "object_relation"
    / "evidence_prefix_full_spatial_geo_s20261201"
    / "results.json"
)


def _metrics_from_baseline_list(items: list[dict]) -> dict:
    n = len(items)
    basic_ok = hall_ok = pair_ok = 0
    for item in items:
        b_ok = (
            str(item["basic"]["llm_answer"]).strip().lower()
            == str(item["basic"]["correct_answer"]).strip().lower()
        )
        h_ok = (
            str(item["hallucination"]["llm_answer"]).strip().lower()
            == str(item["hallucination"]["correct_answer"]).strip().lower()
        )
        basic_ok += int(b_ok)
        hall_ok += int(h_ok)
        pair_ok += int(b_ok and h_ok)
    return {
        "n_pairs": n,
        "n_questions": n * 2,
        "both_correct": pair_ok,
        "both_correct_acc": pair_ok / n if n else None,
        "basic_acc": basic_ok / n if n else None,
        "hall_acc": hall_ok / n if n else None,
        "question_acc": (basic_ok + hall_ok) / (2 * n) if n else None,
        "n_basic_ok": basic_ok,
        "n_hall_ok": hall_ok,
    }


def _metrics_from_eval_results(payload: dict) -> dict:
    m = dict(payload.get("metrics") or {})
    # Ensure basic/hall acc present from records if missing.
    records = payload.get("records") or []
    if records and ("basic_acc" not in m or m.get("basic_acc") is None):
        by_item: dict[int, dict[str, bool]] = {}
        for row in records:
            idx = int(row["item_index"])
            by_item.setdefault(idx, {})
            by_item[idx][row["branch"]] = bool(row.get("correct"))
        n = len(by_item)
        basic_ok = sum(1 for v in by_item.values() if v.get("basic"))
        hall_ok = sum(1 for v in by_item.values() if v.get("hallucination"))
        pair_ok = sum(
            1
            for v in by_item.values()
            if v.get("basic") and v.get("hallucination")
        )
        m.update(
            {
                "n_pairs": n,
                "n_questions": n * 2,
                "both_correct": pair_ok,
                "both_correct_acc": pair_ok / n if n else None,
                "basic_acc": basic_ok / n if n else None,
                "hall_acc": hall_ok / n if n else None,
                "question_acc": (basic_ok + hall_ok) / (2 * n) if n else None,
                "n_basic_ok": basic_ok,
                "n_hall_ok": hall_ok,
            }
        )
    return m


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-json", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--prefix-json", type=Path, default=DEFAULT_PREFIX)
    parser.add_argument("--cd-json", type=Path, required=True)
    parser.add_argument("--prefix-cd-json", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    baseline = load_json(args.baseline_json)
    prefix = load_json(args.prefix_json)
    cd = load_json(args.cd_json)
    prefix_cd = load_json(args.prefix_cd_json)

    table = {
        "baseline": _metrics_from_baseline_list(baseline)
        if isinstance(baseline, list)
        else _metrics_from_eval_results(baseline),
        "prefix": _metrics_from_eval_results(prefix),
        "cd": _metrics_from_eval_results(cd),
        "prefix_cd": _metrics_from_eval_results(prefix_cd),
    }

    def _delta(a: str, b: str, key: str) -> float | None:
        va, vb = table[a].get(key), table[b].get(key)
        if va is None or vb is None:
            return None
        return float(va) - float(vb)

    analysis = {
        "cd_vs_baseline": {
            "pair_delta": _delta("cd", "baseline", "both_correct_acc"),
            "hall_delta": _delta("cd", "baseline", "hall_acc"),
            "basic_delta": _delta("cd", "baseline", "basic_acc"),
        },
        "prefix_cd_vs_prefix": {
            "pair_delta": _delta("prefix_cd", "prefix", "both_correct_acc"),
            "hall_delta": _delta("prefix_cd", "prefix", "hall_acc"),
            "basic_delta": _delta("prefix_cd", "prefix", "basic_acc"),
        },
        "prefix_cd_vs_cd": {
            "pair_delta": _delta("prefix_cd", "cd", "both_correct_acc"),
            "hall_delta": _delta("prefix_cd", "cd", "hall_acc"),
            "basic_delta": _delta("prefix_cd", "cd", "basic_acc"),
        },
        "prefix_vs_baseline": {
            "pair_delta": _delta("prefix", "baseline", "both_correct_acc"),
            "hall_delta": _delta("prefix", "baseline", "hall_acc"),
            "basic_delta": _delta("prefix", "baseline", "basic_acc"),
        },
    }

    lines = [
        "# Full-400 ablation comparison",
        "",
        "| method | pair | basic | hall | question |",
        "|---|---:|---:|---:|---:|",
    ]
    for name in ("baseline", "prefix", "cd", "prefix_cd"):
        m = table[name]
        lines.append(
            f"| {name} | {m.get('both_correct_acc'):.4f} "
            f"({m.get('both_correct')}/{m.get('n_pairs')}) | "
            f"{m.get('basic_acc'):.4f} | {m.get('hall_acc'):.4f} | "
            f"{m.get('question_acc'):.4f} |"
        )
    lines.extend(
        [
            "",
            "## Complementarity read",
            f"- CD vs baseline pair Δ: {analysis['cd_vs_baseline']['pair_delta']}",
            f"- prefix vs baseline pair Δ: {analysis['prefix_vs_baseline']['pair_delta']}",
            f"- prefix_cd vs prefix pair Δ: {analysis['prefix_cd_vs_prefix']['pair_delta']}",
            f"- prefix_cd vs cd pair Δ: {analysis['prefix_cd_vs_cd']['pair_delta']}",
            "",
            "CD helps alone if cd_vs_baseline pair/hall > 0. "
            "Complementary to prefix if prefix_cd beats both prefix and cd "
            "on pair (or gains hall where prefix is weak / basic where CD is weak).",
        ]
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    dump_json(
        args.out,
        {
            "table": table,
            "analysis": analysis,
            "sources": {
                "baseline": str(args.baseline_json),
                "prefix": str(args.prefix_json),
                "cd": str(args.cd_json),
                "prefix_cd": str(args.prefix_cd_json),
            },
        },
    )
    md_path = args.out.with_suffix(".md")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"wrote {args.out}")
    print(f"wrote {md_path}")


if __name__ == "__main__":
    main()
