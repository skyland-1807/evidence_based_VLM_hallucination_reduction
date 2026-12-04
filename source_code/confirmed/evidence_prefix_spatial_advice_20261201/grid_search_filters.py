# Summary: Grid-search denoise/select thresholds with champion baseline update.

"""Sweep filter thresholds on cached E_raw; keep the best LLM accuracy.

Protocol (as agreed):
  - top_k fixed at 20 (selected |O|+|T|+|A| <= 20).
  - Tune on the first N items from the raw manifest (default 10).
  - Start from an initial baseline config; if a candidate scores strictly
    better on acc_all (tie-break: higher acc_hall, then shorter prefixes),
    replace the champion. Final best_cfg.json is the last champion.
"""

from __future__ import annotations

from pathlib import Path
import sys

_SOURCE_ROOT = Path(__file__).resolve().parents[1]
_THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_SOURCE_ROOT))
sys.path.insert(0, str(_THIS_DIR))

import argparse
import csv
import itertools
import json
from datetime import datetime, timezone
from typing import Any

from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from common.paths import project_root
from common.qwen_vl_infer import (
    MAX_PIXELS,
    MODEL_DIR,
    NUM_FRAMES,
    choose_device,
    generate_from_frames,
    parse_yes_no,
    sample_frames,
)
from evidence_pipeline.filter_evidence import (
    TAU_ACT,
    TAU_DUR,
    TAU_EVENT_IOU,
    TAU_OBJ,
    TAU_SEL,
    TAU_TRACK,
    TOP_K,
    denoise_evidence,
    select_for_question,
)
from evidence_pipeline.prefix import build_prefix


PROJECT_ROOT = project_root()
DEFAULT_RAW_DIR = PROJECT_ROOT / "temp" / "evidence_grid" / "raw"
DEFAULT_OUT_DIR = PROJECT_ROOT / "temp" / "evidence_grid"


def dump_json(path: Path, payload: dict) -> None:
    """Write UTF-8 JSON with stable indentation."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def load_manifest(raw_dir: Path) -> dict[str, Any]:
    """Load cache manifest written by cache_raw_evidence.py."""
    path = raw_dir / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError(
            f"missing {path}; run cache_raw_evidence.py first"
        )
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_raw_bank(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def default_grid() -> list[dict[str, float | int]]:
    """Compact grid; top_k fixed; tau_track tied to tau_obj to cut cost."""
    tau_objs = (0.20, 0.30, 0.40)
    tau_acts = (0.05, 0.15)
    tau_sels = (0.05, 0.50, 1.00)
    configs: list[dict[str, float | int]] = []
    for tau_obj, tau_act, tau_sel in itertools.product(tau_objs, tau_acts, tau_sels):
        configs.append(
            {
                "tau_obj": float(tau_obj),
                "tau_track": float(tau_obj),
                "tau_act": float(tau_act),
                "tau_dur": float(TAU_DUR),
                "tau_event_iou": float(TAU_EVENT_IOU),
                "top_k": int(TOP_K),
                "tau_sel": float(tau_sel),
            }
        )
    return configs


def shortlist_from_stage_a(
    stage_a_summaries: list[dict[str, Any]],
    *,
    baseline: dict[str, float | int],
    max_llm_configs: int = 12,
) -> list[dict[str, float | int]]:
    """Keep baseline + densest non-empty Stage-A configs for LLM evaluation."""
    base_key = cfg_id(baseline)
    kept: list[dict[str, float | int]] = [baseline]
    seen = {base_key}
    ranked = []
    for summary in stage_a_summaries:
        cfg = summary["cfg"]
        key = cfg_id(cfg)
        if key in seen:
            continue
        # Hallucination branches often have empty banks (~0.3-0.4 overall).
        if float(summary["empty_rate"]) > 0.50:
            continue
        if float(summary["mean_n_total"]) < 0.5:
            continue
        if float(summary["mean_n_total"]) > float(cfg["top_k"]) + 1e-6:
            continue
        # Prefer moderate density, then shorter prefixes.
        target = 8.0
        ranked.append(
            (
                abs(float(summary["mean_n_total"]) - target),
                float(summary["mean_prefix_chars"]),
                cfg,
            )
        )
    ranked.sort(key=lambda row: (row[0], row[1]))
    for _, _, cfg in ranked:
        key = cfg_id(cfg)
        if key in seen:
            continue
        kept.append(cfg)
        seen.add(key)
        if len(kept) >= max_llm_configs:
            break
    return kept


def baseline_config() -> dict[str, float | int]:
    """Initial champion: current module defaults with top_k=20."""
    return {
        "tau_obj": float(TAU_OBJ),
        "tau_track": float(TAU_TRACK),
        "tau_act": float(TAU_ACT),
        "tau_dur": float(TAU_DUR),
        "tau_event_iou": float(TAU_EVENT_IOU),
        "top_k": int(TOP_K),
        "tau_sel": float(TAU_SEL),
    }


def cfg_id(cfg: dict[str, float | int]) -> str:
    return (
        f"obj{cfg['tau_obj']:.2f}_tr{cfg['tau_track']:.2f}_"
        f"act{cfg['tau_act']:.2f}_sel{cfg['tau_sel']:.2f}_k{int(cfg['top_k'])}"
    )


def apply_filter(
    raw_bank: dict[str, Any],
    question: str,
    cfg: dict[str, float | int],
) -> tuple[dict[str, Any], str]:
    """Denoise + select + prefix for one cached bank."""
    clean = denoise_evidence(
        raw_bank,
        tau_obj=float(cfg["tau_obj"]),
        tau_track=float(cfg["tau_track"]),
        tau_act=float(cfg["tau_act"]),
        tau_dur=float(cfg["tau_dur"]),
        tau_event_iou=float(cfg["tau_event_iou"]),
    )
    selected = select_for_question(
        clean,
        question=question,
        top_k=int(cfg["top_k"]),
        tau_sel=float(cfg["tau_sel"]),
        vocab=raw_bank.get("vocab"),
    )
    prefix = build_prefix(selected, question)
    return selected, prefix


def evidence_stats(selected: dict[str, Any], prefix: str) -> dict[str, Any]:
    n_o = len(selected.get("O", []))
    n_t = len(selected.get("T", []))
    n_a = len(selected.get("A", []))
    return {
        "n_O": n_o,
        "n_T": n_t,
        "n_A": n_a,
        "n_total": n_o + n_t + n_a,
        "prefix_chars": len(prefix),
        "empty": (n_o + n_t + n_a) == 0,
    }


def is_better(candidate: dict[str, Any], champion: dict[str, Any]) -> bool:
    """Strict improvement rule for champion replacement."""
    if candidate["acc_all"] > champion["acc_all"]:
        return True
    if candidate["acc_all"] < champion["acc_all"]:
        return False
    if candidate["acc_hall"] > champion["acc_hall"]:
        return True
    if candidate["acc_hall"] < champion["acc_hall"]:
        return False
    return candidate["mean_prefix_chars"] < champion["mean_prefix_chars"]


def evaluate_config(
    *,
    cfg: dict[str, float | int],
    entries: list[dict[str, Any]],
    raw_banks: dict[str, dict[str, Any]],
    frame_cache: dict[str, tuple[list, float]],
    model,
    processor,
    device: str,
    run_llm: bool,
) -> dict[str, Any]:
    """Score one filter config on all cached entries."""
    rows: list[dict[str, Any]] = []
    n_correct = 0
    n_basic_ok = 0
    n_basic = 0
    n_hall_ok = 0
    n_hall = 0
    prefix_chars: list[int] = []
    empty_count = 0
    over_cap = 0

    for entry in entries:
        key = entry["raw_path"]
        raw_bank = raw_banks[key]
        question = entry["question"]
        selected, prefix = apply_filter(raw_bank, question, cfg)
        stats = evidence_stats(selected, prefix)
        prefix_chars.append(stats["prefix_chars"])
        if stats["empty"]:
            empty_count += 1
        if stats["n_total"] > int(cfg["top_k"]):
            over_cap += 1

        pred = None
        correct = None
        raw_text = None
        if run_llm:
            video_path = Path(entry["video_path"])
            cache_key = str(video_path)
            if cache_key not in frame_cache:
                frame_cache[cache_key] = sample_frames(video_path, NUM_FRAMES)
            frames, source_fps = frame_cache[cache_key]
            prompt = prefix + "\nAnswer with yes or no only."
            raw_text = generate_from_frames(
                model,
                processor,
                device,
                frames,
                source_fps,
                prompt,
                max_pixels=MAX_PIXELS,
                answer_instruction="",
            )
            pred = parse_yes_no(raw_text)
            gold = entry["correct_answer"]
            correct = pred == gold
            if correct:
                n_correct += 1
            if entry["branch"] == "basic":
                n_basic += 1
                if correct:
                    n_basic_ok += 1
            else:
                n_hall += 1
                if correct:
                    n_hall_ok += 1

        rows.append(
            {
                "item_index": entry["item_index"],
                "branch": entry["branch"],
                "question": question,
                "gold": entry["correct_answer"],
                "pred": pred,
                "correct": correct,
                "llm_raw": raw_text,
                **stats,
            }
        )

    n_total = len(entries)
    result = {
        "cfg_id": cfg_id(cfg),
        "cfg": cfg,
        "n_questions": n_total,
        "empty_rate": empty_count / max(n_total, 1),
        "over_cap_count": over_cap,
        "mean_n_total": sum(r["n_total"] for r in rows) / max(n_total, 1),
        "mean_prefix_chars": sum(prefix_chars) / max(len(prefix_chars), 1),
        "acc_all": (n_correct / n_total) if run_llm and n_total else None,
        "acc_basic": (n_basic_ok / n_basic) if run_llm and n_basic else None,
        "acc_hall": (n_hall_ok / n_hall) if run_llm and n_hall else None,
        "n_correct": n_correct if run_llm else None,
        "rows": rows,
    }
    return result


def write_csv(path: Path, summaries: list[dict[str, Any]]) -> None:
    """Write one summary row per config (no per-question rows)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "cfg_id",
        "tau_obj",
        "tau_track",
        "tau_act",
        "tau_sel",
        "top_k",
        "acc_all",
        "acc_basic",
        "acc_hall",
        "n_correct",
        "n_questions",
        "empty_rate",
        "mean_n_total",
        "mean_prefix_chars",
        "is_champion_final",
        "became_champion",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for summary in summaries:
            cfg = summary["cfg"]
            writer.writerow(
                {
                    "cfg_id": summary["cfg_id"],
                    "tau_obj": cfg["tau_obj"],
                    "tau_track": cfg["tau_track"],
                    "tau_act": cfg["tau_act"],
                    "tau_sel": cfg["tau_sel"],
                    "top_k": cfg["top_k"],
                    "acc_all": summary.get("acc_all"),
                    "acc_basic": summary.get("acc_basic"),
                    "acc_hall": summary.get("acc_hall"),
                    "n_correct": summary.get("n_correct"),
                    "n_questions": summary.get("n_questions"),
                    "empty_rate": summary.get("empty_rate"),
                    "mean_n_total": summary.get("mean_n_total"),
                    "mean_prefix_chars": summary.get("mean_prefix_chars"),
                    "is_champion_final": summary.get("is_champion_final", False),
                    "became_champion": summary.get("became_champion", False),
                }
            )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Grid-search filter thresholds with champion baseline."
    )
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--count",
        type=int,
        default=10,
        help="Use entries whose item_index < count.",
    )
    parser.add_argument(
        "--stage",
        type=str,
        default="ab",
        choices=("a", "b", "ab"),
        help="a=evidence only; b=Qwen; ab=Stage-A shortlist then Qwen champion.",
    )
    parser.add_argument(
        "--max-configs",
        type=int,
        default=0,
        help="Optional cap on LLM configs after baseline (0=all / shortlist size).",
    )
    parser.add_argument(
        "--max-llm-configs",
        type=int,
        default=12,
        help="For stage=ab, max configs evaluated with Qwen (includes baseline).",
    )
    args = parser.parse_args()

    manifest = load_manifest(args.raw_dir)
    entries = [
        e for e in manifest["entries"] if int(e["item_index"]) < args.count
    ]
    if not entries:
        raise RuntimeError("no manifest entries in the requested item range")

    raw_banks = {e["raw_path"]: load_raw_bank(e["raw_path"]) for e in entries}
    base = baseline_config()
    grid = default_grid()
    # Ensure baseline is evaluated first, then the rest (skip duplicate).
    ordered = [base]
    base_key = cfg_id(base)
    for cfg in grid:
        if cfg_id(cfg) != base_key:
            ordered.append(cfg)

    stage_a_summaries: list[dict[str, Any]] = []
    if args.stage == "ab":
        print(f"stage=a (prefilter) questions={len(entries)} configs={len(ordered)}")
        for index, cfg in enumerate(ordered):
            result = evaluate_config(
                cfg=cfg,
                entries=entries,
                raw_banks=raw_banks,
                frame_cache={},
                model=None,
                processor=None,
                device="cpu",
                run_llm=False,
            )
            summary = {k: v for k, v in result.items() if k != "rows"}
            summary["became_champion"] = False
            stage_a_summaries.append(summary)
            print(
                f"  [A {index + 1}/{len(ordered)}] {cfg_id(cfg)} "
                f"empty={summary['empty_rate']:.2f} "
                f"mean_n={summary['mean_n_total']:.1f}"
            )
        dump_json(
            args.out_dir / "stage_a_results.json",
            {
                "created_at": datetime.now(timezone.utc).isoformat(),
                "stage": "a",
                "count_items": args.count,
                "n_questions": len(entries),
                "n_configs": len(ordered),
                "summaries": stage_a_summaries,
            },
        )
        write_csv(args.out_dir / "stage_a_metrics.csv", stage_a_summaries)
        ordered = shortlist_from_stage_a(
            stage_a_summaries,
            baseline=base,
            max_llm_configs=args.max_llm_configs,
        )
        print(f"shortlisted {len(ordered)} configs for stage=b")

    if args.max_configs > 0:
        ordered = ordered[: args.max_configs]

    run_llm = args.stage in ("b", "ab")
    model = None
    processor = None
    device = "cpu"
    if run_llm:
        if not MODEL_DIR.is_dir():
            raise FileNotFoundError(f"model directory not found: {MODEL_DIR}")
        device, dtype = choose_device()
        print(f"device={device} dtype={dtype}")
        processor = AutoProcessor.from_pretrained(
            str(MODEL_DIR), trust_remote_code=True
        )
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            str(MODEL_DIR),
            torch_dtype=dtype,
            trust_remote_code=True,
        ).to(device)
        model.eval()

    frame_cache: dict[str, tuple[list, float]] = {}
    summaries: list[dict[str, Any]] = []
    champion: dict[str, Any] | None = None
    history: list[dict[str, Any]] = []

    print(
        f"stage={args.stage} questions={len(entries)} "
        f"configs={len(ordered)} top_k={TOP_K}"
    )

    for index, cfg in enumerate(ordered):
        print(f"\n[{index + 1}/{len(ordered)}] {cfg_id(cfg)}")
        result = evaluate_config(
            cfg=cfg,
            entries=entries,
            raw_banks=raw_banks,
            frame_cache=frame_cache,
            model=model,
            processor=processor,
            device=device,
            run_llm=run_llm,
        )
        became = False
        if run_llm:
            compact = {
                "cfg_id": result["cfg_id"],
                "cfg": result["cfg"],
                "acc_all": result["acc_all"],
                "acc_basic": result["acc_basic"],
                "acc_hall": result["acc_hall"],
                "mean_prefix_chars": result["mean_prefix_chars"],
                "empty_rate": result["empty_rate"],
                "mean_n_total": result["mean_n_total"],
            }
            if champion is None:
                champion = compact
                became = True
                print(
                    f"  init champion acc_all={compact['acc_all']:.3f} "
                    f"hall={compact['acc_hall']:.3f}"
                )
            elif is_better(compact, champion):
                champion = compact
                became = True
                print(
                    f"  NEW champion acc_all={compact['acc_all']:.3f} "
                    f"hall={compact['acc_hall']:.3f}"
                )
            else:
                print(
                    f"  keep champion={champion['cfg_id']} "
                    f"(cand acc_all={compact['acc_all']:.3f})"
                )
            history.append(
                {
                    "step": index,
                    "cfg_id": result["cfg_id"],
                    "became_champion": became,
                    "champion_cfg_id": champion["cfg_id"],
                    "acc_all": result["acc_all"],
                    "acc_hall": result["acc_hall"],
                }
            )
        else:
            print(
                f"  empty_rate={result['empty_rate']:.2f} "
                f"mean_n={result['mean_n_total']:.1f} "
                f"prefix={result['mean_prefix_chars']:.0f}"
            )

        summary = {
            k: v for k, v in result.items() if k != "rows"
        }
        summary["became_champion"] = became
        summary["rows"] = result["rows"]
        summaries.append(summary)

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    for summary in summaries:
        summary["is_champion_final"] = bool(
            champion and summary["cfg_id"] == champion["cfg_id"]
        )

    # Persist full results without huge duplication in CSV.
    dump_json(
        out_dir / f"stage_{args.stage}_results.json",
        {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "stage": args.stage,
            "count_items": args.count,
            "n_questions": len(entries),
            "n_configs": len(ordered),
            "champion": champion,
            "history": history,
            "summaries": [
                {k: v for k, v in s.items() if k != "rows"} for s in summaries
            ],
        },
    )
    write_csv(out_dir / f"stage_{args.stage}_metrics.csv", summaries)

    if champion is not None:
        best = {
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "selection_rule": (
                "max acc_all; tie-break higher acc_hall; "
                "then lower mean_prefix_chars"
            ),
            "cfg": champion["cfg"],
            "metrics": {
                "acc_all": champion["acc_all"],
                "acc_basic": champion["acc_basic"],
                "acc_hall": champion["acc_hall"],
                "mean_prefix_chars": champion["mean_prefix_chars"],
                "empty_rate": champion["empty_rate"],
                "mean_n_total": champion["mean_n_total"],
            },
        }
        dump_json(out_dir / "best_cfg.json", best)
        print(f"\nchampion {champion['cfg_id']}")
        print(f"wrote {out_dir / 'best_cfg.json'}")
    print(f"wrote {out_dir / f'stage_{args.stage}_metrics.csv'}")


if __name__ == "__main__":
    main()
