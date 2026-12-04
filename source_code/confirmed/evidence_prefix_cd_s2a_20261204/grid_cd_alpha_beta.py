# Summary: Grid-search CD alpha/beta on a 30-item object/spatial/action calib set.

"""Tune contrastive-decoding (α, β) on a fixed 30-pair calibration set.

Selection (seed-controlled):
  - 10 existence/object questions (question_mode=object)
  - 10 spatial questions
  - 10 interaction/action questions (dataset has only 13 action pairs)

Pipeline:
  1) Run experts + V/V- once per branch; cache yes/no logits to disk.
     Empty evidence uses L3 CD fallback (center mask / full reverse).
  2) Coarse grid over α, β using cached logits only.
  3) Local refine around the best cell until the ranking stops improving.

Ranking (lexicographic maximize):
  1) pair accuracy (basic=yes AND hall=no)
  2) hall accuracy (hall=no)
  3) basic accuracy (basic=yes)
"""

from __future__ import annotations

from pathlib import Path
import sys

_SOURCE_ROOT = Path(__file__).resolve().parents[1]
_THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_SOURCE_ROOT))
sys.path.insert(0, str(_THIS_DIR))

import argparse
import gc
import json
import random
from itertools import product
from typing import Any

import torch
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from common.paths import project_root
from common.qwen_vl_infer import (
    MAX_PIXELS,
    MODEL_DIR,
    NUM_FRAMES,
    choose_device,
    parse_yes_no,
    sample_frames,
)
from evidence_pipeline.build_evidence import build_raw_evidence, load_yolo_world
from evidence_pipeline.contrastive_decode import (
    DEFAULT_CD_ALPHA,
    DEFAULT_CD_BETA,
    build_counterfactual_frames,
    extract_yes_no_logit_cache,
    score_cached_yes_no,
)
from evidence_pipeline.filter_evidence import (
    TAU_DUR,
    TAU_OBJ,
    TAU_SEL,
    TAU_TRACK,
    TOP_K,
    denoise_evidence,
    select_for_question,
)
from evidence_pipeline.pair_contrast import TAU_ACT_ADVICE
from evidence_pipeline.preprocess import probe_video
from evidence_pipeline.relation_evidence import classify_question_mode
from run_evidence_prefix_eval import (
    _claim_action_events,
    _release_accelerator_cache,
    _vlm_yes_no,
    dump_json,
    load_json,
    load_split_items,
)


PROJECT_ROOT = project_root()
DEFAULT_OUT = PROJECT_ROOT / "temp" / "cd_alpha_beta_grid_l3_s20261202"
CALIB_SEED = 20261202
N_PER_MODE = 10
CACHE_VERSION = "l3_fallback_v1"

# Coarse then local refine.
COARSE_ALPHA = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]
COARSE_BETA = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5]
REFINE_STEPS = (0.25, 0.1, 0.05)
MAX_REFINE_ROUNDS = 6


def select_calib_indices(
    items: list[dict],
    *,
    seed: int = CALIB_SEED,
    n_per_mode: int = N_PER_MODE,
) -> dict[str, list[int]]:
    """Pick up to n_per_mode indices for object / spatial / action by basic Q."""
    buckets: dict[str, list[int]] = {"object": [], "spatial": [], "action": []}
    for index, item in enumerate(items):
        mode = classify_question_mode(item["basic"]["question"])
        if mode in buckets:
            buckets[mode].append(index)

    rng = random.Random(seed)
    selected: dict[str, list[int]] = {}
    for mode, pool in buckets.items():
        if len(pool) < n_per_mode:
            raise RuntimeError(
                f"need >= {n_per_mode} {mode} items, found {len(pool)}"
            )
        picked = list(pool)
        rng.shuffle(picked)
        selected[mode] = sorted(picked[:n_per_mode])
    return selected


def _rank_key(metrics: dict[str, float]) -> tuple[float, float, float]:
    """Lexicographic key: pair > hall > basic."""
    return (
        float(metrics["n_pair_ok"]),
        float(metrics["n_hall_no"]),
        float(metrics["n_basic_yes"]),
    )


def _objective(rows: list[dict[str, Any]]) -> dict[str, float]:
    """Score one (α, β) setting over cached branches."""
    n_basic_yes = 0
    n_hall_no = 0
    n_pair_ok = 0
    n_cd_applied = 0
    n_cd_branches = 0
    for row in rows:
        if row["basic_pred"] == "yes":
            n_basic_yes += 1
        if row["hall_pred"] == "no":
            n_hall_no += 1
        if row["basic_pred"] == "yes" and row["hall_pred"] == "no":
            n_pair_ok += 1
        if row.get("basic_cd_applied") or row.get("hall_cd_applied"):
            n_cd_applied += 1
        n_cd_branches += int(bool(row.get("basic_cd_applied")))
        n_cd_branches += int(bool(row.get("hall_cd_applied")))
    return {
        # Primary scalar kept for logs; ranking uses _rank_key.
        "objective": float(n_pair_ok),
        "n_basic_yes": float(n_basic_yes),
        "n_hall_no": float(n_hall_no),
        "n_pair_ok": float(n_pair_ok),
        "n_items": float(len(rows)),
        "n_cd_applied_items": float(n_cd_applied),
        "n_cd_applied_branches": float(n_cd_branches),
        "basic_acc": float(n_basic_yes) / max(len(rows), 1),
        "hall_acc": float(n_hall_no) / max(len(rows), 1),
        "pair_acc": float(n_pair_ok) / max(len(rows), 1),
    }


def _pred_from_branch_cache(
    branch_cache: dict[str, Any],
    *,
    alpha: float,
    beta: float,
) -> tuple[str, bool]:
    """Return (pred, cd_applied) for one branch under (α, β)."""
    if branch_cache.get("mode") == "cd":
        scored = score_cached_yes_no(
            branch_cache["logits"],
            alpha=alpha,
            beta=beta,
        )
        return str(scored["pred"]), True
    return str(branch_cache["fallback_pred"]), False


def evaluate_params(
    caches: list[dict[str, Any]],
    *,
    alpha: float,
    beta: float,
) -> dict[str, Any]:
    """Evaluate one (α, β) on all cached items."""
    rows: list[dict[str, Any]] = []
    for item_cache in caches:
        basic_pred, basic_cd = _pred_from_branch_cache(
            item_cache["basic"], alpha=alpha, beta=beta
        )
        hall_pred, hall_cd = _pred_from_branch_cache(
            item_cache["hallucination"], alpha=alpha, beta=beta
        )
        rows.append(
            {
                "item_index": item_cache["item_index"],
                "mode": item_cache["mode"],
                "basic_pred": basic_pred,
                "hall_pred": hall_pred,
                "basic_cd_applied": basic_cd,
                "hall_cd_applied": hall_cd,
            }
        )
    metrics = _objective(rows)
    return {
        "alpha": float(alpha),
        "beta": float(beta),
        **metrics,
        "rows": rows,
    }


def _cache_one_branch(
    *,
    model,
    processor,
    device: str,
    frames: list,
    source_fps: float,
    duration_sec: float,
    question: str,
    selected_bank: dict,
) -> dict[str, Any]:
    """Build V- (if possible) and cache CD logits or fallback yes/no pred."""
    prompt = f"{question.strip()}\nAnswer with yes or no only."
    frames_neg, cd_meta = build_counterfactual_frames(
        frames,
        bank=selected_bank,
        question=question,
        duration_sec=duration_sec,
    )
    if frames_neg is None:
        raw = _vlm_yes_no(
            model=model,
            processor=processor,
            device=device,
            frames=frames,
            source_fps=source_fps,
            prompt=prompt,
        )
        return {
            "mode": "fallback",
            "fallback_pred": parse_yes_no(raw),
            "cd_meta": cd_meta,
            "question": question,
            "question_mode": classify_question_mode(question),
        }

    try:
        logits = extract_yes_no_logit_cache(
            model=model,
            processor=processor,
            device=device,
            frames_pos=frames,
            frames_neg=frames_neg,
            source_fps=source_fps,
            prompt=prompt,
            max_pixels=MAX_PIXELS,
        )
        _release_accelerator_cache()
        return {
            "mode": "cd",
            "logits": logits,
            "cd_meta": cd_meta,
            "question": question,
            "question_mode": classify_question_mode(question),
        }
    except torch.OutOfMemoryError:
        print("  [oom] CD logits failed; fallback single decode")
        _release_accelerator_cache()
        raw = _vlm_yes_no(
            model=model,
            processor=processor,
            device=device,
            frames=frames,
            source_fps=source_fps,
            prompt=prompt,
        )
        cd_meta = dict(cd_meta)
        cd_meta["applied"] = False
        cd_meta["reason"] = "oom_fallback"
        return {
            "mode": "fallback",
            "fallback_pred": parse_yes_no(raw),
            "cd_meta": cd_meta,
            "question": question,
            "question_mode": classify_question_mode(question),
        }


def build_logit_caches(
    *,
    indices: list[int],
    mode_by_index: dict[int, str],
    items: list[dict],
    model,
    processor,
    device: str,
    yolo_model,
    action_backend: str,
    detect_conf: float,
    action_conf: float,
    cache_path: Path,
) -> list[dict[str, Any]]:
    """Expert + VLM once per item; resume from cache_path if present."""
    if cache_path.is_file():
        payload = load_json(cache_path)
        cached = list(payload.get("caches") or [])
        have = {int(row["item_index"]) for row in cached}
        version_ok = str(payload.get("cache_version") or "") == CACHE_VERSION
        if version_ok and have == set(indices):
            print(f"reusing logit cache: {cache_path} ({len(cached)} items)")
            return cached
        print(
            f"cache mismatch (version_ok={version_ok}, "
            f"n={len(have)} vs {len(indices)}); rebuilding"
        )

    frame_cache: dict[str, tuple[list, float]] = {}
    caches: list[dict[str, Any]] = []
    for rank, item_index in enumerate(indices):
        item = items[item_index]
        basic = item["basic"]
        hall = item["hallucination"]
        video_path = Path(basic["video_path"])
        mode = mode_by_index[item_index]
        print(
            f"[{rank + 1}/{len(indices)}] item={item_index} mode={mode} "
            f"video={video_path.name}"
        )

        meta = probe_video(video_path)
        key = str(video_path)
        if key not in frame_cache:
            frame_cache[key] = sample_frames(video_path, NUM_FRAMES)
        frames, source_fps = frame_cache[key]
        duration_sec = float(
            meta.get("duration_sec")
            or max(len(frames) / max(source_fps, 1e-3), 1.0)
        )

        raw_action = "skip" if action_backend == "xclip" else action_backend
        raw_bank = build_raw_evidence(
            video_path=video_path,
            meta=meta,
            question=basic["question"],
            yolo_model=yolo_model,
            detect_stride=8,
            detect_conf=detect_conf,
            use_llm_vocab=True,
            action_backend=raw_action,
            action_device=device,
            action_conf=action_conf,
        )
        _release_accelerator_cache()
        clean_bank = denoise_evidence(
            raw_bank,
            tau_obj=TAU_OBJ,
            tau_track=TAU_TRACK,
            tau_act=action_conf,
            tau_dur=TAU_DUR,
        )
        a_basic = _claim_action_events(
            video_path=video_path,
            meta=meta,
            question=basic["question"],
            action_backend=action_backend,
            action_conf=action_conf,
            device=device,
        )
        a_hall = _claim_action_events(
            video_path=video_path,
            meta=meta,
            question=hall["question"],
            action_backend=action_backend,
            action_conf=action_conf,
            device=device,
        )
        _release_accelerator_cache()
        bank_basic = dict(clean_bank)
        bank_basic["A"] = list(a_basic)
        bank_hall = dict(clean_bank)
        bank_hall["A"] = list(a_hall)
        vocab = raw_bank.get("vocab")
        selected_basic = select_for_question(
            bank_basic,
            question=basic["question"],
            top_k=TOP_K,
            tau_sel=TAU_SEL,
            vocab=vocab,
        )
        selected_hall = select_for_question(
            bank_hall,
            question=hall["question"],
            top_k=TOP_K,
            tau_sel=TAU_SEL,
            vocab=vocab,
        )

        basic_cache = _cache_one_branch(
            model=model,
            processor=processor,
            device=device,
            frames=frames,
            source_fps=source_fps,
            duration_sec=duration_sec,
            question=basic["question"],
            selected_bank=selected_basic,
        )
        hall_cache = _cache_one_branch(
            model=model,
            processor=processor,
            device=device,
            frames=frames,
            source_fps=source_fps,
            duration_sec=duration_sec,
            question=hall["question"],
            selected_bank=selected_hall,
        )
        caches.append(
            {
                "item_index": item_index,
                "mode": mode,
                "video": video_path.name,
                "basic": basic_cache,
                "hallucination": hall_cache,
            }
        )
        dump_json(
            cache_path,
            {
                "cache_version": CACHE_VERSION,
                "n": len(caches),
                "indices": [c["item_index"] for c in caches],
                "caches": caches,
            },
        )
        print(
            f"  basic={basic_cache['mode']} hall={hall_cache['mode']} "
            f"saved {len(caches)}/{len(indices)}"
        )
        gc.collect()

    return caches


def _neighbors(
    alpha: float,
    beta: float,
    *,
    step_a: float,
    step_b: float,
) -> list[tuple[float, float]]:
    """3x3 neighborhood clipped to a sensible range."""
    alphas = [alpha - step_a, alpha, alpha + step_a]
    betas = [beta - step_b, beta, beta + step_b]
    out: list[tuple[float, float]] = []
    for a, b in product(alphas, betas):
        a = float(max(0.0, min(3.0, round(a, 6))))
        b = float(max(0.0, min(1.0, round(b, 6))))
        out.append((a, b))
    # Deduplicate.
    return sorted(set(out))


def _trial_sort_key(trial: dict[str, float]) -> tuple:
    """Prefer pair > hall > basic; break ties toward milder α/β near defaults."""
    return (
        *_rank_key(trial),
        -abs(float(trial["alpha"]) - DEFAULT_CD_ALPHA),
        -abs(float(trial["beta"]) - DEFAULT_CD_BETA),
    )


def search_local_optimum(
    caches: list[dict[str, Any]],
) -> dict[str, Any]:
    """Coarse grid then successive local refine until plateau."""
    trials: list[dict[str, Any]] = []
    best: dict[str, Any] | None = None

    def _consider(alpha: float, beta: float) -> dict[str, Any]:
        nonlocal best
        result = evaluate_params(caches, alpha=alpha, beta=beta)
        slim = {k: v for k, v in result.items() if k != "rows"}
        trials.append(slim)
        if best is None or _trial_sort_key(slim) > _trial_sort_key(best):
            best = dict(slim)
            best["rows"] = result["rows"]
        return slim

    print(
        f"coarse grid: |A|={len(COARSE_ALPHA)} |B|={len(COARSE_BETA)} "
        f"cells={len(COARSE_ALPHA) * len(COARSE_BETA)}"
    )
    for alpha, beta in product(COARSE_ALPHA, COARSE_BETA):
        slim = _consider(alpha, beta)
        print(
            f"  a={alpha:.3f} b={beta:.3f} "
            f"pair={slim['n_pair_ok']:.0f} hall_no={slim['n_hall_no']:.0f} "
            f"basic_yes={slim['n_basic_yes']:.0f}"
        )

    assert best is not None
    print(
        f"coarse best: a={best['alpha']} b={best['beta']} "
        f"pair={best['n_pair_ok']} hall={best['n_hall_no']} "
        f"basic={best['n_basic_yes']}"
    )

    for step in REFINE_STEPS:
        improved = True
        round_id = 0
        while improved and round_id < MAX_REFINE_ROUNDS:
            round_id += 1
            improved = False
            center_a, center_b = float(best["alpha"]), float(best["beta"])
            print(
                f"refine step={step} round={round_id} "
                f"center=({center_a}, {center_b})"
            )
            for alpha, beta in _neighbors(
                center_a, center_b, step_a=step, step_b=step
            ):
                if any(
                    abs(t["alpha"] - alpha) < 1e-9 and abs(t["beta"] - beta) < 1e-9
                    for t in trials
                ):
                    continue
                slim = _consider(alpha, beta)
                print(
                    f"  a={alpha:.3f} b={beta:.3f} "
                    f"pair={slim['n_pair_ok']:.0f} hall_no={slim['n_hall_no']:.0f} "
                    f"basic_yes={slim['n_basic_yes']:.0f}"
                )
            new_best = max(trials, key=_trial_sort_key)
            if (new_best["alpha"], new_best["beta"]) != (
                best["alpha"],
                best["beta"],
            ) and _trial_sort_key(new_best) > _trial_sort_key(best):
                best = evaluate_params(
                    caches, alpha=new_best["alpha"], beta=new_best["beta"]
                )
                improved = True
                print(
                    f"  improved -> a={best['alpha']} b={best['beta']} "
                    f"pair={best['n_pair_ok']} hall={best['n_hall_no']} "
                    f"basic={best['n_basic_yes']}"
                )

    return {
        "best": {k: v for k, v in best.items()},
        "trials": trials,
        "n_trials": len(trials),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--seed", type=int, default=CALIB_SEED)
    parser.add_argument("--n-per-mode", type=int, default=N_PER_MODE)
    parser.add_argument("--action-backend", type=str, default="xclip")
    parser.add_argument("--detect-conf", type=float, default=0.25)
    parser.add_argument("--action-conf", type=float, default=TAU_ACT_ADVICE)
    parser.add_argument("--yolo-weights", type=str, default="yolov8s-worldv2.pt")
    parser.add_argument(
        "--reuse-cache-only",
        action="store_true",
        help="Only run α/β search on existing logit_cache.json (no VLM).",
    )
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    items = load_split_items("object_relation")
    selected = select_calib_indices(
        items, seed=args.seed, n_per_mode=args.n_per_mode
    )
    mode_by_index: dict[int, str] = {}
    for mode, idxs in selected.items():
        for idx in idxs:
            mode_by_index[idx] = mode
    indices = sorted(mode_by_index)
    dump_json(
        args.out_dir / "calib_indices.json",
        {
            "seed": args.seed,
            "n_per_mode": args.n_per_mode,
            "selected": selected,
            "flat_indices": indices,
            "notes": {
                mode: [
                    {
                        "item_index": i,
                        "basic": items[i]["basic"]["question"],
                        "hall": items[i]["hallucination"]["question"],
                    }
                    for i in idxs
                ]
                for mode, idxs in selected.items()
            },
        },
    )
    print("calib selection:")
    for mode, idxs in selected.items():
        print(f"  {mode}: {idxs}")

    cache_path = args.out_dir / "logit_cache.json"
    if args.reuse_cache_only:
        if not cache_path.is_file():
            raise FileNotFoundError(cache_path)
        caches = list(load_json(cache_path)["caches"])
    else:
        device, dtype = choose_device()
        yolo_path = Path(args.yolo_weights)
        if not yolo_path.is_file():
            for candidate in (
                PROJECT_ROOT / args.yolo_weights,
                _THIS_DIR / args.yolo_weights,
            ):
                if candidate.is_file():
                    yolo_path = candidate
                    break
        print(f"loading YOLO {yolo_path}")
        yolo_model = load_yolo_world(str(yolo_path))
        print(f"loading VLM {MODEL_DIR} on {device}")
        processor = AutoProcessor.from_pretrained(
            str(MODEL_DIR), trust_remote_code=True
        )
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            str(MODEL_DIR),
            torch_dtype=dtype,
            trust_remote_code=True,
        ).to(device)
        model.eval()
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

    search = search_local_optimum(caches)
    best = search["best"]
    # Default baseline cell for reference.
    default_eval = evaluate_params(
        caches, alpha=DEFAULT_CD_ALPHA, beta=DEFAULT_CD_BETA
    )
    payload = {
        "objective_priority": [
            "n_pair_ok (basic=yes AND hall=no)",
            "n_hall_no",
            "n_basic_yes",
        ],
        "cache_version": CACHE_VERSION,
        "cd_fallback": "L3 center_mask / full_reverse when expert evidence empty",
        "calib": {
            "seed": args.seed,
            "n_per_mode": args.n_per_mode,
            "selected": selected,
            "flat_indices": indices,
        },
        "default_params": {
            "alpha": DEFAULT_CD_ALPHA,
            "beta": DEFAULT_CD_BETA,
            **{k: v for k, v in default_eval.items() if k != "rows"},
        },
        "best": {k: v for k, v in best.items() if k != "rows"},
        "best_rows": best.get("rows"),
        "n_trials": search["n_trials"],
        "trials": search["trials"],
    }
    out_path = args.out_dir / "grid_result.json"
    dump_json(out_path, payload)
    print(
        f"BEST alpha={best['alpha']} beta={best['beta']} "
        f"pair={best['n_pair_ok']}/{best['n_items']} "
        f"hall_no={best['n_hall_no']} basic_yes={best['n_basic_yes']} "
        f"cd_branches={best.get('n_cd_applied_branches')}"
    )
    print(
        f"DEFAULT alpha={DEFAULT_CD_ALPHA} beta={DEFAULT_CD_BETA} "
        f"pair={default_eval['n_pair_ok']}/{default_eval['n_items']} "
        f"hall_no={default_eval['n_hall_no']} "
        f"basic_yes={default_eval['n_basic_yes']}"
    )
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
