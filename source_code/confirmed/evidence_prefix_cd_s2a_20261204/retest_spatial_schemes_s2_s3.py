# Summary: A/B retest of spatial CD scheme2 (axis) vs scheme3 (gate) on errors.

"""Run scheme2 and scheme3 on dual-box spatial failure items; compare metrics."""

from __future__ import annotations

from pathlib import Path
import sys

_SOURCE_ROOT = Path(__file__).resolve().parents[1]
_THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_SOURCE_ROOT))
sys.path.insert(0, str(_THIS_DIR))

import argparse
import gc
import importlib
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
from run_evidence_prefix_eval import (
    _claim_action_events,
    _release_accelerator_cache,
    _vlm_yes_no,
    dump_json,
    load_json,
    load_split_items,
)


PROJECT_ROOT = project_root()
DUALBOX_RESULT = (
    PROJECT_ROOT / "temp" / "spatial_cd_dualbox_retest_s20261202" / "retest_result.json"
)
DEFAULT_OUT = PROJECT_ROOT / "temp" / "spatial_cd_s2_s3_retest_s20261202"


def _failed_spatial_indices(dualbox_path: Path) -> list[int]:
    payload = load_json(dualbox_path)
    return sorted(
        int(d["item_index"])
        for d in payload.get("details") or []
        if not d.get("pair_ok")
    )


def _contrast(logits: dict[str, float] | None) -> float | None:
    if not logits:
        return None
    return (logits["yes_logit_pos"] - logits["yes_logit_neg"]) - (
        logits["no_logit_pos"] - logits["no_logit_neg"]
    )


def _load_scheme(scheme: str):
    if scheme == "s2":
        return importlib.import_module("evidence_pipeline.contrastive_decode_s2_axis")
    if scheme in ("s2a", "s2_asymm"):
        return importlib.import_module("evidence_pipeline.contrastive_decode_s2_asymm")
    if scheme == "s3":
        return importlib.import_module("evidence_pipeline.contrastive_decode_s3_gate")
    raise ValueError(scheme)


def _cache_branch(
    *,
    scheme_mod,
    scheme: str,
    model,
    processor,
    device: str,
    frames: list,
    source_fps: float,
    duration_sec: float,
    question: str,
    selected_bank: dict,
) -> dict[str, Any]:
    prompt = f"{question.strip()}\nAnswer with yes or no only."
    frames_neg, cd_meta = scheme_mod.build_counterfactual_frames(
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
        }

    try:
        logits = scheme_mod.extract_yes_no_logit_cache(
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
        if scheme == "s3" and hasattr(scheme_mod, "attach_expert_agreement"):
            logits = scheme_mod.attach_expert_agreement(
                logits, selected_bank, question
            )
        return {
            "mode": "cd",
            "logits": logits,
            "cd_meta": cd_meta,
            "question": question,
        }
    except torch.OutOfMemoryError:
        print("  [oom] fallback")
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
        }


def _predict_branch(scheme_mod, branch: dict[str, Any], alpha: float, beta: float):
    if branch.get("mode") != "cd":
        return str(branch["fallback_pred"]), {"cd_applied": False}
    scored = scheme_mod.score_cached_yes_no(
        branch["logits"], alpha=alpha, beta=beta
    )
    return str(scored["pred"]), scored


def run_scheme(
    *,
    scheme: str,
    indices: list[int],
    items: list[dict],
    model,
    processor,
    device: str,
    yolo_model,
    dualbox_details: dict[int, dict],
    out_dir: Path,
    action_backend: str,
    detect_conf: float,
    action_conf: float,
) -> dict[str, Any]:
    scheme_mod = _load_scheme(scheme)
    alpha = float(scheme_mod.DEFAULT_CD_ALPHA)
    beta = float(scheme_mod.DEFAULT_CD_BETA)
    frame_cache: dict[str, tuple[list, float]] = {}
    caches: list[dict[str, Any]] = []
    details: list[dict[str, Any]] = []

    for rank, item_index in enumerate(indices):
        item = items[item_index]
        basic = item["basic"]
        hall = item["hallucination"]
        video_path = Path(basic["video_path"])
        print(
            f"[{scheme} {rank + 1}/{len(indices)}] item={item_index} "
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
        basic_cache = _cache_branch(
            scheme_mod=scheme_mod,
            scheme=scheme,
            model=model,
            processor=processor,
            device=device,
            frames=frames,
            source_fps=source_fps,
            duration_sec=duration_sec,
            question=basic["question"],
            selected_bank=selected_basic,
        )
        hall_cache = _cache_branch(
            scheme_mod=scheme_mod,
            scheme=scheme,
            model=model,
            processor=processor,
            device=device,
            frames=frames,
            source_fps=source_fps,
            duration_sec=duration_sec,
            question=hall["question"],
            selected_bank=selected_hall,
        )
        basic_pred, basic_score = _predict_branch(
            scheme_mod, basic_cache, alpha, beta
        )
        hall_pred, hall_score = _predict_branch(
            scheme_mod, hall_cache, alpha, beta
        )
        prev = dualbox_details.get(item_index) or {}
        row = {
            "item_index": item_index,
            "basic_q": basic["question"],
            "hall_q": hall["question"],
            "basic_pred": basic_pred,
            "hall_pred": hall_pred,
            "basic_ok": basic_pred == "yes",
            "hall_ok": hall_pred == "no",
            "pair_ok": basic_pred == "yes" and hall_pred == "no",
            "prev_basic": prev.get("basic_pred"),
            "prev_hall": prev.get("hall_pred"),
            "prev_pair_ok": prev.get("pair_ok"),
            "basic_meta": basic_cache.get("cd_meta"),
            "hall_meta": hall_cache.get("cd_meta"),
            "basic_contrast": _contrast(basic_cache.get("logits")),
            "hall_contrast": _contrast(hall_cache.get("logits")),
            "basic_score": {
                k: basic_score.get(k)
                for k in (
                    "cd_disabled",
                    "gate_reason",
                    "expert_agrees",
                    "contrast",
                )
                if isinstance(basic_score, dict)
            },
            "hall_score": {
                k: hall_score.get(k)
                for k in (
                    "cd_disabled",
                    "gate_reason",
                    "expert_agrees",
                    "contrast",
                )
                if isinstance(hall_score, dict)
            },
        }
        details.append(row)
        caches.append(
            {
                "item_index": item_index,
                "basic": basic_cache,
                "hallucination": hall_cache,
            }
        )
        print(
            f"  basic={basic_pred} hall={hall_pred} pair_ok={row['pair_ok']} "
            f"(prev pair={prev.get('pair_ok')}) "
            f"reasons="
            f"({(basic_cache.get('cd_meta') or {}).get('reason')},"
            f"{(hall_cache.get('cd_meta') or {}).get('reason')}) "
            f"hall_contrast={row['hall_contrast']}"
        )
        dump_json(
            out_dir / f"logit_cache_{scheme}.json",
            {"scheme": scheme, "caches": caches},
        )
        gc.collect()

    n = len(details)
    summary = {
        "scheme": scheme,
        "n_items": n,
        "n_pair_ok": sum(1 for d in details if d["pair_ok"]),
        "n_basic_ok": sum(1 for d in details if d["basic_ok"]),
        "n_hall_ok": sum(1 for d in details if d["hall_ok"]),
        "n_pair_gain_vs_dualbox": sum(
            1
            for d in details
            if d["pair_ok"] and d.get("prev_pair_ok") is False
        ),
        "n_pair_loss_vs_dualbox": sum(
            1
            for d in details
            if (not d["pair_ok"]) and d.get("prev_pair_ok") is True
        ),
        "n_hall_gain_vs_dualbox": sum(
            1
            for d in details
            if d["hall_ok"] and d.get("prev_hall") == "yes"
        ),
        "hall_contrast_negative": sum(
            1
            for d in details
            if d["hall_contrast"] is not None and d["hall_contrast"] < -0.05
        ),
        "s3_cd_disabled_hall": sum(
            1
            for d in details
            if (d.get("hall_score") or {}).get("cd_disabled")
        ),
    }
    payload = {"summary": summary, "details": details}
    dump_json(out_dir / f"retest_{scheme}.json", payload)
    print(
        f"[{scheme}] pair={summary['n_pair_ok']}/{n} "
        f"hall={summary['n_hall_ok']}/{n} basic={summary['n_basic_ok']}/{n} "
        f"pair_gain={summary['n_pair_gain_vs_dualbox']} "
        f"hall_gain={summary['n_hall_gain_vs_dualbox']}"
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--dualbox-result", type=Path, default=DUALBOX_RESULT)
    parser.add_argument("--yolo-weights", type=str, default="yolov8s-worldv2.pt")
    parser.add_argument("--action-backend", type=str, default="xclip")
    parser.add_argument("--detect-conf", type=float, default=0.25)
    parser.add_argument("--action-conf", type=float, default=TAU_ACT_ADVICE)
    parser.add_argument(
        "--schemes",
        type=str,
        default="s2,s3",
        help="Comma list: s2,s3",
    )
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    indices = _failed_spatial_indices(args.dualbox_result)
    dualbox = load_json(args.dualbox_result)
    dualbox_details = {
        int(d["item_index"]): d for d in dualbox.get("details") or []
    }
    print(f"spatial error indices (dualbox pair fail): {indices}")

    items = load_split_items("object_relation")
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

    results = {}
    for scheme in [s.strip() for s in args.schemes.split(",") if s.strip()]:
        results[scheme] = run_scheme(
            scheme=scheme,
            indices=indices,
            items=items,
            model=model,
            processor=processor,
            device=device,
            yolo_model=yolo_model,
            dualbox_details=dualbox_details,
            out_dir=args.out_dir,
            action_backend=args.action_backend,
            detect_conf=args.detect_conf,
            action_conf=args.action_conf,
        )

    compare = {
        "indices": indices,
        "dualbox_on_errors": {
            "n": len(indices),
            "n_pair_ok": sum(
                1
                for i in indices
                if (dualbox_details.get(i) or {}).get("pair_ok")
            ),
            "n_hall_ok": sum(
                1
                for i in indices
                if (dualbox_details.get(i) or {}).get("hall_ok")
            ),
            "n_basic_ok": sum(
                1
                for i in indices
                if (dualbox_details.get(i) or {}).get("basic_ok")
            ),
        },
        "schemes": {k: v["summary"] for k, v in results.items()},
    }
    dump_json(args.out_dir / "compare_s2_s3.json", compare)
    print("COMPARE", compare)
    print(f"wrote {args.out_dir / 'compare_s2_s3.json'}")


if __name__ == "__main__":
    main()
