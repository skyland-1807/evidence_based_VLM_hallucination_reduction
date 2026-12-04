# Summary: Re-run evidence-prefix on prior relation wrongs with R clues enabled.

"""Compare old vs new answers on relation-type questions that failed before."""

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
from datetime import datetime, timezone

import torch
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
from evidence_pipeline.build_evidence import build_raw_evidence, load_yolo_world
from evidence_pipeline.filter_evidence import (
    TAU_ACT,
    TAU_DUR,
    TAU_OBJ,
    TAU_SEL,
    TAU_TRACK,
    TOP_K,
    denoise_evidence,
    select_for_question,
)
from evidence_pipeline.prefix import build_prefix
from evidence_pipeline.preprocess import probe_video


def _release_accelerator_cache() -> None:
    """Free fragmented XPU/CUDA cache between YOLO and Qwen steps."""
    gc.collect()
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        torch.xpu.empty_cache()
    elif torch.cuda.is_available():
        torch.cuda.empty_cache()


PROJECT_ROOT = project_root()
PREV_RESULTS = PROJECT_ROOT / "temp" / "evidence_prefix_eval_200q" / "results.json"
DATA_JSON = (
    PROJECT_ROOT
    / "dataset"
    / "VideoHallucer"
    / "object_relation"
    / "object_relation.json"
)
VIDEO_DIR = (
    PROJECT_ROOT / "dataset" / "VideoHallucer" / "object_relation" / "videos"
)
DEFAULT_OUT_DIR = PROJECT_ROOT / "temp" / "evidence_prefix_relation_retest"


def dump_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Retest prior relation wrongs.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Directory for this retest run.",
    )
    parser.add_argument(
        "--detect-conf",
        type=float,
        default=0.25,
        help="YOLO-World confidence threshold (method 4 uses 0.15).",
    )
    args = parser.parse_args()
    out_dir: Path = args.out_dir

    prev = json.loads(PREV_RESULTS.read_text(encoding="utf-8"))
    items = json.loads(DATA_JSON.read_text(encoding="utf-8"))
    targets = []
    for row in prev["records"]:
        if row.get("correct"):
            continue
        dtype = items[row["item_index"]].get("type")
        if dtype != "relation":
            continue
        targets.append(row)
    print(f"relation wrongs to retest: {len(targets)}")
    print(f"out_dir={out_dir} detect_conf={args.detect_conf}")

    device, dtype = choose_device()
    print(f"device={device} dtype={dtype}")
    # Prefer project-root weights so cwd does not trigger a GitHub download.
    yolo_weights = PROJECT_ROOT / "yolov8s-worldv2.pt"
    yolo = load_yolo_world(
        str(yolo_weights) if yolo_weights.is_file() else "yolov8s-worldv2.pt"
    )
    processor = AutoProcessor.from_pretrained(str(MODEL_DIR), trust_remote_code=True)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        str(MODEL_DIR), torch_dtype=dtype, trust_remote_code=True
    ).to(device)
    model.eval()

    frame_cache: dict[str, tuple[list, float]] = {}
    new_rows = []
    fixed = 0
    still_wrong = 0
    with_r = 0

    for index, old in enumerate(targets):
        item_index = old["item_index"]
        branch = old["branch"]
        gold = old["correct_answer"]
        question = old["question"]
        video_name = old["video"]
        video_path = VIDEO_DIR / video_name
        print(f"\n[{index + 1}/{len(targets)}] item{item_index:03d} {branch}")
        print(f"  Q: {question}")
        print(f"  old pred={old['llm_answer']} gold={gold}")

        meta = probe_video(video_path)
        raw = build_raw_evidence(
            video_path=video_path,
            meta=meta,
            question=question,
            yolo_model=yolo,
            detect_stride=8,
            detect_conf=args.detect_conf,
            use_llm_vocab=True,
            action_backend="skip",
            action_device=device,
        )
        _release_accelerator_cache()
        clean = denoise_evidence(
            raw,
            tau_obj=TAU_OBJ,
            tau_track=TAU_TRACK,
            tau_act=TAU_ACT,
            tau_dur=TAU_DUR,
        )
        selected = select_for_question(
            clean,
            question=question,
            top_k=TOP_K,
            tau_sel=TAU_SEL,
            vocab=raw.get("vocab"),
        )
        prefix = build_prefix(selected, question)
        n_r = len(selected.get("R") or [])
        if n_r:
            with_r += 1

        vocab = raw.get("vocab") or {}
        key = str(video_path)
        if key not in frame_cache:
            frame_cache[key] = sample_frames(video_path, NUM_FRAMES)
        frames, fps = frame_cache[key]
        _release_accelerator_cache()
        try:
            raw_text = generate_from_frames(
                model,
                processor,
                device,
                frames,
                fps,
                prefix + "\nAnswer with yes or no only.",
                max_pixels=MAX_PIXELS,
                answer_instruction="",
            )
        except torch.OutOfMemoryError:
            print("  [oom] retrying generate after cache clear")
            _release_accelerator_cache()
            raw_text = generate_from_frames(
                model,
                processor,
                device,
                frames,
                fps,
                prefix + "\nAnswer with yes or no only.",
                max_pixels=MAX_PIXELS,
                answer_instruction="",
            )
        _release_accelerator_cache()
        pred = parse_yes_no(raw_text)
        ok = pred == gold
        if ok:
            fixed += 1
        else:
            still_wrong += 1
        rel_preview = selected.get("R") or []
        print(
            f"  new pred={pred} ok={ok} R={n_r} "
            f"O_raw={len(raw.get('O') or [])} "
            f"forced={vocab.get('source')} "
            f"inferred={[r.get('inferred_predicate') for r in rel_preview]} "
            f"agrees={[r.get('agrees_with_question') for r in rel_preview]} "
            f"pair="
            f"{[(r.get('subject_category'), r.get('object_category')) for r in rel_preview]}"
        )
        new_rows.append(
            {
                "item_index": item_index,
                "branch": branch,
                "video": video_name,
                "question": question,
                "gold": gold,
                "old_pred": old["llm_answer"],
                "new_pred": pred,
                "old_correct": False,
                "new_correct": ok,
                "num_R": n_r,
                "num_raw_O": len(raw.get("O") or []),
                "vocab_source": vocab.get("source"),
                "vocab_classes": vocab.get("classes"),
                "R": rel_preview,
                "prefix_chars": len(prefix),
                "llm_raw": raw_text,
                "detect_conf": args.detect_conf,
            }
        )

    summary = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "n_retested": len(targets),
        "fixed": fixed,
        "still_wrong": still_wrong,
        "fix_rate": fixed / len(targets) if targets else None,
        "with_relation_clue": with_r,
        "old_all_wrong": len(targets),
        "new_acc_on_subset": fixed / len(targets) if targets else None,
        "detect_conf": args.detect_conf,
        "method_note": "forced question args in open vocab; optional lower detect_conf",
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    dump_json(out_dir / "relation_retest_results.json", {"summary": summary, "rows": new_rows})
    dump_json(out_dir / "relation_retest_summary.json", summary)
    print("\n=== relation retest summary ===")
    print(json.dumps(summary, indent=2))
    print(f"wrote {out_dir / 'relation_retest_summary.json'}")


if __name__ == "__main__":
    main()
