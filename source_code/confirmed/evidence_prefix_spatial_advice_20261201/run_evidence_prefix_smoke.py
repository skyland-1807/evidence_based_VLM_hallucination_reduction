# Summary: End-to-end smoke of evidence-prefix pipeline on 3 VideoHallucer clips.

"""Run preprocess → O/T/A experts → denoise/select → prefix → Qwen2.5-VL.

Only the first three object_relation items are used. Answers and intermediate
evidence dumps are written under temp/evidence_prefix_smoke/.
"""

from __future__ import annotations

from pathlib import Path
import sys

_SOURCE_ROOT = Path(__file__).resolve().parents[1]
_THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_SOURCE_ROOT))
sys.path.insert(0, str(_THIS_DIR))  # so evidence_pipeline resolves locally
from common.paths import project_root

import argparse
import json
from datetime import datetime, timezone

import torch
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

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
from common.qwen_vl_infer import (
    MAX_PIXELS,
    MODEL_DIR,
    NUM_FRAMES,
    choose_device,
    generate_from_frames,
    parse_yes_no,
    sample_frames,
)


PROJECT_ROOT = project_root()
DATA_JSON = (
    PROJECT_ROOT
    / "dataset"
    / "VideoHallucer"
    / "object_relation"
    / "object_relation.json"
)
VIDEO_DIR = PROJECT_ROOT / "dataset" / "VideoHallucer" / "object_relation" / "videos"
DEFAULT_OUT_DIR = PROJECT_ROOT / "temp" / "evidence_prefix_smoke"
BRANCHES = ("basic", "hallucination")
SMOKE_COUNT = 3


def load_smoke_items(count: int = SMOKE_COUNT) -> list[dict]:
    """Load the first N object_relation items and attach video paths."""
    with DATA_JSON.open("r", encoding="utf-8") as handle:
        items = json.load(handle)
    if count < 1:
        raise ValueError("count must be >= 1")
    if count > len(items):
        raise ValueError(f"only {len(items)} items available, asked for {count}")
    selected = items[:count]
    for index, item in enumerate(selected):
        for branch in BRANCHES:
            video_name = item[branch]["video"]
            video_path = VIDEO_DIR / video_name
            if not video_path.is_file():
                raise FileNotFoundError(
                    f"item {index} {branch} is missing {video_path}"
                )
            item[branch]["video_path"] = video_path
    return selected


def dump_json(path: Path, payload: dict) -> None:
    """Write UTF-8 JSON with stable indentation for manual inspection."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def run_one_question(
    *,
    model,
    processor,
    device: str,
    yolo_model,
    video_path: Path,
    question: str,
    correct_answer: str,
    out_stem: Path,
    detect_stride: int,
    tau_obj: float,
    top_k: int,
    tau_sel: float,
    use_llm_vocab: bool,
    action_backend: str,
    action_device: str | None,
) -> dict:
    """Full evidence-prefix path for one (video, question) pair."""
    meta = probe_video(video_path)
    raw_bank = build_raw_evidence(
        video_path=video_path,
        meta=meta,
        question=question,
        yolo_model=yolo_model,
        detect_stride=detect_stride,
        use_llm_vocab=use_llm_vocab,
        action_backend=action_backend,
        action_device=action_device,
    )
    clean_bank = denoise_evidence(
        raw_bank,
        tau_obj=tau_obj,
        tau_track=TAU_TRACK,
        tau_act=TAU_ACT,
        tau_dur=TAU_DUR,
    )
    selected_bank = select_for_question(
        clean_bank,
        question=question,
        top_k=top_k,
        tau_sel=tau_sel,
        vocab=raw_bank.get("vocab"),
    )
    prefix = build_prefix(selected_bank, question)

    frames, source_fps = sample_frames(video_path, NUM_FRAMES)
    # Prefix already ends with [Question]; empty instruction avoids a second yes/no line.
    # Append the yes/no constraint after the rendered prefix instead.
    prompt_with_instruction = prefix + "\nAnswer with yes or no only."
    raw_text = generate_from_frames(
        model,
        processor,
        device,
        frames,
        source_fps,
        prompt_with_instruction,
        max_pixels=MAX_PIXELS,
        answer_instruction="",
    )
    pred = parse_yes_no(raw_text)
    gold = str(correct_answer).strip().lower()

    dump_json(out_stem.with_name(out_stem.name + "_raw.json"), raw_bank)
    dump_json(out_stem.with_name(out_stem.name + "_clean.json"), clean_bank)
    dump_json(out_stem.with_name(out_stem.name + "_selected.json"), selected_bank)
    out_stem.with_name(out_stem.name + "_prefix.txt").write_text(prefix, encoding="utf-8")

    vocab = raw_bank.get("vocab", {})
    return {
        "video": video_path.name,
        "question": question,
        "correct_answer": gold,
        "llm_raw": raw_text,
        "llm_answer": pred,
        "correct": pred == gold,
        "num_raw_O": len(raw_bank.get("O", [])),
        "num_clean_O": len(clean_bank.get("O", [])),
        "num_selected_O": len(selected_bank.get("O", [])),
        "num_raw_T": len(raw_bank.get("T", [])),
        "num_clean_T": len(clean_bank.get("T", [])),
        "num_selected_T": len(selected_bank.get("T", [])),
        "num_raw_A": len(raw_bank.get("A", [])),
        "num_clean_A": len(clean_bank.get("A", [])),
        "num_selected_A": len(selected_bank.get("A", [])),
        "experts": raw_bank.get("experts"),
        "vocab_source": vocab.get("source"),
        "vocab_seed_phrases": vocab.get("seed_phrases"),
        "vocab_classes": vocab.get("classes"),
        "fps": meta["fps"],
        "duration_sec": meta["duration_sec"],
        "frame_count": meta["frame_count"],
        "sampled_llm_frames": len(frames),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evidence-prefix smoke on the first 3 VideoHallucer object_relation items."
    )
    parser.add_argument("--count", type=int, default=SMOKE_COUNT, help="Number of items (default 3).")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Directory for answers and intermediate dumps.",
    )
    parser.add_argument("--detect-stride", type=int, default=8, help="YOLO every N-th frame.")
    parser.add_argument("--tau-obj", type=float, default=TAU_OBJ)
    parser.add_argument("--top-k", type=int, default=TOP_K)
    parser.add_argument("--tau-sel", type=float, default=TAU_SEL)
    parser.add_argument(
        "--yolo-weights",
        type=str,
        default="yolov8s-worldv2.pt",
        help="Ultralytics YOLO-World checkpoint id or local path.",
    )
    parser.add_argument(
        "--no-llm-vocab",
        action="store_true",
        help="Disable DeepSeek noun-phrase extraction; use local heuristics only.",
    )
    parser.add_argument(
        "--action-backend",
        type=str,
        default="auto",
        choices=("auto", "actionformer", "kinetics_sw"),
        help="Event expert backend. auto tries ActionFormer, else Kinetics SW.",
    )
    args = parser.parse_args()
    use_llm_vocab = not args.no_llm_vocab

    if not MODEL_DIR.is_dir():
        raise FileNotFoundError(f"model directory not found: {MODEL_DIR}")

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    items = load_smoke_items(args.count)

    device, dtype = choose_device()
    print(f"device={device} dtype={dtype}")
    print(f"loading YOLO-World: {args.yolo_weights}")
    yolo_model = load_yolo_world(args.yolo_weights)
    print(f"loading Video-LLM: {MODEL_DIR}")
    processor = AutoProcessor.from_pretrained(str(MODEL_DIR), trust_remote_code=True)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        str(MODEL_DIR),
        torch_dtype=dtype,
        trust_remote_code=True,
    ).to(device)
    model.eval()

    results: list[dict] = []
    for item_index, item in enumerate(items):
        print(f"\n=== item {item_index} ===")
        # object_relation shares one video across both branches.
        video_path = item["basic"]["video_path"]
        for branch in BRANCHES:
            question = item[branch]["question"]
            gold = item[branch]["answer"]
            stem = out_dir / f"item{item_index:02d}_{branch}"
            print(f"[{branch}] {question}")
            record = run_one_question(
                model=model,
                processor=processor,
                device=device,
                yolo_model=yolo_model,
                video_path=video_path,
                question=question,
                correct_answer=gold,
                out_stem=stem,
                detect_stride=args.detect_stride,
                tau_obj=args.tau_obj,
                top_k=args.top_k,
                tau_sel=args.tau_sel,
                use_llm_vocab=use_llm_vocab,
                action_backend=args.action_backend,
                action_device=device,
            )
            record["item_index"] = item_index
            record["branch"] = branch
            results.append(record)
            dump_json(stem.with_name(stem.name + "_answer.json"), record)
            print(
                f"  pred={record['llm_answer']} gold={record['correct_answer']} "
                f"O={record['num_raw_O']}→{record['num_selected_O']} "
                f"T={record['num_raw_T']}→{record['num_selected_T']} "
                f"A={record['num_raw_A']}→{record['num_selected_A']} "
                f"experts={record.get('experts')}"
            )

    summary = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "split": "object_relation",
        "count_items": args.count,
        "detect_stride": args.detect_stride,
        "tau_obj": args.tau_obj,
        "top_k": args.top_k,
        "tau_sel": args.tau_sel,
        "yolo_weights": args.yolo_weights,
        "use_llm_vocab": use_llm_vocab,
        "action_backend": args.action_backend,
        "model": str(MODEL_DIR),
        "device": device,
        "num_frames": NUM_FRAMES,
        "max_pixels": MAX_PIXELS,
        "results": results,
    }
    summary_path = out_dir / "summary.json"
    dump_json(summary_path, summary)
    print(f"\nwrote {summary_path}")
    n_ok = sum(1 for row in results if row["correct"])
    print(f"correct {n_ok}/{len(results)} question-level")


if __name__ == "__main__":
    main()
