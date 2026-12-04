# Summary: Smoke test one VideoHallucer object_relation clip with Qwen2.5-VL-3B.

"""Ask one object_relation item its basic and hallucination questions.

This checks that the local model can read a clip. It does not extract visual
evidence. Shared sampling/generation lives in common.qwen_vl_infer.

Run from any directory:

    python source_code/baselines/videohallucer/run_object_relation_smoke.py
    python source_code/baselines/videohallucer/run_object_relation_smoke.py --index 0
"""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.paths import project_root

import argparse
import json

from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from common.qwen_vl_infer import (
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


def load_sample(index: int) -> dict:
    """Read one object_relation item and check that its video file exists."""
    with DATA_JSON.open("r", encoding="utf-8") as handle:
        items = json.load(handle)
    if index < 0 or index >= len(items):
        raise IndexError(
            f"index {index} is outside 0..{len(items) - 1} "
            f"({len(items)} object_relation items)"
        )
    item = items[index]
    for branch in ("basic", "hallucination"):
        video_name = item[branch]["video"]
        video_path = VIDEO_DIR / video_name
        if not video_path.is_file():
            raise FileNotFoundError(f"missing video for {branch}: {video_path}")
        item[branch]["video_path"] = video_path
    return item


def ask(model, processor, device: str, video_path: Path, question: str) -> str:
    """Sample one video, then run one forward generation."""
    frames, source_fps = sample_frames(video_path, NUM_FRAMES)
    print(f"sampled frames: {len(frames)} at {source_fps:.2f} fps")
    return generate_from_frames(
        model, processor, device, frames, source_fps, question
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ask one object_relation video its basic and hallucination questions."
    )
    parser.add_argument(
        "--index",
        type=int,
        default=0,
        help="Which object_relation item to test. Default is the first item.",
    )
    args = parser.parse_args()

    if not MODEL_DIR.is_dir():
        raise FileNotFoundError(f"model folder not found: {MODEL_DIR}")
    if not DATA_JSON.is_file():
        raise FileNotFoundError(f"annotation file not found: {DATA_JSON}")

    sample = load_sample(args.index)
    device, dtype = choose_device()
    print(f"device: {device}")
    print(f"dtype: {dtype}")
    print(f"index: {args.index}")
    print(f"type: {sample.get('type', '')}")
    print(f"loading model from {MODEL_DIR}")

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_DIR,
        torch_dtype=dtype,
        attn_implementation="sdpa",
    )
    model.to(device)
    model.eval()
    processor = AutoProcessor.from_pretrained(MODEL_DIR)

    for branch in ("basic", "hallucination"):
        record = sample[branch]
        print("-" * 60)
        print(f"branch: {branch}")
        print(f"video: {record['video']}")
        print(f"question: {record['question']}")
        print(f"gold: {record['answer']}")
        raw_answer = ask(
            model,
            processor,
            device,
            record["video_path"],
            record["question"],
        )
        predicted = parse_yes_no(raw_answer)
        gold = str(record["answer"]).strip().lower()
        matched = predicted == gold
        print(f"raw: {raw_answer}")
        print(f"predicted: {predicted}")
        print(f"match: {matched}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"smoke test failed: {exc}", file=sys.stderr)
        raise
