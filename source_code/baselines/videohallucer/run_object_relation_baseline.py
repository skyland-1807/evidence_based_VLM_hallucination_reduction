"""Baseline: every item in one VideoHallucer split, both questions.

This is the plain Qwen2.5-VL-3B answer, with no visual-evidence prefix and
no contrastive decoding. Each dataset item keeps its original video,
question, and type. The gold label is stored as correct_answer, and the
model label is stored as llm_answer.

Each answer is saved before the next question starts. Running the same
command again loads that checkpoint and continues at the first unfinished
question. The metric text file is written only after every item has both
answers. One item is correct only when both questions are correct. The
report also counts three answer patterns: both yes, both no, and basic no
with hallucination yes.

object_relation and temporal ask both questions about one video.
semantic_detail asks the same kind of question about two videos, so each
branch is sampled on its own file. A repeated video is still decoded once.

Run from any directory:

    python source_code/baselines/videohallucer/run_object_relation_baseline.py --split object_relation
    python source_code/baselines/videohallucer/run_object_relation_baseline.py --split temporal
    python source_code/baselines/videohallucer/run_object_relation_baseline.py --split semantic_detail
"""


from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.paths import project_root

import argparse
import json
import os
from datetime import datetime

import torch
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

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
DATASET_ROOT = PROJECT_ROOT / "dataset" / "VideoHallucer"
RESULT_ROOT = PROJECT_ROOT / "result" / "video_hallucer"
# These splits use the same question layout: one basic question and one
# hallucination question for each item. semantic_detail uses a different
# video for each question; the other two splits use one video for both.
SUPPORTED_SPLITS = ("object_relation", "temporal", "semantic_detail")
BRANCHES = ("basic", "hallucination")

# Filled in by select_split before any file is read or written.
SPLIT_NAME = "object_relation"
DATA_JSON = DATASET_ROOT / SPLIT_NAME / f"{SPLIT_NAME}.json"
VIDEO_DIR = DATASET_ROOT / SPLIT_NAME / "videos"
RESULT_DIR = RESULT_ROOT / SPLIT_NAME
RESULT_JSON = RESULT_DIR / "baseline_qwen2.5_3B.json"
RUN_FRAMES = NUM_FRAMES
RUN_MAX_PIXELS = MAX_PIXELS


def result_names(num_frames: int, max_pixels: int) -> tuple[str, str]:
    """Name each sampling setting separately.

    The early 8-frame files use baseline_qwen2.5_3B.json. Putting the frame
    count and pixel budget in every new name keeps those files intact.
    """
    tag = f"f{num_frames}_p{max_pixels}"
    return f"baseline_qwen2.5_3B_{tag}.json", f"data_qwen2.5_3B_{tag}"


def select_split(split: str, num_frames: int, max_pixels: int) -> None:
    """Point the input and output paths at one VideoHallucer split.

    object_relation, temporal, and semantic_detail use the same JSON
    layout, so the same runner can test any of those folders. The result
    folder name matches the split name.
    """
    global SPLIT_NAME, DATA_JSON, VIDEO_DIR, RESULT_DIR, RESULT_JSON
    global RUN_FRAMES, RUN_MAX_PIXELS
    if split not in SUPPORTED_SPLITS:
        raise ValueError(f"unsupported split: {split}")
    if num_frames < 2 or num_frames % 2 != 0:
        raise ValueError("num_frames must be an even integer of at least 2")
    if max_pixels < 1:
        raise ValueError("max_pixels must be positive")
    json_name, _ = result_names(num_frames, max_pixels)
    SPLIT_NAME = split
    RUN_FRAMES = num_frames
    RUN_MAX_PIXELS = max_pixels
    DATA_JSON = DATASET_ROOT / split / f"{split}.json"
    VIDEO_DIR = DATASET_ROOT / split / "videos"
    RESULT_DIR = RESULT_ROOT / split
    RESULT_JSON = RESULT_DIR / json_name


def load_items() -> list[dict]:
    """Read one split's annotations and check every video path."""
    with DATA_JSON.open("r", encoding="utf-8") as handle:
        items = json.load(handle)
    for index, item in enumerate(items):
        for branch in BRANCHES:
            video_name = item[branch]["video"]
            video_path = VIDEO_DIR / video_name
            if not video_path.is_file():
                raise FileNotFoundError(
                    f"item {index} {branch} is missing {video_path}"
                )
    return items


def checkpoint_path() -> Path:
    """Sidecar that records which sampling run the answers belong to."""
    return RESULT_JSON.with_suffix(".checkpoint.json")


def atomic_write_text(path: Path, text: str) -> None:
    """Replace a file only after the new copy has reached disk.

    A crash while the temporary file is still open leaves the previous
    checkpoint unchanged, so the next run can load it.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def load_finished_results(item_count: int) -> list[dict]:
    """Load answers saved by an earlier run of this same sampling setting.

    The checkpoint must name the same split, frame count, and pixel budget.
    A result file without a checkpoint is still accepted, so older runs can
    be continued. A file from a different setting is refused.
    """
    saved_checkpoint = None
    path = checkpoint_path()
    if path.is_file():
        with path.open("r", encoding="utf-8") as handle:
            saved_checkpoint = json.load(handle)
        expected = {
            "split": SPLIT_NAME,
            "frames": RUN_FRAMES,
            "max_pixels": RUN_MAX_PIXELS,
        }
        for key, value in expected.items():
            if saved_checkpoint.get(key) != value:
                raise ValueError(
                    f"{path} was saved with {key}={saved_checkpoint.get(key)}, "
                    f"but this command uses {key}={value}. "
                    "Repeat the original --split, --num-frames, and --max-pixels."
                )
    if not RESULT_JSON.is_file():
        return []
    with RESULT_JSON.open("r", encoding="utf-8") as handle:
        saved = json.load(handle)
    if not isinstance(saved, list):
        raise ValueError(f"{RESULT_JSON} is not a JSON list")
    if len(saved) > item_count:
        raise ValueError(
            f"{RESULT_JSON} has {len(saved)} items, but the dataset has {item_count}"
        )
    return saved


def result_is_complete(record: dict) -> bool:
    """An item is finished only when both branches have a model answer."""
    for branch in BRANCHES:
        if branch not in record or "llm_answer" not in record[branch]:
            return False
    return True


def save_checkpoint(results: list[dict], total_items: int) -> None:
    """Save every finished answer and the position of the next question.

    completed_items counts items whose two answers are both on disk.
    next_index is the dataset position the next run should continue from.
    """
    completed = 0
    while completed < len(results) and result_is_complete(results[completed]):
        completed += 1
    atomic_write_text(
        RESULT_JSON,
        json.dumps(results, ensure_ascii=False, indent=4) + "\n",
    )
    checkpoint = {
        "split": SPLIT_NAME,
        "frames": RUN_FRAMES,
        "max_pixels": RUN_MAX_PIXELS,
        "result_file": RESULT_JSON.name,
        "completed_items": completed,
        "next_index": completed,
        "total_items": total_items,
    }
    atomic_write_text(
        checkpoint_path(),
        json.dumps(checkpoint, ensure_ascii=False, indent=4) + "\n",
    )


def stored_answer(raw_text: str) -> str:
    """Store yes or no when the reply contains one; otherwise keep the text.

    Metrics need a yes/no label. Keeping an unparsed reply in the JSON
    shows that the model did not follow the requested answer format.
    """
    parsed = parse_yes_no(raw_text)
    if parsed == "unparsed":
        return raw_text.strip()
    return parsed


def branch_is_saved(record: dict, branch: str) -> bool:
    """True when this question already has an answer in the checkpoint."""
    saved = record.get(branch)
    return isinstance(saved, dict) and "llm_answer" in saved


def frames_for_video(frame_cache: dict, video_name: str):
    """Sample one video, and reuse those frames if it is asked again.

    semantic_detail gives the two questions two different files, so the
    cache key is the file name rather than the item. object_relation and
    temporal still hit this cache on the second question.
    """
    if frame_cache.get("video") != video_name:
        frame_cache["video"] = video_name
        frame_cache["sampled"] = sample_frames(VIDEO_DIR / video_name, RUN_FRAMES)
    return frame_cache["sampled"]


def answer_item(
    model,
    processor,
    device: str,
    item: dict,
    frame_cache: dict,
    record: dict,
    total_items: int,
    results: list[dict],
) -> None:
    """Ask the questions that are not in the checkpoint yet.

    Each question is sampled from its own video. After each answer, both
    the result list and the checkpoint are written, so stopping during the
    second question keeps the first answer.
    """
    record["type"] = item.get("type", "")

    for branch in BRANCHES:
        source = item[branch]
        if branch_is_saved(record, branch):
            saved = record[branch]
            if saved.get("video") != source["video"] or saved.get("question") != source["question"]:
                raise ValueError(
                    f"saved {branch} question does not match the dataset"
                )
            print(
                f"  {branch}: loaded llm={saved['llm_answer']} "
                f"correct={saved['correct_answer']}",
                flush=True,
            )
            continue
        frames, source_fps = frames_for_video(frame_cache, source["video"])
        raw_text = generate_from_frames(
            model,
            processor,
            device,
            frames,
            source_fps,
            source["question"],
            max_pixels=RUN_MAX_PIXELS,
        )
        record[branch] = {
            "video": source["video"],
            "question": source["question"],
            "llm_answer": stored_answer(raw_text),
            "correct_answer": str(source["answer"]).strip().lower(),
        }
        save_checkpoint(results, total_items)
        print(
            f"  {branch}: llm={record[branch]['llm_answer']} "
            f"correct={record[branch]['correct_answer']}",
            flush=True,
        )
        print(f"checkpoint saved: {checkpoint_path()}", flush=True)


def pair_counts(records: list[dict]) -> dict[str, int]:
    """Count pair-level outcomes. One item has two questions.

    An item is correct only when both answers match their gold labels.
    The other three counts are answer patterns, not separate scores.
    Both-yes means the model affirmed the hallucinated question as well
    as the basic one. Both-no means it rejected the true question too.
    """
    counts = {
        "both_correct": 0,
        "both_yes": 0,
        "both_no": 0,
        "basic_no_hallucination_yes": 0,
        "unparsed": 0,
    }
    for record in records:
        basic = parse_yes_no(str(record["basic"]["llm_answer"]))
        hallucinated = parse_yes_no(str(record["hallucination"]["llm_answer"]))
        basic_gold = str(record["basic"]["correct_answer"]).strip().lower()
        hallucinated_gold = str(record["hallucination"]["correct_answer"]).strip().lower()
        if basic == "unparsed" or hallucinated == "unparsed":
            counts["unparsed"] += 1
        if basic == basic_gold and hallucinated == hallucinated_gold:
            counts["both_correct"] += 1
        if basic == "yes" and hallucinated == "yes":
            counts["both_yes"] += 1
        elif basic == "no" and hallucinated == "no":
            counts["both_no"] += 1
        elif basic == "no" and hallucinated == "yes":
            counts["basic_no_hallucination_yes"] += 1
    return counts


def format_count(count: int, total: int) -> str:
    """Show a count, its fraction of the items, and the rate."""
    if total == 0:
        return f"{count}/0 (undefined)"
    return f"{count}/{total} ({count / total:.4f})"


def metric_lines(
    records: list[dict],
    split: str,
    frames: int,
    max_pixels: int,
    when: str,
) -> list[str]:
    """Build the pair-level report. Rates use the number of items."""
    total = len(records)
    counts = pair_counts(records)
    return [
        "VideoHallucer baseline",
        f"split: {split}",
        "model: Qwen2.5-VL-3B-Instruct",
        f"frames: {frames}",
        f"max_pixels: {max_pixels}",
        f"time: {when}",
        f"items: {total}",
        "",
        "An item is correct only when both questions are correct.",
        "Rates use the number of items as the denominator.",
        "",
        f"both correct: {format_count(counts['both_correct'], total)}",
        f"both yes: {format_count(counts['both_yes'], total)}",
        f"both no: {format_count(counts['both_no'], total)}",
        "basic no, hallucination yes: "
        f"{format_count(counts['basic_no_hallucination_yes'], total)}",
        f"items with an unparsed answer: {counts['unparsed']}",
        "",
    ]


def write_metrics(records: list[dict]) -> Path:
    """Write the four pair-level counts and rates."""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    _, metric_stem = result_names(RUN_FRAMES, RUN_MAX_PIXELS)
    path = RESULT_DIR / f"{metric_stem}_{stamp}.txt"
    lines = metric_lines(
        records,
        SPLIT_NAME,
        RUN_FRAMES,
        RUN_MAX_PIXELS,
        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    )
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def load_model(device: str, dtype: torch.dtype):
    """Load the local checkpoint onto the selected device."""
    print(f"loading model from {MODEL_DIR}")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_DIR,
        torch_dtype=dtype,
        attn_implementation="sdpa",
    )
    model.to(device)
    model.eval()
    processor = AutoProcessor.from_pretrained(MODEL_DIR)
    return model, processor


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the Qwen2.5-VL-3B baseline on one VideoHallucer split."
    )
    parser.add_argument(
        "--split",
        choices=SUPPORTED_SPLITS,
        default="object_relation",
        help="Which VideoHallucer folder to test. Default is object_relation.",
    )
    parser.add_argument(
        "--num-frames",
        type=int,
        default=NUM_FRAMES,
        help="How many frames to sample from each video. Must be even. Default is 32.",
    )
    parser.add_argument(
        "--max-pixels",
        type=int,
        default=MAX_PIXELS,
        help="Maximum pixels in one frame after resizing. Default is 640*480.",
    )
    args = parser.parse_args()
    select_split(args.split, args.num_frames, args.max_pixels)

    if not MODEL_DIR.is_dir():
        raise FileNotFoundError(f"model folder not found: {MODEL_DIR}")
    if not DATA_JSON.is_file():
        raise FileNotFoundError(f"annotation file not found: {DATA_JSON}")

    items = load_items()
    results = load_finished_results(len(items))
    finished = 0
    while finished < len(results) and result_is_complete(results[finished]):
        source = items[finished]
        saved = results[finished]
        for branch in BRANCHES:
            if saved[branch]["video"] != source[branch]["video"]:
                raise ValueError(
                    f"saved item {finished} does not match the dataset video"
                )
            if saved[branch]["question"] != source[branch]["question"]:
                raise ValueError(
                    f"saved item {finished} does not match the dataset question"
                )
        finished += 1
    # The last saved item may contain only the basic answer. Continue that
    # item instead of treating the file as corrupt.
    if finished < len(results) - 1:
        raise ValueError(
            f"{RESULT_JSON} has a gap at index {finished}; "
            "only a prefix of finished items can be resumed"
        )

    print(f"split: {SPLIT_NAME}")
    print(f"frames: {RUN_FRAMES}")
    print(f"max_pixels: {RUN_MAX_PIXELS}")
    print(f"result: {RESULT_JSON}")
    print(f"checkpoint: {checkpoint_path()}")
    print(f"dataset items: {len(items)}")
    print(f"already finished: {finished}/{len(items)}", flush=True)

    if finished < len(items):
        device, dtype = choose_device()
        print(f"device: {device}")
        print(f"dtype: {dtype}")
        model, processor = load_model(device, dtype)
        frame_cache: dict = {}
        for index in range(finished, len(items)):
            item = items[index]
            if index == len(results):
                results.append({"type": item.get("type", "")})
            elif index > len(results):
                raise ValueError(f"result list is missing index {index}")
            basic_video = item["basic"]["video"]
            hallucination_video = item["hallucination"]["video"]
            if basic_video == hallucination_video:
                video_label = basic_video
            else:
                video_label = f"{basic_video} | {hallucination_video}"
            print(
                f"[{index + 1}/{len(items)}] {video_label} "
                f"type={item.get('type', '')}",
                flush=True,
            )
            answer_item(
                model,
                processor,
                device,
                item,
                frame_cache,
                results[index],
                len(items),
                results,
            )
            print(f"saved {index + 1}/{len(items)}", flush=True)
    else:
        print("result JSON is already complete")

    metric_path = write_metrics(results)
    print(f"metrics: {metric_path}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"baseline failed: {exc}", file=sys.stderr)
        raise
