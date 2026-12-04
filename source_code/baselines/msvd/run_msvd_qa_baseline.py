"""Baseline: MSVD-QA open-ended test questions.

This is the plain Qwen2.5-VL-3B answer. It does not add a visual-evidence
prefix and it does not change the decoder. Only the official test split is
used. Train and validation are ignored because this run does not train.

Local files under dataset/MSVD-QA store each test video as raw RGB frames
inside parquet shards. Questions come from MSVD-QA.zip / test_qa.json.
Answers in this benchmark are single English words. The model is asked for
one word, and accuracy is exact match after lowercasing the first token.

Each finished question is written before the next one starts. The same
command resumes at the first missing answer. Metrics are written only after
all test answers exist.

Run from any directory:

    python source_code/baselines/msvd/run_msvd_qa_baseline.py
"""


from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.paths import project_root

import argparse
import json
import os
import re
import zipfile
from datetime import datetime

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from common.qwen_vl_infer import (
    MAX_PIXELS,
    MODEL_DIR,
    NUM_FRAMES,
    choose_device,
    generate_from_frames,
)


PROJECT_ROOT = project_root()
DATA_ROOT = PROJECT_ROOT / "dataset" / "MSVD-QA"
ZIP_PATH = DATA_ROOT / "MSVD-QA.zip"
MAPPING_PATH = DATA_ROOT / "youtube_mapping.txt"
PARQUET_DIR = DATA_ROOT / "data"
RESULT_DIR = PROJECT_ROOT / "result" / "MSVD-QA" / "test"

# One-word answers. Leave a little room for a short phrase that still starts
# with the predicted word.
MAX_NEW_TOKENS = 16
ANSWER_INSTRUCTION = "Answer with one word only."
# Pre-extracted clips have no reliable fps. Treat the sampled list as a
# short video at 1 fps so the processor still receives a single float.
SOURCE_FPS = 1.0

RUN_FRAMES = NUM_FRAMES
RUN_MAX_PIXELS = MAX_PIXELS
RESULT_JSON = RESULT_DIR / "baseline_qwen2.5_3B.json"


def result_names(num_frames: int, max_pixels: int) -> tuple[str, str]:
    """Put the sampling setting in the file name."""
    tag = f"f{num_frames}_p{max_pixels}"
    return f"baseline_qwen2.5_3B_{tag}.json", f"data_qwen2.5_3B_{tag}"


def configure_run(num_frames: int, max_pixels: int) -> None:
    """Store the sampling setting and the result path."""
    global RUN_FRAMES, RUN_MAX_PIXELS, RESULT_JSON
    if num_frames < 2 or num_frames % 2 != 0:
        raise ValueError("num_frames must be an even integer of at least 2")
    if max_pixels < 1:
        raise ValueError("max_pixels must be positive")
    json_name, _ = result_names(num_frames, max_pixels)
    RUN_FRAMES = num_frames
    RUN_MAX_PIXELS = max_pixels
    RESULT_JSON = RESULT_DIR / json_name


def checkpoint_path() -> Path:
    """Sidecar that records which sampling run the answers belong to."""
    return RESULT_JSON.with_suffix(".checkpoint.json")


def atomic_write_text(path: Path, text: str) -> None:
    """Replace a file only after the new copy has reached disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def load_youtube_mapping() -> dict[int, str]:
    """Map integer video_id onto the YouTube clip stem.

    youtube_mapping.txt lines look like:
    jfrrO5K_vKM_55_65 vid1451
    """
    if not MAPPING_PATH.is_file():
        raise FileNotFoundError(f"mapping file not found: {MAPPING_PATH}")
    mapping: dict[int, str] = {}
    with MAPPING_PATH.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            stem, video_name = line.split()
            if not video_name.startswith("vid"):
                raise ValueError(f"unexpected mapping line: {line}")
            video_id = int(video_name[3:])
            mapping[video_id] = stem
    return mapping


def load_test_questions() -> list[dict]:
    """Read the official test questions from the annotation zip."""
    if not ZIP_PATH.is_file():
        raise FileNotFoundError(f"annotation zip not found: {ZIP_PATH}")
    with zipfile.ZipFile(ZIP_PATH) as archive:
        raw = json.loads(archive.read("MSVD-QA/test_qa.json"))
    if not isinstance(raw, list) or not raw:
        raise ValueError("test_qa.json does not contain questions")
    items = []
    for entry in raw:
        answer = str(entry["answer"]).strip().lower()
        if not answer or " " in answer:
            raise ValueError(f"question {entry.get('id')} has a multi-word gold answer")
        items.append(
            {
                "id": int(entry["id"]),
                "video_id": int(entry["video_id"]),
                "question": str(entry["question"]),
                "correct_answer": answer,
            }
        )
    return items


def build_video_index(mapping: dict[int, str]) -> dict[int, tuple[Path, int]]:
    """Locate each test video_id inside the parquet shards.

    Only video_path is scanned here. The RGB bytes stay on disk until a
    question needs that clip.
    """
    stem_to_id = {stem: video_id for video_id, stem in mapping.items()}
    index: dict[int, tuple[Path, int]] = {}
    files = sorted(PARQUET_DIR.glob("test-*.parquet"))
    if not files:
        raise FileNotFoundError(f"no test parquet files under {PARQUET_DIR}")
    for path in files:
        table = pq.read_table(path, columns=["video_path"])
        for row_index, video_path in enumerate(table["video_path"].to_pylist()):
            stem = Path(str(video_path)).stem
            video_id = stem_to_id.get(stem)
            if video_id is None:
                raise KeyError(f"{path} row {row_index} has unknown stem {stem}")
            if video_id in index:
                raise ValueError(f"video_id {video_id} appears twice in parquet")
            index[video_id] = (path, row_index)
    return index


def sample_frame_indexes(total_frames: int, num_frames: int) -> list[int]:
    """Pick an even number of frame indexes across the stored clip.

    Qwen2.5-VL expects an even frame count. If the stored clip is shorter
    than the budget, use every frame and drop the last one when the count
    is odd, unless only one frame exists, in which case it is duplicated.
    """
    if total_frames < 1:
        raise ValueError("a clip must contain at least one stored frame")
    if total_frames <= num_frames:
        indexes = list(range(total_frames))
    else:
        indexes = np.linspace(0, total_frames - 1, num_frames, dtype=int).tolist()
    if len(indexes) % 2 == 1:
        if len(indexes) == 1:
            indexes = [indexes[0], indexes[0]]
        else:
            indexes = indexes[:-1]
    return indexes


def frames_from_binary(
    binary_frames: bytes,
    num_frames_stored: int,
    height: int,
    width: int,
    channels: int,
) -> list[Image.Image]:
    """Decode one parquet RGB blob and subsample to the run setting."""
    expected = num_frames_stored * height * width * channels
    if len(binary_frames) != expected:
        raise ValueError(
            f"binary_frames has {len(binary_frames)} bytes, expected {expected}"
        )
    array = np.frombuffer(binary_frames, dtype=np.uint8).reshape(
        num_frames_stored, height, width, channels
    )
    indexes = sample_frame_indexes(num_frames_stored, RUN_FRAMES)
    return [Image.fromarray(array[index], mode="RGB") for index in indexes]


def load_video_frames(video_index: dict[int, tuple[Path, int]], video_id: int) -> list[Image.Image]:
    """Read one video's RGB frames from its parquet row.

    Only the row group that contains the clip is loaded, so a 500 MB shard
    does not need to enter memory for every question.
    """
    if video_id not in video_index:
        raise KeyError(f"video_id {video_id} is not in the test parquet index")
    path, row_index = video_index[video_id]
    parquet_file = pq.ParquetFile(path)
    remaining = row_index
    columns = ["binary_frames", "num_frames", "height", "width", "channels"]
    for group_index in range(parquet_file.num_row_groups):
        group_rows = parquet_file.metadata.row_group(group_index).num_rows
        if remaining >= group_rows:
            remaining -= group_rows
            continue
        table = parquet_file.read_row_group(group_index, columns=columns)
        return frames_from_binary(
            table["binary_frames"][remaining].as_py(),
            int(table["num_frames"][remaining].as_py()),
            int(table["height"][remaining].as_py()),
            int(table["width"][remaining].as_py()),
            int(table["channels"][remaining].as_py()),
        )
    raise IndexError(f"row {row_index} is outside {path}")


def load_finished_results(item_count: int) -> list[dict]:
    """Load answers saved by an earlier run of this same setting."""
    path = checkpoint_path()
    if path.is_file():
        with path.open("r", encoding="utf-8") as handle:
            saved_checkpoint = json.load(handle)
        expected = {
            "split": "test",
            "frames": RUN_FRAMES,
            "max_pixels": RUN_MAX_PIXELS,
        }
        for key, value in expected.items():
            if saved_checkpoint.get(key) != value:
                raise ValueError(
                    f"{path} was saved with {key}={saved_checkpoint.get(key)}, "
                    f"but this command uses {key}={value}. "
                    "Repeat the original --num-frames and --max-pixels."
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
    """An item is finished when a parsed answer string has been stored."""
    return isinstance(record, dict) and isinstance(record.get("llm_answer"), str)


def save_checkpoint(results: list[dict], total_items: int) -> None:
    """Save every finished answer and the position of the next question."""
    completed = 0
    while completed < len(results) and result_is_complete(results[completed]):
        completed += 1
    atomic_write_text(
        RESULT_JSON,
        json.dumps(results, ensure_ascii=False, indent=4) + "\n",
    )
    checkpoint = {
        "split": "test",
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


def parse_one_word(raw_text: str) -> str:
    """Keep the first alphanumeric token as the predicted answer.

    MSVD-QA gold labels are single words. Taking the first token lets a
    short phrase such as 'man.' or 'A man' still count as man.
    """
    text = raw_text.strip().lower()
    match = re.search(r"[a-z0-9]+(?:'[a-z0-9]+)?", text)
    if match is None:
        return "unparsed"
    return match.group(0)


def frames_for_video(frame_cache: dict, video_index: dict[int, tuple[Path, int]], video_id: int):
    """Load one clip, and reuse it while later questions share the video."""
    if frame_cache.get("video_id") != video_id:
        frame_cache["video_id"] = video_id
        frame_cache["frames"] = load_video_frames(video_index, video_id)
    return frame_cache["frames"]


def answer_item(
    model,
    processor,
    device: str,
    item: dict,
    video_index: dict[int, tuple[Path, int]],
    frame_cache: dict,
) -> dict:
    """Ask one open-ended MSVD-QA test question."""
    frames = frames_for_video(frame_cache, video_index, item["video_id"])
    raw_text = generate_from_frames(
        model,
        processor,
        device,
        frames,
        SOURCE_FPS,
        item["question"],
        max_pixels=RUN_MAX_PIXELS,
        answer_instruction=ANSWER_INSTRUCTION,
        max_new_tokens=MAX_NEW_TOKENS,
    )
    predicted = parse_one_word(raw_text)
    return {
        "id": item["id"],
        "video_id": item["video_id"],
        "question": item["question"],
        "llm_answer": predicted,
        "raw_answer": raw_text.strip(),
        "correct_answer": item["correct_answer"],
        "correct": predicted == item["correct_answer"],
    }


def score_counts(records: list[dict]) -> dict[str, int]:
    """Count exact-match accuracy and unparsed replies."""
    counts = {"correct": 0, "wrong": 0, "unparsed": 0}
    for record in records:
        predicted = record["llm_answer"]
        if predicted == "unparsed":
            counts["unparsed"] += 1
        elif predicted == record["correct_answer"]:
            counts["correct"] += 1
        else:
            counts["wrong"] += 1
    return counts


def format_count(count: int, total: int) -> str:
    """Show a count, its fraction of the questions, and the rate."""
    if total == 0:
        return f"{count}/0 (undefined)"
    return f"{count}/{total} ({count / total:.4f})"


def write_metrics(records: list[dict]) -> Path:
    """Write open-ended accuracy for the MSVD-QA test split."""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    _, metric_stem = result_names(RUN_FRAMES, RUN_MAX_PIXELS)
    path = RESULT_DIR / f"{metric_stem}_{stamp}.txt"
    total = len(records)
    counts = score_counts(records)
    lines = [
        "MSVD-QA open-ended baseline",
        "split: test",
        "model: Qwen2.5-VL-3B-Instruct",
        f"frames: {RUN_FRAMES}",
        f"max_pixels: {RUN_MAX_PIXELS}",
        f"time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"questions: {total}",
        "",
        "Accuracy is exact match of the first predicted word against the gold word.",
        "Rates use the number of questions as the denominator.",
        "",
        f"accuracy: {format_count(counts['correct'], total)}",
        f"wrong: {format_count(counts['wrong'], total)}",
        f"unparsed: {format_count(counts['unparsed'], total)}",
        "",
    ]
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def load_model(device: str, dtype: torch.dtype):
    """Load the local video checkpoint onto the selected device."""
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


def check_parser() -> None:
    """Check the one-word parser before any video is opened."""
    if parse_one_word("man") != "man":
        raise RuntimeError("a bare word was not kept")
    if parse_one_word("Man.") != "man":
        raise RuntimeError("punctuation was not stripped")
    if parse_one_word("someone") != "someone":
        raise RuntimeError("someone was not kept")
    if parse_one_word("play!") != "play":
        raise RuntimeError("a trailing mark was not stripped")
    if parse_one_word("???") != "unparsed":
        raise RuntimeError("non-words must stay unparsed")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the Qwen2.5-VL-3B baseline on MSVD-QA test."
    )
    parser.add_argument(
        "--num-frames",
        type=int,
        default=NUM_FRAMES,
        help="How many frames to sample from each stored clip. Must be even. Default is 32.",
    )
    parser.add_argument(
        "--max-pixels",
        type=int,
        default=MAX_PIXELS,
        help="Maximum pixels in one frame after resizing. Default is 640*480.",
    )
    args = parser.parse_args()
    check_parser()
    configure_run(args.num_frames, args.max_pixels)

    if not MODEL_DIR.is_dir():
        raise FileNotFoundError(f"model folder not found: {MODEL_DIR}")
    if not DATA_ROOT.is_dir():
        raise FileNotFoundError(f"dataset folder not found: {DATA_ROOT}")

    mapping = load_youtube_mapping()
    items = load_test_questions()
    video_index = build_video_index(mapping)
    missing = [item["video_id"] for item in items if item["video_id"] not in video_index]
    if missing:
        raise FileNotFoundError(
            f"{len(set(missing))} test videos are missing from parquet, "
            f"for example {missing[0]}"
        )

    results = load_finished_results(len(items))
    finished = 0
    while finished < len(results) and result_is_complete(results[finished]):
        saved = results[finished]
        source = items[finished]
        if saved.get("id") != source["id"] or saved.get("video_id") != source["video_id"]:
            raise ValueError(
                f"saved item {finished} does not match dataset item {source['id']}"
            )
        if saved.get("question") != source["question"]:
            raise ValueError(
                f"saved item {source['id']} does not match the dataset question"
            )
        if saved.get("correct_answer") != source["correct_answer"]:
            raise ValueError(
                f"saved item {source['id']} does not match the dataset answer"
            )
        finished += 1
    if finished < len(results) - 1:
        raise ValueError(
            f"{RESULT_JSON} has a gap at index {finished}; "
            "only a prefix of finished items can be resumed"
        )
    if finished < len(results):
        del results[finished:]

    print("split: test")
    print(f"frames: {RUN_FRAMES}")
    print(f"max_pixels: {RUN_MAX_PIXELS}")
    print(f"result: {RESULT_JSON}")
    print(f"checkpoint: {checkpoint_path()}")
    print(f"dataset questions: {len(items)}")
    print(f"dataset videos: {len(video_index)}")
    print(f"already finished: {finished}/{len(items)}", flush=True)

    if finished < len(items):
        device, dtype = choose_device()
        print(f"device: {device}")
        print(f"dtype: {dtype}")
        model, processor = load_model(device, dtype)
        frame_cache: dict = {}
        for index in range(finished, len(items)):
            item = items[index]
            print(
                f"[{index + 1}/{len(items)}] video={item['video_id']} "
                f"id={item['id']} {item['question']}",
                flush=True,
            )
            record = answer_item(
                model, processor, device, item, video_index, frame_cache
            )
            results.append(record)
            save_checkpoint(results, len(items))
            print(
                f"  llm={record['llm_answer']} correct={record['correct_answer']} "
                f"match={record['correct']}",
                flush=True,
            )
            print(f"checkpoint saved: {checkpoint_path()}", flush=True)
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
