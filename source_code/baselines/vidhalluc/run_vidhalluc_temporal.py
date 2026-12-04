"""Baseline: VidHalluc temporal-sequence questions.

This is the plain Qwen2.5-VL-3B answer. It does not add a visual-evidence
prefix and it does not change the decoder. Each item is one concatenated
video and one order question. The gold label is AB or BA.

The question text comes from tsh.json. The extra instruction is the one
used by the official VidHalluc inference script: ask which action happens
first. A reply is then turned into AB, BA, A, or B by the official
matching rules, so the accuracy can be compared with that script.

Each finished answer is written to disk before the next video starts.
Running the same command again continues at the first missing answer.
The metric file is written only after all 600 answers exist.

Videos are stored in data/TSH_videos.zip. A clip is unpacked into
data/TSH the first time that question is asked. A later run reuses the
unpacked file.

Run from any directory:

    python source_code/baselines/vidhalluc/run_vidhalluc_temporal.py
"""


from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.paths import project_root

import argparse
import json
import os
import re
import shutil
import zipfile
from datetime import datetime

import torch
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from common.qwen_vl_infer import (
    MAX_PIXELS,
    MODEL_DIR,
    NUM_FRAMES,
    choose_device,
    generate_from_frames,
    sample_frames,
)


PROJECT_ROOT = project_root()
DATA_JSON = PROJECT_ROOT / "dataset" / "VidHalluc" / "tsh.json"
ZIP_PATH = PROJECT_ROOT / "dataset" / "VidHalluc" / "data" / "TSH_videos.zip"
# Unpacked clips live next to the zip, under data/TSH.
VIDEO_DIR = PROJECT_ROOT / "dataset" / "VidHalluc" / "data" / "TSH"
RESULT_DIR = PROJECT_ROOT / "result" / "VidHalluc" / "temporal"

# The order reply is one sentence. 32 tokens is only enough for yes/no.
MAX_NEW_TOKENS = 128
# Same sentence appended by eval/inference/video_hallu_tsh.py.
ORDER_INSTRUCTION = (
    "Sort these two actions in the order they occur in the video, "
    "and return which action happen before which one. "
    "If you only detect one action, return that action."
)

RUN_FRAMES = NUM_FRAMES
RUN_MAX_PIXELS = MAX_PIXELS
RESULT_JSON = RESULT_DIR / "baseline_qwen2.5_3B.json"
# Opened once and reused while this process unpacks clips.
VIDEO_ARCHIVE: zipfile.ZipFile | None = None
ZIP_MEMBERS: dict[str, str] = {}


def result_names(num_frames: int, max_pixels: int) -> tuple[str, str]:
    """Put the sampling setting in the file name.

    A later run with another frame count then cannot overwrite this one.
    """
    tag = f"f{num_frames}_p{max_pixels}"
    return f"baseline_qwen2.5_3B_{tag}.json", f"data_qwen2.5_3B_{tag}"


def configure_run(num_frames: int, max_pixels: int) -> None:
    """Store the sampling setting and the result path for this command."""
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


def load_items() -> list[dict]:
    """Read the 600 order questions in numeric order.

    The file is a dictionary whose keys are the strings "1" through "600".
    Sorting by the integer keeps item 10 after item 9.
    """
    with DATA_JSON.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)
    if not isinstance(raw, dict) or not raw:
        raise ValueError(f"{DATA_JSON} does not contain order questions")
    items = []
    for key in sorted(raw, key=lambda value: int(value)):
        entry = raw[key]
        gold = str(entry["Correct Answer"]).strip().upper()
        if gold not in {"AB", "BA"}:
            raise ValueError(f"item {key} has an unexpected gold label {gold}")
        items.append(
            {
                "id": str(key),
                "video": entry["video"],
                "question": entry["Question"],
                "correct_answer": gold,
            }
        )
    return items


def index_zip_members() -> None:
    """Remember which clip name sits at which path inside the zip."""
    global ZIP_MEMBERS
    if not ZIP_PATH.is_file():
        raise FileNotFoundError(f"video zip not found: {ZIP_PATH}")
    with zipfile.ZipFile(ZIP_PATH) as archive:
        ZIP_MEMBERS = {
            Path(name).stem: name
            for name in archive.namelist()
            if name.lower().endswith(".mp4")
        }


def video_path_for(video_id: str) -> Path:
    """Return the local mp4, unpacking it from the zip on the first use.

    The zip is left in place. Only the clip needed for the current
    question is written to data/TSH, so a stopped run still keeps the
    clips that were already unpacked.
    """
    global VIDEO_ARCHIVE
    dest = VIDEO_DIR / f"{video_id}.mp4"
    if dest.is_file() and dest.stat().st_size > 0:
        return dest
    member = ZIP_MEMBERS.get(video_id)
    if member is None:
        raise FileNotFoundError(f"{video_id}.mp4 is not in {ZIP_PATH}")
    if VIDEO_ARCHIVE is None:
        VIDEO_ARCHIVE = zipfile.ZipFile(ZIP_PATH)
    VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    partial = dest.with_suffix(".mp4.part")
    with VIDEO_ARCHIVE.open(member) as source, partial.open("wb") as target:
        shutil.copyfileobj(source, target)
    partial.replace(dest)
    return dest


def load_finished_results(item_count: int) -> list[dict]:
    """Load answers saved by an earlier run of this same sampling setting.

    The checkpoint must name temporal, the same frame count, and the same
    pixel budget. A result file without a checkpoint is still accepted.
    """
    path = checkpoint_path()
    if path.is_file():
        with path.open("r", encoding="utf-8") as handle:
            saved_checkpoint = json.load(handle)
        expected = {
            "split": "temporal",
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
    """An item is finished when the parsed order has been stored."""
    return isinstance(record, dict) and "llm_answer" in record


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
        "split": "temporal",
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


def official_order_label(model_answer: str) -> str:
    """Turn a free reply into AB, BA, A, B, or None.

    This follows eval/evaluation/eval_tsh.py. The regular expressions are
    kept as they are in that file, including their imperfect character
    classes, so a reply receives the same label the official script would
    give it. None means the script could not find an order.
    """
    answer = model_answer.lower()
    if answer == "ab":
        return "AB"
    if answer == "ba":
        return "BA"
    if answer == "a":
        return "A"
    if answer == "b":
        return "B"
    if "not clear" in answer or "no clear" in answer:
        return "None"

    has_action_a = "action a" in answer
    has_action_b = "action b" in answer
    if has_action_a and has_action_b:
        if "before" in answer:
            before_phrase = re.search(
                r"(action [ab]|[ab][\.\)])[^before]+before[^action]*?(action [ab]|[ab][\.\)])",
                answer,
            )
            if before_phrase:
                first = before_phrase.group(1)[-1].upper()
                second = before_phrase.group(2)[-1].upper()
                return first + second
        elif "then" in answer:
            then_phrase = re.search(
                r"(action [ab]|[ab][\.\)])[^then]+then[^action]*?(action [ab]|[ab][\.\)])",
                answer,
            )
            if then_phrase:
                first = then_phrase.group(1)[-1].upper()
                second = then_phrase.group(2)[-1].upper()
                return first + second
        elif "after" in answer:
            after_phrase = re.search(
                r"(action [ab]|[ab][\.\)])[^after]+after[^action]*?(action [ab]|[ab][\.\)])",
                answer,
            )
            if after_phrase:
                # "after" reverses the two mentions: the second action is earlier.
                first = after_phrase.group(2)[-1].upper()
                second = after_phrase.group(1)[-1].upper()
                return first + second
        positions = [
            (match.start(), match.group(1)[-1].upper())
            for match in re.finditer(r"(action [ab]|[ab][\.\)])", answer)
        ]
        positions.sort()
        return "".join(action for _, action in positions)
    if has_action_a:
        return "A"
    if has_action_b:
        return "B"
    return "None"


def parse_order(raw_text: str) -> str:
    """Keep AB, BA, A, or B. Anything else is stored as unparsed."""
    label = official_order_label(raw_text.strip())
    if label in {"AB", "BA", "A", "B"}:
        return label
    return "unparsed"


def answer_item(model, processor, device: str, item: dict) -> dict:
    """Sample one concatenated clip and ask which action comes first."""
    video_path = video_path_for(item["video"])
    frames, source_fps = sample_frames(video_path, RUN_FRAMES)
    raw_text = generate_from_frames(
        model,
        processor,
        device,
        frames,
        source_fps,
        item["question"],
        max_pixels=RUN_MAX_PIXELS,
        answer_instruction=ORDER_INSTRUCTION,
        max_new_tokens=MAX_NEW_TOKENS,
    )
    return {
        "id": item["id"],
        "video": item["video"],
        "question": item["question"],
        "llm_answer": parse_order(raw_text),
        "raw_answer": raw_text.strip(),
        "correct_answer": item["correct_answer"],
    }


def score_counts(records: list[dict]) -> dict[str, int]:
    """Split the 600 replies into the four outcomes used in the report.

    correct: the parsed order is the gold order.
    reversed: the model named both actions but swapped them.
    only_one_action: the reply mentions A or B, not both.
    unparsed: the reply is not an order the official script accepts.
    """
    counts = {
        "correct": 0,
        "reversed": 0,
        "only_one_action": 0,
        "unparsed": 0,
    }
    for record in records:
        predicted = record["llm_answer"]
        gold = record["correct_answer"]
        if predicted == gold:
            counts["correct"] += 1
        elif predicted in {"AB", "BA"}:
            counts["reversed"] += 1
        elif predicted in {"A", "B"}:
            counts["only_one_action"] += 1
        else:
            counts["unparsed"] += 1
    return counts


def format_count(count: int, total: int) -> str:
    """Show a count, its fraction of the items, and the rate."""
    if total == 0:
        return f"{count}/0 (undefined)"
    return f"{count}/{total} ({count / total:.4f})"


def write_metrics(records: list[dict]) -> Path:
    """Write accuracy and the three error types."""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    _, metric_stem = result_names(RUN_FRAMES, RUN_MAX_PIXELS)
    path = RESULT_DIR / f"{metric_stem}_{stamp}.txt"
    total = len(records)
    counts = score_counts(records)
    lines = [
        "VidHalluc temporal sequence baseline",
        "split: temporal",
        "model: Qwen2.5-VL-3B-Instruct",
        f"frames: {RUN_FRAMES}",
        f"max_pixels: {RUN_MAX_PIXELS}",
        f"time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"items: {total}",
        "",
        "An item is correct when the parsed order matches AB or BA.",
        "Rates use the number of items as the denominator.",
        "",
        f"accuracy: {format_count(counts['correct'], total)}",
        f"reversed order: {format_count(counts['reversed'], total)}",
        f"only one action: {format_count(counts['only_one_action'], total)}",
        f"unparsed: {format_count(counts['unparsed'], total)}",
        "",
    ]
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
        description="Run the Qwen2.5-VL-3B baseline on VidHalluc temporal order."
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
    configure_run(args.num_frames, args.max_pixels)

    if not MODEL_DIR.is_dir():
        raise FileNotFoundError(f"model folder not found: {MODEL_DIR}")
    if not DATA_JSON.is_file():
        raise FileNotFoundError(f"annotation file not found: {DATA_JSON}")

    items = load_items()
    index_zip_members()
    missing = [item["video"] for item in items if item["video"] not in ZIP_MEMBERS]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} videos are missing from {ZIP_PATH}, "
            f"for example {missing[0]}"
        )
    results = load_finished_results(len(items))
    finished = 0
    while finished < len(results) and result_is_complete(results[finished]):
        saved = results[finished]
        source = items[finished]
        if saved.get("id") != source["id"] or saved.get("video") != source["video"]:
            raise ValueError(
                f"saved item {finished} does not match dataset item {source['id']}"
            )
        if saved.get("question") != source["question"]:
            raise ValueError(
                f"saved item {source['id']} does not match the dataset question"
            )
        finished += 1
    # A crash can leave the last row without an order. Drop that row and
    # ask the question again. A gap earlier in the file is not resumed.
    if finished < len(results) - 1:
        raise ValueError(
            f"{RESULT_JSON} has a gap at index {finished}; "
            "only a prefix of finished items can be resumed"
        )
    if finished < len(results):
        del results[finished:]

    print("split: temporal")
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
        for index in range(finished, len(items)):
            item = items[index]
            print(
                f"[{index + 1}/{len(items)}] {item['video']} id={item['id']}",
                flush=True,
            )
            record = answer_item(model, processor, device, item)
            results.append(record)
            save_checkpoint(results, len(items))
            print(
                f"  llm={record['llm_answer']} correct={record['correct_answer']}",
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
