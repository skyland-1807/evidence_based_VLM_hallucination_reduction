"""Baseline: VidHalluc action four-choice questions.

This is the plain Qwen2.5-VL-3B answer. It does not add a visual-evidence
prefix and it does not change the decoder. Each item is one clip and one
question with options A, B, C, and D. The gold label is one of those letters.

The question text is the one built by eval/inference/video_hallu_mcq.py.
A reply is scored by eval/evaluation/eval_mcq.py: isolated uppercase letters
A through D are read first. If none are present, the first choice phrase
that appears in the reply is used. The question is correct when that set
of letters equals the gold letter.

Each finished answer is written to disk before the next clip starts.
Running the same command again continues at the first missing answer.
The metric file is written only after all 4276 answers exist.

Videos are stored in data/ACH_videos.zip. A clip is unpacked into data/ACH
the first time it is asked. Clips already unpacked by the binary-question
run are reused.

Run from any directory:

    python source_code/baselines/vidhalluc/run_vidhalluc_action_mcq.py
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
DATA_JSON = PROJECT_ROOT / "dataset" / "VidHalluc" / "ach_mcq.json"
ZIP_PATH = PROJECT_ROOT / "dataset" / "VidHalluc" / "data" / "ACH_videos.zip"
# Same unpacked folder as the binary-question run.
VIDEO_DIR = PROJECT_ROOT / "dataset" / "VidHalluc" / "data" / "ACH"
RESULT_DIR = PROJECT_ROOT / "result" / "VidHalluc" / "action_4"

# The requested reply is a letter. 128 tokens still leaves room for a
# short phrase, which the official scorer can match to a choice. The
# official script allows 1024. Generation stops at the end-of-text token.
MAX_NEW_TOKENS = 128
# Sentence inserted by eval/inference/video_hallu_mcq.py, including the
# example "ABCD". The choice lines are appended after it.
CHOICE_INSTRUCTION = (
    " Please select the correct answer (one or more options), "
    "only return your answer(s). (e.g., ABCD)\nChoices:\n"
)

RUN_FRAMES = NUM_FRAMES
RUN_MAX_PIXELS = MAX_PIXELS
RESULT_JSON = RESULT_DIR / "baseline_qwen2.5_3B.json"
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
    """Read every four-choice question in group order, then clip order.

    ach_mcq.json is a dictionary of groups. Each group maps a clip name
    to one question. The same clip name can appear in another group with
    a different question, so the saved id includes the group number.
    """
    with DATA_JSON.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)
    if not isinstance(raw, dict) or not raw:
        raise ValueError(f"{DATA_JSON} does not contain four-choice questions")
    items = []
    for group_id in sorted(raw, key=lambda value: int(value)):
        clips = raw[group_id]
        if not isinstance(clips, dict) or not clips:
            raise ValueError(f"group {group_id} does not contain clips")
        for video_id, question in clips.items():
            choices = question["Choices"]
            if tuple(choices) != ("A", "B", "C", "D"):
                raise ValueError(f"{group_id} {video_id} does not have choices A-D")
            gold = str(question["Correct Answer"]).strip().upper()
            if gold not in {"A", "B", "C", "D"}:
                raise ValueError(f"{group_id} {video_id} has gold label {gold}")
            items.append(
                {
                    "id": f"{group_id}-{video_id}",
                    "group_id": str(group_id),
                    "video": str(video_id),
                    "question": str(question["Question"]),
                    "choices": {key: str(choices[key]) for key in ("A", "B", "C", "D")},
                    "correct_answer": gold,
                }
            )
    return items


def build_mcq_prompt(question: str, choices: dict[str, str]) -> str:
    """Build the official multiple-choice user text.

    The choice order is A, B, C, D. That order also decides which phrase
    wins when the reply contains more than one choice and no letter.
    """
    prompt = question.rstrip() + CHOICE_INSTRUCTION
    for key in ("A", "B", "C", "D"):
        prompt += f"{key}. {choices[key]}\n"
    return prompt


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
    question is written to data/ACH.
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

    The checkpoint must name action_4, the same frame count, and the same
    pixel budget. A result file without a checkpoint is still accepted.
    """
    path = checkpoint_path()
    if path.is_file():
        with path.open("r", encoding="utf-8") as handle:
            saved_checkpoint = json.load(handle)
        expected = {
            "split": "action_4",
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
    """An item is finished when a parsed choice or unparsed has been stored."""
    label = record.get("llm_answer") if isinstance(record, dict) else None
    if not isinstance(label, str) or not label:
        return False
    if label == "unparsed":
        return True
    return all(letter in {"A", "B", "C", "D"} for letter in label)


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
        "split": "action_4",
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


def extract_answer_letters(model_answer: str) -> set[str]:
    """Read isolated uppercase A-D letters, as eval_mcq.py does.

    "B" and "The answer is B." both yield B. A glued string such as "AB"
    yields nothing, because the official expression requires one letter
    with a word boundary on each side. Lowercase letters are ignored here
    and can still match a choice phrase later.
    """
    letters = re.findall(r"\b[A-D]\b", model_answer)
    if letters:
        return {letter.upper() for letter in letters}
    return set()


def match_choice_text(model_answer: str, choices: dict[str, str]) -> str | None:
    """Return the first choice whose phrase appears in the reply.

    Comparison is lowercase. A, then B, then C, then D, so two phrases
    in one reply keep the earlier option. This is eval_mcq.py.
    """
    lowered = model_answer.lower()
    for key in ("A", "B", "C", "D"):
        if choices[key].lower() in lowered:
            return key
    return None


def parse_mcq(raw_text: str, choices: dict[str, str]) -> tuple[str, str]:
    """Turn one reply into letters and say which rule produced them.

    The second value is letter, choice_text, or unparsed. Letters are
    stored in A-D order, so a reply that names both A and C becomes AC.
    """
    letters = extract_answer_letters(raw_text)
    if letters:
        label = "".join(letter for letter in "ABCD" if letter in letters)
        return label, "letter"
    matched = match_choice_text(raw_text, choices)
    if matched:
        return matched, "choice_text"
    return "unparsed", "unparsed"


def frames_for_video(frame_cache: dict, video_id: str):
    """Sample one clip, and reuse those frames if the next question needs it."""
    if frame_cache.get("video") != video_id:
        frame_cache["video"] = video_id
        frame_cache["sampled"] = sample_frames(video_path_for(video_id), RUN_FRAMES)
    return frame_cache["sampled"]


def answer_item(model, processor, device: str, item: dict, frame_cache: dict) -> dict:
    """Sample one clip and ask the four-choice question."""
    frames, source_fps = frames_for_video(frame_cache, item["video"])
    raw_text = generate_from_frames(
        model,
        processor,
        device,
        frames,
        source_fps,
        build_mcq_prompt(item["question"], item["choices"]),
        max_pixels=RUN_MAX_PIXELS,
        answer_instruction="",
        max_new_tokens=MAX_NEW_TOKENS,
    )
    label, source = parse_mcq(raw_text, item["choices"])
    return {
        "id": item["id"],
        "group_id": item["group_id"],
        "video": item["video"],
        "question": item["question"],
        "choices": item["choices"],
        "llm_answer": label,
        "match_source": source,
        "raw_answer": raw_text.strip(),
        "correct_answer": item["correct_answer"],
    }


def score_counts(records: list[dict]) -> dict[str, int]:
    """Count official accuracy and the two failure types.

    correct: the parsed letter set equals the gold letter.
    wrong: a letter was found, and it is not the gold letter.
    unparsed: neither a letter nor a choice phrase was found.
    """
    counts = {"correct": 0, "wrong": 0, "unparsed": 0}
    for record in records:
        predicted = record["llm_answer"]
        if predicted == "unparsed":
            counts["unparsed"] += 1
        elif set(predicted) == {record["correct_answer"]}:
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
    """Write four-choice accuracy."""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    _, metric_stem = result_names(RUN_FRAMES, RUN_MAX_PIXELS)
    path = RESULT_DIR / f"{metric_stem}_{stamp}.txt"
    total = len(records)
    counts = score_counts(records)
    lines = [
        "VidHalluc action four-choice baseline",
        "split: action_4",
        "model: Qwen2.5-VL-3B-Instruct",
        f"frames: {RUN_FRAMES}",
        f"max_pixels: {RUN_MAX_PIXELS}",
        f"time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"questions: {total}",
        "",
        "A question is correct when the parsed letter set equals the gold letter.",
        "This is the accuracy computed by eval/evaluation/eval_mcq.py.",
        "Rates use the number of questions as the denominator.",
        "",
        f"accuracy: {format_count(counts['correct'], total)}",
        f"wrong letter: {format_count(counts['wrong'], total)}",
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
    """Check the official letter and phrase rules before a video is opened."""
    choices = {
        "A": "collecting trash from the yard",
        "B": "throwing grass in the garbage",
        "C": "watering plants",
        "D": "raking leaves",
    }
    label, source = parse_mcq("B", choices)
    if label != "B" or source != "letter":
        raise RuntimeError("a single letter was not kept")
    label, source = parse_mcq("The answer is B.", choices)
    if label != "B" or source != "letter":
        raise RuntimeError("a letter inside a sentence was not kept")
    label, source = parse_mcq("throwing grass in the garbage", choices)
    if label != "B" or source != "choice_text":
        raise RuntimeError("a choice phrase was not matched")
    label, source = parse_mcq("AB", choices)
    if label != "unparsed" or source != "unparsed":
        raise RuntimeError("glued letters must stay unparsed, as in eval_mcq.py")
    label, source = parse_mcq("A and C", choices)
    if label != "AC" or source != "letter":
        raise RuntimeError("two separate letters were not both kept")
    prompt = build_mcq_prompt("What is the prominent action in the video?", choices)
    if "e.g., ABCD" not in prompt or "\nD. raking leaves\n" not in prompt:
        raise RuntimeError("the official choice prompt was not built")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the Qwen2.5-VL-3B baseline on VidHalluc action four-choice."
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
    check_parser()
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
        if saved.get("correct_answer") != source["correct_answer"]:
            raise ValueError(
                f"saved item {source['id']} does not match the dataset label"
            )
        finished += 1
    # A crash can leave the last row without a choice. Drop that row and
    # ask the question again. A gap earlier in the file is not resumed.
    if finished < len(results) - 1:
        raise ValueError(
            f"{RESULT_JSON} has a gap at index {finished}; "
            "only a prefix of finished items can be resumed"
        )
    if finished < len(results):
        del results[finished:]

    print("split: action_4")
    print(f"frames: {RUN_FRAMES}")
    print(f"max_pixels: {RUN_MAX_PIXELS}")
    print(f"result: {RESULT_JSON}")
    print(f"checkpoint: {checkpoint_path()}")
    print(f"dataset questions: {len(items)}")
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
                f"[{index + 1}/{len(items)}] {item['id']} {item['question']}",
                flush=True,
            )
            record = answer_item(model, processor, device, item, frame_cache)
            results.append(record)
            save_checkpoint(results, len(items))
            print(
                f"  llm={record['llm_answer']} correct={record['correct_answer']} "
                f"via={record['match_source']}",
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
