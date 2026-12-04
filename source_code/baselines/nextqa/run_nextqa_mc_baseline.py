# Summary: Run the Qwen2.5-VL-3B baseline on NExT-QA multiple-choice test.

"""Baseline: NExT-QA multiple-choice test questions.

This is the plain Qwen2.5-VL-3B answer. It does not add a visual-evidence
prefix and it does not change the decoder. Only the official MC test split
is used (8564 questions). Open-ended OE files are ignored.

Each item is one clip and one five-option question (A-E). The gold label is
an integer 0-4 in the parquet, mapped to A-E. Accuracy is exact match of
the parsed letter. Metrics are also broken down into Causal / Temporal /
Descriptive groups, matching the NExT-QA paper.

Local layout expected under dataset/NExT-QA:

    MC/test-*.parquet
    videos/NExTVideo/<video_id>.mp4

Questions that share a video are asked back-to-back so frames stay cached.
Each finished answer is written before the next question starts. The same
command resumes at the first missing answer.

Run from any directory:

    python source_code/baselines/nextqa/run_nextqa_mc_baseline.py
"""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.paths import project_root

import argparse
import json
import os
import re
from datetime import datetime

import pyarrow.parquet as pq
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
DATA_ROOT = PROJECT_ROOT / "dataset" / "NExT-QA"
MC_DIR = DATA_ROOT / "MC"
VIDEO_DIR = DATA_ROOT / "videos" / "NExTVideo"
RESULT_DIR = PROJECT_ROOT / "result" / "NExT-QA" / "MC"

OPTION_KEYS = ("A", "B", "C", "D", "E")
OPTION_FIELDS = ("a0", "a1", "a2", "a3", "a4")
MAX_NEW_TOKENS = 64
CHOICE_INSTRUCTION = "Answer with the option letter only."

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


def category_of(qtype: str) -> str:
    """Map a fine type code onto Causal / Temporal / Descriptive."""
    if not qtype:
        raise ValueError("empty question type")
    head = qtype[0].upper()
    if head == "C":
        return "C"
    if head == "T":
        return "T"
    if head == "D":
        return "D"
    raise ValueError(f"unknown question type: {qtype}")


def load_items() -> list[dict]:
    """Read the MC test parquet and sort by video for frame reuse."""
    files = sorted(MC_DIR.glob("test-*.parquet"))
    if not files:
        raise FileNotFoundError(f"no MC test parquet under {MC_DIR}")
    table = pq.read_table(files)
    required = {
        "video",
        "question",
        "answer",
        "qid",
        "type",
        *OPTION_FIELDS,
    }
    missing = required.difference(table.column_names)
    if missing:
        raise ValueError(f"MC parquet missing columns: {sorted(missing)}")

    items: list[dict] = []
    for row_index in range(table.num_rows):
        video_id = int(table["video"][row_index].as_py())
        qid = int(table["qid"][row_index].as_py())
        answer_index = int(table["answer"][row_index].as_py())
        if answer_index < 0 or answer_index >= len(OPTION_KEYS):
            raise ValueError(f"answer index out of range at row {row_index}: {answer_index}")
        qtype = str(table["type"][row_index].as_py())
        choices = {
            letter: str(table[field][row_index].as_py()).strip()
            for letter, field in zip(OPTION_KEYS, OPTION_FIELDS)
        }
        items.append(
            {
                "id": f"{video_id}_{qid}",
                "video_id": video_id,
                "qid": qid,
                "question": str(table["question"][row_index].as_py()).strip(),
                "choices": choices,
                "correct_answer": OPTION_KEYS[answer_index],
                "correct_index": answer_index,
                "type": qtype,
                "category": category_of(qtype),
            }
        )
    # Keep all questions for one clip together so the frame cache hits.
    items.sort(key=lambda item: (item["video_id"], item["qid"], item["id"]))
    return items


def video_path_for(video_id: int) -> Path:
    """Resolve one MC video id onto the extracted mp4."""
    path = VIDEO_DIR / f"{video_id}.mp4"
    if not path.is_file():
        raise FileNotFoundError(f"video not found: {path}")
    return path


def build_mcq_prompt(question: str, choices: dict[str, str]) -> str:
    """Build a five-option prompt that already contains the reply rule."""
    lines = [question.rstrip(), "", "Options:"]
    for letter in OPTION_KEYS:
        lines.append(f"{letter}. {choices[letter]}")
    lines.append("")
    lines.append(CHOICE_INSTRUCTION)
    return "\n".join(lines)


def extract_answer_letters(model_answer: str) -> set[str]:
    """Read isolated uppercase A-E letters from the reply."""
    letters = re.findall(r"\b[A-E]\b", model_answer)
    if letters:
        return {letter.upper() for letter in letters}
    return set()


def match_choice_text(model_answer: str, choices: dict[str, str]) -> str | None:
    """Return the first option whose phrase appears in the reply."""
    lowered = model_answer.lower()
    for letter in OPTION_KEYS:
        phrase = choices[letter].lower().strip()
        if phrase and phrase in lowered:
            return letter
    return None


def parse_mcq(raw_text: str, choices: dict[str, str]) -> tuple[str, str]:
    """Turn one reply into a single option letter when possible.

    Prefer an isolated letter. If several letters appear, keep the first in
    A-E order only when exactly one letter is present; otherwise fall back
    to choice-text matching so multi-letter noise does not count as correct.
    """
    letters = extract_answer_letters(raw_text)
    if len(letters) == 1:
        return next(iter(letters)), "letter"
    if len(letters) > 1:
        # Ambiguous letter soup; try the option text before giving up.
        matched = match_choice_text(raw_text, choices)
        if matched:
            return matched, "choice_text"
        return "unparsed", "unparsed"
    matched = match_choice_text(raw_text, choices)
    if matched:
        return matched, "choice_text"
    return "unparsed", "unparsed"


def load_finished_results(item_count: int) -> list[dict]:
    """Load answers saved by an earlier run of this same setting."""
    path = checkpoint_path()
    if path.is_file():
        with path.open("r", encoding="utf-8") as handle:
            saved_checkpoint = json.load(handle)
        expected = {
            "split": "MC",
            "frames": RUN_FRAMES,
            "max_pixels": RUN_MAX_PIXELS,
        }
        for key, value in expected.items():
            if saved_checkpoint.get(key) != value:
                raise ValueError(
                    f"{path} was saved with {key}={saved_checkpoint.get(key)}, "
                    f"but this command uses {key}={value}."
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
        "split": "MC",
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


def frames_for_video(frame_cache: dict, video_id: int):
    """Sample one clip, and reuse it while later questions share the video."""
    if frame_cache.get("video_id") != video_id:
        frame_cache["video_id"] = video_id
        frame_cache["sampled"] = sample_frames(video_path_for(video_id), RUN_FRAMES)
    return frame_cache["sampled"]


def answer_item(model, processor, device: str, item: dict, frame_cache: dict) -> dict:
    """Ask one five-option NExT-QA test question."""
    frames, source_fps = frames_for_video(frame_cache, item["video_id"])
    prompt = build_mcq_prompt(item["question"], item["choices"])
    raw_text = generate_from_frames(
        model,
        processor,
        device,
        frames,
        source_fps,
        prompt,
        max_pixels=RUN_MAX_PIXELS,
        answer_instruction="",
        max_new_tokens=MAX_NEW_TOKENS,
    )
    label, source = parse_mcq(raw_text, item["choices"])
    return {
        "id": item["id"],
        "video_id": item["video_id"],
        "qid": item["qid"],
        "question": item["question"],
        "choices": item["choices"],
        "type": item["type"],
        "category": item["category"],
        "llm_answer": label,
        "match_source": source,
        "raw_answer": raw_text.strip(),
        "correct_answer": item["correct_answer"],
        "correct": label == item["correct_answer"],
    }


def score_counts(records: list[dict]) -> dict:
    """Count overall and per-category accuracy."""
    groups = {
        "all": {"correct": 0, "wrong": 0, "unparsed": 0, "total": 0},
        "C": {"correct": 0, "wrong": 0, "unparsed": 0, "total": 0},
        "T": {"correct": 0, "wrong": 0, "unparsed": 0, "total": 0},
        "D": {"correct": 0, "wrong": 0, "unparsed": 0, "total": 0},
    }
    for record in records:
        predicted = record["llm_answer"]
        category = record["category"]
        targets = [groups["all"], groups[category]]
        for bucket in targets:
            bucket["total"] += 1
            if predicted == "unparsed":
                bucket["unparsed"] += 1
            elif predicted == record["correct_answer"]:
                bucket["correct"] += 1
            else:
                bucket["wrong"] += 1
    return groups


def format_count(count: int, total: int) -> str:
    """Show a count, its fraction of the questions, and the rate."""
    if total == 0:
        return f"{count}/0 (undefined)"
    return f"{count}/{total} ({count / total:.4f})"


def write_metrics(records: list[dict]) -> Path:
    """Write overall Acc and Acc@C / Acc@T / Acc@D."""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    _, metric_stem = result_names(RUN_FRAMES, RUN_MAX_PIXELS)
    path = RESULT_DIR / f"{metric_stem}_{stamp}.txt"
    groups = score_counts(records)
    lines = [
        "NExT-QA multiple-choice baseline",
        "split: MC test",
        "model: Qwen2.5-VL-3B-Instruct",
        f"frames: {RUN_FRAMES}",
        f"max_pixels: {RUN_MAX_PIXELS}",
        f"time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"questions: {len(records)}",
        "",
        "A question is correct when the parsed option letter equals the gold letter.",
        "Rates use the number of questions in that group as the denominator.",
        "",
        f"Acc: {format_count(groups['all']['correct'], groups['all']['total'])}",
        f"Acc@C: {format_count(groups['C']['correct'], groups['C']['total'])}",
        f"Acc@T: {format_count(groups['T']['correct'], groups['T']['total'])}",
        f"Acc@D: {format_count(groups['D']['correct'], groups['D']['total'])}",
        f"wrong: {format_count(groups['all']['wrong'], groups['all']['total'])}",
        f"unparsed: {format_count(groups['all']['unparsed'], groups['all']['total'])}",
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
    """Check the five-option parser before any video is opened."""
    choices = {
        "A": "clap proudly",
        "B": "the lady sitting down",
        "C": "lay on floor",
        "D": "just picked it up",
        "E": "crawl",
    }
    label, source = parse_mcq("C", choices)
    if label != "C" or source != "letter":
        raise RuntimeError("a single letter was not kept")
    label, source = parse_mcq("The answer is E.", choices)
    if label != "E" or source != "letter":
        raise RuntimeError("a letter inside a sentence was not kept")
    label, source = parse_mcq("just picked it up", choices)
    if label != "D" or source != "choice_text":
        raise RuntimeError("a choice phrase was not matched")
    label, source = parse_mcq("maybe", choices)
    if label != "unparsed" or source != "unparsed":
        raise RuntimeError("noise must stay unparsed")
    prompt = build_mcq_prompt("what did the baby do", choices)
    if "E. crawl" not in prompt or CHOICE_INSTRUCTION not in prompt:
        raise RuntimeError("the five-option prompt was not built")
    if category_of("CW") != "C" or category_of("TN") != "T" or category_of("DL") != "D":
        raise RuntimeError("category mapping is wrong")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the Qwen2.5-VL-3B baseline on NExT-QA MC test."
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
    if not MC_DIR.is_dir():
        raise FileNotFoundError(f"MC folder not found: {MC_DIR}")
    if not VIDEO_DIR.is_dir():
        raise FileNotFoundError(f"video folder not found: {VIDEO_DIR}")

    items = load_items()
    missing = [
        item["video_id"]
        for item in items
        if not (VIDEO_DIR / f"{item['video_id']}.mp4").is_file()
    ]
    if missing:
        raise FileNotFoundError(
            f"{len(set(missing))} videos are missing under {VIDEO_DIR}, "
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
                f"saved item {source['id']} does not match the dataset label"
            )
        finished += 1
    if finished < len(results) - 1:
        raise ValueError(
            f"{RESULT_JSON} has a gap at index {finished}; "
            "only a prefix of finished items can be resumed"
        )
    if finished < len(results):
        del results[finished:]

    print("split: MC test")
    print(f"frames: {RUN_FRAMES}")
    print(f"max_pixels: {RUN_MAX_PIXELS}")
    print(f"result: {RESULT_JSON}")
    print(f"checkpoint: {checkpoint_path()}")
    print(f"dataset questions: {len(items)}")
    print(f"dataset videos: {len({item['video_id'] for item in items})}")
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
                f"id={item['id']} type={item['type']} {item['question']}",
                flush=True,
            )
            record = answer_item(model, processor, device, item, frame_cache)
            results.append(record)
            save_checkpoint(results, len(items))
            print(
                f"  llm={record['llm_answer']} correct={record['correct_answer']} "
                f"match={record['correct']} via={record['match_source']}",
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
