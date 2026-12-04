"""Baseline: EventHallusion binary event questions.

This is the plain Qwen2.5-VL-3B answer. It does not add a visual-evidence
prefix and it does not change the decoder. The three splits are:

* entire: rare events that fill the whole clip
* misleading: common events asked with a language-prior trap
* mix: common and unexpected events interleaved in one clip

Binary scoring follows eval_binary.py. The first word of the reply is
kept as Yes. or No. An answer is correct when that label equals the
gold string in the question file.

Each finished question is written before the next one starts. The same
command resumes at the first missing question. Metrics are written only
after that split is complete.

Results go under result/EventHallusion/{entire,misleading,mix}.

Run from any directory:

    python source_code/baselines/eventhallusion/run_eventhallusion_baseline.py --split entire
    python source_code/baselines/eventhallusion/run_eventhallusion_baseline.py --split misleading
    python source_code/baselines/eventhallusion/run_eventhallusion_baseline.py --split mix
    python source_code/baselines/eventhallusion/run_eventhallusion_baseline.py --split all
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
    MAX_NEW_TOKENS,
    MAX_PIXELS,
    MODEL_DIR,
    NUM_FRAMES,
    choose_device,
    generate_from_frames,
    sample_frames,
)


PROJECT_ROOT = project_root()
DATA_ROOT = PROJECT_ROOT / "dataset" / "EventHallusion"
RESULT_ROOT = PROJECT_ROOT / "result" / "EventHallusion"
SUPPORTED_SPLITS = ("entire", "misleading", "mix")

# Same suffix used by run_gpt4o.py for binary questions.
YES_NO_INSTRUCTION = "Please answer yes or no:"

RUN_FRAMES = NUM_FRAMES
RUN_MAX_PIXELS = MAX_PIXELS
RUN_SPLIT = "entire"
RESULT_DIR = RESULT_ROOT / "entire"
RESULT_JSON = RESULT_DIR / "baseline_qwen2.5_3B.json"


def result_names(num_frames: int, max_pixels: int) -> tuple[str, str]:
    """Put the sampling setting in the file name."""
    tag = f"f{num_frames}_p{max_pixels}"
    return f"baseline_qwen2.5_3B_{tag}.json", f"data_qwen2.5_3B_{tag}"


def configure_run(split: str, num_frames: int, max_pixels: int) -> None:
    """Store the split, sampling setting, and result path."""
    global RUN_FRAMES, RUN_MAX_PIXELS, RUN_SPLIT, RESULT_DIR, RESULT_JSON
    if split not in SUPPORTED_SPLITS:
        raise ValueError(f"split must be one of {SUPPORTED_SPLITS}")
    if num_frames < 2 or num_frames % 2 != 0:
        raise ValueError("num_frames must be an even integer of at least 2")
    if max_pixels < 1:
        raise ValueError("max_pixels must be positive")
    json_name, _ = result_names(num_frames, max_pixels)
    RUN_FRAMES = num_frames
    RUN_MAX_PIXELS = max_pixels
    RUN_SPLIT = split
    RESULT_DIR = RESULT_ROOT / split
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


def video_dir_for(split: str) -> Path:
    """Map a question split onto the local video folder.

    The Hugging Face copy keeps mix clips under videos/interleave, while
    entire and misleading use folders with the same names as the splits.
    """
    if split == "mix":
        return DATA_ROOT / "videos" / "interleave"
    return DATA_ROOT / "videos" / split


def data_json_for(split: str) -> Path:
    """Return the question file for one split."""
    return DATA_ROOT / f"{split}_questions.json"


def video_path_for(split: str, video_id: str) -> Path:
    """Return the local mp4 for one annotated video id."""
    path = video_dir_for(split) / f"{video_id}.mp4"
    if not path.is_file():
        raise FileNotFoundError(f"video not found: {path}")
    return path


def normalize_gold(answer: str) -> str:
    """Map gold strings such as 'No.' onto yes/no."""
    text = answer.strip().lower().rstrip(".")
    if text in {"yes", "no"}:
        return text
    raise ValueError(f"unexpected gold answer: {answer}")


def load_items(split: str) -> list[dict]:
    """Flatten one split into question rows in file order.

    A few entire and misleading videos have two questions. Each question
    becomes its own checkpoint row so a kill during the second question
    still keeps the first.
    """
    path = data_json_for(split)
    with path.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"{path} does not contain EventHallusion items")
    items = []
    for entry in raw:
        video_id = str(entry["id"])
        questions = entry.get("questions")
        if not isinstance(questions, list) or not questions:
            raise ValueError(f"{video_id} has no questions")
        for question_index, question in enumerate(questions):
            items.append(
                {
                    "id": f"{video_id}-{question_index}",
                    "video": video_id,
                    "question_index": question_index,
                    "split": split,
                    "category": str(entry.get("category", "")),
                    "question": str(question["question"]),
                    "question_type": str(question.get("type", "hallucination")),
                    "correct_answer": normalize_gold(str(question["answer"])),
                    "event_info": entry.get("event_info", {}),
                }
            )
    return items


def load_finished_results(item_count: int) -> list[dict]:
    """Load answers saved by an earlier run of this same setting."""
    path = checkpoint_path()
    if path.is_file():
        with path.open("r", encoding="utf-8") as handle:
            saved_checkpoint = json.load(handle)
        expected = {
            "split": RUN_SPLIT,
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
    """An item is finished when a yes/no/unparsed label has been stored."""
    return isinstance(record, dict) and record.get("llm_answer") in {
        "yes",
        "no",
        "unparsed",
    }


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
        "split": RUN_SPLIT,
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


def extract_pred(raw_text: str) -> str:
    """Read the first word the way eval_binary.py does.

    Official code lowercases the reply and checks startswith('yes') or
    startswith('no'). Matching replies become Yes. or No. Everything
    else is treated as unparsed here.
    """
    text = raw_text.strip().lower()
    if text.startswith("yes"):
        return "yes"
    if text.startswith("no"):
        return "no"
    return "unparsed"


def frames_for_video(frame_cache: dict, split: str, video_id: str):
    """Sample one clip, and reuse frames when the next question shares it."""
    cache_key = f"{split}:{video_id}"
    if frame_cache.get("key") != cache_key:
        frame_cache["key"] = cache_key
        frame_cache["sampled"] = sample_frames(
            video_path_for(split, video_id), RUN_FRAMES
        )
    return frame_cache["sampled"]


def answer_item(model, processor, device: str, item: dict, frame_cache: dict) -> dict:
    """Ask one binary EventHallusion question about one video."""
    frames, source_fps = frames_for_video(frame_cache, item["split"], item["video"])
    raw_text = generate_from_frames(
        model,
        processor,
        device,
        frames,
        source_fps,
        item["question"],
        max_pixels=RUN_MAX_PIXELS,
        answer_instruction=YES_NO_INSTRUCTION,
        max_new_tokens=MAX_NEW_TOKENS,
    )
    return {
        "id": item["id"],
        "video": item["video"],
        "question_index": item["question_index"],
        "split": item["split"],
        "category": item["category"],
        "question": item["question"],
        "question_type": item["question_type"],
        "llm_answer": extract_pred(raw_text),
        "raw_answer": raw_text.strip(),
        "correct_answer": item["correct_answer"],
        "event_info": item["event_info"],
    }


def score_counts(records: list[dict]) -> dict[str, int]:
    """Count official accuracy and the unparsed replies."""
    counts = {
        "correct": 0,
        "wrong": 0,
        "unparsed": 0,
        "pred_yes": 0,
        "pred_no": 0,
    }
    for record in records:
        predicted = record["llm_answer"]
        if predicted == "yes":
            counts["pred_yes"] += 1
        elif predicted == "no":
            counts["pred_no"] += 1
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
    """Write binary accuracy for one EventHallusion split."""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    _, metric_stem = result_names(RUN_FRAMES, RUN_MAX_PIXELS)
    path = RESULT_DIR / f"{metric_stem}_{stamp}.txt"
    total = len(records)
    counts = score_counts(records)
    lines = [
        "EventHallusion binary baseline",
        f"split: {RUN_SPLIT}",
        "model: Qwen2.5-VL-3B-Instruct",
        f"frames: {RUN_FRAMES}",
        f"max_pixels: {RUN_MAX_PIXELS}",
        f"time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"questions: {total}",
        "",
        "Scoring follows eval_binary.py: the reply must start with yes or no.",
        "Rates use the number of questions as the denominator.",
        "",
        f"accuracy: {format_count(counts['correct'], total)}",
        f"wrong: {format_count(counts['wrong'], total)}",
        f"unparsed: {format_count(counts['unparsed'], total)}",
        f"predicted yes: {format_count(counts['pred_yes'], total)}",
        f"predicted no: {format_count(counts['pred_no'], total)}",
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
    """Check the official first-word rule before any video is opened."""
    if extract_pred("Yes") != "yes":
        raise RuntimeError("Yes was not parsed")
    if extract_pred("No.") != "no":
        raise RuntimeError("No. was not parsed")
    if extract_pred("yes, the person is eating") != "yes":
        raise RuntimeError("yes with a continuation was not parsed")
    if extract_pred("The answer is no") != "unparsed":
        raise RuntimeError("a mid-sentence no must stay unparsed")
    if normalize_gold("No.") != "no" or normalize_gold("Yes.") != "yes":
        raise RuntimeError("gold normalization failed")


def run_split(split: str, model, processor, device: str) -> Path:
    """Evaluate one EventHallusion split with checkpointed answers."""
    configure_run(split, RUN_FRAMES, RUN_MAX_PIXELS)
    items = load_items(split)
    missing = []
    for item in items:
        path = video_dir_for(split) / f"{item['video']}.mp4"
        if not path.is_file():
            missing.append(item["video"])
    if missing:
        raise FileNotFoundError(
            f"{len(set(missing))} videos are missing for {split}, "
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
    if finished < len(results) - 1:
        raise ValueError(
            f"{RESULT_JSON} has a gap at index {finished}; "
            "only a prefix of finished items can be resumed"
        )
    if finished < len(results):
        del results[finished:]

    print(f"split: {split}")
    print(f"frames: {RUN_FRAMES}")
    print(f"max_pixels: {RUN_MAX_PIXELS}")
    print(f"result: {RESULT_JSON}")
    print(f"checkpoint: {checkpoint_path()}")
    print(f"dataset questions: {len(items)}")
    print(f"already finished: {finished}/{len(items)}", flush=True)

    if finished < len(items):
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
                f"  llm={record['llm_answer']} correct={record['correct_answer']}",
                flush=True,
            )
            print(f"checkpoint saved: {checkpoint_path()}", flush=True)
            print(f"saved {index + 1}/{len(items)}", flush=True)
    else:
        print("result JSON is already complete")

    metric_path = write_metrics(results)
    print(f"metrics: {metric_path}")
    return metric_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the Qwen2.5-VL-3B baseline on EventHallusion."
    )
    parser.add_argument(
        "--split",
        choices=(*SUPPORTED_SPLITS, "all"),
        default="all",
        help="Which EventHallusion subset to evaluate. Default is all three.",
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
    if not MODEL_DIR.is_dir():
        raise FileNotFoundError(f"model folder not found: {MODEL_DIR}")
    if not DATA_ROOT.is_dir():
        raise FileNotFoundError(f"dataset folder not found: {DATA_ROOT}")

    # Frames and pixels are fixed for the whole process before the first split.
    global RUN_FRAMES, RUN_MAX_PIXELS
    if args.num_frames < 2 or args.num_frames % 2 != 0:
        raise ValueError("num_frames must be an even integer of at least 2")
    if args.max_pixels < 1:
        raise ValueError("max_pixels must be positive")
    RUN_FRAMES = args.num_frames
    RUN_MAX_PIXELS = args.max_pixels

    splits = list(SUPPORTED_SPLITS) if args.split == "all" else [args.split]
    device, dtype = choose_device()
    print(f"device: {device}")
    print(f"dtype: {dtype}")
    model, processor = load_model(device, dtype)
    for split in splits:
        run_split(split, model, processor, device)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"baseline failed: {exc}", file=sys.stderr)
        raise
