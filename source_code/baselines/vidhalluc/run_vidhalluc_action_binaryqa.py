"""Baseline: VidHalluc action binary questions.

This is the plain Qwen2.5-VL-3B answer. It does not add a visual-evidence
prefix and it does not change the decoder. Each question is asked about
two clips. The gold label is yes for the clip that contains the action
and no for the other clip.

The extra instruction is the one used by the official VidHalluc inference
script: answer with a single word, Yes or No. A question counts as correct
only when both clips match their gold labels. That is the accuracy
reported by eval/evaluation/eval_bqa.py.

Each clip is saved before the next clip starts. Running the same command
again continues at the first clip that does not yet have an answer. The
metric file is written only after every question has both answers.

Videos are stored in data/ACH_videos.zip. A clip is unpacked into data/ACH
the first time it is asked. A later question that uses the same clip
reuses the unpacked file and the frames sampled for it.

Run from any directory:

    python source_code/baselines/vidhalluc/run_vidhalluc_action_binaryqa.py
"""


from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.paths import project_root

import argparse
import json
import os
import shutil
import zipfile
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
DATA_JSON = PROJECT_ROOT / "dataset" / "VidHalluc" / "ach_binaryqa.json"
ZIP_PATH = PROJECT_ROOT / "dataset" / "VidHalluc" / "data" / "ACH_videos.zip"
VIDEO_DIR = PROJECT_ROOT / "dataset" / "VidHalluc" / "data" / "ACH"
RESULT_DIR = PROJECT_ROOT / "result" / "VidHalluc" / "action_binaryqa"

# Same sentence appended by eval/inference/video_hallu_bqa.py.
YES_NO_INSTRUCTION = "Only answer with a single word 'Yes' or 'No'."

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
    """Read every binary question in group order, then question order.

    ach_binaryqa.json is a dictionary. Each value is a list of questions,
    and each question maps two clip names to Yes or No. The list returned
    here is flat, so a checkpoint can store one index into it.
    """
    with DATA_JSON.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)
    if not isinstance(raw, dict) or not raw:
        raise ValueError(f"{DATA_JSON} does not contain binary questions")
    items = []
    for group_id in sorted(raw, key=lambda value: int(value)):
        questions = raw[group_id]
        if not isinstance(questions, list):
            raise ValueError(f"group {group_id} is not a question list")
        for question_index, question in enumerate(questions):
            clips = []
            for video_id, gold in question["a"].items():
                label = str(gold).strip().lower()
                if label not in {"yes", "no"}:
                    raise ValueError(
                        f"group {group_id} question {question_index} "
                        f"has an unexpected gold label {gold}"
                    )
                clips.append({"video": video_id, "correct_answer": label})
            if len(clips) != 2:
                raise ValueError(
                    f"group {group_id} question {question_index} "
                    "does not have two clips"
                )
            items.append(
                {
                    "id": f"{group_id}-{question_index}",
                    "group_id": str(group_id),
                    "question_index": question_index,
                    "question": question["q"],
                    "clips": clips,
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

    The checkpoint must name action_binaryqa, the same frame count, and
    the same pixel budget. A result file without a checkpoint is still
    accepted.
    """
    path = checkpoint_path()
    if path.is_file():
        with path.open("r", encoding="utf-8") as handle:
            saved_checkpoint = json.load(handle)
        expected = {
            "split": "action_binaryqa",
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


def clip_is_saved(clip: dict) -> bool:
    """True when this clip already has a model answer."""
    return isinstance(clip, dict) and "llm_answer" in clip


def question_is_complete(record: dict) -> bool:
    """A question is finished only when both clips have a model answer."""
    clips = record.get("clips")
    if not isinstance(clips, list) or len(clips) != 2:
        return False
    return all(clip_is_saved(clip) for clip in clips)


def save_checkpoint(results: list[dict], total_items: int) -> None:
    """Save every finished clip and the position of the next question.

    completed_items counts questions whose two clips are both on disk.
    next_index is the dataset position the next run should continue from.
    A question with only the first clip saved keeps next_index on itself.
    """
    completed = 0
    while completed < len(results) and question_is_complete(results[completed]):
        completed += 1
    atomic_write_text(
        RESULT_JSON,
        json.dumps(results, ensure_ascii=False, indent=4) + "\n",
    )
    checkpoint = {
        "split": "action_binaryqa",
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


def parse_yes_no_token(raw_text: str) -> str:
    """Read the first Yes or No the way the official evaluator does.

    eval_bqa.py keeps the text before the first period or comma. "Yes."
    and "Yes, the man is driving" both become yes. A sentence that does
    not start with that word is left unparsed.
    """
    chunk = raw_text.strip().split(".")[0].split(",")[0].strip().lower()
    if chunk in {"yes", "no"}:
        return chunk
    return "unparsed"


def frames_for_video(frame_cache: dict, video_id: str):
    """Sample one clip, and reuse those frames if the next question needs it.

    Two questions in one group usually name the same two clips. Keeping
    the last clip avoids decoding it again.
    """
    if frame_cache.get("video") != video_id:
        frame_cache["video"] = video_id
        frame_cache["sampled"] = sample_frames(video_path_for(video_id), RUN_FRAMES)
    return frame_cache["sampled"]


def answer_question(
    model,
    processor,
    device: str,
    item: dict,
    record: dict,
    frame_cache: dict,
    total_items: int,
    results: list[dict],
) -> None:
    """Ask the clips that are not in the checkpoint yet.

    The checkpoint is written after each clip. Stopping during the second
    clip keeps the first clip's answer.
    """
    record["id"] = item["id"]
    record["group_id"] = item["group_id"]
    record["question_index"] = item["question_index"]
    record["question"] = item["question"]
    saved_clips = record.get("clips")
    if not isinstance(saved_clips, list) or len(saved_clips) != 2:
        record["clips"] = [
            {"video": clip["video"], "correct_answer": clip["correct_answer"]}
            for clip in item["clips"]
        ]
    for clip_index, source in enumerate(item["clips"]):
        saved = record["clips"][clip_index]
        if saved.get("video") != source["video"]:
            raise ValueError(
                f"saved clip {clip_index} of {item['id']} does not match the dataset"
            )
        if saved.get("correct_answer") != source["correct_answer"]:
            raise ValueError(
                f"saved gold label of {item['id']} does not match the dataset"
            )
        if clip_is_saved(saved):
            print(
                f"  {source['video']}: loaded llm={saved['llm_answer']} "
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
            item["question"],
            max_pixels=RUN_MAX_PIXELS,
            answer_instruction=YES_NO_INSTRUCTION,
            max_new_tokens=MAX_NEW_TOKENS,
        )
        saved["llm_answer"] = parse_yes_no_token(raw_text)
        saved["raw_answer"] = raw_text.strip()
        save_checkpoint(results, total_items)
        print(
            f"  {source['video']}: llm={saved['llm_answer']} "
            f"correct={saved['correct_answer']}",
            flush=True,
        )
        print(f"checkpoint saved: {checkpoint_path()}", flush=True)


def score_counts(records: list[dict]) -> dict[str, int]:
    """Count pair-level outcomes. One question has two clips.

    both_correct is the official accuracy: both clips match their labels.
    The gold pair is always one yes and one no. both_yes means the model
    affirmed the action in both clips. both_no means it rejected the
    action in both. reversed means it swapped the two labels.
    """
    counts = {
        "both_correct": 0,
        "both_yes": 0,
        "both_no": 0,
        "reversed": 0,
        "unparsed": 0,
    }
    for record in records:
        first, second = record["clips"]
        predicted = (first["llm_answer"], second["llm_answer"])
        gold = (first["correct_answer"], second["correct_answer"])
        if "unparsed" in predicted:
            counts["unparsed"] += 1
        if predicted == gold:
            counts["both_correct"] += 1
        elif predicted == ("yes", "yes"):
            counts["both_yes"] += 1
        elif predicted == ("no", "no"):
            counts["both_no"] += 1
        elif predicted == (gold[1], gold[0]):
            counts["reversed"] += 1
    return counts


def format_count(count: int, total: int) -> str:
    """Show a count, its fraction of the questions, and the rate."""
    if total == 0:
        return f"{count}/0 (undefined)"
    return f"{count}/{total} ({count / total:.4f})"


def write_metrics(records: list[dict]) -> Path:
    """Write the official pair accuracy and the three answer patterns."""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    _, metric_stem = result_names(RUN_FRAMES, RUN_MAX_PIXELS)
    path = RESULT_DIR / f"{metric_stem}_{stamp}.txt"
    total = len(records)
    counts = score_counts(records)
    lines = [
        "VidHalluc action binary QA baseline",
        "split: action_binaryqa",
        "model: Qwen2.5-VL-3B-Instruct",
        f"frames: {RUN_FRAMES}",
        f"max_pixels: {RUN_MAX_PIXELS}",
        f"time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"questions: {total}",
        "",
        "A question is correct only when both clips are correct.",
        "Rates use the number of questions as the denominator.",
        "",
        f"accuracy: {format_count(counts['both_correct'], total)}",
        f"both yes: {format_count(counts['both_yes'], total)}",
        f"both no: {format_count(counts['both_no'], total)}",
        f"reversed: {format_count(counts['reversed'], total)}",
        f"questions with an unparsed answer: {counts['unparsed']}",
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
        description="Run the Qwen2.5-VL-3B baseline on VidHalluc action binary QA."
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
    missing = sorted(
        {
            clip["video"]
            for item in items
            for clip in item["clips"]
            if clip["video"] not in ZIP_MEMBERS
        }
    )
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} videos are missing from {ZIP_PATH}, "
            f"for example {missing[0]}"
        )
    results = load_finished_results(len(items))
    finished = 0
    while finished < len(results) and question_is_complete(results[finished]):
        saved = results[finished]
        source = items[finished]
        if saved.get("id") != source["id"] or saved.get("question") != source["question"]:
            raise ValueError(
                f"saved item {finished} does not match dataset item {source['id']}"
            )
        finished += 1
    if finished < len(results) - 1:
        raise ValueError(
            f"{RESULT_JSON} has a gap at index {finished}; "
            "only a prefix of finished questions can be resumed"
        )

    print("split: action_binaryqa")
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
            if index == len(results):
                results.append(
                    {
                        "id": item["id"],
                        "group_id": item["group_id"],
                        "question_index": item["question_index"],
                        "question": item["question"],
                        "clips": [
                            {
                                "video": clip["video"],
                                "correct_answer": clip["correct_answer"],
                            }
                            for clip in item["clips"]
                        ],
                    }
                )
            elif index > len(results):
                raise ValueError(f"result list is missing index {index}")
            print(
                f"[{index + 1}/{len(items)}] {item['id']} {item['question']}",
                flush=True,
            )
            answer_question(
                model,
                processor,
                device,
                item,
                results[index],
                frame_cache,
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
