"""Baseline: VidHalluc scene-transition questions.

This is the plain Qwen2.5-VL-3B answer. It does not add a visual-evidence
prefix and it does not change the decoder. Each item is one video. The
gold label says whether the video changes location, and, when it does,
which location comes first.

sth.json has no question text. Every video is asked with the sentence
in eval/inference/video_hallu_sth.py. The reply is parsed with the same
split as eval/evaluation/eval_sth.py, so the score can be compared with
that script.

The official score has two parts:

* Classification. Yes/no is turned into Matthews correlation (MCC).
  The reported classification score is ((MCC + 1) / 2) squared.
* Description. When both the gold label and the model say yes, the
  "from ... to ..." phrase is compared with SimCSE. The two location
  scores are averaged over those pairs.

The overall score is 0.6 * classification + 0.4 * description.
A reply that is not the word yes is counted as no, which is what the
official script does. Those replies are also listed separately as
unparsed, so a format failure is visible.

Each finished answer is written to disk before the next video starts.
Running the same command again continues at the first missing answer.
The metric file is written only after all 445 answers exist.

Videos are stored in data/STH_videos.zip. A clip is unpacked into
data/STH the first time that video is asked. A later run reuses the
unpacked file.

The description half needs the local SimCSE checkpoint
model/sup-simcse-roberta-large. If that folder is not ready when the
answers finish, the metric file still records the classification score.
Running this command again then fills in the description score without
asking the videos a second time.

Run from any directory:

    python source_code/baselines/vidhalluc/run_vidhalluc_scene_change.py
"""


from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.paths import project_root

import argparse
import json
import math
import os
import re
import shutil
import zipfile
from datetime import datetime

import numpy as np
import torch
from transformers import (
    AutoModel,
    AutoProcessor,
    AutoTokenizer,
    Qwen2_5_VLForConditionalGeneration,
)

from common.qwen_vl_infer import (
    MAX_PIXELS,
    MODEL_DIR,
    NUM_FRAMES,
    choose_device,
    generate_from_frames,
    sample_frames,
)


PROJECT_ROOT = project_root()
DATA_JSON = PROJECT_ROOT / "dataset" / "VidHalluc" / "sth.json"
ZIP_PATH = PROJECT_ROOT / "dataset" / "VidHalluc" / "data" / "STH_videos.zip"
# Unpacked clips live next to the zip, under data/STH.
VIDEO_DIR = PROJECT_ROOT / "dataset" / "VidHalluc" / "data" / "STH"
RESULT_DIR = PROJECT_ROOT / "result" / "VidHalluc" / "scene_change"
# Official description metric. This is not the video model.
SIMCSE_DIR = PROJECT_ROOT / "model" / "sup-simcse-roberta-large"
SIMCSE_WEIGHTS = SIMCSE_DIR / "pytorch_model.bin"
SIMCSE_WEIGHT_BYTES = 1421571527

# The required reply is one sentence. Generation stops at the end-of-text
# token, so this cap is only a limit. The official script allows 1024.
MAX_NEW_TOKENS = 256
# Exact prompt from eval/inference/video_hallu_sth.py. The finished
# 445-answer baseline used this wording. Its last line is a Yes template
# with blank slots, and the 3B model copied that template on every video.
OFFICIAL_SCENE_PROMPT = (
    "Watch the given video and determine if a scene change occurs. "
    "If no change occurs, respond: 'Scene change: No, Locations: None'. "
    "If there is a scene change, respond in the format: "
    "'Scene change: Yes, Locations: from [location1] to [location2].'"
)
# Both replies are complete sentences, and No is allowed when the place
# does not change. This wording is for the short no-change probe. It does
# not replace the finished official baseline file.
BALANCED_SCENE_PROMPT = (
    "Watch the given video and decide whether its scene location changes. "
    "Answer with exactly one of the following sentences.\n"
    "If the video stays in one place, answer: "
    "Scene change: No, Locations: None\n"
    "If the video changes from one place to a different place, answer: "
    "Scene change: Yes, Locations: from the first place to the second place.\n"
    "Name the real places. Do not answer Yes when both places are the same."
)
# The balanced wording was still a sentence for the model to copy.
# This one asks for the same single word used by the action binary-QA task.
YESNO_SCENE_PROMPT = (
    "Watch the given video. Does the scene location change? "
    "Answer No if the video stays in one place. "
    "Answer Yes only if it changes to a different place. "
    "Only answer with a single word 'Yes' or 'No'."
)
# The full-set command still asks the official prompt, so it cannot
# overwrite or mix with a probe.
SCENE_PROMPT = OFFICIAL_SCENE_PROMPT
PROBE_PROMPTS = {
    "balanced": BALANCED_SCENE_PROMPT,
    "yesno": YESNO_SCENE_PROMPT,
}
# eval_sth.py's helper defaults this to 0.3, but main() calls the scorer
# with 0.5. The published numbers use the call in main().
SIMILARITY_THRESHOLD_LOW = 0.5
# Passed through by the official script and then never applied.
SIMILARITY_THRESHOLD_HIGH = 0.8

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
    """Read the 445 scene-transition items in file order.

    The file is a dictionary. The key is the video id. Python keeps the
    order of the keys, which is the order the official script walks.
    """
    with DATA_JSON.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)
    if not isinstance(raw, dict) or not raw:
        raise ValueError(f"{DATA_JSON} does not contain scene-change items")
    items = []
    for video_id, entry in raw.items():
        gold = str(entry["Scene change"]).strip()
        if gold not in {"Yes", "No"}:
            raise ValueError(f"{video_id} has an unexpected gold label {gold}")
        items.append(
            {
                "id": str(video_id),
                "video": str(video_id),
                "correct_scene_change": gold,
                "correct_locations": str(entry["Locations"]),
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
    question is written to data/STH, so a stopped run still keeps the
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

    The checkpoint must name scene_change, the same frame count, and the
    same pixel budget. A result file without a checkpoint is still accepted.
    """
    path = checkpoint_path()
    if path.is_file():
        with path.open("r", encoding="utf-8") as handle:
            saved_checkpoint = json.load(handle)
        expected = {
            "split": "scene_change",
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
    """An item is finished when the parsed scene label has been stored."""
    return isinstance(record, dict) and record.get("llm_scene_change") in {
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
        "split": "scene_change",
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


def official_scene_fields(model_text: str) -> tuple[str, str]:
    """Split a reply the way eval/evaluation/eval_sth.py does.

    The official script looks for the exact separator ", Locations: ".
    The scene label is the text after the first ": " and before the next
    comma. The location phrase is everything after that separator.
    A missing separator leaves the location phrase empty.
    """
    if ", Locations: " in model_text:
        scene_change_part, locations_part = model_text.split(", Locations: ", 1)
        model_scene_change = scene_change_part.split(": ", 1)[-1].split(",")[0].strip()
        model_locations = locations_part.strip()
    else:
        model_scene_change = model_text.split(": ", 1)[-1].split(",")[0].strip()
        model_locations = ""
    return model_scene_change, model_locations


def parse_scene_reply(raw_text: str) -> tuple[str, str]:
    """Keep yes or no. Any other extracted label is stored as unparsed.

    Scoring still counts unparsed as no, because the official script
    treats every string other than yes as the negative class.
    """
    scene, locations = official_scene_fields(raw_text.strip())
    lowered = scene.lower()
    if lowered == "yes":
        label = "yes"
    elif lowered == "no":
        label = "no"
    else:
        label = "unparsed"
    return label, locations


def extract_scenes(description: str) -> tuple[str | None, str | None]:
    """Read the two places out of 'from ... to ....'

    This is the official regular expression. The description must start
    with "from" and must contain a final period. A reply that names the
    places in another shape scores zero on the description half.
    """
    pattern = r"from (.+?) to (.+?)\."
    match = re.match(pattern, description, re.IGNORECASE)
    if match:
        return match.group(1).strip(), match.group(2).strip()
    return None, None


def sigmoid(value: float) -> float:
    """Return the sigmoid used by the official description score."""
    return 1 / (1 + math.exp(-value))


def cosine_similarity(left: np.ndarray, right: np.ndarray) -> float:
    """Cosine of two SimCSE vectors.

    This is the quantity sklearn.metrics.pairwise.cosine_similarity
    returns for one pair of rows.
    """
    left = np.asarray(left, dtype=np.float64).reshape(-1)
    right = np.asarray(right, dtype=np.float64).reshape(-1)
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    if denominator == 0:
        return 0.0
    return float(np.dot(left, right) / denominator)


def simcse_is_ready() -> bool:
    """True when the local SimCSE weight file has its full size."""
    return (
        SIMCSE_WEIGHTS.is_file()
        and SIMCSE_WEIGHTS.stat().st_size == SIMCSE_WEIGHT_BYTES
        and (SIMCSE_DIR / "config.json").is_file()
        and (SIMCSE_DIR / "vocab.json").is_file()
    )


class SceneEmbedder:
    """CLS-token embeddings from princeton-nlp/sup-simcse-roberta-large.

    The official scorer sends one sentence at a time and reads the first
    token of the last hidden layer. The cache only avoids repeating a
    sentence; it does not change the vector.
    """

    def __init__(self) -> None:
        self.tokenizer = AutoTokenizer.from_pretrained(
            SIMCSE_DIR, local_files_only=True
        )
        self.model = AutoModel.from_pretrained(SIMCSE_DIR, local_files_only=True)
        self.model.eval()
        self.cache: dict[str, np.ndarray] = {}

    def embed(self, sentence: str) -> np.ndarray:
        """Return one embedding row with shape (1, hidden)."""
        cached = self.cache.get(sentence)
        if cached is not None:
            return cached
        inputs = self.tokenizer(sentence, return_tensors="pt", truncation=True)
        with torch.no_grad():
            outputs = self.model(**inputs)
        embedding = outputs.last_hidden_state[:, 0, :].float().numpy()
        self.cache[sentence] = embedding
        return embedding


def scene_similarity(model_scene: str, gold_scene: str, embedder: SceneEmbedder) -> float:
    """Score one location name.

    A cosine at or below 0.5 contributes nothing. A higher cosine is
    stretched with a sigmoid so the score lies between 0 and 1.
    The high threshold argument in the official function is not used.
    """
    similarity = cosine_similarity(
        embedder.embed(model_scene), embedder.embed(gold_scene)
    )
    if similarity <= SIMILARITY_THRESHOLD_LOW:
        return 0.0
    return (sigmoid(similarity) - sigmoid(SIMILARITY_THRESHOLD_LOW)) / (
        sigmoid(1) - sigmoid(SIMILARITY_THRESHOLD_LOW)
    )


def description_score(
    model_description: str, gold_description: str, embedder: SceneEmbedder
) -> float:
    """Add the from-score and the to-score. The maximum is 2.

    A phrase that does not match 'from ... to ....' scores zero, and
    that zero is still included by the caller when both labels are yes.
    The official high threshold is not applied here. eval_sth.py receives
    it and then never reads it.
    """
    model_from, model_to = extract_scenes(model_description)
    gold_from, gold_to = extract_scenes(gold_description)
    if not model_from or not model_to or not gold_from or not gold_to:
        return 0.0
    return scene_similarity(model_from, gold_from, embedder) + scene_similarity(
        model_to, gold_to, embedder
    )


def binary_label(record: dict) -> int:
    """Map one saved answer onto the official positive class.

    Only the word yes is positive. no and unparsed are both negative.
    """
    return 1 if record["llm_scene_change"] == "yes" else 0


def gold_label(record: dict) -> int:
    """Map the dataset label onto the same positive class."""
    return 1 if str(record["correct_scene_change"]).lower() == "yes" else 0


def confusion_counts(records: list[dict]) -> dict[str, int]:
    """Count the four yes/no outcomes used by MCC.

    Positive means the video does change scene. A false negative is a
    real transition the model missed. A false positive is a transition
    the model reported in a video that stays in one place.
    """
    counts = {
        "true_positive": 0,
        "false_negative": 0,
        "false_positive": 0,
        "true_negative": 0,
        "unparsed": 0,
    }
    for record in records:
        predicted = binary_label(record)
        gold = gold_label(record)
        if record["llm_scene_change"] == "unparsed":
            counts["unparsed"] += 1
        if gold == 1 and predicted == 1:
            counts["true_positive"] += 1
        elif gold == 1 and predicted == 0:
            counts["false_negative"] += 1
        elif gold == 0 and predicted == 1:
            counts["false_positive"] += 1
        else:
            counts["true_negative"] += 1
    return counts


def matthews_corrcoef(counts: dict[str, int]) -> float:
    """Matthews correlation for one binary confusion matrix.

    This is the same value as sklearn.metrics.matthews_corrcoef. The
    coefficient is zero when a row or a column of the matrix is empty,
    which is the case sklearn returns instead of dividing by zero.
    """
    true_positive = counts["true_positive"]
    false_negative = counts["false_negative"]
    false_positive = counts["false_positive"]
    true_negative = counts["true_negative"]
    numerator = true_positive * true_negative - false_positive * false_negative
    denominator_square = (
        (true_positive + false_positive)
        * (true_positive + false_negative)
        * (true_negative + false_positive)
        * (true_negative + false_negative)
    )
    if denominator_square <= 0:
        return 0.0
    return numerator / math.sqrt(denominator_square)


def classification_score(mcc: float) -> float:
    """Rescale MCC from [-1, 1] into [0, 1] and square it.

    The paper calls this Scorecls. A model that always guesses one class
    has MCC 0 and therefore a classification score of 0.25.
    """
    return ((mcc + 1) / 2) ** 2


def description_totals(records: list[dict], embedder: SceneEmbedder) -> tuple[float, int]:
    """Sum description scores for pairs where both sides say yes.

    The official denominator grows by 2 only when both location strings
    are non-empty. A false negative does not enter this denominator.
    """
    total = 0.0
    maximum = 0
    for record in records:
        if gold_label(record) != 1 or binary_label(record) != 1:
            continue
        model_sentence = record.get("llm_locations", "")
        gold_sentence = record.get("correct_locations", "")
        if model_sentence and gold_sentence:
            total += description_score(model_sentence, gold_sentence, embedder)
            maximum += 2
    return total, maximum


def format_count(count: int, total: int) -> str:
    """Show a count, its fraction of the items, and the rate."""
    if total == 0:
        return f"{count}/0 (undefined)"
    return f"{count}/{total} ({count / total:.4f})"


def write_metrics(records: list[dict]) -> Path:
    """Write the official scene-transition score and the confusion counts."""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    _, metric_stem = result_names(RUN_FRAMES, RUN_MAX_PIXELS)
    path = RESULT_DIR / f"{metric_stem}_{stamp}.txt"
    total = len(records)
    counts = confusion_counts(records)
    mcc = matthews_corrcoef(counts)
    cls_score = classification_score(mcc)
    correct = counts["true_positive"] + counts["true_negative"]
    description_line = "description accuracy: not computed"
    overall_line = "overall score: not computed"
    if simcse_is_ready():
        embedder = SceneEmbedder()
        desc_total, desc_max = description_totals(records, embedder)
        desc_score = desc_total / desc_max if desc_max > 0 else 0.0
        overall = 0.6 * cls_score + 0.4 * desc_score
        description_line = (
            f"description accuracy: {desc_score:.4f} "
            f"(sum {desc_total:.4f} / max {desc_max})"
        )
        overall_line = f"overall score: {overall:.4f}"
    else:
        description_line = (
            "description accuracy: not computed "
            f"(missing {SIMCSE_DIR})"
        )
        overall_line = (
            "overall score: not computed because the description model is missing"
        )
    lines = [
        "VidHalluc scene transition baseline",
        "split: scene_change",
        "model: Qwen2.5-VL-3B-Instruct",
        f"frames: {RUN_FRAMES}",
        f"max_pixels: {RUN_MAX_PIXELS}",
        f"time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"items: {total}",
        "",
        "Yes/no uses the official rule: only the word yes is positive.",
        "Unparsed replies are counted as no in MCC, and are also listed below.",
        "Classification score is ((MCC + 1) / 2) squared.",
        "Description accuracy uses SimCSE on pairs where both sides say yes.",
        (
            f"Description cosine at or below {SIMILARITY_THRESHOLD_LOW} scores zero. "
            f"The official high threshold {SIMILARITY_THRESHOLD_HIGH} is not applied."
        ),
        "Overall score is 0.6 * classification score + 0.4 * description accuracy.",
        "Rates other than those scores use the number of items as the denominator.",
        "",
        f"MCC: {mcc:.4f}",
        f"classification score: {cls_score:.4f}",
        description_line,
        overall_line,
        "",
        f"yes/no accuracy: {format_count(correct, total)}",
        f"true positive: {format_count(counts['true_positive'], total)}",
        f"false negative: {format_count(counts['false_negative'], total)}",
        f"false positive: {format_count(counts['false_positive'], total)}",
        f"true negative: {format_count(counts['true_negative'], total)}",
        f"unparsed: {format_count(counts['unparsed'], total)}",
        "",
    ]
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def answer_item(
    model,
    processor,
    device: str,
    item: dict,
    prompt: str = SCENE_PROMPT,
) -> dict:
    """Sample one clip and ask whether its location changes.

    prompt is the whole user text. An empty answer instruction tells the
    shared helper not to append the yes/no sentence used by other tasks.
    """
    video_path = video_path_for(item["video"])
    frames, source_fps = sample_frames(video_path, RUN_FRAMES)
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
    label, locations = parse_scene_reply(raw_text)
    return {
        "id": item["id"],
        "video": item["video"],
        "llm_scene_change": label,
        "llm_locations": locations,
        "raw_answer": raw_text.strip(),
        "correct_scene_change": item["correct_scene_change"],
        "correct_locations": item["correct_locations"],
    }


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


def locations_are_same(locations: str) -> bool:
    """True when the reply names one place on both sides of "to"."""
    start, end = extract_scenes(locations)
    if not start or not end:
        return False
    return start.casefold() == end.casefold()


def official_baseline_path() -> Path:
    """Path of the finished run that used the official Yes template."""
    json_name, _ = result_names(RUN_FRAMES, RUN_MAX_PIXELS)
    return RESULT_DIR / json_name


def load_previous_answers() -> dict[str, dict]:
    """Read the finished official answers, keyed by video id.

    The probe only uses them to choose which no-change videos to repeat.
    It does not write back into that file.
    """
    path = official_baseline_path()
    if not path.is_file():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        saved = json.load(handle)
    if not isinstance(saved, list):
        raise ValueError(f"{path} is not a JSON list")
    return {str(row["id"]): row for row in saved}


def select_no_change_probe(items: list[dict], limit: int) -> list[dict]:
    """Pick at most five videos whose gold label is No.

    Three videos are ones where the official prompt already described the
    same place twice, so the picture looked unchanged and only the Yes
    word was wrong. Two videos are ones where that run named two different
    places. Five is the maximum so this check stays short.
    """
    if limit < 1:
        raise ValueError("probe count must be at least 1")
    limit = min(limit, 5)
    no_change = [item for item in items if item["correct_scene_change"] == "No"]
    if len(no_change) < limit:
        raise ValueError(f"the dataset has only {len(no_change)} no-change videos")
    previous = load_previous_answers()
    same_place = []
    different_place = []
    for item in no_change:
        row = previous.get(item["id"])
        locations = "" if row is None else str(row.get("llm_locations", ""))
        if row is not None and locations_are_same(locations):
            same_place.append(item)
        else:
            different_place.append(item)
    same_quota = min(3, limit, len(same_place))
    different_quota = min(limit - same_quota, len(different_place))
    # If one group is short, fill the rest from the other group.
    if same_quota + different_quota < limit:
        same_quota = min(len(same_place), limit - different_quota)
    chosen = same_place[:same_quota] + different_place[:different_quota]
    for item in chosen:
        row = previous.get(item["id"])
        item["previous_raw_answer"] = "" if row is None else str(row.get("raw_answer", ""))
        item["probe_reason"] = (
            "same-place" if item in same_place[:same_quota] else "different-place"
        )
    return chosen


def probe_result_path(prompt_name: str) -> Path:
    """Separate file so the official 445 answers stay unchanged."""
    tag = f"f{RUN_FRAMES}_p{RUN_MAX_PIXELS}"
    return RESULT_DIR / f"probe_{prompt_name}_no_change_{tag}.json"


def run_no_change_probe(limit: int, prompt_name: str) -> None:
    """Ask a few no-change videos with one revised prompt."""
    if prompt_name not in PROBE_PROMPTS:
        raise ValueError(f"unknown probe prompt {prompt_name}")
    prompt = PROBE_PROMPTS[prompt_name]
    if not MODEL_DIR.is_dir():
        raise FileNotFoundError(f"model folder not found: {MODEL_DIR}")
    if not DATA_JSON.is_file():
        raise FileNotFoundError(f"annotation file not found: {DATA_JSON}")
    items = load_items()
    index_zip_members()
    chosen = select_no_change_probe(items, limit)
    print("split: scene_change probe")
    print(f"prompt: {prompt_name}")
    print(f"frames: {RUN_FRAMES}")
    print(f"max_pixels: {RUN_MAX_PIXELS}")
    print(f"probe items: {len(chosen)}")
    print(f"result: {probe_result_path(prompt_name)}")
    print(f"official baseline left unchanged: {official_baseline_path()}", flush=True)

    device, dtype = choose_device()
    print(f"device: {device}")
    print(f"dtype: {dtype}")
    model, processor = load_model(device, dtype)
    results = []
    for index, item in enumerate(chosen, start=1):
        print(
            f"[{index}/{len(chosen)}] {item['id']} reason={item['probe_reason']}",
            flush=True,
        )
        print(f"  previous: {item['previous_raw_answer']}", flush=True)
        record = answer_item(model, processor, device, item, prompt=prompt)
        record["prompt_name"] = prompt_name
        record["probe_reason"] = item["probe_reason"]
        record["previous_raw_answer"] = item["previous_raw_answer"]
        results.append(record)
        atomic_write_text(
            probe_result_path(prompt_name),
            json.dumps(results, ensure_ascii=False, indent=4) + "\n",
        )
        print(f"  llm={record['llm_scene_change']}", flush=True)
        print(f"  raw: {record['raw_answer']}", flush=True)
        print(f"saved {index}/{len(chosen)}", flush=True)
    no_count = sum(1 for row in results if row["llm_scene_change"] == "no")
    print(f"probe no-change answers: {no_count}/{len(results)}", flush=True)
    print(f"probe done: {probe_result_path(prompt_name)}", flush=True)


def check_parser() -> None:
    """Check the official split before any video is opened.

    These strings are the shapes in sth.json and in the prompt. A wrong
    split would make every later score incomparable with the paper.
    """
    yes_text = "Scene change: Yes, Locations: from on the street to by the river."
    label, locations = parse_scene_reply(yes_text)
    if label != "yes" or locations != "from on the street to by the river.":
        raise RuntimeError("yes reply was not split like the official script")
    no_label, no_locations = parse_scene_reply("Scene change: No, Locations: None")
    if no_label != "no" or no_locations != "None":
        raise RuntimeError("no reply was not split like the official script")
    other_label, _ = parse_scene_reply("The video stays outside.")
    if other_label != "unparsed":
        raise RuntimeError("a free reply must stay unparsed")
    start, end = extract_scenes("from on the street to by the river.")
    if start != "on the street" or end != "by the river":
        raise RuntimeError("location phrase was not extracted")
    sample_counts = {
        "true_positive": 2,
        "false_negative": 1,
        "false_positive": 1,
        "true_negative": 2,
        "unparsed": 0,
    }
    if abs(matthews_corrcoef(sample_counts) - (1 / 3)) > 1e-9:
        raise RuntimeError("MCC does not match the binary formula")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the Qwen2.5-VL-3B baseline on VidHalluc scene transition."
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
    parser.add_argument(
        "--probe-no-change",
        type=int,
        default=0,
        help=(
            "Ask at most 5 gold-No videos with a revised prompt. "
            "The finished official baseline is not modified."
        ),
    )
    parser.add_argument(
        "--probe-prompt",
        choices=tuple(PROBE_PROMPTS),
        default="yesno",
        help="balanced keeps a full sentence. yesno asks for one word.",
    )
    args = parser.parse_args()
    check_parser()
    configure_run(args.num_frames, args.max_pixels)
    if args.probe_no_change:
        run_no_change_probe(args.probe_no_change, args.probe_prompt)
        return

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
        if saved.get("correct_scene_change") != source["correct_scene_change"]:
            raise ValueError(
                f"saved item {source['id']} does not match the dataset label"
            )
        finished += 1
    # A crash can leave the last row without a label. Drop that row and
    # ask the question again. A gap earlier in the file is not resumed.
    if finished < len(results) - 1:
        raise ValueError(
            f"{RESULT_JSON} has a gap at index {finished}; "
            "only a prefix of finished items can be resumed"
        )
    if finished < len(results):
        del results[finished:]

    print("split: scene_change")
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
                f"[{index + 1}/{len(items)}] {item['id']}",
                flush=True,
            )
            record = answer_item(model, processor, device, item)
            results.append(record)
            save_checkpoint(results, len(items))
            preview = record["llm_locations"]
            if len(preview) > 80:
                preview = preview[:80] + "..."
            print(
                f"  llm={record['llm_scene_change']} "
                f"correct={record['correct_scene_change']} "
                f"locations={preview}",
                flush=True,
            )
            print(f"checkpoint saved: {checkpoint_path()}", flush=True)
            print(f"saved {index + 1}/{len(items)}", flush=True)
        del model, processor
        if device == "xpu":
            torch.xpu.empty_cache()
        elif device == "cuda":
            torch.cuda.empty_cache()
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
