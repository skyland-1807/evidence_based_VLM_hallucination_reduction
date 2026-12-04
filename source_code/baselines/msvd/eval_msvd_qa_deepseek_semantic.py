# Summary: Sample MSVD-QA baseline answers and score them with DeepSeek using the Video-ChatGPT judge prompt.

"""Estimate MSVD-QA accuracy with DeepSeek semantic judging.

This script does not re-run the vision model. It reads finished answers from
the MSVD-QA baseline JSON, draws a fixed random sample, and asks DeepSeek
whether each prediction matches the gold answer meaningfully.

The judge prompt is copied from Video-ChatGPT's ActivityNet/MSVD quantitative
evaluation script so the protocol matches common Video-LLM tables:

    https://github.com/mbzuai-oryx/Video-ChatGPT/blob/main/quantitative_evaluation/evaluate_activitynet_qa.py

Predicted text sent to the judge is the model's raw reply (raw_answer), not
the first-word exact-match token. That matches open-ended Video-LLM eval.

API key path (do not commit this file):

    E:/Essay/API_KEY/key.txt

Run:

    python source_code/baselines/msvd/eval_msvd_qa_deepseek_semantic.py
    python source_code/baselines/msvd/eval_msvd_qa_deepseek_semantic.py --sample-size 1000 --seed 42
"""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.paths import project_root

import argparse
import ast
import json
import math
import os
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

from openai import OpenAI


PROJECT_ROOT = project_root()
API_KEY_PATH = PROJECT_ROOT / "API_KEY" / "key.txt"
RESULT_JSON = (
    PROJECT_ROOT
    / "result"
    / "MSVD-QA"
    / "test"
    / "baseline_qwen2.5_3B_f32_p307200.json"
)
OUT_DIR = PROJECT_ROOT / "result" / "MSVD-QA" / "test" / "semantic_deepseek"
DEFAULT_MODEL = "deepseek-chat"
BASE_URL = "https://api.deepseek.com"

SYSTEM_PROMPT = (
    "You are an intelligent chatbot designed for evaluating the correctness "
    "of generative outputs for question-answer pairs. "
    "Your task is to compare the predicted answer with the correct answer and "
    "determine if they match meaningfully. Here's how you can accomplish the task:"
    "------"
    "##INSTRUCTIONS: "
    "- Focus on the meaningful match between the predicted answer and the correct answer.\n"
    "- Consider synonyms or paraphrases as valid matches.\n"
    "- Evaluate the correctness of the prediction compared to the answer."
)

USER_PROMPT_TEMPLATE = (
    "Please evaluate the following video-based question-answer pair:\n\n"
    "Question: {question}\n"
    "Correct Answer: {answer}\n"
    "Predicted Answer: {pred}\n\n"
    "Provide your evaluation only as a yes/no and score where the score is an "
    "integer value between 0 and 5, with 5 indicating the highest meaningful match. "
    "Please generate the response in the form of a Python dictionary string with "
    "keys 'pred' and 'score', where value of 'pred' is a string of 'yes' or 'no' "
    "and value of 'score' is in INTEGER, not STRING."
    "DO NOT PROVIDE ANY OTHER OUTPUT TEXT OR EXPLANATION. Only provide the Python "
    "dictionary string. "
    "For example, your response should look like this: {{'pred': 'yes', 'score': 4.8}}."
)


def load_api_key(path: Path) -> str:
    """Read the DeepSeek key from a local text file."""
    if not path.is_file():
        raise FileNotFoundError(f"API key file not found: {path}")
    key = path.read_text(encoding="utf-8").strip()
    if not key:
        raise ValueError(f"API key file is empty: {path}")
    return key


def atomic_write_json(path: Path, payload: object) -> None:
    """Write JSON through a temporary file so a crash cannot truncate the store."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    with temporary.open("w", encoding="utf-8") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def build_sample(records: list[dict], sample_size: int, seed: int) -> list[dict]:
    """Draw a reproducible subset of finished baseline items."""
    if sample_size < 1:
        raise ValueError("sample_size must be positive")
    if sample_size > len(records):
        raise ValueError(
            f"sample_size={sample_size} exceeds available results ({len(records)})"
        )
    rng = random.Random(seed)
    indexes = sorted(rng.sample(range(len(records)), sample_size))
    sample = []
    for index in indexes:
        item = records[index]
        predicted = str(item.get("raw_answer") or item.get("llm_answer") or "").strip()
        sample.append(
            {
                "sample_index": index,
                "id": item["id"],
                "video_id": item["video_id"],
                "question": item["question"],
                "correct_answer": item["correct_answer"],
                "llm_answer": item.get("llm_answer"),
                "raw_answer": item.get("raw_answer"),
                "predicted_for_judge": predicted,
                "exact_match": bool(item.get("correct")),
            }
        )
    return sample


def parse_judge_text(text: str) -> dict:
    """Parse the Video-ChatGPT-style {'pred': 'yes', 'score': N} reply."""
    cleaned = text.strip()
    # Some models wrap the dict in markdown fences.
    fence = re.search(r"```(?:python|json)?\s*(.*?)```", cleaned, flags=re.S)
    if fence:
        cleaned = fence.group(1).strip()
    match = re.search(r"\{.*\}", cleaned, flags=re.S)
    if match:
        cleaned = match.group(0)
    try:
        value = ast.literal_eval(cleaned)
    except (SyntaxError, ValueError):
        value = json.loads(cleaned.replace("'", '"'))
    if not isinstance(value, dict):
        raise ValueError(f"judge reply is not a dict: {text!r}")
    pred = str(value.get("pred", "")).strip().lower()
    if "yes" in pred:
        pred_label = "yes"
    elif "no" in pred:
        pred_label = "no"
    else:
        raise ValueError(f"judge pred is neither yes nor no: {text!r}")
    score = value.get("score")
    score_number = int(float(score))
    if score_number < 0 or score_number > 5:
        raise ValueError(f"judge score out of range: {text!r}")
    return {"pred": pred_label, "score": score_number, "raw_judge": text}


def judge_one(client: OpenAI, model: str, item: dict, max_retries: int = 5) -> dict:
    """Ask DeepSeek to score one QA pair with the Video-ChatGPT prompt."""
    user_content = USER_PROMPT_TEMPLATE.format(
        question=item["question"],
        answer=item["correct_answer"],
        pred=item["predicted_for_judge"],
    )
    last_error: Exception | None = None
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_content},
                ],
                temperature=0,
                max_tokens=64,
                stream=False,
                extra_body={"thinking": {"type": "disabled"}},
            )
            content = response.choices[0].message.content or ""
            judged = parse_judge_text(content)
            return {
                **item,
                "judge_pred": judged["pred"],
                "judge_score": judged["score"],
                "judge_raw": judged["raw_judge"],
                "semantic_correct": judged["pred"] == "yes",
            }
        except Exception as exc:  # noqa: BLE001 - retry transient API/parse failures
            last_error = exc
            time.sleep(min(2**attempt, 20))
    raise RuntimeError(f"failed after {max_retries} retries for id={item['id']}: {last_error}")


def summarize(results: list[dict], population_size: int) -> dict:
    """Compute sample metrics and a normal-approx 95% CI for full-test accuracy."""
    n = len(results)
    yes = sum(1 for row in results if row.get("semantic_correct"))
    no = n - yes
    exact = sum(1 for row in results if row.get("exact_match"))
    score_sum = sum(int(row["judge_score"]) for row in results)
    p = yes / n if n else 0.0
    se = math.sqrt(p * (1.0 - p) / n) if n else 0.0
    # Finite-population correction when sampling without replacement from the test set.
    if population_size > 1 and n < population_size:
        fpc = math.sqrt((population_size - n) / (population_size - 1))
        se *= fpc
    return {
        "sample_size": n,
        "population_size": population_size,
        "yes_count": yes,
        "no_count": no,
        "semantic_accuracy": p,
        "semantic_accuracy_ci95": [max(0.0, p - 1.96 * se), min(1.0, p + 1.96 * se)],
        "average_score": score_sum / n if n else 0.0,
        "exact_match_accuracy_on_sample": exact / n if n else 0.0,
        "estimated_full_correct_count": round(p * population_size),
    }


def load_progress(path: Path) -> dict[int, dict]:
    """Load finished sample judgments keyed by sample_index."""
    if not path.is_file():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError(f"{path} is not a JSON list")
    return {int(row["sample_index"]): row for row in payload if "sample_index" in row}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="DeepSeek semantic evaluation on a MSVD-QA baseline sample."
    )
    parser.add_argument("--sample-size", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--result-json",
        type=Path,
        default=RESULT_JSON,
        help="Baseline prediction JSON from run_msvd_qa_baseline.py",
    )
    args = parser.parse_args()

    if not args.result_json.is_file():
        raise FileNotFoundError(f"baseline result not found: {args.result_json}")

    records = json.loads(args.result_json.read_text(encoding="utf-8"))
    if not isinstance(records, list) or not records:
        raise ValueError(f"{args.result_json} has no predictions")

    sample = build_sample(records, args.sample_size, args.seed)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tag = f"n{args.sample_size}_seed{args.seed}"
    progress_path = OUT_DIR / f"judgments_{tag}.json"
    metrics_path = OUT_DIR / f"metrics_{tag}.txt"
    summary_path = OUT_DIR / f"summary_{tag}.json"

    done = load_progress(progress_path)
    pending = [item for item in sample if item["sample_index"] not in done]
    print(f"baseline items: {len(records)}")
    print(f"sample size: {len(sample)} seed={args.seed}")
    print(f"already judged: {len(done)}")
    print(f"pending: {len(pending)}")
    print(f"model: {args.model}")
    print(f"progress: {progress_path}", flush=True)

    if pending:
        client = OpenAI(api_key=load_api_key(API_KEY_PATH), base_url=BASE_URL)
        workers = max(1, args.workers)
        completed = list(done.values())
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(judge_one, client, args.model, item): item["sample_index"]
                for item in pending
            }
            for future in as_completed(futures):
                row = future.result()
                done[row["sample_index"]] = row
                completed.append(row)
                # Persist after each success so an interrupt keeps finished judgments.
                ordered = [done[item["sample_index"]] for item in sample if item["sample_index"] in done]
                atomic_write_json(progress_path, ordered)
                print(
                    f"judged {len(done)}/{len(sample)} "
                    f"id={row['id']} semantic={row['judge_pred']} "
                    f"score={row['judge_score']} exact={row['exact_match']}",
                    flush=True,
                )

    ordered_results = [done[item["sample_index"]] for item in sample]
    if len(ordered_results) != len(sample):
        raise RuntimeError("sample is incomplete; re-run the same command to resume")

    summary = summarize(ordered_results, population_size=len(records))
    summary.update(
        {
            "judge_model": args.model,
            "seed": args.seed,
            "prompt_source": (
                "Video-ChatGPT quantitative_evaluation/evaluate_activitynet_qa.py"
            ),
            "predicted_field": "raw_answer",
            "baseline_result": str(args.result_json),
            "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
    )
    atomic_write_json(progress_path, ordered_results)
    atomic_write_json(summary_path, summary)

    lines = [
        "MSVD-QA DeepSeek semantic evaluation (Video-ChatGPT prompt)",
        f"time: {summary['time']}",
        f"baseline: {args.result_json}",
        f"judge_model: {args.model}",
        f"sample_size: {summary['sample_size']}",
        f"seed: {args.seed}",
        f"population_size: {summary['population_size']}",
        f"yes: {summary['yes_count']}",
        f"no: {summary['no_count']}",
        f"semantic_accuracy: {summary['semantic_accuracy']:.4f}",
        (
            "semantic_accuracy_ci95: "
            f"[{summary['semantic_accuracy_ci95'][0]:.4f}, "
            f"{summary['semantic_accuracy_ci95'][1]:.4f}]"
        ),
        f"average_score: {summary['average_score']:.4f}",
        (
            "exact_match_accuracy_on_sample: "
            f"{summary['exact_match_accuracy_on_sample']:.4f}"
        ),
        (
            "estimated_full_correct_count: "
            f"{summary['estimated_full_correct_count']}/{summary['population_size']}"
        ),
        "",
    ]
    metrics_path.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines), flush=True)
    print(f"summary json: {summary_path}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"semantic eval failed: {exc}", file=sys.stderr)
        raise
