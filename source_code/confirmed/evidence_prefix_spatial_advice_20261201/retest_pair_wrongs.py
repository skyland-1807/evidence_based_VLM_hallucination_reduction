# Summary: Retest pair items where at least one branch failed under pair-contrast.

"""Re-run run_pair on previously failed pairs after support-threshold changes."""

from __future__ import annotations

from pathlib import Path
import sys

_SOURCE_ROOT = Path(__file__).resolve().parents[1]
_THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_SOURCE_ROOT))
sys.path.insert(0, str(_THIS_DIR))

import argparse
import json
from datetime import datetime, timezone

from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from common.paths import project_root
from common.qwen_vl_infer import MODEL_DIR, choose_device
from evidence_pipeline.build_evidence import load_yolo_world
from run_evidence_prefix_eval import (
    BRANCHES,
    dump_json,
    load_split_items,
    run_pair,
)


PROJECT_ROOT = project_root()
DEFAULT_PREV = (
    PROJECT_ROOT / "temp" / "evidence_prefix_eval_200q_pair_s20261126" / "results.json"
)
DEFAULT_OUT = (
    PROJECT_ROOT / "temp" / "evidence_prefix_pair_wrong_retest_tau16"
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Retest failed pair-contrast items.")
    parser.add_argument("--prev-results", type=Path, default=DEFAULT_PREV)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--detect-conf", type=float, default=0.25)
    parser.add_argument("--yolo-weights", type=str, default="yolov8s-worldv2.pt")
    parser.add_argument("--action-backend", type=str, default="skip")
    args = parser.parse_args()

    prev = json.loads(args.prev_results.read_text(encoding="utf-8"))
    by_item: dict[int, dict[str, dict]] = {}
    for row in prev["records"]:
        by_item.setdefault(int(row["item_index"]), {})[row["branch"]] = row

    targets: list[int] = []
    for item_index, branches in sorted(by_item.items()):
        basic = branches.get("basic")
        hall = branches.get("hallucination")
        if basic is None or hall is None:
            continue
        if (not basic.get("correct")) or (not hall.get("correct")):
            targets.append(item_index)

    print(f"failed pairs to retest: {len(targets)}")
    print(f"out_dir={args.out_dir}")

    items = load_split_items("object_relation")
    device, dtype = choose_device()
    print(f"device={device} dtype={dtype}")

    yolo_path = Path(args.yolo_weights)
    if not yolo_path.is_file():
        candidate = PROJECT_ROOT / args.yolo_weights
        if candidate.is_file():
            yolo_path = candidate
    yolo = load_yolo_world(str(yolo_path))
    processor = AutoProcessor.from_pretrained(str(MODEL_DIR), trust_remote_code=True)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        str(MODEL_DIR), torch_dtype=dtype, trust_remote_code=True
    ).to(device)
    model.eval()

    frame_cache: dict[str, tuple[list, float]] = {}
    new_rows: list[dict] = []
    pair_fixed = 0
    q_gain = 0
    q_lose = 0
    q_still_wrong = 0

    for rank, item_index in enumerate(targets):
        item = items[item_index]
        basic = item["basic"]
        hall = item["hallucination"]
        print(f"\n[{rank + 1}/{len(targets)}] item{item_index:03d}")
        pair = run_pair(
            model=model,
            processor=processor,
            device=device,
            yolo_model=yolo,
            video_path=Path(basic["video_path"]),
            question_basic=basic["question"],
            answer_basic=basic["answer"],
            question_hall=hall["question"],
            answer_hall=hall["answer"],
            detect_stride=8,
            detect_conf=args.detect_conf,
            use_llm_vocab=True,
            action_backend=args.action_backend,
            frame_cache=frame_cache,
        )
        old_pair_ok = (
            by_item[item_index]["basic"]["correct"]
            and by_item[item_index]["hallucination"]["correct"]
        )
        new_pair_ok = pair["basic"]["correct"] and pair["hallucination"]["correct"]
        if new_pair_ok and not old_pair_ok:
            pair_fixed += 1

        for branch in BRANCHES:
            old = by_item[item_index][branch]
            new = pair[branch]
            new["item_index"] = item_index
            new["branch"] = branch
            new["old_correct"] = bool(old["correct"])
            new["old_pred"] = old["llm_answer"]
            new["old_support_basic"] = old.get("support_basic")
            new["old_support_hall"] = old.get("support_hall")
            new_rows.append(new)
            if (not old["correct"]) and new["correct"]:
                q_gain += 1
            elif old["correct"] and (not new["correct"]):
                q_lose += 1
            elif not new["correct"]:
                q_still_wrong += 1
            own = new["support_basic" if branch == "basic" else "support_hall"]
            print(
                f"  [{branch}] old={old['llm_answer']}/{old['correct']} "
                f"new={new['llm_answer']}/{new['correct']} "
                f"support={own}"
            )

    n_q = len(new_rows)
    n_ok = sum(1 for r in new_rows if r["correct"])
    summary = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "prev_results": str(args.prev_results),
        "n_pairs_retested": len(targets),
        "n_questions_retested": n_q,
        "new_question_acc_on_subset": n_ok / n_q if n_q else None,
        "pairs_now_both_correct": pair_fixed,
        "question_gain_from_old_wrong": q_gain,
        "question_lose_from_old_correct": q_lose,
        "question_still_wrong": q_still_wrong,
        "item_indexes": targets,
        "detect_conf": args.detect_conf,
        "note": "support thresholds TAU_PRESENT=1.6 TAU_WEAK=1.0; mild SUPPORT score",
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    dump_json(args.out_dir / "retest_results.json", {"summary": summary, "rows": new_rows})
    dump_json(args.out_dir / "retest_summary.json", summary)
    print("\n=== retest summary ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
