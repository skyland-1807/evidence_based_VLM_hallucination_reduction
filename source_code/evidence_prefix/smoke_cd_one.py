# Summary: Smoke one object_relation pair under contrastive-decoding ablation.

"""Run ablation=cd on a single item (default: spatial item 50)."""

from __future__ import annotations

from pathlib import Path
import sys

_SOURCE_ROOT = Path(__file__).resolve().parents[1]
_THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_SOURCE_ROOT))
sys.path.insert(0, str(_THIS_DIR))

import argparse
import json

from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from common.paths import project_root
from evidence_pipeline.build_evidence import load_yolo_world
from evidence_pipeline.contrastive_decode import DEFAULT_CD_ALPHA, DEFAULT_CD_BETA
from run_evidence_prefix_eval import (
    MODEL_DIR,
    choose_device,
    dump_json,
    load_split_items,
    run_pair,
)


PROJECT_ROOT = project_root()
DEFAULT_OUT = PROJECT_ROOT / "temp" / "smoke_cd_one"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--item-index", type=int, default=50)
    parser.add_argument(
        "--ablation",
        type=str,
        default="cd",
        choices=("baseline", "prefix", "cd", "prefix_cd"),
    )
    parser.add_argument("--action-backend", type=str, default="xclip")
    parser.add_argument("--detect-conf", type=float, default=0.25)
    parser.add_argument("--cd-alpha", type=float, default=DEFAULT_CD_ALPHA)
    parser.add_argument("--cd-beta", type=float, default=DEFAULT_CD_BETA)
    parser.add_argument("--yolo-weights", type=str, default="yolov8s-worldv2.pt")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    items = load_split_items("object_relation")
    item = items[args.item_index]
    basic = item["basic"]
    hall = item["hallucination"]
    print(f"ablation={args.ablation} item={args.item_index}")
    print(f"basic: {basic['question']} (gold={basic['answer']})")
    print(f"hall:  {hall['question']} (gold={hall['answer']})")

    device, dtype = choose_device()
    yolo_path = Path(args.yolo_weights)
    if not yolo_path.is_file():
        for candidate in (
            PROJECT_ROOT / args.yolo_weights,
            _THIS_DIR / args.yolo_weights,
        ):
            if candidate.is_file():
                yolo_path = candidate
                break
    yolo_model = None
    if args.ablation != "baseline":
        yolo_model = load_yolo_world(str(yolo_path))
    processor = AutoProcessor.from_pretrained(str(MODEL_DIR), trust_remote_code=True)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        str(MODEL_DIR),
        torch_dtype=dtype,
        trust_remote_code=True,
    ).to(device)
    model.eval()

    pair = run_pair(
        model=model,
        processor=processor,
        device=device,
        yolo_model=yolo_model,
        video_path=Path(basic["video_path"]),
        question_basic=basic["question"],
        answer_basic=basic["answer"],
        question_hall=hall["question"],
        answer_hall=hall["answer"],
        detect_stride=8,
        detect_conf=args.detect_conf,
        use_llm_vocab=True,
        action_backend=args.action_backend,
        frame_cache={},
        ablation=args.ablation,
        cd_alpha=args.cd_alpha,
        cd_beta=args.cd_beta,
    )
    for branch in ("basic", "hallucination"):
        row = pair[branch]
        print(
            f"[{branch}] pred={row['llm_answer']} gold={row['correct_answer']} "
            f"ok={row['correct']} cd={row.get('cd')} scores={row.get('cd_scores')}"
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    dump_json(
        args.out_dir / "smoke_result.json",
        {
            "item_index": args.item_index,
            "ablation": args.ablation,
            "cd_alpha": args.cd_alpha,
            "cd_beta": args.cd_beta,
            "basic": pair["basic"],
            "hallucination": pair["hallucination"],
        },
    )
    print(f"wrote {args.out_dir / 'smoke_result.json'}")


if __name__ == "__main__":
    main()
