# Summary: Expert-only smoke test that ActionFormer A events are non-empty.

"""Sample N pairs, run action expert with no A score filter, report raw/kept A."""

from __future__ import annotations

from pathlib import Path
import sys

_SOURCE_ROOT = Path(__file__).resolve().parents[1]
_THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_SOURCE_ROOT))
sys.path.insert(0, str(_THIS_DIR))

import argparse
import json
import random
from datetime import datetime, timezone

from common.paths import project_root
from evidence_pipeline.build_evidence import load_yolo_world
from evidence_pipeline.detect_actionformer import actionformer_is_ready, build_events
from evidence_pipeline.detect_yolo_world import build_raw_object_bank
from evidence_pipeline.filter_evidence import denoise_evidence
from evidence_pipeline.preprocess import probe_video
from evidence_pipeline.track_boxes import build_tracks_from_detections
from run_evidence_prefix_eval import dump_json, load_split_items


PROJECT_ROOT = project_root()


def main() -> None:
    parser = argparse.ArgumentParser(description="Smoke-test ActionFormer A channel.")
    parser.add_argument("--n-pairs", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20261127)
    parser.add_argument("--action-backend", type=str, default="actionformer")
    parser.add_argument(
        "--action-conf",
        type=float,
        default=0.0,
        help="Expert-side event score floor before NMS (0 = keep all scored)",
    )
    parser.add_argument(
        "--tau-act",
        type=float,
        default=0.0,
        help="Denoise A threshold (0 = do not filter A by score)",
    )
    parser.add_argument("--yolo-weights", type=str, default="yolov8s-worldv2.pt")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=PROJECT_ROOT / "temp" / "evidence_prefix_smoke_action_a",
    )
    args = parser.parse_args()

    print(f"actionformer_is_ready={actionformer_is_ready()}")
    items = load_split_items("object_relation")
    rng = random.Random(args.seed)
    indices = rng.sample(range(len(items)), k=min(args.n_pairs, len(items)))
    print(f"sampled item indices={indices} seed={args.seed}")

    yolo_path = Path(args.yolo_weights)
    if not yolo_path.is_file():
        candidate = PROJECT_ROOT / args.yolo_weights
        if candidate.is_file():
            yolo_path = candidate
    yolo = load_yolo_world(str(yolo_path))

    rows: list[dict] = []
    for rank, item_index in enumerate(indices):
        item = items[item_index]
        basic = item["basic"]
        video_path = Path(basic["video_path"])
        print(f"\n[{rank + 1}/{len(indices)}] item{item_index:03d} {video_path.name}")
        print(f"  Q: {basic['question']}")
        meta = probe_video(video_path)

        # O/T still built so bank schema matches pipeline; vocab LLM off for speed.
        bank = build_raw_object_bank(
            video_path=video_path,
            meta=meta,
            question=basic["question"],
            model=yolo,
            stride=8,
            conf_threshold=0.25,
            use_llm_vocab=False,
        )
        bank["T"] = build_tracks_from_detections(bank["O"])
        events, action_name = build_events(
            video_path,
            meta,
            backend=args.action_backend,
            conf_threshold=args.action_conf,
        )
        bank["A"] = events
        bank["experts"]["tracker"] = "iou_box_track"
        bank["experts"]["action"] = action_name

        clean = denoise_evidence(
            bank,
            tau_act=args.tau_act,
        )
        top = sorted(events, key=lambda e: float(e.get("score", 0.0)), reverse=True)[:5]
        top_brief = [
            {
                "action": e.get("action"),
                "score": round(float(e.get("score", 0.0)), 4),
                "t": [
                    round(float(e.get("t_start_sec", 0.0)), 2),
                    round(float(e.get("t_end_sec", 0.0)), 2),
                ],
            }
            for e in top
        ]
        row = {
            "item_index": item_index,
            "video": basic["video"],
            "question": basic["question"],
            "action_expert": action_name,
            "num_raw_A": len(events),
            "num_clean_A": len(clean.get("A") or []),
            "num_raw_O": len(bank.get("O") or []),
            "top_raw_A": top_brief,
            "denoise_tau_act": args.tau_act,
            "action_conf": args.action_conf,
        }
        rows.append(row)
        print(
            f"  expert={action_name} raw_A={row['num_raw_A']} "
            f"clean_A={row['num_clean_A']} (tau_act={args.tau_act})"
        )
        for brief in top_brief:
            print(f"    {brief}")

    n_nonempty = sum(1 for r in rows if r["num_raw_A"] > 0)
    summary = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "n_pairs": len(rows),
        "seed": args.seed,
        "action_backend": args.action_backend,
        "action_conf": args.action_conf,
        "tau_act": args.tau_act,
        "actionformer_ready": actionformer_is_ready(),
        "pairs_with_raw_A": n_nonempty,
        "pairs_with_clean_A": sum(1 for r in rows if r["num_clean_A"] > 0),
        "mean_raw_A": round(sum(r["num_raw_A"] for r in rows) / max(len(rows), 1), 3),
        "rows": rows,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / "smoke_action_a.json"
    dump_json(out_path, summary)
    print("\n=== A smoke summary ===")
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=2))
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
