# Summary: Cache E_raw banks for filter-threshold grid search.

"""Run O/T/A experts once per (item, branch) and dump raw JSON under temp/.

Grid search reloads these banks so denoise/select can be swept without
re-running YOLO, DeepSeek vocab, I3D, or ActionFormer.
"""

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

from common.paths import project_root
from evidence_pipeline.build_evidence import build_raw_evidence, load_yolo_world
from evidence_pipeline.preprocess import probe_video
from run_evidence_prefix_smoke import BRANCHES, load_smoke_items


PROJECT_ROOT = project_root()
DEFAULT_OUT_DIR = PROJECT_ROOT / "temp" / "evidence_grid" / "raw"


def dump_json(path: Path, payload: dict) -> None:
    """Write UTF-8 JSON with stable indentation."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Cache E_raw for grid search.")
    parser.add_argument("--count", type=int, default=10, help="Number of items.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--detect-stride", type=int, default=8)
    parser.add_argument("--yolo-weights", type=str, default="yolov8s-worldv2.pt")
    parser.add_argument(
        "--no-llm-vocab",
        action="store_true",
        help="Disable DeepSeek NP extraction.",
    )
    parser.add_argument(
        "--action-backend",
        type=str,
        default="actionformer",
        choices=("auto", "actionformer", "kinetics_sw"),
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Torch device for ActionFormer/I3D (default: auto).",
    )
    args = parser.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    items = load_smoke_items(args.count)
    use_llm_vocab = not args.no_llm_vocab

    print(f"loading YOLO-World: {args.yolo_weights}")
    yolo_model = load_yolo_world(args.yolo_weights)

    index_rows: list[dict] = []
    for item_index, item in enumerate(items):
        video_path = item["basic"]["video_path"]
        meta = probe_video(video_path)
        print(f"\n=== item {item_index} video={video_path.name} ===")
        for branch in BRANCHES:
            question = item[branch]["question"]
            gold = item[branch]["answer"]
            stem = f"item{item_index:02d}_{branch}"
            print(f"[{branch}] {question}")
            raw_bank = build_raw_evidence(
                video_path=video_path,
                meta=meta,
                question=question,
                yolo_model=yolo_model,
                detect_stride=args.detect_stride,
                use_llm_vocab=use_llm_vocab,
                action_backend=args.action_backend,
                action_device=args.device,
            )
            out_path = out_dir / f"{stem}_raw.json"
            dump_json(out_path, raw_bank)
            row = {
                "item_index": item_index,
                "branch": branch,
                "video": video_path.name,
                "video_path": str(video_path),
                "question": question,
                "correct_answer": str(gold).strip().lower(),
                "raw_path": str(out_path),
                "num_O": len(raw_bank.get("O", [])),
                "num_T": len(raw_bank.get("T", [])),
                "num_A": len(raw_bank.get("A", [])),
                "experts": raw_bank.get("experts"),
                "vocab_source": (raw_bank.get("vocab") or {}).get("source"),
            }
            index_rows.append(row)
            print(
                f"  wrote {out_path.name} "
                f"O={row['num_O']} T={row['num_T']} A={row['num_A']}"
            )

    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "count_items": args.count,
        "detect_stride": args.detect_stride,
        "yolo_weights": args.yolo_weights,
        "use_llm_vocab": use_llm_vocab,
        "action_backend": args.action_backend,
        "entries": index_rows,
    }
    manifest_path = out_dir / "manifest.json"
    dump_json(manifest_path, manifest)
    print(f"\nwrote {manifest_path} ({len(index_rows)} banks)")


if __name__ == "__main__":
    main()
