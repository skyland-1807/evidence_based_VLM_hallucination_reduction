# Summary: Expert-only smoke test for X-CLIP A on interaction-verb questions.

"""Sample interaction questions, run xclip A with score floors at 0, report events."""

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
from evidence_pipeline.detect_xclip import (
    DEFAULT_XCLIP_DIR,
    build_interaction_phrases,
    build_events_xclip,
    xclip_is_ready,
)
from evidence_pipeline.filter_evidence import denoise_evidence
from evidence_pipeline.preprocess import probe_video
from evidence_pipeline.relation_evidence import parse_interaction_verb
from evidence_pipeline.schema import empty_raw_bank
from run_evidence_prefix_eval import dump_json, load_split_items


PROJECT_ROOT = project_root()


def main() -> None:
    parser = argparse.ArgumentParser(description="Smoke-test X-CLIP A channel.")
    parser.add_argument("--n-questions", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20261127)
    parser.add_argument("--action-conf", type=float, default=0.0)
    parser.add_argument("--tau-act", type=float, default=0.0)
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=DEFAULT_XCLIP_DIR,
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=PROJECT_ROOT / "temp" / "evidence_prefix_smoke_xclip_a",
    )
    args = parser.parse_args()

    ready = xclip_is_ready(args.model_dir)
    print(f"xclip_is_ready={ready} dir={args.model_dir}")
    if not ready:
        raise FileNotFoundError(f"X-CLIP checkpoint missing under {args.model_dir}")

    items = load_split_items("object_relation")
    candidates: list[tuple[int, str, str, Path]] = []
    for idx, item in enumerate(items):
        for branch in ("basic", "hallucination"):
            row = item[branch]
            q = str(row["question"])
            if parse_interaction_verb(q) is None:
                continue
            candidates.append(
                (idx, branch, q, Path(row["video_path"]))
            )
    rng = random.Random(args.seed)
    if len(candidates) < args.n_questions:
        raise RuntimeError(
            f"only {len(candidates)} interaction questions available"
        )
    picked = rng.sample(candidates, k=args.n_questions)
    print(f"picked {len(picked)} interaction questions from {len(candidates)}")

    rows: list[dict] = []
    for rank, (item_index, branch, question, video_path) in enumerate(picked):
        verb, phrases = build_interaction_phrases(question)
        print(
            f"\n[{rank + 1}/{len(picked)}] item{item_index:03d}/{branch} "
            f"{video_path.name}"
        )
        print(f"  Q: {question}")
        print(f"  verb={verb} phrases={phrases}")
        meta = probe_video(video_path)
        # One whole-clip window is enough to verify A wiring (thresholds=0).
        duration = float(meta.get("duration_sec") or 2.0)
        events = build_events_xclip(
            video_path,
            meta,
            question,
            conf_threshold=args.action_conf,
            model_dir=args.model_dir,
            window_sec=max(duration, 2.0),
            stride_sec=max(duration, 2.0),
        )
        bank = empty_raw_bank(
            video_id=video_path.stem,
            video_path=str(video_path),
            fps=float(meta.get("fps") or 1.0),
            duration_sec=float(meta.get("duration_sec") or 0.0),
            frame_count=int(meta.get("frame_count") or 0),
            detector_name="none",
            action_name="xclip",
        )
        bank["A"] = events
        clean = denoise_evidence(bank, tau_act=args.tau_act)
        brief = [
            {
                "action": e.get("action"),
                "score": round(float(e.get("score", 0.0)), 4),
                "t": [
                    round(float(e.get("t_start_sec", 0.0)), 2),
                    round(float(e.get("t_end_sec", 0.0)), 2),
                ],
            }
            for e in events
        ]
        row = {
            "item_index": item_index,
            "branch": branch,
            "video": video_path.name,
            "question": question,
            "verb": verb,
            "phrases": phrases,
            "num_raw_A": len(events),
            "num_clean_A": len(clean.get("A") or []),
            "events": brief,
            "action_conf": args.action_conf,
            "tau_act": args.tau_act,
        }
        rows.append(row)
        print(
            f"  raw_A={row['num_raw_A']} clean_A={row['num_clean_A']} "
            f"(conf={args.action_conf}, tau_act={args.tau_act})"
        )
        for e in brief:
            print(f"    {e}")

    summary = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "n_questions": len(rows),
        "seed": args.seed,
        "model_dir": str(args.model_dir),
        "action_conf": args.action_conf,
        "tau_act": args.tau_act,
        "questions_with_raw_A": sum(1 for r in rows if r["num_raw_A"] > 0),
        "questions_with_clean_A": sum(1 for r in rows if r["num_clean_A"] > 0),
        "mean_raw_A": round(
            sum(r["num_raw_A"] for r in rows) / max(len(rows), 1), 3
        ),
        "rows": rows,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / "smoke_xclip_a.json"
    dump_json(out_path, summary)
    print("\n=== X-CLIP A smoke summary ===")
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=2))
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
