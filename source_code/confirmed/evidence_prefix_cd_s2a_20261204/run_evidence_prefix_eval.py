# Summary: Evidence-prefix eval on sampled VideoHallucer items vs frozen baseline.

"""Run current evidence-prefix pipeline on a random item sample, then compare
question-level and pair-level accuracy against the frozen Qwen baseline JSON.

object_relation has 200 items (400 yes/no questions). Default samples 100 items
(=200 questions) with a fixed seed so both branches stay paired for the
official both-correct metric.
"""

from __future__ import annotations

from pathlib import Path
import sys

_SOURCE_ROOT = Path(__file__).resolve().parents[1]
_THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_SOURCE_ROOT))
sys.path.insert(0, str(_THIS_DIR))

import argparse
import gc
import json
import random
from datetime import datetime, timezone

import torch
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from common.paths import project_root
from common.qwen_vl_infer import (
    MAX_PIXELS,
    MODEL_DIR,
    NUM_FRAMES,
    choose_device,
    generate_from_frames,
    parse_yes_no,
    sample_frames,
)
from evidence_pipeline.build_evidence import build_raw_evidence, load_yolo_world
from evidence_pipeline.filter_evidence import (
    TAU_ACT,
    TAU_DUR,
    TAU_OBJ,
    TAU_SEL,
    TAU_TRACK,
    TOP_K,
    denoise_evidence,
    select_for_question,
)
from evidence_pipeline.contrastive_decode import (
    DEFAULT_CD_ALPHA,
    DEFAULT_CD_BETA,
    build_counterfactual_frames,
    score_yes_no_contrastive,
)
from evidence_pipeline.detect_xclip import build_events_xclip
from evidence_pipeline.pair_contrast import (
    TAU_ACT_ADVICE,
    get_tier_thresholds,
    load_tier_thresholds,
    summarize_claim_support,
)
from evidence_pipeline.prefix import build_pair_contrast_prefix
from evidence_pipeline.preprocess import probe_video
from evidence_pipeline.relation_evidence import parse_interaction_verb

# Ablation modes for thesis-style experiments.
# baseline: video+question only
# prefix: evidence NL prefix only
# cd: contrastive decoding only (no NL prefix)
# prefix_cd: NL prefix + contrastive decoding
ABLATION_MODES = ("baseline", "prefix", "cd", "prefix_cd")


PROJECT_ROOT = project_root()
DATASET_ROOT = PROJECT_ROOT / "dataset" / "VideoHallucer"
RESULT_ROOT = PROJECT_ROOT / "result" / "video_hallucer"
BRANCHES = ("basic", "hallucination")
DEFAULT_BASELINE = (
    RESULT_ROOT
    / "object_relation"
    / "baseline_qwen2.5_3B_f32_p307200.json"
)
DEFAULT_OUT_DIR = PROJECT_ROOT / "temp" / "evidence_prefix_eval_200q"


def _release_accelerator_cache() -> None:
    """Free fragmented XPU/CUDA cache between YOLO and Qwen steps."""
    gc.collect()
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        torch.xpu.empty_cache()
    elif torch.cuda.is_available():
        torch.cuda.empty_cache()


def dump_json(path: Path, payload: object) -> None:
    """Atomic-ish UTF-8 JSON write."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    tmp.replace(path)


def load_json(path: Path) -> object:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_split_items(split: str) -> list[dict]:
    """Load split JSON and attach absolute video paths per branch."""
    data_json = DATASET_ROOT / split / f"{split}.json"
    video_dir = DATASET_ROOT / split / "videos"
    items = load_json(data_json)
    if not isinstance(items, list):
        raise TypeError(f"expected list in {data_json}")
    for item in items:
        for branch in BRANCHES:
            video_name = item[branch]["video"]
            path = video_dir / video_name
            if not path.is_file():
                raise FileNotFoundError(path)
            item[branch]["video_path"] = str(path)
    return items


def sample_item_indices(n_items: int, sample_items: int, seed: int) -> list[int]:
    """Sample item indices without replacement (keeps basic+hall paired)."""
    if sample_items < 1:
        raise ValueError("sample_items must be >= 1")
    if sample_items > n_items:
        raise ValueError(f"only {n_items} items available, asked for {sample_items}")
    rng = random.Random(seed)
    indices = list(range(n_items))
    rng.shuffle(indices)
    return sorted(indices[:sample_items])


def _vlm_yes_no(
    *,
    model,
    processor,
    device: str,
    frames: list,
    source_fps: float,
    prompt: str,
) -> str:
    """Run VLM once and parse the first yes/no token."""
    _release_accelerator_cache()
    try:
        raw_text = generate_from_frames(
            model,
            processor,
            device,
            frames,
            source_fps,
            prompt,
            max_pixels=MAX_PIXELS,
            answer_instruction="",
        )
    except torch.OutOfMemoryError:
        print("  [oom] retrying generate after cache clear")
        _release_accelerator_cache()
        raw_text = generate_from_frames(
            model,
            processor,
            device,
            frames,
            source_fps,
            prompt,
            max_pixels=MAX_PIXELS,
            answer_instruction="",
        )
    _release_accelerator_cache()
    return raw_text


def _claim_action_events(
    *,
    video_path: Path,
    meta: dict,
    question: str,
    action_backend: str,
    action_conf: float,
    device: str,
) -> list[dict]:
    """Build per-claim A events (X-CLIP only when interaction verb present)."""
    if action_backend != "xclip":
        return []
    if parse_interaction_verb(question) is None:
        return []
    duration = float(meta.get("duration_sec") or 2.0)
    return build_events_xclip(
        video_path,
        meta,
        question,
        conf_threshold=action_conf,
        device=device,
        window_sec=max(duration, 2.0),
        stride_sec=max(duration, 2.0),
    )


def _resolve_ablation(ablation: str) -> tuple[bool, bool]:
    """Map ablation name to (use_prefix, use_cd)."""
    if ablation not in ABLATION_MODES:
        raise ValueError(f"unknown ablation={ablation}; choose from {ABLATION_MODES}")
    use_prefix = ablation in ("prefix", "prefix_cd")
    use_cd = ablation in ("cd", "prefix_cd")
    return use_prefix, use_cd


def run_pair(
    *,
    model,
    processor,
    device: str,
    yolo_model,
    video_path: Path,
    question_basic: str,
    answer_basic: str,
    question_hall: str,
    answer_hall: str,
    detect_stride: int,
    detect_conf: float,
    use_llm_vocab: bool,
    action_backend: str,
    frame_cache: dict[str, tuple[list, float]],
    action_conf: float = TAU_ACT_ADVICE,
    tau_act: float = TAU_ACT_ADVICE,
    ablation: str = "cd",
    cd_alpha: float = DEFAULT_CD_ALPHA,
    cd_beta: float = DEFAULT_CD_BETA,
) -> dict[str, dict]:
    """Run one video pair under an ablation mode.

    Ablation modes:
      baseline: video + question only
      prefix: evidence NL prefix only
      cd: contrastive decoding only (default for current MVP work)
      prefix_cd: NL prefix + contrastive decoding

    Detection vocab is taken from the basic question when experts are needed.
    Experts are mandatory for prefix and CD: CD builds V- only from expert-
    selected O/T/A/R; question type uses shared classify_question_mode.
    """
    use_prefix, use_cd = _resolve_ablation(ablation)
    # CD cannot skip experts: counterfactual frames need O/R or A evidence.
    need_experts = use_prefix or use_cd

    meta = probe_video(video_path)
    cache_key = str(video_path)
    if cache_key not in frame_cache:
        frame_cache[cache_key] = sample_frames(video_path, NUM_FRAMES)
    frames, source_fps = frame_cache[cache_key]
    duration_sec = float(meta.get("duration_sec") or max(len(frames) / max(source_fps, 1e-3), 1.0))

    raw_bank: dict = {"O": [], "T": [], "A": [], "experts": {}}
    clean_bank: dict = {"O": [], "T": [], "A": []}
    a_basic: list = []
    a_hall: list = []
    selected_basic: dict = {"O": [], "T": [], "A": [], "R": []}
    selected_hall: dict = {"O": [], "T": [], "A": [], "R": []}
    support_basic: dict = {"tier": "none", "geometry": "none"}
    support_hall: dict = {"tier": "none", "geometry": "none"}
    shared_bank: dict = {"O": [], "T": [], "A": [], "R": []}
    vocab = None

    if need_experts:
        if yolo_model is None:
            raise ValueError("yolo_model is required when ablation uses prefix or CD")
        raw_action = "skip" if action_backend == "xclip" else action_backend
        raw_bank = build_raw_evidence(
            video_path=video_path,
            meta=meta,
            question=question_basic,
            yolo_model=yolo_model,
            detect_stride=detect_stride,
            detect_conf=detect_conf,
            use_llm_vocab=use_llm_vocab,
            action_backend=raw_action,
            action_device=device,
            action_conf=action_conf,
        )
        _release_accelerator_cache()
        clean_bank = denoise_evidence(
            raw_bank,
            tau_obj=TAU_OBJ,
            tau_track=TAU_TRACK,
            tau_act=tau_act,
            tau_dur=TAU_DUR,
        )
        a_basic = _claim_action_events(
            video_path=video_path,
            meta=meta,
            question=question_basic,
            action_backend=action_backend,
            action_conf=action_conf,
            device=device,
        )
        a_hall = _claim_action_events(
            video_path=video_path,
            meta=meta,
            question=question_hall,
            action_backend=action_backend,
            action_conf=action_conf,
            device=device,
        )
        _release_accelerator_cache()
        bank_basic = dict(clean_bank)
        bank_basic["A"] = list(a_basic)
        bank_hall = dict(clean_bank)
        bank_hall["A"] = list(a_hall)
        vocab = raw_bank.get("vocab")
        selected_basic = select_for_question(
            bank_basic,
            question=question_basic,
            top_k=TOP_K,
            tau_sel=TAU_SEL,
            vocab=vocab,
        )
        selected_hall = select_for_question(
            bank_hall,
            question=question_hall,
            top_k=TOP_K,
            tau_sel=TAU_SEL,
            vocab=vocab,
        )
        support_basic = summarize_claim_support(bank_basic, question_basic)
        support_hall = summarize_claim_support(bank_hall, question_hall)
        shared_a = list(selected_basic.get("A") or [])
        for event in selected_hall.get("A") or []:
            if event not in shared_a:
                shared_a.append(event)
        shared_bank = {
            "O": list(selected_basic.get("O") or []),
            "T": list(selected_basic.get("T") or []),
            "A": shared_a,
            "R": [],
        }

    if need_experts:
        claim_bank_basic = bank_basic
        claim_bank_hall = bank_hall
    else:
        claim_bank_basic = clean_bank
        claim_bank_hall = clean_bank

    results: dict[str, dict] = {}
    branch_specs = (
        ("basic", question_basic, answer_basic, selected_basic, a_basic, claim_bank_basic),
        (
            "hallucination",
            question_hall,
            answer_hall,
            selected_hall,
            a_hall,
            claim_bank_hall,
        ),
    )
    for branch, question, gold_raw, selected_bank, raw_a, claim_bank in branch_specs:
        if use_prefix:
            prefix = build_pair_contrast_prefix(
                shared_bank,
                support_basic=support_basic,
                support_hall=support_hall,
                question=question,
                question_basic=question_basic,
                question_hall=question_hall,
            )
            prompt = prefix + "\nAnswer with yes or no only."
        else:
            prefix = ""
            prompt = f"{question.strip()}\nAnswer with yes or no only."

        cd_meta: dict = {"applied": False, "reason": "disabled"}
        cd_scores: dict | None = None
        raw_text: str
        pred: str

        if use_cd:
            # V- uses the same expert-selected bank as the NL prefix path.
            frames_neg, cd_meta = build_counterfactual_frames(
                frames,
                bank=selected_bank,
                question=question,
                duration_sec=duration_sec,
            )
            if frames_neg is not None:
                try:
                    cd_scores = score_yes_no_contrastive(
                        model=model,
                        processor=processor,
                        device=device,
                        frames_pos=frames,
                        frames_neg=frames_neg,
                        source_fps=source_fps,
                        prompt=prompt,
                        max_pixels=MAX_PIXELS,
                        alpha=cd_alpha,
                        beta=cd_beta,
                    )
                    pred = str(cd_scores["pred"])
                    raw_text = (
                        f"[cd] pred={pred} "
                        f"yes={cd_scores['yes_logit_cd']:.3f} "
                        f"no={cd_scores['no_logit_cd']:.3f}"
                    )
                except torch.OutOfMemoryError:
                    print("  [oom] CD failed; falling back to single-branch decode")
                    _release_accelerator_cache()
                    cd_meta = {"applied": False, "reason": "oom_fallback"}
                    raw_text = _vlm_yes_no(
                        model=model,
                        processor=processor,
                        device=device,
                        frames=frames,
                        source_fps=source_fps,
                        prompt=prompt,
                    )
                    pred = parse_yes_no(raw_text)
            else:
                # Empty / unsupported evidence: single-branch decode.
                raw_text = _vlm_yes_no(
                    model=model,
                    processor=processor,
                    device=device,
                    frames=frames,
                    source_fps=source_fps,
                    prompt=prompt,
                )
                pred = parse_yes_no(raw_text)
        else:
            raw_text = _vlm_yes_no(
                model=model,
                processor=processor,
                device=device,
                frames=frames,
                source_fps=source_fps,
                prompt=prompt,
            )
            pred = parse_yes_no(raw_text)

        gold = str(gold_raw).strip().lower()
        experts = dict(raw_bank.get("experts") or {})
        if need_experts and action_backend == "xclip":
            experts["action"] = "xclip"
        results[branch] = {
            "video": video_path.name,
            "question": question,
            "correct_answer": gold,
            "llm_raw": raw_text,
            "llm_answer": pred,
            "correct": pred == gold,
            "num_raw_O": len(raw_bank.get("O", [])),
            "num_selected_O": len(selected_bank.get("O", [])),
            "num_raw_T": len(raw_bank.get("T", [])),
            "num_selected_T": len(selected_bank.get("T", [])),
            "num_raw_A": len(raw_a),
            "num_selected_A": len(selected_bank.get("A", [])),
            "num_selected_R": len(selected_bank.get("R", [])),
            "experts": experts,
            "prefix_chars": len(prefix),
            "pair_contrast": bool(use_prefix),
            "ablation": ablation,
            "use_prefix": use_prefix,
            "use_cd": use_cd,
            "cd": cd_meta,
            "cd_scores": cd_scores,
            "support_basic": support_basic,
            "support_hall": support_hall,
            "vocab_source_question": "basic" if need_experts else "none",
        }
    return results


def baseline_lookup(baseline_items: list[dict]) -> dict[tuple[str, str, str], str]:
    """Map (video, question, gold) -> baseline llm_answer."""
    table: dict[tuple[str, str, str], str] = {}
    for item in baseline_items:
        for branch in BRANCHES:
            row = item[branch]
            key = (
                str(row["video"]),
                str(row["question"]),
                str(row["correct_answer"]).strip().lower(),
            )
            table[key] = str(row["llm_answer"]).strip().lower()
    return table


def summarize(records: list[dict], baseline_map: dict[tuple[str, str, str], str]) -> dict:
    """Question-level and pair-level metrics vs gold and vs baseline."""
    n_q = len(records)
    n_ok = sum(1 for r in records if r.get("correct"))
    by_branch = {b: {"n": 0, "ok": 0} for b in BRANCHES}
    for r in records:
        b = r["branch"]
        by_branch[b]["n"] += 1
        if r.get("correct"):
            by_branch[b]["ok"] += 1

    # Pair metric: group by item_index.
    pairs: dict[int, dict[str, dict]] = {}
    for r in records:
        pairs.setdefault(r["item_index"], {})[r["branch"]] = r

    both_ok = 0
    pair_n = 0
    base_both_ok = 0
    q_agree = 0
    q_with_base = 0
    ep_win = 0  # evidence correct, baseline wrong
    ep_lose = 0  # evidence wrong, baseline correct

    for item_index, branches in pairs.items():
        if "basic" not in branches or "hallucination" not in branches:
            continue
        pair_n += 1
        b_ok = bool(branches["basic"].get("correct"))
        h_ok = bool(branches["hallucination"].get("correct"))
        if b_ok and h_ok:
            both_ok += 1

        base_branch_ok = []
        for branch in BRANCHES:
            r = branches[branch]
            key = (r["video"], r["question"], r["correct_answer"])
            base_ans = baseline_map.get(key)
            r["baseline_answer"] = base_ans
            if base_ans is None:
                base_branch_ok.append(False)
                continue
            q_with_base += 1
            base_correct = base_ans == r["correct_answer"]
            r["baseline_correct"] = base_correct
            if r["llm_answer"] == base_ans:
                q_agree += 1
            if r.get("correct") and not base_correct:
                ep_win += 1
            if (not r.get("correct")) and base_correct:
                ep_lose += 1
            base_branch_ok.append(base_correct)
        if len(base_branch_ok) == 2 and all(base_branch_ok):
            base_both_ok += 1

    return {
        "n_questions": n_q,
        "question_acc": n_ok / n_q if n_q else None,
        "n_correct_questions": n_ok,
        "basic_acc": (
            by_branch["basic"]["ok"] / by_branch["basic"]["n"]
            if by_branch["basic"]["n"]
            else None
        ),
        "hall_acc": (
            by_branch["hallucination"]["ok"] / by_branch["hallucination"]["n"]
            if by_branch["hallucination"]["n"]
            else None
        ),
        "n_pairs": pair_n,
        "both_correct": both_ok,
        "both_correct_acc": both_ok / pair_n if pair_n else None,
        "baseline_both_correct": base_both_ok,
        "baseline_both_correct_acc": base_both_ok / pair_n if pair_n else None,
        "question_agree_with_baseline": q_agree / q_with_base if q_with_base else None,
        "n_compared_to_baseline": q_with_base,
        "evidence_fixes_baseline": ep_win,
        "evidence_breaks_baseline": ep_lose,
        "net_question_delta": ep_win - ep_lose,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evidence-prefix eval vs frozen VideoHallucer baseline."
    )
    parser.add_argument("--split", type=str, default="object_relation")
    parser.add_argument(
        "--num-questions",
        type=int,
        default=200,
        help="Target yes/no questions (= 2 * sampled items).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--baseline-json", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--detect-stride", type=int, default=8)
    parser.add_argument(
        "--detect-conf",
        type=float,
        default=0.25,
        help="YOLO-World confidence threshold for kept detections.",
    )
    parser.add_argument("--yolo-weights", type=str, default="yolov8s-worldv2.pt")
    parser.add_argument("--no-llm-vocab", action="store_true")
    parser.add_argument(
        "--action-backend",
        type=str,
        default="actionformer",
        choices=("auto", "xclip", "actionformer", "kinetics_sw", "skip"),
    )
    parser.add_argument(
        "--action-conf",
        type=float,
        default=TAU_ACT_ADVICE,
        help="X-CLIP / action expert score floor before keeping A events.",
    )
    parser.add_argument(
        "--tau-act",
        type=float,
        default=TAU_ACT_ADVICE,
        help="Denoise threshold for A events.",
    )
    parser.add_argument(
        "--tier-thresholds",
        type=Path,
        default=None,
        help="JSON with weak/strong advice-score cuts from calibrate_advice_tiers.py",
    )
    parser.add_argument(
        "--ablation",
        type=str,
        default="cd",
        choices=ABLATION_MODES,
        help="baseline | prefix | cd | prefix_cd (default: cd for current MVP).",
    )
    parser.add_argument("--cd-alpha", type=float, default=DEFAULT_CD_ALPHA)
    parser.add_argument("--cd-beta", type=float, default=DEFAULT_CD_BETA)
    parser.add_argument(
        "--item-indices",
        type=int,
        nargs="+",
        default=None,
        help="Optional explicit item indices (overrides num-questions sampling).",
    )
    args = parser.parse_args()

    if args.tier_thresholds is not None:
        if not args.tier_thresholds.is_file():
            raise FileNotFoundError(args.tier_thresholds)
        load_tier_thresholds(args.tier_thresholds)
        print(f"loaded advice tier thresholds: {get_tier_thresholds()}")
    else:
        print(f"advice tier thresholds (default): {get_tier_thresholds()}")

    if args.num_questions % 2 != 0:
        raise ValueError("num-questions must be even so basic+hall pairs stay intact")
    sample_items = args.num_questions // 2
    use_prefix, use_cd = _resolve_ablation(args.ablation)

    if not MODEL_DIR.is_dir():
        raise FileNotFoundError(MODEL_DIR)
    if not args.baseline_json.is_file():
        raise FileNotFoundError(args.baseline_json)

    items = load_split_items(args.split)
    if args.item_indices is not None:
        selected_indices = sorted(set(int(i) for i in args.item_indices))
        sample_items = len(selected_indices)
    else:
        selected_indices = sample_item_indices(len(items), sample_items, args.seed)
    baseline_items = load_json(args.baseline_json)
    baseline_map = baseline_lookup(baseline_items)

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "checkpoint.json"
    results_path = out_dir / "results.json"
    compare_path = out_dir / "compare_vs_baseline.json"

    done: dict[str, dict] = {}
    if ckpt_path.is_file():
        prev = load_json(ckpt_path)
        for row in prev.get("records", []):
            key = f"{row['item_index']}_{row['branch']}"
            done[key] = row
        print(f"resuming with {len(done)} finished questions from {ckpt_path}")

    device, dtype = choose_device()
    print(f"device={device} dtype={dtype}")
    print(
        f"split={args.split} sample_items={sample_items} "
        f"questions={sample_items * 2} seed={args.seed} "
        f"ablation={args.ablation} use_prefix={use_prefix} use_cd={use_cd}"
    )
    print(
        f"thresholds tau_obj={TAU_OBJ} tau_track={TAU_TRACK} "
        f"tau_act={args.tau_act} tau_sel={TAU_SEL} top_k={TOP_K} "
        f"detect_conf={args.detect_conf} action_backend={args.action_backend} "
        f"action_conf={args.action_conf} cd_alpha={args.cd_alpha} cd_beta={args.cd_beta}"
    )

    yolo_model = None
    if use_prefix or use_cd:
        yolo_path = Path(args.yolo_weights)
        if not yolo_path.is_file():
            candidate = PROJECT_ROOT / args.yolo_weights
            if candidate.is_file():
                yolo_path = candidate
            else:
                candidate2 = Path(__file__).resolve().parent / args.yolo_weights
                if candidate2.is_file():
                    yolo_path = candidate2
        yolo_model = load_yolo_world(str(yolo_path))
    processor = AutoProcessor.from_pretrained(str(MODEL_DIR), trust_remote_code=True)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        str(MODEL_DIR),
        torch_dtype=dtype,
        trust_remote_code=True,
    ).to(device)
    model.eval()

    frame_cache: dict[str, tuple[list, float]] = {}
    use_llm_vocab = not args.no_llm_vocab
    records: list[dict] = []

    for rank, item_index in enumerate(selected_indices):
        item = items[item_index]
        print(f"\n=== sample {rank + 1}/{sample_items} item_index={item_index} ===")
        keys = {branch: f"{item_index}_{branch}" for branch in BRANCHES}
        if all(keys[branch] in done for branch in BRANCHES):
            for branch in BRANCHES:
                records.append(done[keys[branch]])
                print(f"[{branch}] skip (checkpoint)")
            continue

        basic = item["basic"]
        hall = item["hallucination"]
        video_path = Path(basic["video_path"])
        print(f"[pair] basic: {basic['question']}")
        print(f"[pair] hall:  {hall['question']}")
        pair_results = run_pair(
            model=model,
            processor=processor,
            device=device,
            yolo_model=yolo_model,
            video_path=video_path,
            question_basic=basic["question"],
            answer_basic=basic["answer"],
            question_hall=hall["question"],
            answer_hall=hall["answer"],
            detect_stride=args.detect_stride,
            detect_conf=args.detect_conf,
            use_llm_vocab=use_llm_vocab,
            action_backend=args.action_backend,
            frame_cache=frame_cache,
            action_conf=args.action_conf,
            tau_act=args.tau_act,
            ablation=args.ablation,
            cd_alpha=args.cd_alpha,
            cd_beta=args.cd_beta,
        )
        for branch in BRANCHES:
            result = pair_results[branch]
            result["item_index"] = item_index
            result["branch"] = branch
            result["sample_rank"] = rank
            records.append(result)
            done[keys[branch]] = result
            support = result[
                "support_basic" if branch == "basic" else "support_hall"
            ]
            cd_info = result.get("cd") or {}
            print(
                f"[{branch}] pred={result['llm_answer']} "
                f"gold={result['correct_answer']} ok={result['correct']} "
                f"ablation={result.get('ablation')} "
                f"tier={support.get('tier')} score={support.get('advice_score')} "
                f"cd={cd_info.get('reason')} "
                f"O={result['num_raw_O']}→{result['num_selected_O']} "
                f"A={result['num_raw_A']}→{result['num_selected_A']} "
                f"R={result.get('num_selected_R', 0)}"
            )
        dump_json(
            ckpt_path,
            {
                "updated_at": datetime.now(timezone.utc).isoformat(),
                "split": args.split,
                "seed": args.seed,
                "selected_indices": selected_indices,
                "records": list(done.values()),
            },
        )

    metrics = summarize(records, baseline_map)
    payload = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "split": args.split,
        "seed": args.seed,
        "num_questions": sample_items * 2,
        "selected_indices": selected_indices,
        "ablation": args.ablation,
        "use_prefix": use_prefix,
        "use_cd": use_cd,
        "cd_alpha": args.cd_alpha,
        "cd_beta": args.cd_beta,
        "thresholds": {
            "tau_obj": TAU_OBJ,
            "tau_track": TAU_TRACK,
            "tau_act": args.tau_act,
            "tau_sel": TAU_SEL,
            "top_k": TOP_K,
            "detect_conf": args.detect_conf,
            "action_conf": args.action_conf,
            "advice_tier": get_tier_thresholds(),
        },
        "action_backend": args.action_backend,
        "pipeline_note": (
            f"ablation={args.ablation}; "
            "experts required for prefix and CD; "
            "question type via classify_question_mode (spatial>action>other); "
            "CD V- from expert-selected bank: spatial masks O/R subject, "
            "action reverses A window; empty/other skips CD"
        ),
        "baseline_json": str(args.baseline_json),
        "model": str(MODEL_DIR),
        "device": device,
        "num_frames": NUM_FRAMES,
        "max_pixels": MAX_PIXELS,
        "metrics": metrics,
        "records": records,
    }
    dump_json(results_path, payload)
    dump_json(compare_path, {"metrics": metrics, "baseline_json": str(args.baseline_json)})

    print("\n=== summary ===")
    print(f"question_acc={metrics['question_acc']:.4f} "
          f"({metrics['n_correct_questions']}/{metrics['n_questions']})")
    print(f"basic_acc={metrics['basic_acc']:.4f} hall_acc={metrics['hall_acc']:.4f}")
    print(
        f"both_correct evidence={metrics['both_correct']}/{metrics['n_pairs']} "
        f"({metrics['both_correct_acc']:.4f}) | "
        f"baseline={metrics['baseline_both_correct']}/{metrics['n_pairs']} "
        f"({metrics['baseline_both_correct_acc']:.4f})"
    )
    print(
        f"vs baseline: agree={metrics['question_agree_with_baseline']:.4f} "
        f"fix={metrics['evidence_fixes_baseline']} "
        f"break={metrics['evidence_breaks_baseline']} "
        f"net={metrics['net_question_delta']}"
    )
    print(f"wrote {results_path}")
    print(f"wrote {compare_path}")


if __name__ == "__main__":
    main()
