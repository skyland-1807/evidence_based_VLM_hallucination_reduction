# Archived spatial-aware evidence-prefix (2026-12-01)

Snapshot of `source_code/evidence_prefix` after spatial advice reweighting,
asked-axis geometry fixes (above/beneath / near-away), center-point prompts,
and full object_relation 400-question re-eval.

## Eval snapshot

- Out dir: `temp/evidence_prefix_eval_full_spatial_geo_s20261201/`
- Seed: 20261126 (same full 200 pairs as prior xclip_a05 run)
- Pair both-correct: **67.0%** (134/200); baseline 60.5% (121/200)
- basic / hall: **74.5% / 87.5%**
- Question acc: **81.0%** (324/400)
- vs baseline: fix 54 / break 45 / net **+9**
- Prior archived comparator (advice + X-CLIP A@0.5, pre-spatial-geo):
  `temp/evidence_prefix_eval_full_xclip_a05_s20261126/` → pair 64.5%, basic 81.5%, hall 79.5%

## What this tree adds vs `evidence_prefix_pair_contrast_20261126`

- Signed advice_score + five tiers (already in live tree after 11-26).
- X-CLIP zero-shot A for interaction verbs (`detect_xclip.py`), τ=0.5.
- Spatial-only weights: `W_ARG_SPATIAL=0.5`, `W_GEO_SPATIAL=1.5`.
- Asked-axis geometry + containment/support-surface + size-aware near/away
  (`relation_evidence.py`).
- Evidence text uses box **centers**; Policy notes spatial attention (`prefix.py`).
- Parse coverage: `far from`, bare `front`/`back`.

## Note

Large YOLO / CLIP weight binaries are **not** copied here; use the live
`evidence_prefix` or project `model/` paths. `__pycache__` excluded.
