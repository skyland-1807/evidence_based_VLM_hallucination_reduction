# Archived evidence-prefix + contrastive decoding (2026-12-04)

Snapshot of `source_code/evidence_prefix` after wiring ablation modes and
asymmetric spatial contrastive decoding (scheme `s2_asymm`), then running
full object_relation 400-question evals for `cd` and `prefix_cd`.

Live entrypoint re-exports `contrastive_decode_s2_asymm`. Earlier V- designs
are kept beside it and are not the scored full-eval path:

- `contrastive_decode_dualbox_s1l4.py` — dual-box mask + light-blur L3
- `contrastive_decode_s2_axis.py` — shared axis-flip V- on both branches
- `contrastive_decode_s3_gate.py` — dual-box plus CONFLICT contrast gate
- `contrastive_decode_s2_asymm.py` — **the archived active scheme**

## Eval snapshot (seed=20261126, 200 pairs / 400 questions, xclip, α=1.0, β=0.1)

| method | pair | basic | hall |
|--------|------|-------|------|
| baseline | 121/200 (60.5%) | 77.5% | 80.0% |
| prefix only (2026-12-01 archive) | 134/200 (67.0%) | 74.5% | 87.5% |
| cd only (this tree) | 119/200 (59.5%) | 82.0% | 75.0% |
| prefix + cd (this tree) | 138/200 (69.0%) | 81.5% | 84.0% |

- CD results: `result/video_hallucer/object_relation/cd_s2a_full_s20261126/`
- prefix+CD results: `result/video_hallucer/object_relation/prefix_cd_s2a_full_s20261126/`
- Comparison: `result/video_hallucer/object_relation/ablation_compare_s2a_full_s20261126.md`
- Prefix comparator: `result/video_hallucer/object_relation/evidence_prefix_full_spatial_geo_s20261201/`
- Learning note: `learning_log/2026-12-04.md`

## Note

YOLO / CLIP weight binaries are not copied. `__pycache__` excluded.
The activity tree `source_code/evidence_prefix` was not deleted.
