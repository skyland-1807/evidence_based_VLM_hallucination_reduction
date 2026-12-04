# Archived pair-contrast evidence-prefix (2026-11-26)

Snapshot of `source_code/evidence_prefix` that achieved +8pp pair accuracy
on a new 200-question subset (seed=20261126) vs baseline on the same subset.

## Eval snapshot

- Out dir: `temp/evidence_prefix_eval_200q_pair_s20261126/`
- Pair acc: 67% (baseline 59% on same subset)
- basic / hall: 68% / 98%
- vs baseline: fix 21 / break 12 / net +9

## Note

This tree keeps the original support scoring
(`SUPPORT -> 2.0 + ...`, present if SUPPORT or score>=2.0, weak if score>=0.8
or any O/R). Later threshold rebalancing lives in the live `evidence_prefix`
tree, not in this archive.
