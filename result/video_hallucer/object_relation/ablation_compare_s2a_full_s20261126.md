# Full-400 ablation comparison

| method | pair | basic | hall | question |
|---|---:|---:|---:|---:|
| baseline | 0.6050 (121/200) | 0.7750 | 0.8000 | 0.7875 |
| prefix | 0.6700 (134/200) | 0.7450 | 0.8750 | 0.8100 |
| cd | 0.5950 (119/200) | 0.8200 | 0.7500 | 0.7850 |
| prefix_cd | 0.6900 (138/200) | 0.8150 | 0.8400 | 0.8275 |

## Complementarity read
- CD vs baseline pair Δ: -0.010000000000000009
- prefix vs baseline pair Δ: 0.06500000000000006
- prefix_cd vs prefix pair Δ: 0.019999999999999907
- prefix_cd vs cd pair Δ: 0.09499999999999997

CD helps alone if cd_vs_baseline pair/hall > 0. Complementary to prefix if prefix_cd beats both prefix and cd on pair (or gains hall where prefix is weak / basic where CD is weak).
