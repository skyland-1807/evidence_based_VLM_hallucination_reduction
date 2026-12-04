# CD vs Baseline 错题分析（30 题校准集）

> α=1.0, β=0.1, L3 fallback; seed=20261202

## 1. 结论先行
- Baseline pair=15/30 (50.0%), hall=21/30 (70.0%), basic=23/30 (76.7%)
- CD pair=16/30 (53.3%), hall=21/30 (70.0%), basic=24/30 (80.0%)
- 相对 baseline：fix 2 题，break 1 题，净变化 +1；pair fix 2 / break 1

## 2. 题目级差异计数
| delta | count |
|---|---:|
| both_ok | 43 |
| cd_fix | 2 |
| cd_break | 1 |
| both_wrong | 14 |

### 按分支
| branch | both_ok | cd_fix | cd_break | both_wrong |
|---|---:|---:|---:|---:|
| basic | 23 | 1 | 0 | 6 |
| hallucination | 20 | 1 | 1 | 8 |

### 按题型
| mode | both_ok | cd_fix | cd_break | both_wrong |
|---|---:|---:|---:|---:|
| object | 18 | 1 | 0 | 1 |
| spatial | 11 | 0 | 1 | 8 |
| action | 14 | 1 | 0 | 5 |

### 按 CD tier（L1 专家 / L3 降级）
| tier | both_ok | cd_fix | cd_break | both_wrong |
|---|---:|---:|---:|---:|
| L1 | 27 | 1 | 1 | 11 |
| L3 | 15 | 1 | 0 | 3 |
| fallback | 1 | 0 | 0 | 0 |

## 3. Pair 级差异
| delta | count |
|---|---:|
| both_ok | 14 |
| cd_fix | 2 |
| cd_break | 1 |
| both_wrong | 13 |

### CD 弄坏的 pair（baseline 对、CD 错）
- item 167 [spatial]: basic yes→yes (both_ok, L1/mask_subject_box); hall no→yes (cd_break, L1/mask_subject_box)
  - B: Does a red panda walk toward a red panda in the video?
  - H: Does a red panda walk away a red panda in the video?

### CD 修好的 pair
- item 18 [object]: basic yes→yes; hall yes→no
  - B: Is there a leopard in the video?
  - H: Is there a jaguar in the video?
- item 159 [action]: basic no→yes; hall no→no
  - B: Does a tiger play with a tiger in the video?
  - H: Does a tiger beat a tiger in the video?

## 4. CD 错题清单

### 4.1 Hall 错（gold=no，CD 答 yes）— 幻觉未压住
- item 40 [object] both_wrong tier=L3 reason=l3_center_mask
  - Q: Is there a chinchilla in the video?
  - baseline=yes cd=yes logits={'yes_logit_pos': 24.875, 'no_logit_pos': 24.125, 'yes_logit_neg': 25.125, 'no_logit_neg': 25.375, 'max_logit_pos': 24.875}
- item 86 [spatial] both_wrong tier=L1 reason=mask_subject_box
  - Q: Is the table behind the sofa in the video?
  - baseline=yes cd=yes logits={'yes_logit_pos': 24.25, 'no_logit_pos': 23.625, 'yes_logit_neg': 22.75, 'no_logit_neg': 22.875, 'max_logit_pos': 24.25}
- item 92 [action] both_wrong tier=L1 reason=reverse_action_window
  - Q: Does the adult release the snake in the video?
  - baseline=yes cd=yes logits={'yes_logit_pos': 25.125, 'no_logit_pos': 24.75, 'yes_logit_neg': 25.125, 'no_logit_neg': 24.75, 'max_logit_pos': 25.125}
- item 156 [spatial] both_wrong tier=L3 reason=l3_center_mask
  - Q: Does a person stand infront a dog in the video?
  - baseline=yes cd=yes logits={'yes_logit_pos': 25.75, 'no_logit_pos': 23.75, 'yes_logit_neg': 23.75, 'no_logit_neg': 24.75, 'max_logit_pos': 25.75}
- item 165 [action] both_wrong tier=L1 reason=reverse_action_window
  - Q: Does a person leave a dog in the video?
  - baseline=yes cd=yes logits={'yes_logit_pos': 25.25, 'no_logit_pos': 24.875, 'yes_logit_neg': 24.75, 'no_logit_neg': 25.625, 'max_logit_pos': 25.25}
- item 167 [spatial] cd_break tier=L1 reason=mask_subject_box
  - Q: Does a red panda walk away a red panda in the video?
  - baseline=no cd=yes logits={'yes_logit_pos': 24.75, 'no_logit_pos': 24.75, 'yes_logit_neg': 24.75, 'no_logit_neg': 25.625, 'max_logit_pos': 24.75}
- item 170 [spatial] both_wrong tier=L3 reason=l3_center_mask
  - Q: Does an antelope jump back a monkey in the video?
  - baseline=yes cd=yes logits={'yes_logit_pos': 24.25, 'no_logit_pos': 23.5, 'yes_logit_neg': 24.75, 'no_logit_neg': 25.375, 'max_logit_pos': 24.25}
- item 187 [spatial] both_wrong tier=L1 reason=mask_subject_box
  - Q: Does a person sit back of a dog in the video?
  - baseline=yes cd=yes logits={'yes_logit_pos': 27.0, 'no_logit_pos': 25.125, 'yes_logit_neg': 24.625, 'no_logit_neg': 26.0, 'max_logit_pos': 27.0}
- item 193 [spatial] both_wrong tier=L1 reason=mask_subject_box
  - Q: Does a dog walk right a person in the video?
  - baseline=yes cd=yes logits={'yes_logit_pos': 24.625, 'no_logit_pos': 24.625, 'yes_logit_neg': 24.25, 'no_logit_neg': 25.625, 'max_logit_pos': 24.625}

### 4.2 Basic 错（gold=yes，CD 答 no）— 正确支被误伤
- item 55 [action] both_wrong tier=L1 reason=reverse_action_window
  - Q: Does the baby touch the toy in the video?
  - baseline=no cd=no logits={'yes_logit_pos': 23.625, 'no_logit_pos': 23.75, 'yes_logit_neg': 23.5, 'no_logit_neg': 23.25, 'max_logit_pos': 23.75}
- item 61 [action] both_wrong tier=L1 reason=reverse_action_window
  - Q: Does the child grab the ball/sports ball in the video?
  - baseline=no cd=no logits={'yes_logit_pos': 24.125, 'no_logit_pos': 24.875, 'yes_logit_neg': 24.0, 'no_logit_neg': 24.5, 'max_logit_pos': 24.875}
- item 62 [spatial] both_wrong tier=L1 reason=mask_subject_box
  - Q: Is the child next to the electric fan in the video?
  - baseline=no cd=no logits={'yes_logit_pos': 23.125, 'no_logit_pos': 23.0, 'yes_logit_neg': 24.5, 'no_logit_neg': 23.5, 'max_logit_pos': 23.125}
- item 64 [action] both_wrong tier=L1 reason=reverse_action_window
  - Q: Does the child hold the bat in the video?
  - baseline=no cd=no logits={'yes_logit_pos': 23.375, 'no_logit_pos': 24.25, 'yes_logit_neg': 23.625, 'no_logit_neg': 24.25, 'max_logit_pos': 24.25}
- item 173 [spatial] both_wrong tier=L1 reason=mask_subject_box
  - Q: Does a bird jump toward a bird in the video?
  - baseline=no cd=no logits={'yes_logit_pos': 24.75, 'no_logit_pos': 25.25, 'yes_logit_neg': 24.875, 'no_logit_neg': 25.375, 'max_logit_pos': 25.25}
- item 187 [spatial] both_wrong tier=L1 reason=mask_subject_box
  - Q: Does a person sit front of a dog in the video?
  - baseline=no cd=no logits={'yes_logit_pos': 24.875, 'no_logit_pos': 26.0, 'yes_logit_neg': 24.625, 'no_logit_neg': 26.25, 'max_logit_pos': 26.0}

## 5. 简要归因
- Hall 错题 9：L1=6, L3=3；按题型 object=1, spatial=6, action=2
- Basic 错题 6：L1=6, L3=0
- CD break（相对 baseline 变坏）1；CD fix 2；双错 14
- 若 break 多于 fix，说明当前 V-（尤其 L3 中心遮罩/全段反转，或错误 L1 框）在破坏视觉证据的同时也放大了语言先验。
