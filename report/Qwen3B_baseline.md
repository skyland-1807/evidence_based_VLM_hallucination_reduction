# Qwen2.5-VL-3B Baseline 评测汇总

> 一句话摘要：汇总本地冻结 baseline（Qwen2.5-VL-3B-Instruct，training-free）在 3 个幻觉基准与 2 个通用基准上的实测结果。
> 元信息：创建日期 2026-11-23；统一设定 frames=32、max_pixels=307200；依据 `E:\Essay\result\**/data_*.txt` 与 MSVD 语义抽样指标；本会话相关评测轮次。

## 1. 结论先行

- [Confirmed] 统一设定下，模型为本地 `Qwen2.5-VL-3B-Instruct`，不做证据前缀、不做对比解码、不微调。
- [Confirmed] 幻觉基准整体可测：VideoHallucer 成对正确率约 55%–68%；EventHallusion 三子集约 53%–80%；VidHalluc 时序/动作较高（约 79%–83%），场景切换分类几乎全 Yes 偏置（MCC=0）。
- [Confirmed] 通用基准：NExT-QA MC 全量 Acc=**76.99%**；MSVD-QA 硬匹配 Acc=**24.26%**，DeepSeek 语义抽样（n=1000）约 **44.2%**。
- [Inferred] MSVD 硬匹配偏低主要来自评测协议（一字 exact match），不宜与 GPT/DeepSeek 语义分直接横向对比。
- [Confirmed] 除 VidHalluc action_4 / temporal 有少量 unparsed 外，多数任务 unparsed≈0。

## 2. 实验设定

| 项 | 值 |
|---|---|
| 模型 | Qwen2.5-VL-3B-Instruct |
| 设备 | XPU，bfloat16，attn=sdpa |
| 帧数 | 32（偶数） |
| max_pixels | 307200（640×480） |
| 方法 | training-free baseline |
| 结果根目录 | `E:\Essay\result\` |

## 3. 总表

| 类型 | 基准 | 子集 / 指标 | 题量 | 主指标 | 数值 |
|---|---|---|---:|---|---:|
| 幻觉 | VideoHallucer | temporal（both correct） | 176 | Acc | 55.11% |
| 幻觉 | VideoHallucer | object_relation（both correct） | 200 | Acc | 60.50% |
| 幻觉 | VideoHallucer | semantic_detail（both correct） | 200 | Acc | 68.00% |
| 幻觉 | EventHallusion | Entire | 114 | Acc | 52.63% |
| 幻觉 | EventHallusion | Misleading | 102 | Acc | 80.39% |
| 幻觉 | EventHallusion | Mix | 193 | Acc | 60.10% |
| 幻觉 | VidHalluc | temporal（AB/BA） | 600 | Acc | 82.00% |
| 幻觉 | VidHalluc | action_binaryqa（pair both correct） | 4275 | Acc | 78.90% |
| 幻觉 | VidHalluc | action_4（MCQ） | 4276 | Acc | 82.95% |
| 幻觉 | VidHalluc | scene_change | 445 | overall / yes-no Acc / MCC | 0.3576 / 58.43% / 0.0000 |
| 通用 | MSVD-QA | test，首词 exact match | 13157 | Acc | 24.26% |
| 通用 | MSVD-QA | test，DeepSeek 语义抽样 | 1000 / 13157 | semantic Acc（95% CI） | 44.20% [41.24%, 47.16%] |
| 通用 | NExT-QA | MC test | 8564 | Acc | 76.99% |

## 4. 幻觉基准明细

### 4.1 VideoHallucer

对抗式成对 Yes/No：仅当 basic + hallucination 两题都对才计正确。

| 子集 | both correct | both yes | both no | basic no + hallu yes | unparsed |
|---|---:|---:|---:|---:|---:|
| temporal | 97/176 (0.5511) | 38/176 | 31/176 | 10/176 | 0 |
| object_relation | 121/200 (0.6050) | 34/200 | 39/200 | 6/200 | 0 |
| semantic_detail | 136/200 (0.6800) | 45/200 | 19/200 | 0/200 | 0 |

[Source: Code] `result/video_hallucer/temporal/data_qwen2.5_3B_f32_p307200_20261021_155700.txt`  
[Source: Code] `result/video_hallucer/object_relation/data_qwen2.5_3B_f32_p307200_20261022_144104.txt`  
[Source: Code] `result/video_hallucer/semantic_detail/data_qwen2.5_3B_f32_p307200_20261023_124721.txt`

### 4.2 EventHallusion

二分类 Yes/No；回复需以 yes/no 开头（`eval_binary.py` 规则）。

| 子集 | Acc | pred yes | pred no | unparsed |
|---|---:|---:|---:|---:|
| Entire | 60/114 (0.5263) | 54/114 | 60/114 | 0 |
| Misleading | 82/102 (0.8039) | 20/102 | 82/102 | 0 |
| Mix | 116/193 (0.6010) | 118/193 | 75/193 | 0 |

[Source: Code] `result/EventHallusion/Entire/data_qwen2.5_3B_f32_p307200_20261110_190253.txt`  
[Source: Code] `result/EventHallusion/Misleading/data_qwen2.5_3B_f32_p307200_20261110_203950.txt`  
[Source: Code] `result/EventHallusion/Mix/data_qwen2.5_3B_f32_p307200_20261110_234426.txt`

### 4.3 VidHalluc

| 子集 | 主指标 | 数值 | 备注 |
|---|---|---:|---|
| temporal | Acc | 492/600 (0.8200) | reversed 84；unparsed 24 |
| action_binaryqa | Acc（两 clip 都对） | 3373/4275 (0.7890) | both yes 564；both no 308；reversed 30 |
| action_4 | Acc | 3547/4276 (0.8295) | wrong letter 556；unparsed 173 |
| scene_change | overall score | 0.3576 | MCC=0；classification=0.2500；desc Acc=0.5189；yes-no Acc=260/445 |

[Source: Code] `result/VidHalluc/temporal/data_qwen2.5_3B_f32_p307200_20261026_221357.txt`  
[Source: Code] `result/VidHalluc/action_binaryqa/data_qwen2.5_3B_f32_p307200_20261102_082922.txt`  
[Source: Code] `result/VidHalluc/action_4/data_qwen2.5_3B_f32_p307200_20261106_041707.txt`  
[Source: Code] `result/VidHalluc/scene_change/data_qwen2.5_3B_f32_p307200_20261102_174203.txt`

scene_change 补充：TP=260，FN=0，FP=185，TN=0；模型对场景切换题呈现强 Yes 偏置。  
[Confirmed]

## 5. 通用基准明细

### 5.1 MSVD-QA（开放问答）

| 协议 | 范围 | 结果 |
|---|---|---|
| 首词 exact match | 全量 test 13157 | 3192/13157 = **24.26%** |
| DeepSeek 语义评判（Video-ChatGPT prompt） | 抽样 n=1000，seed=42 | **44.20%**；平均分 2.28/5；95% CI [41.24%, 47.16%] |
| 同子集 exact match | 上述 1000 条 | 23.30%（与全量接近） |

[Source: Code] `result/MSVD-QA/test/data_qwen2.5_3B_f32_p307200_20261113_223558.txt`  
[Source: Code] `result/MSVD-QA/test/semantic_deepseek/metrics_n1000_seed42.txt`

### 5.2 NExT-QA（MC test）

五选一，字母 exact match；按题型汇总。

| 指标 | 结果 |
|---|---:|
| Acc | 6593/8564 (**76.99%**) |
| Acc@C（Causal） | 3450/4502 (76.63%) |
| Acc@T（Temporal） | 1981/2657 (74.56%) |
| Acc@D（Descriptive） | 1162/1405 (82.70%) |
| unparsed | 0/8564 |

[Source: Code] `result/NExT-QA/MC/data_qwen2.5_3B_f32_p307200_20261121_081503.txt`

## 6. 易错点与读表注意

| 现象 | 原因 | 规避 |
|---|---|---|
| MSVD 24% 远低于论文常见 65%–80% | 论文多用 GPT 语义裁判，本地主表是一字硬匹配 | 报告时并列写 exact / semantic；勿直接对表 |
| VidHalluc scene_change MCC=0 | 全判 Yes，无真阴性 | 后续方法需重点观察 TN/MCC，不只看 overall |
| VideoHallucer / action_binary 用 pair Acc | 单题对不算分 | 与普通单题 Acc 不可混写 |
| 早期 VideoHallucer 另有无 `f32_p307200` 后缀的旧 metrics | 帧设定可能不同 | 本汇总只采用带 `f32_p307200` 的最终文件 |

## 7. 待验证 / 未覆盖

- [Unknown] VideoHallucer 是否还有未跑完的其他官方子集（当前本地仅 temporal / object_relation / semantic_detail）。
- [Assumption] DeepSeek 语义分外推全量约 44%，需全量评判或更大样本才能收紧置信区间。
- [Unknown] 与公开 Qwen2.5-VL 官方/第三方榜单的严格对齐（帧采样、prompt、裁判模型可能不同）。

## 8. 参考资料

- 结果文件：上表所列 `result/**/data_*.txt` 与 `result/MSVD-QA/test/semantic_deepseek/metrics_n1000_seed42.txt`
- 评测脚本：`source_code/run_*baseline*.py`、`run_vidhalluc_*.py`、`run_msvd_qa_baseline.py`、`run_nextqa_mc_baseline.py`、`eval_msvd_qa_deepseek_semantic.py`
- 开题规划：[Source: Dialogue] 本会话 — 幻觉三件套 + MSVD/NExT 通用补测
