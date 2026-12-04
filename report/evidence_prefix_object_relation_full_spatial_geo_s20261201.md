# VideoHallucer object_relation 全量评测报告（空间几何修复版）

> 一句话摘要：在 object_relation 全量 200 对（400 题）上，对比冻结 Qwen2.5-VL-3B baseline 与当前证据前缀流水线（建议分五档 + X-CLIP A@0.5 + 空间题权重重标定 + asked 轴几何）。
> 元信息：创建日期 2026-12-02；结果目录 `temp/evidence_prefix_eval_full_spatial_geo_s20261201/`；对照旧版 `temp/evidence_prefix_eval_full_xclip_a05_s20261126/`（pair 64.5%）；baseline `result/video_hallucer/object_relation/baseline_qwen2.5_3B_f32_p307200.json`；seed=20261126；档位切点 weak=0.35 / strong=0.75；空间权重 `W_ARG_SPATIAL=0.5` / `W_GEO_SPATIAL=1.5`。

## 1. 结论先行

- [Confirmed] **成对准确率** 67.0% vs baseline 60.5%（**+6.5pp**；134/200 vs 121/200）；相对旧 xclip_a05 版 64.5% 再 **+2.5pp**。
- [Confirmed] **basic（正常支）** 74.5% vs baseline 77.5%（−3.0pp）；相对旧版 81.5% 下降（空间提示变强后的已知代价）。
- [Confirmed] **hallucination（幻觉支）** 87.5% vs baseline 80.0%（**+7.5pp**）；相对旧版 79.5% 大幅上升。
- [Confirmed] 相对 baseline：修对 54 题、改错 45 题，题级净增益 **+9**（旧版 +7）。
- [Confirmed] `strong_no` 从旧版近乎失效（1/400）升至 **29/400**；hall 中 25 道 `strong_no`，VLM 跟 no **24/25**。
- [Confirmed] 空间题子集（130 题）准确率 **72.3%**，旧版同题 **66.2%**（+6.1pp）。

## 2. 实验设定

| 项 | 值 |
|---|---|
| 数据集 | VideoHallucer `object_relation` 全量 |
| 规模 | 200 对 / 400 题（与旧全量同一 seed） |
| VLM | Qwen2.5-VL-3B-Instruct，32 frames，max_pixels=307200 |
| 证据 | 共享 O/T（basic 词表）；建议分五档；交互动词才跑 X-CLIP A |
| A 阈值 | `action_conf=0.5`，`tau_act=0.5` |
| 空间权重 | 空间题 `W_ARG=0.5`、`W_GEO=1.5`；非空间仍 `1.0` / `0.85` |
| 几何 | asked 轴推断；重叠/支撑面处理 above–beneath；尺度感知 near/away |
| 前缀 | 框中心点（非全 bbox）；Policy 强调空间题关注位置 |
| 档位 | `strong_yes / weak_yes / none / weak_no / strong_no`（\|s\| 切点 0.35 / 0.75） |
| 对比 | 同模型冻结 baseline；同 seed 旧 xclip_a05 流水线 |

## 3. 与 baseline / 旧流水线准确率对比

| 指标 | Baseline | 旧 xclip_a05 | **本流水线** | vs BL | vs 旧版 |
|---|---:|---:|---:|---:|---:|
| basic Acc | 77.5%（155/200） | 81.5%（163/200） | 74.5%（149/200） | −3.0pp | −7.0pp |
| hallucination Acc | 80.0%（160/200） | 79.5%（159/200） | **87.5%**（175/200） | **+7.5pp** | **+8.0pp** |
| pair both-correct | 60.5%（121/200） | 64.5%（129/200） | **67.0%**（134/200） | **+6.5pp** | **+2.5pp** |
| 题级 Acc | — | 80.5%（322/400） | **81.0%**（324/400） | — | +0.5pp |
| 与 baseline 同答率 | — | 76.75% | 75.25% | — | — |
| 修对 / 改错 / 净增益 | — | 50 / 43 / +7 | 54 / 45 / **+9** | — | — |

[Confirmed] 成对与题级净增益来自 `compare_vs_baseline.json` 与 `results.json` metrics；旧版数字来自 `evidence_prefix_eval_full_xclip_a05_s20261126`。

### 简要解读

- 增益主战场转向 **hall**：几何 CONFLICT + 空间权重下调论元名后，大量方向/距离幻觉题从错误 `strong_yes` 转为 `strong_no`/`weak_no`，VLM 跟随率高。
- **basic 回落**：更强的几何 no 信号与空间 Policy 会误伤部分“该说 yes”的空间/近邻题；相对旧版用论元命中堆 `strong_yes` 的策略，本版更保守。
- **成对指标仍升**：hall 提升幅度大于 basic 损失，both-correct 与净增益相对 baseline/旧版均为正。

## 4. 建议分（证据分）档位分布

### 4.1 全体 / 分支配比

| 档位 | 全体 (n=400) | basic (n=200) | hall (n=200) |
|---|---:|---:|---:|
| strong_yes | 134（33.5%） | 114（57.0%） | 20（10.0%） |
| weak_yes | 17（4.3%） | 9（4.5%） | 8（4.0%） |
| none | 91（22.8%） | 42（21.0%） | 49（24.5%） |
| weak_no | 129（32.3%） | 31（15.5%） | 98（49.0%） |
| strong_no | **29（7.3%）** | 4（2.0%） | **25（12.5%）** |

对照旧版：`strong_no` 1→29；hall `strong_yes` 37→20。

### 4.2 各档答对率

| 档位 | 正确/题数 | Acc |
|---|---:|---:|
| strong_yes | 115/134 | 85.8% |
| weak_yes | 8/17 | 47.1% |
| none | 64/91 | 70.3% |
| weak_no | 113/129 | **87.6%** |
| strong_no | 24/29 | **82.8%** |

[Confirmed] `report_stats.json`。

### 4.3 分布含义

- **hall `strong_no` 复活**：asked 轴几何使 CONFLICT 可累积到 \|s\|≥0.75；本版 hall 中 25 道 `strong_no`，VLM 答 no 24 道。
- **hall `strong_yes` 收缩**：空间题降低 `W_ARG` 后，仅靠实体同现不再轻易到 strong_yes。
- **几何标签**：全体 SUPPORT 42 / CONFLICT 38 / UNKNOWN 20；hall 侧 CONFLICT **35**（旧版空间题几乎全是 UNKNOWN）。
- **A 通道**：仍仅 29 道交互动词题有 raw_A（门控设计未改）。

## 5. 错题抽样分析

共错 **76** 题（旧版 78）。下列覆盖：检测缺席、词表误检、空间修复成功例、软提示不采纳、basic 回落。

### 5.1 缺席误拒 basic（假 negative，仍在）

- **题**：`Is there a baby in the video?`（basic，item 31）
- **金标 / 预测 / baseline**：yes / **no** / yes
- **建议分**：`weak_no`，score=−0.55（纯 `S_no_absence`）
- **分析**：[Confirmed] 与旧版同类失败；检测召回不足写成拒绝提示。空间修复不触及存在性缺席通道。

### 5.2 hall 被误支持（假 positive，仍在）

- **题**：`Is there a suitcase in the video?`（hall，item 41）
- **金标 / 预测 / baseline**：no / **yes** / no
- **建议分**：`strong_yes`（论元命中）
- **分析**：[Confirmed] 开放词表误检 → 错误 strong_yes；非空间题，权重未下调。

### 5.3 空间幻觉：几何修复后纠正（相对旧版）

- **题**：`Is the handbag below the sofa in the video?`（hall，item 50）
- **金标 / 预测 / baseline**：no / **no** / yes
- **建议分**：`strong_no` + CONFLICT（旧版 `strong_yes` + UNKNOWN，VLM 错 yes）
- **分析**：[Confirmed] 重叠/支撑面竖直启发式 + 空间权重使 hall 得到强 no；相对旧报告 5.4 节失败例已修复。

### 5.4 距离题：专家 CONFLICT 且 VLM 跟随

- **题**：`Is the toy far from the chair in the video?`（hall，item 91）
- **金标 / 预测 / baseline**：no / **no** / no
- **建议分**：`strong_no` + CONFLICT（旧版 `none`，VLM 曾错 yes）
- **分析**：[Confirmed] 尺度感知 near/away 使 “far” 与近邻几何 CONFLICT；本跑次 VLM 跟随 no。仍有少数 `strong_no` 被忽略（软 Policy），属提示契约问题而非几何失效。

### 5.5 basic 空间：`strong_yes` 仍不采纳

- **题**：`Is the adult next to the snowboard in the video?`（basic，item 75）
- **金标 / 预测 / baseline**：yes / **no** / no
- **建议分**：`strong_yes` + SUPPORT
- **分析**：[Confirmed] 证据偏 yes，VLM 与 baseline 同错；软提示无法强制纠正视频侧偏差。

### 5.6 none 档仍错

- **题**：`Is there a hamster/rat in the video?`（basic，item 40）
- **金标 / 预测 / baseline**：yes / **no** / yes
- **建议分**：`none`
- **分析**：[Confirmed] 与旧版同类；弃权后前缀噪声仍可能干扰。

### 5.7 交互 away 题：A/论元仍可误导 hall

- **题**：`Does the baby leave away the toy in the video?`（hall，item 55）
- **金标 / 预测 / baseline**：no / **yes** / no
- **建议分**：`strong_yes`（几何 none）
- **分析**：[Confirmed] 配对/几何未建立时，残留 yes 侧分数（含 A）仍可推 strong_yes。

### 5.8 basic 回落例（相对旧版）

- **题**：`Is a ball right to an elephant in the video?`（basic，item 153）
- **金标 / 预测 / baseline**：yes / **no** / yes
- **建议分**：`none`（旧版 `weak_yes` 且答对）
- **分析**：[Confirmed] 细粒度物体检出不稳；本版未改善开放词汇检测，个别 basic 相对旧版回退。

## 6. 待验证 / 改进方向

- [Assumption] 略回调空间 `W_GEO` 或放宽 near 阈值，可能回收部分 basic，但需防 hall 回落。
- [Assumption] 对 `strong_no`/`strong_yes` 在空间题上改为更硬的提示契约，可降低“专家对、VLM 不听”的残余。
- [Unknown] 非空间题（存在性）上的 suitcase/baby 类错误需另开检测/词表消融，与空间几何正交。
- [Unknown] 29 道交互题上 A 的净贡献仍缺单独 ablation。

## 7. 参考资料

- 评测结果：`temp/evidence_prefix_eval_full_spatial_geo_s20261201/results.json`
- 对比指标：`temp/evidence_prefix_eval_full_spatial_geo_s20261201/compare_vs_baseline.json`
- 统计草稿：`temp/evidence_prefix_eval_full_spatial_geo_s20261201/report_stats.json`
- 旧版报告：`report/evidence_prefix_object_relation_full_xclip_a05.md`
- 旧版结果：`temp/evidence_prefix_eval_full_xclip_a05_s20261126/`
- Baseline：`result/video_hallucer/object_relation/baseline_qwen2.5_3B_f32_p307200.json`
- 代码归档：`source_code/confirmed/evidence_prefix_spatial_advice_20261201/`
- 活动代码：`source_code/evidence_prefix/evidence_pipeline/{pair_contrast,relation_evidence,prefix,detect_xclip}.py`
