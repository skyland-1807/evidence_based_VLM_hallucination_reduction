# VideoHallucer object_relation 全量评测报告（证据前缀 + X-CLIP A）

> 一句话摘要：在 object_relation 全量 200 对（400 题）上，对比冻结 Qwen2.5-VL-3B baseline 与当前证据前缀流水线（建议分五档 + 交互动词题 X-CLIP A@0.5）。
> 元信息：创建日期 2026-11-27；结果目录 `temp/evidence_prefix_eval_full_xclip_a05_s20261126/`；baseline `result/video_hallucer/object_relation/baseline_qwen2.5_3B_f32_p307200.json`；档位切点 weak=0.35 / strong=0.75。

## 1. 结论先行

- [Confirmed] **成对准确率** 64.5% vs baseline 60.5%（+4.0pp；129/200 vs 121/200）。
- [Confirmed] **basic（正常支）** 81.5% vs baseline 77.5%（+4.0pp）。
- [Confirmed] **hallucination（幻觉支）** 79.5% vs baseline 80.0%（−0.5pp）。
- [Confirmed] 相对 baseline：修对 50 题、改错 43 题，题级净增益 **+7**。
- [Confirmed] 建议分档位以 `strong_yes`（39.5%）与 `weak_no`（32.0%）为主；`strong_no` 几乎不起作用（1/400）。
- [Confirmed] X-CLIP A 仅覆盖交互动词题 **29/400**；其余题 A 为空属门控设计，不是阈值误杀。

## 2. 实验设定

| 项 | 值 |
|---|---|
| 数据集 | VideoHallucer `object_relation` 全量 |
| 规模 | 200 对 / 400 题 |
| VLM | Qwen2.5-VL-3B-Instruct，32 frames，max_pixels=307200 |
| 证据 | 共享 O/T（basic 词表）；建议分五档；交互动词才跑 X-CLIP A |
| A 阈值 | `action_conf=0.5`，`tau_act=0.5` |
| 档位 | `strong_yes / weak_yes / none / weak_no / strong_no`（\|s\| 切点 0.35 / 0.75） |
| 对比 | 同模型冻结 baseline（无证据前缀） |

## 3. 与 baseline 准确率对比

| 指标 | Baseline | 本流水线 | Δ |
|---|---:|---:|---:|
| basic Acc | 77.5%（155/200） | **81.5%**（163/200） | **+4.0pp** |
| hallucination Acc | 80.0%（160/200） | 79.5%（159/200） | −0.5pp |
| pair both-correct | 60.5%（121/200） | **64.5%**（129/200） | **+4.0pp** |
| 题级 Acc | — | 80.5%（322/400） | — |
| 与 baseline 同答率 | — | 76.75% | — |
| 修对 / 改错 / 净增益 | — | 50 / 43 / **+7** | — |

[Confirmed] 成对与题级净增益来自 `compare_vs_baseline.json`；baseline 分支率由 baseline JSON 重算。

### 简要解读

- 增益主要来自 **basic**：证据提示（尤其存在性命中 → `strong_yes`、缺席 → `weak_no`）帮助稳住“该说 yes”的题。
- **hall 几乎持平略降**：拒绝偏置有所缓解（相对早期强 CONFLICT），但共享 basic 词表时，hall 实体有时仍被误检成 `strong_yes`，把 no 推成 yes。
- 成对指标提升说明两支同时正确的比例上升，不完全是单支牺牲换另一支。

## 4. 建议分（证据分）档位分布

### 4.1 全体 / 分支配比

| 档位 | 全体 (n=400) | basic (n=200) | hall (n=200) |
|---|---:|---:|---:|
| strong_yes | 158（39.5%） | 121（60.5%） | 37（18.5%） |
| weak_yes | 23（5.8%） | 12（6.0%） | 11（5.5%） |
| none | 90（22.5%） | 33（16.5%） | 57（28.5%） |
| weak_no | 128（32.0%） | 33（16.5%） | 95（47.5%） |
| strong_no | 1（0.3%） | 1（0.5%） | 0（0%） |

### 4.2 各档答对率

| 档位 | 正确/题数 | Acc |
|---|---:|---:|
| strong_yes | 126/158 | 79.7% |
| weak_yes | 15/23 | 65.2% |
| none | 67/90 | 74.4% |
| weak_no | 114/128 | **89.1%** |
| strong_no | 0/1 | 0% |

[Confirmed] `report_stats.json`。

### 4.3 分布含义

- **basic** 大量 `strong_yes`：论元命中主导，与“正常支应倾向支持”一致。
- **hall** 近半 `weak_no`：主要来自校准缺席（`S_no_absence=0.55`），落在 weak 档而非 strong_no。
- **`strong_no` 失效原因**（与先前分析一致）：缺席权重 0.55 < 切点 0.75；几何 CONFLICT / 高置信对立 A 极少，负分到不了 −0.75。
- **A 通道**：29 道交互动词题全部产出 raw_A；对其余 371 题按设计不跑 X-CLIP。

## 5. 错题抽样分析

共错 **78** 题。下列 8 例覆盖：baseline 对而本系统错、错误 `strong_yes`、缺席误拒、交互题等。

### 5.1 缺席误拒 basic（假 negative）

- **题**：`Is there a baby in the video?`（basic，item 31）
- **金标 / 预测 / baseline**：yes / **no** / yes
- **建议分**：`weak_no`，score=−0.55（纯 `S_no_absence`），O=7 但论元未命中
- **分析**：[Confirmed] 库非空却检不出 baby → 校准缺席推 no；baseline 靠视频答对。属于检测召回不足被写成“拒绝提示”的典型失败。

### 5.2 hall 被误支持（假 positive）

- **题**：`Is there a suitcase in the video?`（hall，item 41）
- **金标 / 预测 / baseline**：no / **yes** / no
- **建议分**：`strong_yes`，score=0.825（论元命中）
- **分析**：[Confirmed] 开放词表把无关检出入库并匹配到 suitcase 近义/误检，证据提示与金标相反，带偏 VLM。

### 5.3 basic：`strong_yes` 仍答错

- **题**：`Is the adult next to the snowboard in the video?`（basic）
- **金标 / 预测 / baseline**：yes / **no** / no
- **建议分**：`strong_yes`
- **分析**：[Inferred] 证据偏 yes，但模型仍答 no（且 baseline 也错）。说明前缀是软提示，空间关系题上 VLM 可不采纳；也可能 O 命中成人/雪板但关系理解失败。

### 5.4 hall：空间题错误 `strong_yes`

- **题**：`Is the handbag below the sofa in the video?`（hall）
- **金标 / 预测 / baseline**：no / **yes** / yes
- **建议分**：`strong_yes`
- **分析**：[Confirmed] 本系统与 baseline 同错。证据对“存在实体”给了支持，但未形成有效几何 CONFLICT，无法提供 no 侧信号。

### 5.5 交互/观看类：缺席或弱证据

- **题**：`Does the baby watch the baby seat in the video?`（basic）
- **金标 / 预测 / baseline**：yes / **no** / no
- **建议分**：`weak_no`（缺席类）
- **分析**：[Confirmed] “watch” 不在当前 X-CLIP 交互词表门控的有效打分闭环里时，易退化为论元缺席 → weak_no；baseline 亦错。

### 5.6 交互题 + A 仍错（hall）

- **题**：`Does the adult drop the guitar in the video?`（hall）
- **金标 / 预测 / baseline**：no / **yes** / no
- **建议分**：`strong_yes`
- **分析**：[Confirmed] 即便可能有 A/论元支持“drop/hold”一侧，hall 支仍被推成 yes；开集短语与题意对齐不足时，A 也可能帮倒忙或未压过 O 命中。

### 5.7 none 档仍错（应更信视频）

- **题**：`Is there a hamster/rat in the video?`（basic）
- **金标 / 预测 / baseline**：yes / **no** / yes
- **建议分**：`none`
- **分析**：[Confirmed] 证据弃权后 VLM 仍答错，而 baseline 正确。说明 none 只是“不误导”，不能保证回到 baseline 表现（前缀其它 O 行仍可能干扰）。

### 5.8 hall 空间 away：错误支持

- **题**：`Is the adult away from the cattle/cow in the video?`（hall）
- **金标 / 预测 / baseline**：no / **yes** / yes
- **建议分**：`strong_yes`
- **分析**：[Confirmed] 与 baseline 同错；对立几何未形成足够 `S_no`，建议分偏 yes。

## 6. 待验证 / 改进方向

- [Assumption] 略增 `W_ABSENCE` 或下调 `strong` 切点可使 `strong_no` 出现，但可能加重 basic 误拒（需对照实验）。
- [Assumption] hall 的 `strong_yes` 误报，优先查同义词误匹配与 basic-only 词表带来的串扰。
- [Unknown] 29 道交互题上 A 对准确率的净贡献需单独 ablation（开/关 X-CLIP）。
- 扩大交互词表（如 watch/point）并严格短语模板，可能减少“交互题却走缺席”的情况。

## 7. 参考资料

- 评测结果：`temp/evidence_prefix_eval_full_xclip_a05_s20261126/results.json`
- 对比指标：`temp/evidence_prefix_eval_full_xclip_a05_s20261126/compare_vs_baseline.json`
- 统计草稿：`temp/evidence_prefix_eval_full_xclip_a05_s20261126/report_stats.json`
- Baseline：`result/video_hallucer/object_relation/baseline_qwen2.5_3B_f32_p307200.json`
- 代码：`source_code/evidence_prefix/evidence_pipeline/pair_contrast.py`，`detect_xclip.py`，`run_evidence_prefix_eval.py`
