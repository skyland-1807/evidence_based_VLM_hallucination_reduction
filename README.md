# 基于时空视觉证据的视频大模型幻觉缓解

训练无关的幻觉缓解实验：小模型抽出物体、轨迹、动作和空间关系，写成自然语言前缀，并可用对比解码做推理侧干预。Video-LLM 权重不更新。

当前可报告的证据流水线只跑在 VideoHallucer `object_relation`（200 对 / 400 题）。其余已下载基准只完成了 Qwen2.5-VL-3B 的无证据 baseline。本文依据 2026-12-07 读取的本地结果、开题实验方案和活动代码。

活动代码在 `source_code/evidence_prefix/`。全量打分留档在 `source_code/confirmed/evidence_prefix_cd_s2a_20261204/`。说明见 `learning_log/2026-12-04.md`。

## 模型

### 已经使用

| 角色 | 模型 | 在本实验中的用法 |
|------|------|------------------|
| 视频大模型 | Qwen2.5-VL-3B-Instruct | 全部已跑评测的骨干。本地目录 `model/Qwen2.5-VL-3B-Instruct`。统一 32 帧、`max_pixels=307200`。 |
| 开放词汇检测 | YOLOv8s-Worldv2（`yolov8s-worldv2.pt`） | 证据流水线的物体专家。全量检测置信度 0.25。 |
| 动作专家 | X-CLIP `microsoft/xclip-base-patch16-zero-shot` | 只在问题含交互动词时给动作证据。全量证据评测使用该后端。本地目录 `model/xclip-base-patch16-zero-shot`。 |
| 跟踪 | IoU 跟踪 | 代码内轨迹，没有单独的权重文件。 |
| 辅助语言模型 | DeepSeek `deepseek-chat`（API） | 从问题抽取视觉名词，供检测词表；另用于 MSVD-QA 的语义评判。密钥在本地 `API_KEY/`，不进入本仓库。 |

全量证据评测没有使用 ActionFormer。代码里保留了 torchvision `r3d_18` 的 Kinetics-400 滑动窗，作为 ActionFormer 权重缺失时的后备；已报告的全量结果指定的是 `xclip`。

本地还有三份 CLIP `ViT-B-32.pt`。当前 `source_code/evidence_prefix/` 的 Python 代码没有引用它们，它们也不在已报告的全量设定里。

### 计划使用

依据开题报告第 3.2.4 节和第 6.1 节，尚未下载、也尚未评测：

- 更多开源 Video-LLM。实验方案点名 Qwen2.5-VL；引言里把 LLaVA-Video 列为可迁移骨干。3B 已测，7B 及其他检查点未下载。
- Qwen2.5-VL-72B：开题写明需要多卡，暂不测试。
- 可选闭源小样本：GPT-4o、Gemini 1.5 Flash。只作为可选 API 测试，不是当前主实验。
- 时序专家 ActionFormer。代码预留 `model/ActionFormer/`（发布代码、checkpoint、I3D 特征），该目录目前不存在。
- 对照方法 TCD、DINO-HEAL、CAT-V。开题把它们列为轻量方法对照，不是另一个生成骨干。对照实验尚未实现。

视频描述分支（工作二）还未开工，因此没有描述侧的生成模型或事实性评判模型。

## 数据集

`dataset/` 与 `model/` 在 `.gitignore` 中，只留在本地。下面的体积是 2026-12-04 扫描的磁盘占用，压缩包仍在目录内，所以大于解压后的净数据。

### 已经下载

| 数据集 | 本地目录 | 磁盘占用 | 本地内容 |
|--------|----------|----------|----------|
| VideoHallucer | `dataset/VideoHallucer` | 13.4 GB | `object_relation`、`temporal`、`semantic_detail`、`interaction`、`fact_detect`、`external_factual`、`external_nonfactual` |
| VidHalluc | `dataset/VidHalluc` | 46.5 GB | ACH / STH / TSH 视频包，以及 `ach_binaryqa.json`、`ach_mcq.json`、`sth.json`、`tsh.json` |
| EventHallusion | `dataset/EventHallusion` | 7.2 GB | `entire`、`misleading`、`mix` 问题文件，以及 `entire` / `misleading` / `interleave` 视频 |
| NExT-QA | `dataset/NExT-QA` | 12.5 GB | MC test parquet 与视频 |
| MSVD-QA | `dataset/MSVD-QA` | 10.4 GB | test 标注与视频 |

开题把工作二的描述基准定为 ARGUS，并提到 FactVC、NOAH。这三个都还没有下载。引言中的 Video-MME、MVBench 也没有下载，实验方案没有把它们列为必测集。

### 已经测试

证据流水线（前缀、对比解码、二者合用）只测试了 VideoHallucer `object_relation`。下表其余行都是同一 Qwen2.5-VL-3B、32 帧、`max_pixels=307200` 的无证据 baseline。

| 数据 | 范围 | 主要结果 | 结果文件 |
|------|------|----------|----------|
| VideoHallucer `object_relation` | 200 对 | baseline 成对正确 121/200（60.5%） | `result/video_hallucer/object_relation/data_qwen2.5_3B_f32_p307200_20261022_144104.txt` |
| VideoHallucer `temporal` | 176 对 | 成对正确 97/176（55.1%） | `result/video_hallucer/temporal/data_qwen2.5_3B_f32_p307200_20261021_155700.txt` |
| VideoHallucer `semantic_detail` | 200 对 | 成对正确 136/200（68.0%） | `result/video_hallucer/semantic_detail/data_qwen2.5_3B_f32_p307200_20261023_124721.txt` |
| VidHalluc temporal | 600 条 | 顺序正确 492/600（82.0%） | `result/VidHalluc/temporal/data_qwen2.5_3B_f32_p307200_20261026_221357.txt` |
| VidHalluc action binary QA | 4275 题 | 两段都对 3373/4275（78.9%） | `result/VidHalluc/action_binaryqa/data_qwen2.5_3B_f32_p307200_20261102_082922.txt` |
| VidHalluc scene change | 445 条 | yes/no 260/445（58.4%）；综合分 0.3576 | `result/VidHalluc/scene_change/data_qwen2.5_3B_f32_p307200_20261102_174203.txt` |
| VidHalluc action 四选 | 4276 题 | 3547/4276（83.0%） | `result/VidHalluc/action_4/data_qwen2.5_3B_f32_p307200_20261106_041707.txt` |
| EventHallusion entire | 114 题 | 60/114（52.6%） | `result/EventHallusion/Entire/data_qwen2.5_3B_f32_p307200_20261110_190253.txt` |
| EventHallusion misleading | 102 题 | 82/102（80.4%） | `result/EventHallusion/Misleading/data_qwen2.5_3B_f32_p307200_20261110_203950.txt` |
| EventHallusion mix | 193 题 | 116/193（60.1%） | `result/EventHallusion/Mix/data_qwen2.5_3B_f32_p307200_20261110_234426.txt` |
| NExT-QA MC test | 8564 题 | 6593/8564（77.0%） | `result/NExT-QA/MC/data_qwen2.5_3B_f32_p307200_20261121_081503.txt` |
| MSVD-QA test | 13157 题 | 首词精确匹配 3192/13157（24.3%） | `result/MSVD-QA/test/data_qwen2.5_3B_f32_p307200_20261113_223558.txt` |
| MSVD-QA 语义评判 | 从 test 抽 1000 题，seed 42 | DeepSeek 语义准确率 44.2% | `result/MSVD-QA/test/semantic_deepseek/metrics_n1000_seed42.txt` |

`object_relation` 上的证据方法见下一节。VidHalluc 现有四个任务文件都有 baseline。EventHallusion 现有三份问题文件都有 baseline。

### 还未测试

已下载、但没有 baseline、也没有证据流水线结果：

- VideoHallucer `interaction`
- VideoHallucer `fact_detect`
- VideoHallucer `external_factual`
- VideoHallucer `external_nonfactual`

已有 baseline、但证据前缀和对比解码都还没跑：

- VideoHallucer `temporal`、`semantic_detail`
- VidHalluc 全部四个任务
- EventHallusion 全部三个划分
- NExT-QA MC
- MSVD-QA test

尚未下载，因此也无法测试：ARGUS、FactVC、NOAH，以及 Video-MME、MVBench。

## 实验构建和测试情况

证据流水线的调用顺序是：问题词表 → YOLO-World 检测 → IoU 跟踪 → X-CLIP 动作（仅交互动词）→ 几何关系 → 去噪与选题 → 自然语言前缀和/或对比解码 → 同一个 Qwen2.5-VL-3B。题型入口是 `spatial > action > object > other`。时序题目前归入 `other`，对比解码会跳过。

活动方案是 `s2_asymm`：空间题在专家判定 CONFLICT 时按谓词轴翻转反事实视频，SUPPORT 时跳过对比解码；物体题遮住存在性实体；动作题反转动作时间窗；没有专家框时用轻模糊或整段反转，不再直接退回原始 VLM。全量参数是 α=1.0、β=0.1、seed=20261126、动作后端 `xclip`。

消融有四档：`baseline`（只给视频和问题）、`prefix`（只加自然语言证据）、`cd`（只做对比解码）、`prefix_cd`（两者都用）。只要打开前缀或对比解码，就必须先跑专家。

`object_relation` 全量 200 对：

| 方法 | 成对正确 | basic | hall | 题级 |
|------|----------|-------|------|------|
| baseline | 121/200（60.5%） | 77.5% | 80.0% | 78.75% |
| 仅自然语言前缀 | 134/200（67.0%） | 74.5% | 87.5% | 81.0% |
| 仅对比解码 | 119/200（59.5%） | 82.0% | 75.0% | 78.5% |
| 前缀 + 对比解码 | 138/200（69.0%） | 81.5% | 84.0% | 82.75% |

前缀列是 2026-12-01 的空间几何版，不是和对比解码同一次新跑的。来源：`result/video_hallucer/object_relation/ablation_compare_s2a_full_s20261126.md`。

这组结果的读法：单独对比解码没有压住幻觉，hall 从 80.0% 降到 75.0%，basic 从 77.5% 升到 82.0%。单独前缀相反，hall 升到 87.5%，basic 降到 74.5%。两者合用的成对正确率是 69.0%：前缀负责把幻觉支推向 no，对比解码把被前缀误伤的 yes 拉回来。相对仅前缀，成对正确率只高 2.0 个百分点。

更早的前缀迭代也留了结果，都只在 `object_relation` 上：

- 建议分 + X-CLIP：成对正确 64.5%。`result/video_hallucer/object_relation/evidence_prefix_full_xclip_a05_s20261126/`
- 空间几何增强：成对正确 67.0%，即上表的前缀列。`result/video_hallucer/object_relation/evidence_prefix_full_spatial_geo_s20261201/`

2026-11-25 曾在 seed=42 的 100 对子集上测过更早的硬策略包，成对正确率低于当时的 baseline。该路线已放弃，现行数字以上表 seed=20261126 的 200 对为准。记录在 `learning_log/2026-11-25.md`。

尚未完成的部分：

- 证据方法向其他基准和其他 VideoHallucer 划分迁移。
- 按题型拆开全量 hall 下降，以及前缀+对比解码相对仅前缀多出的 2.0 个百分点是否集中在空间题。
- ActionFormer 接入、描述任务、跨骨干复现，以及与 TCD、DINO-HEAL、CAT-V 的对照。

## 本地运行时不入库的内容

`.gitignore` 排除 `dataset/`、`model/`、`Reference/`、`API_KEY/`、`__pycache__/`、`*.pyc`，以及三份大于 100MB 的 `ViT-B-32.pt`。两份 `yolov8s-worldv2.pt`（各约 24.7MB）在仓库内。换机器复现前，需要自行放回数据集、Qwen2.5-VL-3B、X-CLIP 和 DeepSeek 密钥。
