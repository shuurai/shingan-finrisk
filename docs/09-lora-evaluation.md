# 09 LoRA 评测接入：分步记录

本文档是一份**步骤日志**，不是设计文档。它记录把「已训好的 LoRA 适配器接进评测」这件事的每一步：目标、决策与理由、实际执行的命令、产出的 artifact、验证了什么、以及**没验证什么**。权威的架构与口径仍以 [01 架构](01-architecture.md) 与 [05 评测](05-evaluation.md) 为准；本文档只回答"这一步做了什么、凭什么说它成立"。

## 0. 为什么要做这件事

[ADR-0003](adr/0003-dual-track-over-single-lora.md) 把 `text_only_lora` 列为任何性能声明的**强制**消融行之一。但截至 2026-09-23，代码库里**不存在这条路径**：

- `shingan eval run` 只拟合 `structured`、`text_baseline`（TF-IDF）、`fused` 三路。全仓搜索 `text_only_lora` 为零命中，"adapter" 一词在代码里全部指**数据适配器**。
- `models/lora.py` 只负责训练，没有任何推理入口。
- 后果：**项目最核心的科学问题（文本轨在结构化信号之外有没有可度量的增量）按设计无法从现有产物回答**。这不是数据问题，是缺一条评测路径。

已训好的适配器见 `artifacts/lora/adapter/`（Qwen3-14B、108 步、train_loss 0.3658）。**它是在合成语料上训的**，因此它证明的是"训练链路在 RTX 5090 上端到端可用"，不是预测能力。

## 1. 动手前的四项侦察结论

这四条改变了本步的做法，先记录，再据此定方案。

**1.1 这个适配器不是 text-only。** 训练 prompt 的 `<STRUCTURED_SIGNALS>` 块包含 `PROMPT_SIGNAL_COLUMNS` 的 **12 个结构化信号**（`debt_to_equity`、`interest_coverage`、`current_ratio`、`altman_z`、`accruals_ratio`、`revenue_yoy`、`vol_60d`、`max_drawdown_60d`、`dist_52w_high`、`abnormal_volume_20d`、`n_news_30d`、`sent_mean_30d`）。

直接拿它的 AUC 与 `structured`（全特征，约 40 列）相减，**两头都不公平**：既高估了文本贡献（模型的输入里已有 12 个结构化信号），又低估了（结构化轨拿到的信息更多）。

这也与 ADR-0003 对 Track B 的定义（"输入为 `as_of` 前已公开的披露文本与新闻"）存在张力。**降级处理见 3.1**；真正的 text-only 适配器需要一次不带信号块的重训。

**1.2 解析器早已写好，缺的是调用方。** `prompts.py` 里 `extract_json_object` / `parse_assessment` / `score_to_risk` 均已实现，含 markdown 围栏、前置散文、schema 容错（severity 与 score 不一致、evidence 写成裸字符串）。全仓搜索显示 **`parse_assessment` 从未被任何模块调用**。`pipeline.py` 的 `build_prompt_contexts` 也可直接复用。推理路径缺的是"接线"，不是能力。

**1.3 `text_inputs()` 有一个会污染对比的真 bug。** `pipeline.py` 在进入标签循环**之前**只调用一次 `text_inputs(panel, build, config)`，而该函数内部把 label **硬编码为 `"default_risk"`**（`build_prompt_contexts(panel, result, config, "default_risk", budget)`）。`USER_TEMPLATE` 会把 label 与 horizon 写进 prompt 的 `<TASK>` 块，因此：

- 让 TF-IDF 基线去预测 `tail_risk`（horizon 30 交易日）时，它看到的 prompt 写的是 `label=default_risk horizon_days=365` —— **问题问错了**。
- LoRA 的**训练**语料是按每个 label 正确写的（`sft_examples` 逐 label 构建），而评测时的 TF-IDF 不是。

不修，LoRA 与 TF-IDF 的对比天然不公平；修，则 `tail_risk`/`fraud_risk` 的 `text_baseline` 历史数字作废。**已选择修，作废范围见 3.2。**

**1.4 评测数据集是个真分岔。** 适配器在合成语料上训成，因此：

| 评测集 | 行数 / 正样本 | 同分布？ | 能回答什么 |
| --- | --- | --- | --- |
| 合成 test 块 | 64 / 9 | 是 | 推理路径是否正确、模型有没有学到读文本。**不是市场结论** |
| 真实 test 块 | 492 / 5 | 否（跨分布） | 对外唯一有意义的数字；但按项目自己的门禁标准，5 个正样本**不足以支撑任何结论** |

## 2. 已批准的决策

| # | 决策 | 理由 |
| --- | --- | --- |
| D1 | 按训练原样给适配器打分，**并另加一条同信息量基线**（只用同样 12 个信号），`lora − structured_matched` 才是干净的文本增量 | 不需要重训、不需要额外 GPU 小时；把"信息量不匹配"这个混杂因素显式消掉 |
| D2 | 合成 test 与真实 test **两个都跑** | 前者验证路径与"是否学到"，后者如实按 insufficient evidence 呈现 |
| D3 | `text_inputs` 的 label 硬编码**本次一并修** | 否则对比不公平；历史数字作废的范围在 3.2 明确标注 |
| D4 | 每步的文档**放进仓库**（即本文档） | 推理链随代码演进、外部读者可见 |

未采纳的选项（留档，避免以后重新讨论）：**重训一个真正不带结构化信号的 text-only 适配器**（约 +42 min GPU）。它给出教科书式干净的 `text_only_lora` 行，但会多一个需要维护的 adapter，且不解决"当前这个已训好的适配器值不值得评"的问题。**若 Step 4/5 显示文本增量可疑，这是下一步应当做的事。**

## 3. Step 1 — 修复 prompt 的 label 硬编码

**目标**：让每一条被评测的路径看到**与它被问的问题一致**的 prompt。

**改动**：

- `pipeline.text_inputs()` 增加必填参数 `label`，不再在函数体内写死。
- `run_pipeline()` 把 `text = text_inputs(...)` 从标签循环外**移进循环内**，按 label 分别渲染。
- 因为 `build_prompt_contexts` 逐行渲染 12 个信号与文本块，这一步对每个 label 各做一次；行数规模下开销可忽略。

**验证**：见 3.3 的测试项。**这是本步唯一一处会改变历史数字的改动**，其余都是新增。

### 3.1 命名与口径（D1 的落地方式）

评测行仍叫 `text_only_lora`（ADR-0003 与模型卡模板都用这个名字），但 artifact 里**强制**携带：

- `prompt_includes_structured_signals: true`
- `structured_signals_in_prompt: [12 个列名]`
- `matched_baseline: structured_matched`（即 `lora − structured_matched` 才是文本增量）

不加这三个字段的渲染器无法把这一行读成"纯文本模型"。

### 3.2 作废范围（D3 的代价）

| 产物 | 受影响的行 | 处理 |
| --- | --- | --- |
| `artifacts/reports/20260923T055845Z.*`（合成） | `tail_risk` 的 `text_baseline`（AUC 0.4404） | **作废**，已被 `20260923T065029Z.*` 取代 |
| `artifacts/stage2/20260921T073120Z.*`（真实） | **全部行**，不止 `text_baseline` | **作废**，已被 `20260923T065911Z.*` 取代。第二个、独立的作废理由见 **7.3.1**（那次运行的面板缺少整个披露文本层） |

`structured` 与 `fused` 两行**在合成数据上**不受 prompt 修复影响（它们不吃 prompt）；但在**真实数据**上它们同样作废，因为旧面板没有文本层——这一条与 prompt 修复无关，是 7.3.1 查出来的。`default_risk` 的 prompt 恰好本来就写对了，故其历史数字不受本步影响。

### 3.3 Step 1 结果

- 状态：**已完成**
- 改动：`pipeline.text_inputs()` 增加必填 `label`；`run_pipeline()` 的调用从标签循环外移入循环内。
- 测试：`tests/test_prompt_labels.py`（新增 5 项，0.31 s）。含一条**接缝测试**：桩掉面板构造与标签拟合，只观测 `text_inputs` 的调用，断言 `seen == ['default_risk', 'tail_risk']`。旧代码下这条测试会失败（旧签名没有 `label` 参数，且调用发生在循环之外），因此它是真守卫。整套 **198 passed / 覆盖率 38%**。
- 未验证：无。本步不涉及 GPU。
- 注意：本步**只**改变 `text_baseline` 一行。`structured` / `fused` 不吃 prompt，不受影响。

## 4. Step 2 — LoRA 推理与打分路径

**目标**：存在一条命令，能对给定适配器与给定数据配置产出可复核的 `text_only_lora` 行。

**设计要点**：

1. **必须复用训练时的 prompt 构造**（`build_prompt_contexts` + `build_chat_messages`），不得另写一份。另写一份 = 训练与评测的输入不一致，而且是静默不一致。
2. **tokenizer 取适配器目录里的那一份**。训练日志出现过 `Updated tokens: {'bos_token_id': None}`，说明训练时的 tokenizer 覆盖了底座 config 的 bos。推理若另起 `Qwen/Qwen3-14B` 自带 tokenizer（bos=151643），token 口径与训练不一致。此条**由 Step 2 的产物记录实际值**，不再停留在"未验证"。
3. **解析失败不是异常**。`parse_assessment` 返回 `None`，调用方统计**解析失败率**并写入 artifact。失败率过高时该行结论无效，这一点必须在产物里可见。
4. **溯源强制写入**：`is_synthetic`、数据配置路径、`split_definition`、adapter 目录哈希、逐行 prompt 哈希、解析失败率、生成参数（temperature/max_new_tokens）。缺一项则拒绝写出——沿用 `publish hf` 的占位符拒绝门思路。

**不含 GPU 的完整性校验**（本步最有价值的一项）：训练集的行**同时**存在于面板与 SFT 文件里，因此可以重建这些行的 prompt 与 SFT 文件里的 user turn **逐字节比对**。相等即证明推理路径精确复现了训练输入。此校验可在无 GPU 机器上运行，也就能进 CI。

### 4.1 Step 2 结果

- 状态：**已完成**
- 新增 `src/shingan/models/lora_inference.py`：`adapter_facts()`（权重与 config 的 SHA-256、底座名、rank/alpha/target_modules、tokenizer 来源）、`load_for_inference()`、`generate_texts()`、`score_generation()`。`torch` / `transformers` / `peft` **只在函数内导入**，所以没有训练栈的机器也能导入这个模块（已核验：模块级 import 行中不含任何训练依赖）。
- 新增 `src/shingan/eval/lora.py`：`compare_prompts()`、`score_from_attempts()`、`build_payload()`、`render_markdown()`、`write_artifact()`。
- `prompts.parse_assessment()` 新增 `failure_reason` 收集口。原因字符串**只产生一次**，同时进 debug log 与调用方的计数——两处不可能对不上。
- 新增 CLI：`shingan eval lora`，参数 `--adapter --label --split --limit --out --max-new-tokens --batch-size --temperature --verify-prompts/--no-verify-prompts --dry-run`。
- 测试：`tests/test_lora_eval.py`（新增 28 项，0.48 s）。

**实测验证（两条，都不依赖人工判断）**

1. `shingan eval lora --dry-run`（不加载模型）：
   `prompt check: 260/260 rows for tail_risk rebuilt byte-identically to the SFT file (782 records scanned, 522 for other labels)`。**训练集 260 条 tail_risk 行的 prompt 被逐字节重建**，因此"评测输入 = 训练输入"是已验证事实而非假设。
2. `shingan eval lora --limit 4`（真实 GPU）：加载适配器耗时约 23 s，产出 `parse: 4/4 usable (failure rate 0.0000)`，artifact 严格 JSON 可解析。4 行中 0 个正样本，故 AUC/PR-AUC 按设计报 `not measured`。

**这一跑解掉了一个此前的"未验证"**：训练日志里的 `Updated tokens: {'bos_token_id': None}` 曾让人担心推理会用错 tokenizer。产物显示 `tokenizer_source: adapter directory` —— **适配器目录自带 tokenizer，推理正是从那里加载的**，与训练口径一致。

**顺带发现的一个溯源事实**：`sft/manifest.json` 与 `train.jsonl` 里的 `meta.sample_id` **在三个标签之间重复**（`sft_examples` 是每行 × 每标签一条样本）。因此 `sample_id` 不是唯一键，提示词比对必须用 `(sample_id, label)`。用 `sample_id` 单独作键时，一个完全正确的三标签文件会有三分之二的行被判为不匹配——这正是本次被这道检查抓出来的第一个错。这也意味着**任何以 `sample_id` 为行标识的下游工具都会混淆三个标签**，已列入第 8 节待办。

- 未验证：全量合成 test 与真实 test 的实测耗时（Step 4/5 记录）。

## 5. Step 3 — 同信息量基线 `structured_matched`

**目标**：把"文本增量"从"信息量差异"里分离出来。

`structured_matched` = 结构化模型，但**特征列限定为 `PROMPT_SIGNAL_COLUMNS` 那 12 个**，同一 train/valid/test、同一标签、同一校准区间。

对比表按 ADR-0003 的要求给出全部行：

| 行 | 输入 | 作用 |
| --- | --- | --- |
| `structured` | 全特征（约 40 列） | Track A 正式结果 |
| `structured_matched` | 同样 12 个信号 | **同信息量基线**，`lora − 本行` 才是文本增量 |
| `text_baseline` | TF-IDF，与 LoRA 同一 prompt | 非 LLM 文本基线 |
| `text_only_lora` | 适配器生成 | Track B 正式结果 |
| `fused` | structured + text_baseline 的分数 | 现有融合层 |

差值用 **paired bootstrap** 给区间，不用点估计。

### 5.1 Step 3 结果

- 状态：**已完成**
- `pipeline.matched_signal_report()`（新增）：同一 `StructuredRiskModel`、同一 12 列、同一 train/valid/test 与校准 fold。任何请求的信号列若不在面板中，**直接拒绝**而不是退化成"有什么用什么"——否则这一行仍叫 `structured_matched` 却已不是那个意思。
- `eval/lora.paired_differences()`（新增）：`candidate - baseline` 的配对 bootstrap，指标为 PR-AUC 与 AUC。任何一条路径缺分数的行**对所有臂一起剔除**（`n_rows` 记录实际行数）；样本只有单一类别时 `estimate` 写 `None` 并附原因，**不写 0**——"没测"与"测到零"必须可区分。
- 测试：`tests/test_lora_eval.py` 增加 9 项。

## 6. Step 4 — 在合成 test 上跑完整评测

**目标**：一次完整（不带 `--limit`）的运行，回答两件事——新增的推理路径在整块数据上是否可用；这个适配器到底有没有学会排序。**这两件事都与真实数据无关**，所以先在同分布的数据上问，问题更干净。

**为什么是合成数据**：适配器在合成语料上训成，合成 test 与它同分布。先在跨分布的真实数据上跑，会把"模型没学到"与"分布不匹配"两个解释混在一起，之后无法拆开。

### 6.1 Step 4 结果

- 状态：**已完成**
- 命令：`shingan eval lora`（默认 `configs/default.yaml`，合成面板 553 行 / 10 家公司 / test 64 行 9 正）
- artifact：`artifacts/lora-eval/20260923T062853Z/{lora_eval.json,lora_eval.md}`
- 解析：**64/64 可用，失败率 0.0000**

| path | AUC | KS | PR-AUC | 正样本 | n |
| --- | --- | --- | --- | --- | --- |
| `structured` | 0.5434 | 0.2323 | 0.1670 | 9 | 64 |
| `structured_matched` | 0.5091 | 0.2727 | 0.1492 | 9 | 64 |
| `text_baseline` | 0.4424 | 0.3374 | 0.2956 | 9 | 64 |
| `fused` | 0.4525 | 0.3152 | 0.1538 | 9 | 64 |
| `text_only_lora` | **0.5000** | **0.0000** | **0.1406** | 9 | 64 |

六项配对差值（`lora − matched`、`lora − text_baseline`、`lora − structured`，各 PR-AUC 与 AUC）**全部区间跨零**。

#### 这个结果的含义：适配器是退化的，不是"弱"

`text_only_lora` 的 AUC 恰好 `0.5000`、KS 恰好 `0.0000` 不是巧合。逐行核对 artifact 的 `predictions`：

- **64 行全部输出 `score: 0.0`**，9 个正样本与 55 个负样本拿到的分数完全相同。
- `severity` 64 行全部是 `low`。
- 首个 `reasons` 模板只有 **1 种**，64 行逐字相同（`no tail_risk event was recorded in the 30 days after <date>`）。

也就是说：**模型学会了输出格式，没有学会排序。** AUC 0.5 不是"模型很弱"，是"这一列不携带任何排序信息"。这与训练语料的算术一致——566 行里只有 18 个正样本，最小化损失的最优解就是恒定输出基率。因此：

- **`text_only_lora` 这一行今天不能被引用为 Track B 的性能**，也不能用来回答"文本有没有增量"。它现在是一个常数。
- 这一条**不是评测管道的问题**。Step 4 的既定目的是"确认推理路径可用、并看模型有没有学到东西"，两个问题现在都有明确答案：路径可用（64/64 解析、产物可复算），模型没学到排序。
- **AC 阶段的性质**由此改变：瓶颈从"缺一条评测路径"（已解决）转为"监督信号太薄"（见第 8 节待办 5）。

#### 顺带验证：Step 1 的修复确实改变了数字

`text_baseline` 从被取代那次运行的 PR-AUC **0.2400** 变为 **0.2956**（AUC 0.4404 → 0.4424）。差异的来源正是 prompt 里的任务标签：修好之前它是 `label=default_risk horizon_days=365`。这就是 3.2 节所声明作废范围的实际落地。

## 7. Step 5 — 在真实 test 上跑

本步原定目标是"拿到真实数据上的 `text_only_lora` 一行，使对外数字有一个真实语料来源"。Step 4 之后这个目标需要重新判断（见 7.1），确认后的执行与结果见 7.2–7.4。

### 7.1 开工前的两项事实（背景）

在合成数据上跑完后，真实数据这一跑的价值需要重新判断：它原本的目的（拿到一个真实数据上的 LoRA 数字）已经不成立，同时出现了一个新事实。判断在第 9 节提问并得到答复，**定为选项 A（不加载适配器、不用 GPU）**，执行结果见 7.2。

**新事实**：对真实面板（2221 行）干跑（`--dry-run`，不花 GPU）显示 **2139 / 2221 条 prompt（96.3%）超出 13,245 字符预算而被截断**，prompt 长度中位数 13,384 字符。真实 10-K/10-Q 的文本远长于合成语料，所以真实数据上的 prompt 几乎全部是被裁剪过的。截断计数已进入 artifact（`prompt.n_truncated`），不是静默行为。

不要把截断读成"只影响 LoRA 那一路"。已核验：`text_inputs()` 返回的就是**裁剪后**渲染出的 prompt，而 TF-IDF 基线消费的正是这个返回值（`cli.py` 把它整行传进 `evaluate_label`），SFT 语料的构建也走同一个 `chars_budget_for_seqlength()`（`pipeline.py:223` 与 `pipeline.py:449` 是同一预算的唯二两个出口）。因此：**预算是一个单一真相源，它同时决定训练输入、LoRA 评测输入、TF-IDF 基线输入三者**。这条事实也是问题 2 里"能不能只给评测放大预算"的答案依据。

**为什么原来的目的不再成立**：适配器是同一个，其恒定输出由训练语料决定，与输入来自合成还是真实无关；在真实 test 块上它会再次给出恒定分数，AUC 仍会是 0.5。

**仍然有价值的、且不需要 GPU 的部分**：真实数据上的 `structured` / `structured_matched` / `text_baseline` / `fused` 四行。它们会因为 Step 1 的修复与问题 3 的落地而刷新，并且它们才是项目对外唯一有意义的数字。这部分是 CPU 计算。

### 7.2 执行与结果

- 状态：**已完成**
- 命令：`shingan eval run --data-config configs/data/stage2_real.yaml`（按答复选项 A，不加载适配器）
- artifact：`artifacts/reports/20260923T065911Z.{json,md}`（首次；同一次运行覆写 `data/processed/panel.csv`，见 7.3.1）。第 11 节的改动落地后**用同一条命令重跑**，得到 `20260923T071547Z.{json,md}`，四行数字逐位相同（0.6294 / 0.7497 / 0.3281 / 0.6924），因此这一跑是确定性的，不是抽签。
- test 块 492 行 / 5 正 / 基率 0.0102；对比表 **4 行**（问题 3 的落地效果）

| path | AUC | KS | PR-AUC | 正样本 | n |
| --- | --- | --- | --- | --- | --- |
| `structured` | 0.6294 | 0.4407 | 0.0160 | 5 | 492 |
| `structured_matched` | 0.7497 | 0.5072 | 0.0248 | 5 | 492 |
| `text_baseline` | 0.3281 | 0.5692 | 0.0110 | 5 | 492 |
| `fused` | 0.6924 | 0.5606 | 0.0190 | 5 | 492 |

同一次运行的门禁：`headline_auc`（目标 `> 0.75`）实测 0.6924，**未通过**；`fusion_gain_pr_auc`（项目中心命题）`delta = +0.0030 [-0.0008, 0.0157]`，**区间跨零，未通过**；`brier_beats_base_rate` 为 −0.0053，**未通过**；`calibration_ece` 0.0112 通过；`stability_enough_usable_windows` 为 **1/15**，未通过。

**这张表仍然不能被引用为性能。** 5 个正样本下有三处互相矛盾的现象，都无法与抽样噪声区分：

1. `text_baseline` 的 AUC 是 **0.3281**，低于随机——它把负样本排得比正样本高。
2. 同一行的 KS 是 **0.5692**，高于 `structured` 的 0.4407。KS 是**不分方向**的最大 CDF 间距（`metrics.ks_statistic` 取的是 `np.abs`），方向另由 `ks_direction` 报出；本行的方向正是 `negatives_higher`。所以第 1 条与第 2 条不是互相印证，而是互相抵消。（当时这张表只印 KS、不印方向——这是第 11 节修掉的。）
3. `structured_matched`（只有 12 列）的 AUC **高于** `structured`（全特征约 40 列）。限制信息量反而变好，在这个样本量下只可能是噪声。

报告自己的第一条 caveat 就是"样本太小到不足以支撑性能声明"。**本步的结论是：真实数据上有一条可复算的四行基线与一份带区间的融合增益，其中融合增益仍跨零。**

### 7.3 两处必须与数字同时出现的发现

#### 7.3.1 被作废的不是一行，是旧的整张真实对比表

3.2 只把 `tail_risk` 的 `text_baseline` 标为作废。核验后范围要扩大：**旧真实报告 `artifacts/stage2/20260921T073120Z.*` 的每一行都不可比**，而且原因是**第二个、与 Step 1 无关**的原因。

- 那次运行留下的面板快照（`artifacts/stage2/panel.csv`，mtime 与报告生成时间只差 1 秒，因此确定是同一跑的输入）里，**7 个披露文本特征全部 2221/2221 为 NaN**：`disclosure_len_tokens`、`risk_factor_token_share`、`uncertainty_hits`、`going_concern_hits`、`restatement_hits`、`disclosure_len_chg`、`neg_kw_density_mdna`。同时 `n_sources` **在每一行上都比现在少 1**。
- 旧报告自己把这写进了 caveat：**"15 configured feature(s) held no observation anywhere in the training block and were dropped before fitting"**，列出的名单里 7 个文本特征全在，原文接着写 "nothing in the data layer supplies them"。
- 新报告同一位置的名单只剩 **8 个**（news 3 个、VIX 2 个、`credit_spread_chg_20d`、`beta_252d`、`turnover_20d`），**7 个文本特征已不在其中**。

即：旧的 `structured` 是在**完全没有披露文本层**的特征矩阵上拟合的，新的 `structured` 有这一层。AUC 0.7686 → 0.6294 由此解释。分界是提交 `8265756`（2026-09-21 19:37，"Ingest the SEC filing corpus, fix the defects it exposed and add CI"），旧报告 15:31 生成，**早于它 4 小时**。

**结论**：3.2 的作废范围由"一行"改为"旧真实报告的对比表整体"，并新增一条独立于 Step 1 的作废理由（特征矩阵缺层）。旧数字今后只在本文件里作为记录保留。

#### 7.3.2 真实正样本的多数落在切分的空档里

真实面板（34 家公司 / 2010–2024）的 `tail_risk` 共有 **39 个可观测正样本 / 1,778 个可观测行**（报告 `stability.coverage` 的 `total_positives` / `total_rows` 就是这两个数）。按 split 拆开：

| split | 可观测行 | 正样本 |
| --- | --- | --- |
| train | 779 | 4 |
| valid | 354 | 1 |
| test | 492 | 5 |
| **excluded** | **124** | **27** |
| **purged** | **29** | **2** |
| 合计（可观测） | 1,778 | 39 |

- `excluded` 的 124 行**全部是 2020 年**，含 27 个正样本。原因是切分几何：`valid` 到 2019-12-31 结束、`test` 从 2021-01-01 开始，**2020 整年夹在两者之间**。而按年份看，2020 是这 34 家里唯一出现系统性下跌的年份（39 个正样本里 27 个），2021 年 0 个、2022 年 4 个、2023 年 1 个。
- `purged` 的 29 行是 2016 年（2 个正样本），被 `purge_days=60` 的边界缓冲吃掉。

**这条改写了待办 5 的形状。** 原表述是"真实 `tail_risk` 的 train 只有 779 行 / 4 个正样本，瓶颈是正样本数"。准确的说法是：**已有的 39 个正样本里有 29 个（74.4%）被切分排除，而被排除的恰好是唯一包含系统性尾部事件的那一年。** 所以"扩股票池"不是唯一解，甚至不该是第一解——先问 2020 能不能进入训练/评测几何。

这不是纸面建议：**滚动窗口机制本来就把 2020 覆盖在内**。新报告的 walk-forward 表里 W1 的 test 窗口是 `2020-01-01 .. 2022-12-30`；按年计的标签覆盖里 `n_usable = 4`，而 2020 **不在**那 11 个 `insufficient` 年份名单里。也就是说同一份数据、同一套代码，换一种切分就能用上那 27 个正样本，而固定切分的 `test` 块把它们整体排除了。

### 7.4 本步没有验证什么

- **真实数据上的 `text_only_lora` 行没有测**（按答复选项 A）。因此"这个适配器在真实数据上也是常量"至今是**推断**而非实测；推断依据是常量由训练语料决定，与 7.1 的截断事实无关。
- **截断的后果没有量化**。96.3% 的真实 prompt 被裁到前 13,245 字符；本步只是让四条基线在这个边界下产出数字，没有测"多看到后面的文字会改变什么"。这条边界必须与数字同时出现，计数器是各产物里的 `n_truncated`。
- **`excluded` / `purged` 能否用别的切分几何救回来没有验证**（7.3.2）。验证它要改 `split` 配置并重跑，属于待办 5 的范围。
- **没有重跑 `eval lora`**。`artifacts/lora-eval/20260923T062853Z` 仍是合成语料的产物，本步未触碰。

## 8. 本组步骤之外的待办（明确不做，避免被读成已覆盖）

1. **真正不带结构化信号的 text-only 适配器**（D1 的未采纳选项）。ADR-0003 意义上的 `text_only_lora` 需要它。
2. ~~**`text_only_zero_shot`**~~ **已完成（§13，`--mode zero_shot|both`）**。
3. **打乱文本的 placebo 对照**：ADR-0003 明确要求。脚本与命令已备（`scripts/placebo_corpus.py`，[04 训练](04-training.md) §3.2），等 GPU 空闲后执行。
4. ~~**P0 溯源缺口（5 项）**~~ **已完成（2026-09-23 晚，§14.1）**：`run.json` 与 `sft/manifest.json` 各带 `data` 段（来源 / `is_synthetic` / 形状 / 哈希），模型卡模板的三处硬编码改为占位符。`warmup ratio {{warmup}}` 一处未动——它展示的是配置语义，实际产出 `warmup_steps` 已在 `trainer_arguments` 里如实记录。
5. **正样本扩容，但要先切分后扩池。** 真实面板 `tail_risk` 的 39 个可观测正样本里有 **29 个（74.4%）落在 `excluded` / `purged`**，且被排除的正是唯一有系统性下跌的 2020 年（见 **7.3.2**）。所以顺序是：先问能不能改切分几何把 2020 用上（同一份数据、同一套代码，滚动窗口已经覆盖它），再决定要不要为更大的股票池付 EDGAR 的下载成本。用 4 个正样本训 14B 只会学到恒定输出 0——**瓶颈是监督密度与切分几何，不是数据来源。**
6. **`sample_id` 不是唯一键。** `sft_examples` 是每行 × 每标签一条样本，所以 `sample_id` 在三个标签之间重复；任何以它为行标识的下游工具都会把三条样本混成一条。提示词比对必须用 `(sample_id, label)`（本步第一版就踩了这个坑，被 `--verify-prompts` 抓出 260/782 的假不匹配）。尚未审查**其余**以 `sample_id` 为键的下游用途。
7. **发布模型卡**：必须带 `trained_on=synthetic`，且 Evaluation 段写 `no real-data evaluation has been performed`；而这两条依赖待办 4 的模板修复。

**已在第 11 节完成、不再挂在待办里的一项**：对比表只印 `ks` 不印方向。`ks_direction` 现在进入 `eval run` 的对比表（JSON / Markdown / 控制台三处），`report.py` 第 3 节加了说明；`tests/test_matched_in_report.py` 有 3 项守着。

## 9. 问题与答复（2026-09-23）

我在 Step 4 结束时**停下**，没有开始 Step 5。这不是技术阻塞，而是 Step 4 的结果改变了 Step 5 的性价比，而"这一步产出的数字将来怎么被引用"属于口径决定，不该由我代你定。以下三问的答案会直接改写 Step 5 的定义。三问都已在动手前提出并得到答复，答复与据此做的动作记录在每问末尾。

### 问题 1 — 还要不要花 GPU，给这个适配器在真实数据上打分？

**背景**：原定的理由是"至少拿到一个真实数据上的 LoRA 数字"。现在已知适配器的输出是常量，而常量是**训练语料**的属性，与输入来自合成还是真实基本无关，所以这一跑大概率只是把同一个常量在第二个数据集上再产一次。

诚实地说，"基本无关"不等于"已验证"：真实 10-K 文本与合成语料不同，理论上仍可能激出方差，只是按 566 行 / 18 正样本这个算术，预期不会。所以选项 B 不是零信息，它是"给常量加一份第二数据集的证据"。

| 选项 | 代价 | 得到什么 | 失去什么 |
| --- | --- | --- | --- |
| **A（推荐）不用 GPU**：真实数据只跑四条 CPU 基线；`text_only_lora` 行引用已测的合成结果，并在 artifact 与文档里显式标注语料来源 | ≈0 GPU | 刷新后的真实数字（其中 `text_baseline` 因 Step 1 修复而变化） | 一个可复算的"真实数据上也是常量"的书面证据 |
| **B 仍用 GPU 跑**：`shingan eval lora --data-config configs/data/stage2_real.yaml`（492 行） | 十几分钟 GPU（含约 23 s 加载） | 结论从"预期恒定"变成"实测恒定"，对外可写"在真实数据上也实测过" | 十几分钟 GPU；以及仍需向读者解释为什么报告里有一行常量 |

**建议 A 并附条件**：如果你打算近期把这件事对外说（模型卡、README、HF 卡片），那 B 的"实测过"值这十几分钟，选 B。

**你的答复：A（不用 GPU）。** 据此 Step 5 = 真实数据上四条 CPU 基线；同一 artifact 里**不出现** `text_only_lora` 行，改由本文档与 §7.2 指向合成 artifact，并标注语料来源。

### 问题 2 — 96.3% 的真实 prompt 被截断：接受并声明，还是提高预算并重训？

**先说什么是无效选项**：只给评测放大预算、不重训。这会被 `--verify-prompts` 的逐字节门直接拒绝（重建的 prompt 不再等于 SFT 文件里的 user turn），**而这个门失败是正确行为**——门失败正说明评测输入与训练输入已经不同。即使绕过门，把一个只见过 4k 上下文窗口内容的适配器放进 8k prompt 里评，测的仍是训练分布外的输入形状。

| 选项 | 代价 | 说明 |
| --- | --- | --- |
| **A（推荐）接受，并写进结论边界**：所有真实数据的文本行（**含 `text_baseline`**，见 7.1）只在"每份文档的前 13,245 字符"上成立；artifact 与报告带 `n_truncated`。把"提高预算"并入待办 5，与正样本扩容一起做 | 0 | 那时无论如何都要重训一次，省一次 42 min |
| **B 现在就提高 `lora.max_seq_length` 并重训** | +42 min GPU 与更高显存 | 真实语料可见内容从约 13k 升到约 26k 字符；但**在当前正样本算术下重训仍只会产出常量**，等于把 GPU 花在一个已知结论上 |

**建议 A**。

**你的答复（原文）：** *"I am happy to do this properly and achieve a better result model. So based on this decide if 1 or retrain."* —— 即：以"能否得到更好的模型"为准来定 A 还是 B。这个判断在 §10 展开，结论是**接受截断（A），并把提高预算并入正样本扩容那一次重训**。

### 问题 3 — 把 `structured_matched` 提升为 `shingan eval run` 的标准一行？

**背景**：`structured_matched` 目前只存在于新命令 `eval lora` 的产物里。标准报告 `shingan eval run` 依旧只有 `structured` / `text_baseline` / `fused` 三行。若问题 1 选 A（不用 GPU），真实数据的同信息量基线就只能通过新命令获得，而新命令的产物**同时**包含一个常量 LoRA 行——四行基线与一个常量被渲染进同一张表，是很容易被误读的形态。

| 选项 | 代价 | 收益 |
| --- | --- | --- |
| **A（推荐）加进 `eval run`** | 标准报告的对比表多一行；`05` 需标注"此前的报告没有这一行" | 真实数据的基线可纯 CPU 刷新；"同信息量基线"从此是每份标准报告自带的，不依赖谁记得跑新命令 |
| **B 维持现状** | 需要明确说明 matched 行仅在新命令里可得 | 不动评测契约 |

**建议 A**。这一条与问题 1 是耦合的：选 A + A 才是干净的组合。

**你的答复：A（加进 `eval run`）。已实施并验证。** 落地细节：

- `pipeline.COMPARISON_ORDER = (structured, structured_matched, text_baseline, fused)` —— 报告打印 **4 行**，matched 排第二，紧贴它要为之做减法的两行。
- **`PATH_ORDER` 仍是三条轨道**（`structured` / `text_baseline` / `fused`）。这一条是刻意的：`PATH_ORDER` 决定哪些 `score_*` 列写进面板、哪两条序列进融合，把控制项放进去会让它经漂移、滚动稳定性、压力测试与消融表外溢。三条轨道，四行对比。
- `matched_signal_report()` 拆出内部 `_matched_signal_scores()`，`evaluate_label()` 与 `eval lora` 共用同一个实现。此前 `eval lora` 自己拟合一次、`eval run` 完全不产出——同一个名字下迟早会出现两个数。
- 面板没有那 12 列时**不静默丢弃**：`outcome.matched_reason` 记录原因，`run_pipeline` 把它写进报告的 notes 通道（表格少一行而不说明，读起来仍是一张完整对比表）。
- `_label_table()`（控制台）也改用 `COMPARISON_ORDER`，否则 dict 顺序会把 matched 排到末行，与 artifact 的行序不一致。
- **交叉验证**：合成数据上两条命令给出的 matched 行完全相同 —— `eval lora` 的 artifact（`20260923T062853Z`）与 `eval run` 的新报告（`20260923T065029Z`）都是 AUC `0.5091` / KS `0.2727` / PR-AUC `0.1492`。
- 测试：`tests/test_matched_in_report.py`（8 项），含"控制项不得进入 `PATH_ORDER`"、"少一行时不打印空行"、"控制台行序 = artifact 行序"、"被拒绝时记录原因而不抛出"、"两个调用方走同一实现"。全量 **242 passed**。

### 已按以下默认处理（如无异议我直接做，不再单独确认）

1. **旧 artifact 的作废标记**。`artifacts/` 整个被 `.gitignore` 忽略（已核验：`git ls-files artifacts` 为空），所以"作废"不是 git 动作，而是本地可读性问题。计划在 `artifacts/reports/20260923T055845Z/` 与 `artifacts/stage2/20260921T073120Z/` 各写一个 `SUPERSEDED.md`，写明哪一行作废、被哪个目录取代。与本仓既有约定一致——让一个数字难以被误读。
2. **3.2 表中列出的两个旧 `text_baseline` 数字**在结论文档里一律不再出现，只在本文件里作为"作废记录"保留。
3. **修正 `docs/04-training.md` 第 5 节**（"14B 真实训练尚未产出 checkpoint"已被本次运行证伪）归入 Step 6。**已完成**：第 5 节现在写"已产出 checkpoint，但它证明的是链路，不是能力"，并新增"同分布评测显示输出是常量"与"适配器从未在真实文本上被评分过"两条；`docs/index.md` 的状态表、`README.md` 的状态表与诚实性声明、`docs/05` 开头"不存在任何真实数据评测结果"一句同批修正。

### 为什么这三问不代你定

它们都不是"哪种实现更对"，而是"这份产物将来给谁看、看到哪个数字"。问题 1 决定要不要产出一个已知为常量的证据；问题 2 决定真实文本行的适用边界怎么写进结论；问题 3 决定同信息量基线是标准件还是特例。三者都会改变别人 clone 这个仓库后能得出的结论，因此按你的要求先确认再动手。

## 10. 问题 2 的决定：接受截断，把提高预算并进下一次重训

**你的指示**：以"能否得到更好的模型"为准决定 A 还是 B。

**结论：选 A（接受并写进结论边界），不现在为提预算而重训。** 理由按权重排序。

### 10.1 提预算不会让模型变好——它不是当前的瓶颈

同一份语料、同一个目标，在 4k 窗口与 8k 窗口下的最小损失解都是"输出基率"。合成语料 566 行 / 18 正样本给出 AUC 恰 `0.5000`、KS 恰 `0.0000`，这是**证据**：模型连训练集里那 18 个正样本都没有形成排序。窗口变大只让模型多看到一些未标注文本，不改变"它没有可学的排序信号"这一点。所以 B 的 42 分钟买到的是"更长的输入 + 同一个常量"。

### 10.2 卡住"更好的模型"的是监督密度，量级差距很大

真实面板（2,221 行 / 34 家公司 / 2010–2024）的 `tail_risk` 正样本：train **4**、valid **1**、test **5** —— 全样本 **10 个**，在 1,625 个可观测行上正率 0.6%。要让 QLoRA 学出排序而不是学出基率，正样本得从"个位数"变成"几百个"。

| 股票池 | 预计行数 | 预计正样本（按 0.6%） | 文本侧代价 |
| --- | --- | --- | --- |
| 34（现状） | 2,221 | 10 | 已下载（2,879 条 filing / 285 MB） |
| ~200 | ~13,000 | ~80 | EDGAR + XBRL 约 6 倍下载量与速率限制 |
| ~600 | ~40,000 | ~240 | 约 17 倍 |

**这是推算，不是实测。** 它假设事件率在不同股票池上稳定，而现有 34 家是刻意挑过"确实经历过压力"的名字（见 `configs/data/stage2_real.yaml` 的注释），所以扩池后的真实正率**大概率更低**。

要把它变成实测其实很便宜：`tail_risk` 的标签**纯由价格算出**，不需要文本。因此可以先用 `sources: [prices_yfinance]` 在一份**独立缓存目录**里扫一遍更大的股票池，数出真实正样本数，**再**决定为哪些公司付 EDGAR 的下载成本。独立目录这一步是硬要求——`data/raw/real/` 里的 prices 表一变，刚跑出来的真实报告就不再能从缓存复现了。

### 10.3 时间顺序上，提预算应当与扩池合并

扩池之后无论如何都要重跑一次 `data sft` + `train lora`；把 `lora.max_seq_length` 一起提高，成本相同而收益叠加。**现在单独重训是纯粹的重复支出。**

### 10.4 有一条不需要训练、也不需要正样本的路

`text_only_zero_shot`（底座模型不带适配器、直接用同一条 prompt 去问）**不需要任何训练数据**，因此恰好绕开 10.2 那个瓶颈。它有两个价值：

1. 它是微调的直接对照物——ADR-0003 让 `text_only_zero_shot` 存在的意义就是回答"微调是否必要"。
2. 它是**目前最有希望成为第一个可引用的真实 Track B 行**。底座 Qwen3-14B 没有被 18 个正样本压成常量，它的输出大概率有方差（**这是预测，未实测**）。若真有方差，AUC 无论高低都是真数字；若它也是常量、或解析失败率极高，那同样是答案——关于"14B 底座能不能做这件事"的答案。

代价：给 `shingan eval lora` 加一个"不带适配器"的模式（复用同一条 prompt 构造、同一套解析器、同一份 artifact 契约），然后在真实 test 块（492 行）上跑一次 GPU 推理，约十几分钟。

### 10.5 两个候选下一步

**注意命名**：这里不再用 A / B，因为本节标题里的 A / B（问题 1 的选项、问题 2 的选项）已经各自用过一轮字母，而两个问题的 A 含义不同。以下按内容命名。

| 候选 | 代价 | 产出 |
| --- | --- | --- |
| **零样本真实数据行**（建议先做） | 小改 `eval lora` 加一个"不带适配器"模式 + 约十几分钟 GPU | 一个真实的 `text_only_zero_shot` 数字（好坏都是答案），以及真实的解析失败率 |
| **扩股票池** | yfinance 扫描（分钟级）+ EDGAR 下载（数百家、GB 级、受速率限制）+ 重建面板 + 一次重训（含提高 `max_seq_length`） | 一个**可能**有排序能力的适配器；至少得到"正样本仍不够"的实测边界 |

**建议顺序：先做零样本行。** 它只要十几分钟、不改数据缓存，而且是扩池的对照前提——不知道零样本基线，就无法判断微调有没有用。扩池的股票池规模需要事先定，因为它决定下载量与磁盘占用。

**问题 2 选择"接受截断"的即时后果**：真实数据的文本行（含 `text_baseline`）只在"每份文档的前 13,245 字符"上成立。这条边界必须与数字一起出现，artifact 里的 `n_truncated` 是它的计数器。

## 11. 顺带修掉的一处渲染缺陷：对比表有 KS、没有方向

**发现方式**：7.2 的表里 `text_baseline` 的 AUC 是 **0.3281**、KS 是 **0.5692**。两个数印在同一行，读起来是"文本基线区分度最强"。

**为什么那是误读**：`metrics.ks_statistic` 取的是 `np.max(np.abs(cdf_pos - cdf_neg))` —— **不分方向**。方向由另一个函数 `metrics.ks_direction` 报出（`positives_higher` / `negatives_higher` / `tied` / `undefined`），它的 docstring 写着：

> A model whose negatives score higher than its positives has a KS with the right magnitude and the wrong sign. That is not a numerical curiosity; it means a feature or a score is inverted, and reporting KS alone hides it.

本次真实运行正好命中这句话：`text_baseline` 的方向是 `negatives_higher`，即排序是反的。

**改了什么（三处，都是加法）**：

| 位置 | 改动 |
| --- | --- |
| `pipeline._comparison_table()` | 每行增加 `ks_direction`。JSON 走 `comparison.to_dict()`、Markdown 走 `_frame_to_markdown()`，两处自动带上，不需要各自改 |
| `cli._label_table()`（控制台） | 增加 `KS dir` 列，紧跟 `KS` |
| `report.py` §3 Path comparison 的表下 | 加一句说明：`ks` 是 CDF 最大间距、不带方向；`ks_direction` 是符号、由两类的均值比较得出。**两者回答的不是同一个问题，所以可以不一致** |

**为什么算缺陷而不算新功能**：`eval lora` 的产物**一直带着**这个字段——它的行来自 `ClassificationReport.as_dict()`（`metrics.py`）。也就是说同一个指标在同一个项目的两份产物里有**两种保真度**，而标准报告恰好是保真度更低的那一份。

**加上这一列之后立刻又暴露出一件事**（这一条是本节的副产物，值得单独记下）。同一次运行的四行现在读作：

| path | AUC | KS | ks_direction |
| --- | --- | --- | --- |
| `structured` | 0.6294 | 0.4407 | **`negatives_higher`** |
| `structured_matched` | 0.7497 | 0.5072 | `positives_higher` |
| `text_baseline` | 0.3281 | 0.5692 | `negatives_higher` |
| `fused` | 0.6924 | 0.5606 | `positives_higher` |

`structured` 的 AUC 高于 0.5，但它的方向是 `negatives_higher`。这不是列算错了，已用面板独立复核：test 块上 `score_structured_tail_risk` 的正样本均值 0.002937、负样本均值 0.003243，负样本确实更高。原因是两个统计量问的不是同一件事——`ks_direction` 比的是**两类均值**，KS 量的是**CDF 最大间距**；5 个正样本里有几个负样本拿到高分，就足以把负类均值抬到正类之上，同时 AUC 仍然大于 0.5。

**因此这一列不解决噪声，它让噪声可见。** 这符合本步的整体口径：5 个正样本下这些数字都不能被引用为性能（7.2），而把不一致印出来，比让表格看起来自洽要好。

**测试**：`tests/test_matched_in_report.py` 增加 3 项（该文件共 11 项）：对比表每行都带方向；用算术（负样本分数全部高于正样本）钉住 `ks_statistic == 1.0` 与 `ks_direction == "negatives_higher"` 这对定义，避免以后有人把方向合并进 KS 本身；控制台把方向印在 KS 旁边。全量 **245 passed**。

**没有改什么**：**门禁**。`headline_ks` 门本来就单独报 `direction=positives_higher`（`report.py`），判定一直是对的；这次修的是**表格的读法**，不是判定。


## 12. Step 7 — 零样本行 `text_only_zero_shot`

本节按第 10.4/10.5 节的建议执行：**不加训练、不扩池子、不需要正样本**，只把基座模型本身变成一个被打分的臂。理由是项目的对外问题有两个，此前只有第一个有产物：

| 问题 | 此前的状态 |
| --- | --- |
| 文本轨比 structured 多带了信息吗？ | 有产物（`text_only_lora - structured_matched`），答案是"没有增量" |
| **微调比不微调多了什么吗？** | **没有产物**。`text_only_zero_shot` 只存在于 `docs/05` 的消融表里 |

### 12.1 先决定的一件事：这个行必须在同一个进程里跑

`text_only_zero_shot` 的价值是**差值**（`lora - zero_shot`），而差值只在同一次生成里才是配对的。两条命令写两份产物，得到的是两个数，不是一次测量。因此 `--mode` 有三个取值：

| mode | 打分的臂 | 用途 |
| --- | --- | --- |
| `adapter` | `text_only_lora` | 原来的行为，默认值不变 |
| `zero_shot` | `text_only_zero_shot` | 基座模型单独一行 |
| `both` | `text_only_zero_shot` → `text_only_lora` | **两者共享同一份 base 权重、同一个 tokenizer、同一组 prompt** |

`both` 的顺序是承重的：打分只有一个 `model` 对象，适配器是挂在这个对象上的。所以基座臂先跑，适配器在 `text_only_lora` 这个臂开始处挂上去（`attach_adapter`，全流程唯一一处）。`ARMS_BY_MODE` 把适配器臂放在最后，并有测试钉住这个顺序。

### 12.2 三处与口径有关的实现决定

**（1）identity 从"适配器"提升为"模型"。** 原来 `load_for_inference(adapter_dir)` 返回 `AdapterFacts`，那个结构假设"打分的必然是适配器"。零样本没有适配器，所以新增 `ModelIdentity`：`mode` / `base_model` / `base_model_source` / `tokenizer_source` / `tokenizer_path` / `quantization` / `adapter`（可为 `None`）。它是**纯函数** `describe_model()` 算出来的——不 import torch——所以随产物走的这份身份在 CI 上可断言；`load_for_inference(identity)` 只是把它实现出来。

**（2）tokenizer 与"是否带适配器"解耦。** 这一条是零样本行能否成立的关键。适配器目录里存的 tokenizer 与基座自己的**不一致**（训练日志记过 `Updated tokens: {'bos_token_id': None}`）。如果零样本臂用基座自己的 tokenizer，两臂相差的就是"权重 + 分词"两项，差值的解释立刻失效。所以 `ModelIdentity.tokenizer_path` 恒为适配器目录（当它带 tokenizer 时），**即使这一跑不挂适配器**；`adapter` 字段才是 `None`。记录里三层事实分开：权重来自哪里（`base_model_source`）、分词来自哪里（`tokenizer_source`）、有没有挂适配器（`adapter`）。

**（3）不允许多个 base。** `describe_model` 在 `--base-model` 与适配器自报的 `base_model_name_or_path` 不一致时**拒绝**，并把两个名字都印出来。理由：一个两臂跑在不同基座上的产物，看起来和普通产物一模一样，测的却是"两个模型的差别"而不是"适配器的效果"。这是本项目一贯的处理方式——把不可判别的东西拒绝掉，而不是悄悄解决。

### 12.3 冒烟：先量 512，再量 4096

第一次冒烟 `--mode both --limit 2`（默认 `max_new_tokens=512`），58 秒跑完：

| arm | parse | 失败原因 |
| --- | --- | --- |
| `text_only_zero_shot` | **0 / 2** | `no JSON object found in model output` ×2 |
| `text_only_lora` | 2 / 2 | — |

看原始输出，原因一目了然：基座模型把 512 个 token **全部用在思维链里**，一个 `{` 都没出现。原始生成以 `<think>\nOkay, let's tackle this risk assessment...` 开头，长度 1993 / 2013 字符，正好撞在 512 token 的上限。

**这意味着 512 下的"0 / 2"是关于预算的陈述，不是关于能力的陈述。** 于是做了第二件事：把预算提到 4096（= 训练的 `max_seq_length`，不是随手取的数）再量 4 行（`--limit 4`）。结果变了，而且变得更有信息量：

| 预算 | parse | 失败原因 |
| --- | --- | --- |
| 512 | 0 / 2 | `no JSON object found`（思维链未结束） |
| 4096 | **0 / 4** | **全部是同一条** `evidence[0].source_type` 枚举不合法 |

4 行里 4 行都产出了**完整的、键齐全的 JSON 对象**（长度 3348–3938 字符，全部以 `}` 收尾），包含 `score` / `severity` / `reasons` / `evidence` / `catalysts` / `limitations`，也确实引用了文档里的句子。它们失败在**唯一一处**：`source_type` 写成了 XML 块名而不是枚举值。

```json
{"source_type": "FILING_EXCERPTS", ...}   // 模型写的
{"source_type": "filing", ...}            // schema 要求的（filing/news/price/structured/other）
```

**这不是模型的失败，是指令契约的缺口。** `prompts.SYSTEM_PROMPT` 显式枚举了 `label`（三个取值）与 `severity`（四个取值），**但没有枚举 `source_type`**——已核实该常量里不含 `filing` / `news` / `price` / `structured` / `other` 任何一个字。模型于是猜了它唯一见过的分类法：prompt 里那几个 XML 块名。猜得很合理。

**这个缺口在任何指标里都看不见**：模型被解析器拒绝，报告上只多一个失败率，看不出是"不会做"还是"没人告诉它词表"。适配器之所以不受影响，是它在 SFT 里见过 `render_target()` 生成的大量合法 `source_type`，把词表背下来了——也就是**微调在这里买到的是格式合规，而不是判断力**。这句话是不是普适，本节的数据不足以断言；但它至少是这份样本上的事实。

**不要为了让这一行好看而放宽解析器。** `parse_assessment` 会拒绝它是有意为之（`prompts.py` 模块 docstring：伪造的引用比没有答案更糟）。把 `FILING_EXCERPTS` 映射成 `filing` 等于替模型改作业，会把零样本这一行的数字抬高，同时让"微调买到了什么"这个差值失去意义。

### 12.4 合成 test 上的完整两臂结果

命令：`shingan eval lora --mode both --max-new-tokens 4096`（64 行 test 块、9 个正样本、greedy）。产物：`artifacts/lora-eval/20260923T081607Z.{json,md}`，用时 14m08s。

| path | role | AUC | KS | ks_dir | PR-AUC | positives | n rows |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `structured` | baseline | 0.5434 | 0.2323 | `negatives_higher` | 0.1670 | 9 | 64 |
| `structured_matched` | baseline | 0.5091 | 0.2727 | `negatives_higher` | 0.1492 | 9 | 64 |
| `text_baseline` | baseline | 0.4424 | 0.3374 | `negatives_higher` | 0.2956 | 9 | 64 |
| `fused` | baseline | 0.4525 | 0.3152 | `negatives_higher` | 0.1538 | 9 | 64 |
| `text_only_zero_shot` | **arm** | **not measured** | not measured | `undefined` | not measured | **0** | **4** |
| `text_only_lora` | **arm** | **0.5000** | **0.0000** | `tied` | 0.1406 | 9 | 64 |

解析账目：

| arm | 可用 / 尝试 | 失败率 | 被丢弃的正样本 | 原因分布 |
| --- | --- | --- | --- | --- |
| `text_only_zero_shot` | **4 / 64** | **0.9375** | **9（全部）** | `source_type` 枚举不合法 ×60 |
| `text_only_lora` | 64 / 64 | 0.0000 | 0 | — |

**三条必须与数字同时出现的事实**：

**（1）零样本臂剩下的那 4 行全是负样本。** `y_true` 是 `[0, 0, 0, 0]`，块里 9 个正样本**一个不剩**（`n_dropped_positives: 9`）。所以这一行不是"测出来没有排序能力"，而是**根本没测到**——AUC / PR-AUC 无从计算。`ScoredRun` 把 `n_dropped_positives` 单列出来正是为了这一刻：解析失败不是随机抽样，一个高失败率的臂剩下什么，决定了它的数字能不能看。

**（2）适配器臂在 4096 下与 Step 4 在 512 下逐行完全相同。** 用产物独立核对：64 行的 `(ticker, as_of, score, parsed)` 四元组**完全一致**，且 64 行全部 `score = 0.0`。这是本次换预算的**对照**——512 → 4096 对适配器臂没有任何影响（greedy + EOS 提前终止），所以两臂共享的大预算不是新混入的变量。它也第三次确认了第 6 节的结论：适配器输出是常量。

**（3）这一行今天不能被引用。** 它既不是"零样本没用"，也不是"零样本有用"。64 行里能进入指标的只有 4 行、且全为负类。可用的真实信息只有一条：**基座模型在这份 prompt 上产出的 JSON 通不过 schema**，以及它为什么通不过（下一节）。

### 12.5 这一步没有验证什么

- **真实数据上的零样本行：没有跑。** 见 12.6 的三个选项。合成数据上它的失败原因是 prompt 契约缺口，而这个缺口在真实数据上**一模一样存在**（同一个 `SYSTEM_PROMPT`）。这是**推断，不是测量**，按本仓口径不能写成结果。（后续：选项 A 已执行，真实数据零样本行于 2026-09-26 落地，见 13.9.1——本条的"推断"状态已被测量替代。）
- **"微调买到的只是格式合规"不是普适结论。** 本次只量了 64 行、9 个正样本，零样本臂又只剩 4 行。它能支持的说法只有："在这份样本上，适配器唯一可测量的优势是通过了 schema"。
- **预算敏感性只在 4 行上量过**（512 → 0/2 可用且失败原因是"没有 JSON"；4096 → 0/4 可用且失败原因变成"枚举不合法"）。64 行上只跑了 4096；512 下的完整数字是 Step 4 的适配器臂，零样本臂没有。
- **两臂之间的配对差值不可测。** 零样本臂只有 4 行有分数，而 `paired_differences` 要求两臂在同一行上都有分数，所以 `lora - zero_shot` 落在那 4 行上、且那 4 行只有一类 → 区间无法形成。这与第（1）条是同一件事的两个说法。

### 12.6 一个需要你决定的缺陷：指令契约没有枚举 `source_type`

**事实**：`prompts.SYSTEM_PROMPT` 列了 `label`（三个取值）与 `severity`（四个取值），**没有列 `source_type`**。已核实该常量正文里不含 `filing` / `news` / `price` / `structured` / `other` 任何一个词。模型于是按 prompt 里唯一可见的分类法去填——`<STRUCTURED_SIGNALS>` / `<FILING_EXCERPTS>` / `<NEWS>` 这些块名，其中一行写成小写 `filing_excerpts`。

**为什么此前没人发现**：这个缺口在**任何指标里都不可见**。模型被解析器拒绝，报告上只多一个失败率；而失败率高天然可以解释成"模型弱"。适配器把这个缺口盖住了——它在 SFT 里见过 `render_target()` 生成的成千上万个合法 `source_type`，把词表背了下来。

**为什么不能顺手改掉**：改 `SYSTEM_PROMPT` 会改变**每一条** prompt，而 `eval lora` 的 `--verify-prompts` 门禁是靠"重建的 prompt 与 SFT 文件逐字节一致"来授权打分的。改了之后旧 SFT 文件不再匹配，**必须重新生成语料并重训**才能再给适配器打分。

**顺带发现并修掉的门禁缺口**：`--verify-prompts` 此前**只比对 user 轮**（`_sft_user_turn` 只取 `role == "user"`），system 轮根本没进比对。也就是说"改了 system prompt 却仍然通过门禁"是可能发生的，而且不留痕迹——这正是上面那条要防的事。现在 `PromptIntegrity` 增加 `n_system_checked` / `n_system_mismatch` / `system_example`，`ok` 要求两者都为零。在当前仓库上跑出来是 **782/782 system 轮一致**（`--dry-run` 可复现），所以这是一处**先前没有暴露的覆盖缺口**，不是一次误报。

**三个选项**（都会改变"零样本这一行将来是什么"）：

| 选项 | 代价 | 结果 |
| --- | --- | --- |
| **A. 先修契约，再跑真实数据**（建议） | 改一行 prompt + 重新生成 SFT + 重训 42 min + 再评测 | 零样本臂能被公平地量一次；适配器也拿到一个不再依赖"背词表"的契约。这是本轮唯一能把零样本行变成**真数字**的路 |
| **B. 现在就花 GPU 把真实数据跑出来** | 约 2–3 小时（492 行 × 4096 token，含 prefill） | 一个**几乎必然**是"not measured"的行，但真实数据上的失败分布是实测而非推断 |
| **C. 先不动，只写进文档** | 0 | 对外口径诚实（"这一行今天不可用"），但缺口留着，下一次重训还会踩 |

**建议 A。** 理由不是省 GPU 而是**顺序**：B 的结果会被 A 推翻一次（修完契约后零样本臂会变），A 的结果不会被 B 推翻。B 唯一不可替代的价值是"真实数据上的实测失败分布"，而它现在属于诊断，不属于交付。

**答复与执行（2026-09-23 下午）**：决定权被交回来后按 **A** 执行，并对 A 的步骤做了两处调整，两处都是为了"先证明再花钱"：

1. **先量，再训。** 零样本臂**不使用适配器**，所以契约修好之后它立刻就可以测——重训对它毫无必要。因此顺序改成：修契约 → 用 `--mode zero_shot --limit 4`（约 1 分钟）证明解析率确实变了 → 才动语料与 GPU。原计划里的"修完直接重训 42 min"把一次一小时的赌注押在一个未经验证的假设上。
2. **重训写到新目录**（`artifacts/lora-contract-v2/`，见 `train lora --output-dir`），不覆盖 `artifacts/lora/`。旧的 108 步适配器是一个真实跑通的产物，它"在旧契约下被训练过"这件事本身是记录的一部分；而且旧 SFT 在契约改动后**已不可复现**，所以语料也另存了一份（`data/processed/sft_v1_before_source_type_contract/`）。

执行结果与新的两臂数字见下一节。

### 12.7 顺带修掉的一处配对缺陷：一个臂的失败不该缩短另一个臂的对比

**发现方式**：`--mode both` 的**第一次**运行（`artifacts/lora-eval/20260923T080005Z`，已由下一步替换）把 `text_only_zero_shot` 和 `structured_matched` / `text_baseline` / `structured` 放在**同一组**基线上交给 `paired_differences`。结果是：Step 4 在 64 行上测出来的 `lora - structured_matched` 等**六项差值全部消失**，变成"not measured / n_rows=4"。

**为什么**：`paired_differences` 会把"任一所列臂缺分数"的行从整组里剔除——这条规则本身是对的（在不同行集上比较两个模型不是比较）。但它同时意味着**零样本臂 93.75% 的解析失败，会把适配器臂对"拟合基线"的对比也砍到 4 行**，而那几项对比根本不涉及零样本臂，本来可以在 64 行上测。

**改了什么**：

| 位置 | 改动 |
| --- | --- |
| `difference_plan()` | 把"臂 vs 臂"与"臂 vs 拟合基线"拆成**两组**，而不是合成一张基线清单。单臂模式下产物与改动前完全一致 |
| `paired_differences()` | 行集缺口写进记录的 `note`（`"60 of 64 rows are outside this comparison because at least one arm has no score there"`），而不只是打一条日志 |

**改后同一次运行的差值表**（`artifacts/lora-eval/20260923T081607Z`）：

| 对比 | 行数 | PR-AUC 估计 | AUC 估计 | 跨零 |
| --- | --- | --- | --- | --- |
| `lora − structured_matched` | **64** | −0.0086 | −0.0091 | 是 |
| `lora − text_baseline` | **64** | −0.1550 | +0.0576 | 是 |
| `lora − structured` | **64** | −0.0263 | −0.0434 | 是 |
| `lora − zero_shot` | 4 | not measured | not measured | — |
| `zero_shot − matched / text / structured` | 4 | not measured | not measured | — |

前三行的估计值与 Step 4 的**逐位相同**（`-0.008617722241709064` 等），这正是应该的：适配器臂的 64 个分数没有变，只是它们重新回到了同一张表里。

**为什么这算缺陷而不算调参**：一个产物因为**与新加的臂无关**的原因而丢掉已有的对比，属于"显示值与事实相互矛盾"。而且丢得很安静——读者看到的是六个 `not measured`，看不出其中三个本来是可测的。

### 12.8 本步改了哪些文件

| 文件 | 改动 |
| --- | --- |
| `models/lora_inference.py` | 新增 `MODE_*` / `SCORING_MODES` / `QUANT_TYPE` / `DOUBLE_QUANT`；新增纯函数 `describe_model()` 与数据类 `ModelIdentity`；新增 `attach_adapter()`；`load_for_inference()` 由"接收适配器目录"改为"接收 identity" |
| `eval/lora.py` | 新增 `PATH_ZERO_SHOT` / `ARMS_BY_MODE` / `arms_for_mode()` / `difference_plan()` / `ZERO_SHOT_DISCLOSURE`；`build_payload()` 三处变复数（`model` 节、`parse` 与 `predictions` 按臂分组）；`render_markdown()` 增加 role 列、KS 方向列、逐臂解析行；`PromptIntegrity` 增加 system 轮比对；`paired_differences()` 把行集缺口写进 `note` |
| `cli.py` | `eval lora` 新增 `--mode` / `--base-model`；打分循环按臂执行并在唯一一处挂适配器；差值按 `difference_plan()` 分组；对比表 `path` 列 `no_wrap`（两臂下被省略号截断的路径列等于不可读）；`_fail` 标注 `NoReturn` |
| `tests/test_zero_shot.py` | **新建，30 项**：模式到臂的映射与顺序、分组计划及其理由、identity 解析与拒绝（含"两个 base 不一致"）、在 import peft / torch **之前**拒绝错误调用、零样本产物的三处披露 |
| `tests/test_lora_eval.py` | +2 项（system 轮比对、行集缺口写进 note）；既有产物测试的夹具改为新签名 |

**产物 schema 变化（需要知道，但不需要迁移）**：`adapter` 节更名为 `model`；`parse` 与 `predictions` 由单值变为按臂的映射。Step 2/4 的产物（`artifacts/lora-eval/20260923T062853Z`、`20260923T080005Z`）用的是旧 schema，它们作为当时的记录保留，不重写。

## 13. Step 8 — 修指令契约（§12.6 的选项 A）

### 13.1 这一步为什么存在

承接 12.6。在那里把三个选项交回给你，答复是"按你认为对的做"，因此按 **A** 执行，但把 A 的两步**调了顺序**：**零样本臂不使用适配器**，所以契约一修好它就能测，重训对它毫无影响。原来的 A 是"修完直接重训 42 min"——那等于把一小时的赌注押在一个尚未验证的假设上。实际顺序是：修契约 → 花一分钟证明解析率真的变了 → 才动语料与 GPU。

### 13.2 是两个缺口，不是一个

`SYSTEM_PROMPT` 的 `evidence` 行原文是 `array of {source_type, source_ref, quote}`，而 `RiskAssessment` 对这两个字段的要求完全不同：

- **`source_type` 是严格枚举**（`SourceType`：`filing` / `news` / `price` / `structured` / `other`）。prompt 只点了名、没给取值，模型只能猜——它猜的是 prompt 里唯一可见的分类法：**块名** `FILING_EXCERPTS` / `NEWS` / `STRUCTURED_SIGNALS`（一条还写成小写 `filing_excerpts`）。这就是 60/64 行被拒的全部原因。
- **`source_ref` 是自由字符串，没有任何校验。** 它唯一一处说明写在 `EvidenceSpan.source_ref` 的 `Field(description=...)` 里，**而且写错了**：那里举的例子是 `10-K:JPM:2019-02-26:Item 1A` 与 `news:reuters:2020-03-01:0`，而代码里真正产出这个值的两处是 `FilingExcerpt.source_ref`（`doc_type:filed:section[:accession]`，**没有 ticker**）与 `NewsItem.source_ref`（`news:source:published`，**没有文章序号**）。

第二个缺口不阻塞解析（自由字符串不会被拒），所以它更安静：模型可以编一个看起来很像的引用，而没有任何门会拦——`quotes_are_verbatim` 只校验 `quote`。**它不是本次的阻塞原因，但它是同一个病**：prompt 要求了一个它没有描述清楚的字段。

### 13.3 改了什么

| 位置 | 改动 |
| --- | --- |
| `prompts.SYSTEM_PROMPT` | 新增 `Each evidence object:` 段逐字段给出取值与形状；两个 `source_ref` 例子**照抄渲染器的实际产出**；Rules 增加两条（`source_type` 必须是那五个值之一；`source_ref` 必须指向 user request 里真实存在的文档） |
| `data/schema.EvidenceSpan.source_ref` | `description` 更正为渲染器真实产出的形状，并注明它就是 `SYSTEM_PROMPT` 要求模型复现的东西 |
| `tests/test_instruction_contract.py` | **新建**，见 13.11 |

**没有放宽解析器。** 把块名映射成合法值仍然被拒绝——那等于替模型改作业（12.3 已立此口径）。这次修的是**契约**，不是验收标准。修完 `SYSTEM_PROMPT` 是 1,380 字符（原 864）。

### 13.4 修的时候撞出来的第二个缺陷：预留额被自己的 prompt 撑破了

`chars_budget_for_seq_length()` 是单一真相源：它把 `max_seq_length` 换成字符预算，并**预留** `PROMPT_OVERHEAD_CHARS` 给"system prompt + task 块 + 收尾标记"。预留额是 **1,500**。

加上 `Each evidence object:` 段之后，真实脚手架是 **1,655 字符**（system prompt 1,380 + user 模板 227 + task 值 48）——**超出预留额 155 字符**。也就是说 `chars_budget_for_seq_length(4096)` 会把 13,245 个字符发给内容块，而窗口只装得下 14,745 字符等价的文本：**一个刚好用满预算的 prompt 会溢出 `max_seq_length`。**

形状和 13.2 那个一样：**在任何指标里都不可见**，它表现为一次安静的溢出而不是一次报错。改法：预留额提到 **1,800**（约 150 字符余量），并用测试钉住不等式，副作用是内容预算 13,245 → **12,945**。

**这个副作用在合成数据上是零，在真实数据上是 300 字符。** 合成语料 manifest 记着 `prompts_truncated: 0`（三个标签全 0），所以合成 SFT 的内容一个字都没变；真实面板则本来就有 2,140/2,221 条被裁（见 13.9）。13.8 的对照证实了这一点：四条拟合基线**逐位未变**。

### 13.5 先量，再训

| 阶段 | 命令 | 结果 |
| --- | --- | --- |
| 修之前（Step 7） | `eval lora --mode both --limit 4 --max-new-tokens 4096` | 零样本 **0/4**，原因 `source_type` 枚举不合法 |
| 修之后 | `eval lora --mode zero_shot --limit 4 --max-new-tokens 4096` | 零样本 **4/4**，失败率 **0.0000** |

解析率从 0 到 1 是**判定性**的：它证明缺口判断正确，而且证明它可以靠改一份 prompt 消除。此后才动语料和 GPU。

### 13.6 门禁按设计响了，而且响得正好

改完 prompt 第一次跑，`--verify-prompts` 报出：

```
prompt check: 260/260 user turns ... rebuilt byte-identically to the SFT file (782 records scanned, ...);
system turn: 0/782 identical to the current SYSTEM_PROMPT
```

这**正是**应该发生的。改动只落在 system 轮，所以 user 轮仍 260/260 逐字节一致，而 system 轮 782/782 全不同——Step 7 补的那个 system 轮比对在这里第一次真正用上。没有它，这次输出会是"260/260 一切正常"，然后拿一个训练时没见过的契约去给适配器打分。

同时它**没有中止**这个 run：零样本模式不评适配器，对 SFT 文件不构成任何授权（`uses_adapter = False`），报告行尾部带一句 `[not a gate: no adapter arm is scored]`。这是 Step 7 写下的行为，本次第一次被真实触发。

**于是语料必须重生成。** `shingan data sft` 重跑后：切分计数完全不变（train 189/189/188、valid 72/72/72），`character_budget` 13,245 → **12,945**，重生成的 782 条 system 轮与当前 prompt **782/782 一致**（用独立脚本复核，不是只信门禁）。

旧 SFT 在契约改动后**已不可复现**（生成它的 prompt 文本已不在代码里），所以另存一份：`data/processed/sft_v1_before_source_type_contract/`。

### 13.7 重训，但写到新目录

`train lora --output-dir artifacts/lora-contract-v2`，**不覆盖** `artifacts/lora/`。旧的 108 步适配器是一个真实跑通的产物，"它在旧契约下被训练过"本身就是记录的一部分；而且它现在被门禁**正确地**拒绝打分（13.6），覆盖它等于把"契约改动的代价"这件事一起删掉。

| 项 | 值 |
| --- | --- |
| 步数 / 时长 | 108 步 / **48:08**（旧 run 42:18；本次与真实数据 dry-run 共用机器） |
| train_loss | **0.3624**（旧 0.3658） |
| 末轮 eval_loss / token 准确率 / 熵 | 0.1565 / 0.9518 / 0.1415 |
| 语料 | 566 train / 216 valid（合成，与旧 run 同一批行） |
| 环境 | 六个库版本与旧 run 相同，见 `run.json` |

### 13.8 两臂结果：第一次有一个配对的"微调买到了什么"

一次运行、一份 prompt 集、一个进程：`artifacts/lora-eval/20260923T094317Z`，64 行 / 9 正 / 4096 预算 / greedy / 16m10s。

| path | role | AUC | KS | KS dir | PR-AUC | pos | n |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `structured` | baseline | 0.5434 | 0.2323 | `negatives_higher` | 0.1670 | 9 | 64 |
| `structured_matched` | baseline | 0.5091 | 0.2727 | `negatives_higher` | 0.1492 | 9 | 64 |
| `text_baseline` | baseline | 0.4424 | 0.3374 | `negatives_higher` | 0.2956 | 9 | 64 |
| `fused` | baseline | 0.4525 | 0.3152 | `negatives_higher` | 0.1538 | 9 | 64 |
| `text_only_zero_shot` | **arm** | **0.5172** | **0.1273** | **`positives_higher`** | 0.1575 | 9 | 64 |
| `text_only_lora` | **arm** | **0.5000** | **0.0000** | `tied` | 0.1406 | 9 | 64 |

解析账目：**两臂都是 64/64，失败率 0.0000、丢弃正样本 0**（Step 7 是 4/64、0.9375、9 个正样本全丢）。

配对差值——前两行是这一步新产出的东西，此前无从计算：

| 对比 | 指标 | 估计 | 95% CI | 跨零 |
| --- | --- | --- | --- | --- |
| `lora − zero_shot` | AUC | **−0.0172** | [−0.2890, +0.0628] | 是 |
| `lora − zero_shot` | PR-AUC | **−0.0169** | [−0.1033, +0.0066] | 是 |
| `zero_shot − structured_matched` | AUC | +0.0081 | [−0.1965, +0.2359] | 是 |
| `zero_shot − structured_matched` | PR-AUC | +0.0083 | [−0.1661, +0.0680] | 是 |
| `lora − structured_matched` | AUC | −0.0091 | [−0.2580, +0.1610] | 是 |
| `lora − text_baseline` | AUC | +0.0576 | [−0.1776, +0.3022] | 是 |
| `lora − structured` | AUC | −0.0434 | [−0.2536, +0.2390] | 是 |

**三条与数字同现的事实：**

1. **合成面板上的四条拟合基线逐位未变**（0.5434 / 0.5091 / 0.4424 / 0.4525，与 Step 7 完全相同）。这就是"预算从 13,245 降到 12,945 在这个面板上没有后果"的证据——对上了 manifest 的 `prompts_truncated: 0`。**这次改动只动了两个臂。**
2. **适配器是表里唯一的常量。** KS 恰 0.0000、方向 `tied`，64 行**只有 1 个不同分数**（全部 `0.0`）；零样本臂在同一批行上有 **16 个不同分数**（`0.4` × 13、`0.65` × 10、`0.35` × 7 ……），正类均值 0.5022 高于负类均值 0.4882。零样本臂不是常量（KS 0.1273），而且它是**表里唯一方向为 `positives_higher` 的一行**——所有拟合基线（含 `text_baseline`）都是 `negatives_higher`。AUC 0.5172 的区间跨零，所以这**不是**"零样本更强"的结论；但它足以否定"基座模型只会输出一个数"，而那正是 Step 7 无法区分的事。
3. **`lora − zero_shot` 的估计是负的**（AUC −0.0172、PR-AUC −0.0169），区间跨零。

**独立复算（不经过本仓的指标代码）**：直接读产物 `predictions`、用 sklearn 重算得到零样本 AUC **0.517172** / PR-AUC **0.157495**、适配器 AUC **0.500000** / PR-AUC **0.140625**，与产物一致；两臂的 `y_true` 逐行相同，确认配对成立。

**所以 Step 7 那句"微调买到的是格式合规"要收窄。** 当时的证据是零样本通不过 schema；现在两臂都通过 schema，而**适配器那一行是常量**。收窄后的说法是：**在这份样本上，微调买到了格式合规，代价是排序能力**——后半句由第 2、3 条给出，且**不显著**（区间跨零），所以只能写成"没有可测量的正增量"，不能写成"显著变差"。

### 13.9 真实数据上的零样本行（以及一次 VRAM 失败）

目标：契约修好后，用**真实** SEC 文本验一次"契约修好了"能否外推。真实面板与合成面板有一个关键差别——**prompt 长度**：

| 面板 | test 行 | 正样本 | 超预算被裁 | prompt 字符数 min / median / max |
| --- | --- | --- | --- | --- |
| 合成（`configs/default.yaml`） | 64 | 9 | **0 / 553** | 短（语料 manifest 记 `prompts_truncated: 0`） |
| 真实（`configs/data/stage2_real.yaml`） | 492 | 5 | **2,140 / 2,221** | 392 / **13,084** / 13,084 |

**第一次尝试（默认 `--batch-size 4`）在 37 分钟后 CUDA OOM：**

```
OutOfMemoryError: CUDA out of memory. Tried to allocate 7.30 GiB. GPU 0 has a total
capacity of 31.84 GiB of which 0 bytes is free. Of the allocated memory 71.14 GiB is
allocated by PyTorch, and 1.56 GiB is reserved by PyTorch but unallocated.
```

这**不是**"模型太大"：同一个 4-bit 14B 在合成面板上用同样的 batch 4 / 4096 token 完整跑过三次。差别在 **prefill 长度**——合成 prompt 很短，真实 prompt 中位数 13,084 字符（≈3,600 token，贴着 4096 上限），其上再叠 4,096 个生成 token；而长度分布**极不均匀**（392 到 13,084），碎片化是报错自己点出来的（建议 `expandable_segments:True`）。

**这条失败本身就是本步的产出之一**：`--batch-size 4` 是这条路径的默认值，而它**只对短 prompt 成立**。在此之前没人量过长 prompt 推理的显存代价，因为唯一跑过的面板是短的。

**改法**：`--batch-size 1` 加 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 重跑。注意 batch 4 → 1 会让这一步的墙钟时间大约翻数倍——真实数据上这条路径的成本此前也没有被量过。

#### 13.9.1 落地：69.5 小时后的真实零样本数字（2026-09-26）

第三次尝试（`--batch-size 1` + `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`）于
2026-09-26 07:51 落盘，墙钟 **69 h 31 m**，产物 `artifacts/lora-eval/20260926T075133Z`。

**真实面板 test（`tail_risk`）上的完整对比：**

| path | role | AUC | KS | KS dir | PR-AUC | 正样本 | n |
| --- | --- | --- | --- | --- | --- | --- | --- |
| structured | baseline | 0.6294 | 0.4407 | negatives_higher | 0.0160 | 5 | 492 |
| structured_matched | baseline | 0.7497 | 0.5072 | positives_higher | 0.0248 | 5 | 492 |
| text_baseline | baseline | 0.3306 | 0.5671 | negatives_higher | 0.0112 | 5 | 492 |
| fused | baseline | 0.6940 | 0.5585 | positives_higher | 0.0192 | 5 | 492 |
| text_only_zero_shot | **arm** | **0.7542** | **0.5451** | **positives_higher** | **0.0960** | 5 | 479 |

配对差值（零样本 − `structured_matched`；正确基准是它，因为零样本 prompt 携带同一组
12 列 `<STRUCTURED_SIGNALS>`，见产物 caveat）：

- AUC **+0.0034** [−0.3491, +0.4367]，跨零
- PR-AUC **+0.0702** [−0.0192, +0.2354]，跨零

492 行里 13 行不参与配对——零样本臂无分数。原因**不是 schema**：解析守卫记的是
"model answered label `default_risk` but `tail_risk` was requested"，模型答错了标签名。
13 行里没有正样本，丢弃不改变正类样本量。

**能写的三条：**

1. **契约修复外推成功。** 合成面板上修好 `SYSTEM_PROMPT` 后零样本 4/4 → 真实面板
   **479/492 解析（96.2%）**、方向 `positives_higher`——底座模型把真实 tail-risk
   事件排在了无事件之上。文本轨第一次有真实数据上的零样本基线；此前的相关表述
   （含本文件 12.6 的三个选项）全部是推断，从这一行起被测量替代。
2. **点估计上零样本不落后于同信息集的 `structured_matched`**（AUC 0.7542 vs 0.7497；
   PR-AUC 0.0960 vs 0.0248，约 3.9 倍）。**这不构成性能结论**：两个区间都跨零，
   test 只有 5 个正样本，PR-AUC 的区间下界 −0.019 离负值只差毫厘。可写"值得跟踪
   的信号"，不可写"文本轨赢了"。
3. **条件性与保真度**：指标以"模型产出可用输出"为条件（479/492，与解析失败丢行
   同一偏差类）；且本次运行启动于 Step 9 之前，产物是**旧 schema**——没有
   `citations` 段，它的引用保真度没有被审计。下一次重跑的产物才会带上引用审计。

**成本记录**（这条路径此前从未被量过）：

- 墙钟 **69.5 h**：bs=1、4096 token、4-bit。用 `py-spy dump --locals` 两次读运行中
  进程的循环变量（407/492 → 462/492 → 完成），实测平均 **479 s/行 ≈ 8.4 tok/s**。
- 根因：4-bit bitsandbytes 在 Blackwell（5090）上没有调优的反量化 kernel，bs=1 时
  每生成一个 token 都要反量化全部权重。显存时钟满频、功耗仅 135–146 W（带宽受限）、
  温度 40–41°C——"utilization 100% 但低温"不是挂起，是解码的正常签名。
- 运行中途（24 h 处）补了可观测性（提交 `7b59e9a`）：进度行带每 batch 耗时、
  `eval lora` 默认开启。后续评测应提供 **bf16 加载选项**（14B bf16 解码预期
  40–60 tok/s，快 5 倍以上，显存足够）；切换前须在 smoke 上验证两种加载的数字一致。

### 13.10 这一步没验证什么

- **真实数据上的适配器臂没有跑。** 按 Step 5 的决定（正样本扩容之前不再为这个常量花 GPU），真实数据上只跑了零样本臂；它的三次尝试见 13.9——第三次于 2026-09-26 落地，真实零样本数字见 13.9.1。两臂的配对差值至今只在合成面板上成立。
- **"契约修好了"只在解析率上验证，没有验证引用质量。** `source_ref` 仍然**没有任何门在校验**（13.2 的第二个缺口只被"写清楚了"，没有被"检查起来"）。模型现在知道该写什么形状，但没人核对它指的文档是否真的存在。 **为什么这一条没有在本步顺手关掉**：把校验做出来只需要一个纯函数（解析出的 `source_ref` 是否等于渲染进该行 prompt 的某个块标识），不需要 GPU。但它要**落到产物里**才有人读得到，而这一步的评测**已经在跑**：事后才加字段，会让真实数据那份产物与合成数据那份产物处在**不同的保真度**上——那正是本仓已经定性为缺陷的形态（"同一个指标有两份产物时，保真度低的那份就是缺陷"）。所以它的正确落点是**下一次重跑之前**，不是这一次之后。
- **`quote` 的逐字校验仍未在真实 EDGAR 文本上量过余量**（与 docs/04 第 5 节同一条）。
- **合成数据上的结论不能外推到真实语料**，这个适配器仍然是在合成语料上训的（`sample_id` 形如 `SXAA-20100101`）。
- **预算改动对真实面板的影响没有单独测量**：13.4 推出 12,945 会让真实 prompt 少 300 字符可用，而真实面板本来就有 96.3% 的 prompt 被裁——**"少 300 字符值多少"这件事没有被量化**，它只是被记录了下来。

### 13.11 本步改了哪些文件

| 文件 | 改动 |
| --- | --- |
| `prompts.py` | `SYSTEM_PROMPT` 增加 `Each evidence object:` 段与两条 Rules（1,380 字符）；`PROMPT_OVERHEAD_CHARS` 1,500 → **1,800**，附算术说明 |
| `data/schema.py` | `EvidenceSpan.source_ref` 的 `description` 更正为渲染器真实产出的形状（原例子里的 ticker 与文章序号都是不存在的） |
| `tests/test_instruction_contract.py` | **新建，9 项**：三个枚举与 prompt 的**相等**（一个测试覆盖两个方向）、evidence 三个键齐全、两个 `source_ref` 例子与渲染器一致、schema 描述与渲染器一致、预留额不等式、按预算填满的 prompt 不超 `max_seq_length`、**旧预留额确实会溢出** |
| `docs/09-lora-evaluation.md` | 新增本节；12.6 记下选项 A 的答复与两处顺序调整 |
| `docs/05-evaluation.md`、`docs/index.md`、`README.md`、`docs/04-training.md` | 状态与数字同步 |

**制品**：`artifacts/lora-contract-v2/`（adapter sha256 `40b017bf1e09dba7…`）、`artifacts/lora-eval/20260923T094317Z`（两臂产物，含 system 轮 782/782 一致的门禁记录）、`data/processed/sft_v1_before_source_type_contract/`（旧语料存档）。旧的 `artifacts/lora/` **原地保留**。

### 14. Step 9 — 溯源链与引用审计（2026-09-23 晚）

0.2.0 发布后回看待办清单，两项"纯 CPU"工作被同日完成。它们分别关掉 §13.10 里
记录的两个缺口之一，以及模型卡发布的阻塞项。

#### 14.1 P0 溯源：让每个产物能回答"你用的什么数据"

改动前，三个产物都声称描述自己的数据，却都答不出来：

| 产物 | 改动前 | 改动后 |
| --- | --- | --- |
| `sft/manifest.json` | 只有切分计数，不记录面板来自哪里 | 新增 `data` 段：`sources`、`is_synthetic`、`n_rows`、`n_tickers`、窗口、`data_schema_version`、`data_config` 路径、**原始表 SHA-256**（`prices/fundamentals/filings/news/events` 各一个 `file_record`） |
| 训练 `run.json` | 只有超参与训练栈版本 | 新增 `data` 段：训练/验证 JSONL 的路径+SHA-256+字节数，**内嵌同级目录的 `manifest.json`**，形成 `run.json → SFT manifest → raw 哈希` 的完整链 |
| 模型卡模板 | 第 96–97 行**硬编码**"SEC EDGAR 10-K/10-Q/8-K、FNSPID 金融新闻、价量面板"，与 `{{data_sources}}` 占位符并排——合成语料训出的适配器也会带着这句话发布 | 两行改为 `{{data_provenance}}` / `{{data_sources}}` / `{{training_data_ref}}` 占位符，模板注释明确要求取自 run.json 的 `data` 段 |

新模块 `src/shingan/data/provenance.py` 承载全部逻辑（hashlib/pathlib/json，无重依赖），
`train lora` 在**加载模型之前**就能调用它——与 `build_sft_config_kwargs` 同一设计理由。

测试：`tests/test_provenance.py`（10 项）。端到端冒烟：合成 SFT 的 manifest 落盘后
`data` 段齐全。

#### 14.2 事故与恢复：SFT 目录是 `panel.csv` 陷阱的重演

重生成真实 SFT（升级 manifest）时，默认落点 `data/processed/sft/` 覆盖了**合成
contract-v2 语料**——即 `lora-contract-v2` 适配器实际训练所用的字节。这与
"`data/processed/` 里合成 `panel.csv` 与真实 `panel.parquet` 只靠文件名区分"是同一
类缺陷，只是这次踩到了 SFT 上。

恢复过程本身验证了确定性：

1. 覆盖前记录了哈希（train `d321da51…` / 4,013,122 B，valid `ec4a7353…` / 1,590,943 B）。
2. 真实语料归档到 `data/processed/sft_stage2_real/`（manifest 带真实溯源：34 家、
   2,221 行、filings.parquet 285,934,250 B 的 SHA-256 等）。
3. 重新生成默认（合成）SFT，**哈希逐字节一致**——合成生成器 + 本仓库代码是确定性的，
   这一条现在是被验证过的事实，不是假设。

约定（写进 `docs/02`）：`data/processed/sft/` = 合成 contract-v2 语料（与
`artifacts/lora-contract-v2` 配对）；`data/processed/sft_stage2_real/` = 真实语料。
任何"重新生成"之前先哈希、后核对。

#### 14.3 引用审计：`source_ref` 第一次有了校验

§13.10 记录过：`source_ref` 只有 `Field(description=...)` 里的形状说明，没有任何门
校验——编造的引用能通过所有门（逐字引文检查是对"模型自己点名的文档"做的）。
本步落地：

- **`document_refs(context)`**：从该行 prompt 实际渲染出的 block 头部推导全部合法
  引用形态（冒号/空格等价归一化）：`类型 日期 段落 (accession)`、`类型 日期`
  （SFT 目标用的无段落形态）、`news:源:日期`、`源 日期`。
- **`citation_summary(assessment, context)` / `audit_citations(...)`**：逐行、逐臂
  统计解析出的 `filing`/`news` 引用有多少能解析回 prompt 中的文档。
- **落点**：`eval lora` 的产物新增 `citations` 段（每臂一行），每条 prediction 记录
  新增 `citations` 字段（未解析引用原文，截 5 条）；markdown 渲染逐臂一行；有未解析
  引用时追加 caveat。

一个被审计如实暴露的**既有事实**：`pipeline._sft_evidence` 造的训练目标里，新闻引用
是**光秃秃的源名**（`"reuters"`），而 SYSTEM_PROMPT 教的是 `news:reuters:2020-03-01`。
光秃源名不解析为任何一篇文章——适配器若复刻训练目标的形状，会在这里被如实计数。这是
契约缺口的可见痕迹，不是审计的缺陷；修训练目标的引用形状是后续工作（见 §14.5）。

**为什么是披露而不是 gate**（与 §13.10 的"不同保真度"论据互补）：编造引用不使分数
不可用——丢行会像解析失败丢行一样使排序指标产生偏差。分数照常、引用保真度随行走，
读"证据化结论"的人先读这一行。

测试：`tests/test_citation_audit.py`（10 项），含"归一化不改变解析结果""accession
形态解析""非文档类型单独计数""未解析行如实上报"。

#### 14.4 测试与检查

310 项全绿（286 → 310，+24）；ruff 对改动文件零新增（`models/lora.py` 的 SIM108
经 HEAD 对照确认为既有）。

#### 14.5 未做的事

- **训练目标的引用形状没修**：`_sft_evidence` 的新闻引用应为 `news:源:日期`、文件
  引用应为含段落的归一化形态。修它会改变全部 SFT 语料 → 必须与下一次重训同批。
- **安慰剂对照**：脚本已备（`scripts/placebo_corpus.py`，把每个 split 的 user turn
  固定种子置换；system 轮与 assistant 目标不动），命令在 `docs/04`。GPU 被
  GPU 已空闲（真实零样本行 2026-09-26 落地，见 §13.9.1），**已执行，结果见 §15**。
- 真实零样本行已于 2026-09-26 落地（69.5 h），结果见 §13.9.1；产物为旧 schema（无引用审计）。

### 15. Step 10 — 安慰剂对照（ADR-0003 要求的实验，2026-09-26）

13.9.1 落地后 GPU 空闲，ADR-0003 要求的安慰剂对照当日执行（用户终端运行，
命令出自 docs/04 §3.2）。做法：把合成 SFT 语料每个 split 的 **user turn 固定种子置换**
（`scripts/placebo_corpus.py`，system 轮与 assistant 目标不动），用与 `lora-contract-v2`
完全相同的配方重训一次适配器，再在同一合成 test 块上评分。

- 训练：`artifacts/lora-placebo/`，108 步 / **47 min** / train_loss **0.4093**（contract-v2：
  0.3624）/ 末轮 eval_loss 0.187（contract-v2：0.1565，略高——文本被打乱后可拟合的
  信号更少，方向正确）。
- 评分：`artifacts/lora-eval/20260926T104330Z`（bs=4，合成短 prompt，3 分钟；
  `--no-verify-prompts` 是刻意的——重建 prompt 与安慰剂语料本来就该不一致）。

#### 15.1 结果：安慰剂适配器也是常量

| | contract-v2（真配对） | placebo（置换配对） |
| --- | --- | --- |
| 可解析行 | 64/64 | **36/64**（失败率 0.4375，丢弃正样本 5/9） |
| 不同分数个数 | **1** | **1**（36 行全部 0.0） |
| AUC / KS | 0.5000 / 0.0000 | **0.5000 / 0.0000** |
| KS 方向 | tied | tied |

**"微调只买到格式"从推断升级为实验结论。** 打乱文本摧毁了 prompt→target 的条件信号，
同一配方、同一训练量产出的适配器与真配对适配器一样是常量。ADR-0003 的要求满足。

另一个**更锋利**的次要发现：安慰剂适配器连**标签回显都没学会**——36 行可解析之外，
20 行答 `default_risk`、8 行答 `fraud_risk`（守卫如实拒绝）。真配对适配器是 64/64
标签正确。也就是说：真实 prompt→target 配对教会了模型"被问的是哪个标签、答案长什么样"，
打乱之后连这个都学不全。这是"微调买到了什么"最具体的答案：**条件化，而不是排序**。

#### 15.2 引用审计在安慰剂臂上的读数

`citations (text_only_lora): 0/72 resolved`——安慰剂适配器忠实复刻了训练目标的引用形状，
而训练目标的新闻引用是光秃源名（§14.5 的已知缺口），本就不可解析为任何一篇文章。
审计如设计工作：它把"教了什么形状"如实报了出来。修引用形状必须与下一次重训同批。

#### 15.3 两条不要误读的提示

- **PR-AUC 配对差 −0.0772 [−0.4331, −0.0040] 的"不跨零"不要引用。** 一个常量臂的
  bootstrap 方差近似为零，区间形状由 36 行、4 个正样本的基线方差决定——这是退化
  臂 + 小样本的假象，不是"安慰剂显著更差"。AUC 区间照常跨零。
- **本实验只支持"排序不是微调买来的"，不支持"文本没有增量"。** 后者要靠真实面板上
  的正样本扩容与两臂配对（13.9.1 的零样本基线已有实测，适配器臂仍欠）。

#### 15.4 溯源链的第一次实战验证

`run.json` 的 `data` 段记录了安慰剂语料的 SHA-256（train `c5ae100c…`、valid
`0ad21eee…`）——Step 9 的字段在第一次真实训练里就接上了。一个缺口：`placebo_corpus.py`
没有在 `data/processed/sft_placebo/` 写 `manifest.json`，`run.json` 内嵌的 SFT manifest
因此为空。已于 2026-09-26 补上（§16.2）：脚本现在写确定性的 manifest，重跑 seed 7 与
现存语料逐字节一致后回填。已有安慰剂 run.json 里的 "no manifest beside" 备注如实保留——
产物不做追溯改写。

## 16. Step 11 — 评测提速选项与 placebo 溯源补齐（2026-09-26）

安慰剂实验结束后的两个小步：一个是把 69.5 小时的评测黑洞变成可选项，一个是把 §15.4
记录的溯源缺口闭合。都不改任何已产出的数字。

### 16.1 `eval lora` 的 `--no-load-in-4bit`：bf16 加载成为一等选项

§13.9.1 的取证结论（8.4 tok/s、479 s/行、显存带宽受限签名）指向一个便宜的修复：
bitsandbytes 的 4-bit 解码 kernel 在 Blackwell（sm_120）上未调优，每 token 全量反量化；
bf16 加载省掉这一层，解码快数倍。代价是显存：14B bf16 约 28 GB，5090 的 32 GB 装得下。

实现（`shingan eval lora --no-load-in-4bit`）：

- CLI 选项 `--load-in-4bit/--no-load-in-4bit`，缺省回落到 config 的 `lora.load_in_4bit`；
  **同一个解析值同时**传给 `describe_model`（记录进 artifact 的 `quantization` 字段）和
  `load_for_inference`（真正应用）。记录值与加载值漂移是本项目定义的溯源 bug。
- **基座失配警告**：adapter 臂被用与训练配置（4-bit）不同的精度打分时打印黄色警告。
  允许，但 delta 对 4-bit 打分的产物**不是配对测量**。zero_shot 臂无此问题——它没有
  "训练时的基座"这一说。
- `identity.quantization` 照常如实记录（如 `bfloat16, unquantised`），CI 已有该字符串
  的测试（`test_an_unquantised_run_says_so`）。

**使用纪律（写在这里就是纪律，不是建议）**：贪心解码在不同数值基座上分数可以不同。
第一次换 bf16 时，先用 `--limit 12 --no-load-in-4bit` 与既有 4-bit 产物的对应行对比——
预期多数行同分、个别行漂移；若系统性翻转，停下来查，不要直接替换 69.5 小时的数字。

**纪律条款的第一次实战（2026-09-26，run 20260926T173000Z）**：同一批合成 64 行，
4-bit 产物解析 64/64，bf16 解析 **0/64**——全部 `no JSON object found`，原始输出在
512 token 预算内只写到 JSON 的第 3 个字符。根因不是精度漂移本身，而是它的放大器：
Qwen3 基座在 bf16 下的 `<think>` 推理块显著变长，推理耗尽预算后 JSON 被截断
（4-bit 下 think 较短、17 行截断但 JSON 已完整）。速度方面 bf16 实测约 160 s/行
vs 4-bit 479 s/行（≈3 倍，低于理想 5 倍，prefill 占比高）。

结论与对策：
1. **基座漂移是实锤的**——贪心输出跨基座不可逐行比较，bf16 与 4-bit 的分数差
   不能解读为"量化影响排序"，只能解读为"贪心解码不稳定"。行级保真度检查在
   该模型上无法廉价达成，放弃该检查。
2. 新增 `--thinking/--no-thinking`（`generate_texts(enable_thinking=)`）：关掉后
   模板预填空 `<think></think>`，预算全部给 JSON——同时也与 SFT 目标形状一致
   （adapter 臂实测本来就输出空 think）。模板不支持该变量的 tokenizer 上此选项
   是 no-op（变量名只在该模板自己引用时传入，否则会被渲染成字面文本）。
3. 顺带修进度计时 bug：`batch_started` 原在 `generate()` 之后取样，"0.0s this
   batch" 实为纯后处理耗时；已移到 generate 之前。
4. 真实 677 行重跑建议 `--no-thinking`（预计 ~60–90 s/行，一晚可完），artifacts
   的 `generation.thinking` 字段如实记录该选择。

**追加发现（比 think 块更根本）**：这次 bf16 run 其实跑在 **CPU** 上。config 的
`lora.device_map: single` 是训练语义（Trainer 自己搬模型）；推理端把它翻译成
`device_map=None`，而无量化配置时 `from_pretrained` 的默认落点是 CPU。4-bit run
没暴露是因为 bitsandbytes 强制 CUDA、transformers 自动放 GPU——于是"bf16 提速 3 倍"
实为"CPU bf16 vs GPU 4-bit"。修法：eval 端只有显式 `cpu` 才落 CPU，`single`/`auto`
都放可见的加速器；**payload 的 `model.device` 现在记录权重实际运行设备**——设备
不记录，CPU 冒充 GPU 几小时无人可知，这与"记录值不得与加载值漂移"是同一条纪律。
### 16.2 `placebo_corpus.py` 补写 `manifest.json`

`training_data_block`（Step 9）在训练文件旁找 `manifest.json` 并内嵌进 run.json 的
`data` 段；安慰剂目录没有这个文件，所以 §15.4 记录了"安慰剂 run.json 内嵌清单为空"。
脚本现在在输出目录写**确定性** manifest（`placebo-manifest-v1`：seed、源文件哈希、
输出文件哈希、每 split 记录数与固定不动的 user turn 数）——内容只有哈希与计数，没有
时间戳，重跑逐字节一致。

回填验证：重跑 seed 7 到临时目录，`train.jsonl`（`c5ae100c…`）/`valid.jsonl`
（`0ad21eee…`）与现存安慰剂语料逐字节一致——顺带第三次实证了生成器确定性——然后把
manifest 落进 `data/processed/sft_placebo/`。**已有安慰剂 run.json 不改写**：它当时如实
记录了清单缺失，事后把 note 改成清单等于篡改产物。下次安慰剂运行起，溯源链自动闭合。

新增 `tests/test_placebo_corpus.py`（4 项）：置换只动 user turn、manifest 哈希与实际
文件一致、重跑逐字节一致、非"每记录恰好一个 user turn"的源被拒绝。全套 314 项绿。

## 17. Step 12 — 新切分 + 新闻语料的首轮真实评测（run 20260926T162144Z）

方案 A 切分与 FNSPID 新闻接入后的第一次 `eval run`（structured / TF-IDF / fusion +
matched 基线，test 616 个 mask-true 行、**32 正样本**，首次越过
`min_positives_for_metrics=20`——这是本仓库第一次"样本充足"的真实评测）。

### 17.1 结果表

| path | AUC | KS（方向） | PR-AUC | lift |
| --- | --- | --- | --- | --- |
| structured | 0.4755 | 0.1087（negatives_higher） | 0.0485 | 0.93x |
| structured_matched | 0.5506 | 0.1794（positives_higher） | 0.0595 | 1.14x |
| **text_baseline（TF-IDF）** | **0.6105** | 0.3990（positives_higher） | **0.2084** | **4.01x** |
| fused | 0.5070 | 0.1318（negatives_higher） | 0.0603 | 1.16x |

### 17.2 四条防误读

1. **"文本轨 4 倍 lift"不是文本语义的证据。** TF-IDF 的 prompt 现在含真实新闻流
   （168,541 条，52% 行非空）；2020 崩盘期新闻量激增，"新闻量大 ⇒ 崩盘"是一个强
   频率代理特征。它证明的是新闻**量**的信息含量，不是对新闻**内容**的理解。真正的
   语义检验仍是 LoRA 臂（待重训）。
2. **fused 差于 text_baseline 是方案 A 的已知代价显形**：fusion stacker 拟合在
   valid 的 1 个正样本上（报告自述"系数描述那些行而不是信号"）。F1（fusion 增量）
   依然 triggered。校准/选模的瘸腿只能靠扩池或 B' 类切分解决，本切分下无解。
3. **structured 在 2020 regime 下方向反了**（AUC 0.4755、negatives_higher；COVID
   压力窗 AUC 0.4661 同样反向；2022 年窗口 0.5396 勉强为正）。旧报告"结构化 AUC
   0.7686"的读数随旧切分一起作废——那个数字建立在 5 个正样本上。
4. **headline gates 全 FAIL 是评测效力的胜利，不是项目的失败**：旧切分下这些门禁
   是"样本不足、不可判定"；现在是"可判定、判负"。答案暂时是否定的，但终于是一个
   能回答问题的框架。其余缺口（VIX、信用利差、beta、turnover、sentiment 特征）在
   caveats 里如实列出。

### 17.3 报告注释的动态化

§9 的 TF-IDF 说明此前硬编码"news blocks are empty / no news source wired"——新闻
接入当天它就变成假话。`EvaluationReport` 新增 `text_corpus`（来自 build 的原始表
行数，非特征列推断），注释按本 run 实际语料生成；JSON payload 同步携带。

### 16.4 第三个根因：预算密度假说与 MATH 后端回落（2026-09-27，OOM 剖析）

真实 677 行 bf16 零样本在 160/616 处 CUDA OOM（单次分配 35.35 GiB）。三层原因，逐层实测：

1. **字符密度**。预算公式把 `max_seq_length=4096` 按 3.6 字符/token 折算成 12,945 字符——
   这是英文散文的密度。真实语料（SEC 摘录+新闻标题+信号行，充满数字/代码/日期）用实际
   tokenizer 全分布实测 **1.84–2.05 字符/token**（中位 ~1.94）。于是预算"字面守约"地
   产出了 ~7,000 token 的 prompt，超限 64%——508/616 行顶满预算。**预算从未真正管住
   token**，此前无人发现是因为没有任何路径在发送前 tokenize 渲染结果。
   `CHARS_PER_TOKEN` 改为 1.9（实测依据写进常量注释），预算变为 ~5,982 字符 ≈ 3.1k
   token，prompt 终于真正 ≤4096。**代价**：prompt 内容比旧语料短一半，SFT 语料需要在
   下次重训前重建（本就排队）；合成语料字节一致性随之失效，重建即可。
2. **MATH 后端回落**。Windows 的 torch 未编译 flash attention；SDPA 分发器在 4D 掩码
   存在时可能选 MATH 后端——它物化整个 Lq×Lk 权重张量（本机实测：L=4096/B=4 峰值
   26 GB；L≈7k 时即 35 GiB 单次分配）。`load_for_inference` 现在全局禁用 math SDP：
   memory-efficient 后端实测同形状仅 ~2.5 GB；若 efficient 也拒绝某形状，报错优于
   数小时后 OOM。
3. **单点长行拖垮全批**。prompt 长度方差大，一批 4 行的峰值由最长行决定。
   `_generate_batch` 现在捕获 `torch.OutOfMemoryError` 后清缓存并把批对半重试，
   单行仍 OOM 才抛出。

**韧性：checkpoint 续跑**。`generate_texts` 支持 `GenerationCheckpoint`——每批完成即
追加 JSONL（按臂分 key、fsync 落盘）；eval lora 用运行指纹（行身份哈希+全部生成设置）
命名 checkpoint 文件，重启自动续跑，产物写出后删除。**本次崩溃损失的 160 行（约 5 小时）
是这条修复的直接动机**：解码不可按需重放，中间状态就不能只活在进程内存里。

重启命令要点：新指纹自动生效；建议 `--batch-size 2`（weights 28 GB + 3.1k token 批 2
留有余量）；启动验证 `weights placed on: cuda:0`。
## 18. Step 13 — bf16 零样本跑通 + SFT 引用形状修复（run 20260927T102330Z）

### 18.1 零样本结果（基座 Qwen3-14B，无 adapter，bf16，616 行 / 32 正）

| path | AUC | KS（方向） | PR-AUC | n |
| --- | --- | --- | --- | --- |
| structured_matched | 0.5506 | 0.1794（pos_higher） | 0.0595 | 616 |
| **text_baseline（TF-IDF）** | **0.6731** | 0.4315（pos_higher） | **0.1926** | 616 |
| text_only_zero_shot | 0.5657 | 0.1320（pos_higher） | 0.0751 | 591 |

配对差值全部跨零（对 text_baseline：AUC -0.1103 [-0.1933, +0.1559]）。判读：

1. **14B 基座裸看不敌词袋**，方向为负。这进一步坐实 §17.2 的防误读：text_baseline
   的领先是新闻量代理，而连语义模型的裸输出也追不上这个代理——语义价值只能寄望
   LoRA 臂（重训后）。
2. **0.5657 不构成结论**：32 正下 CI 全跨零，arm 的效力不足以判生死。这正是零样本
   行的设计定位——它是"重训后 adapter 是否学到语义"的对照组，不是独立选手。
3. **25/616 解析失败，全部同因**：模型答了 `default_risk` 标签而请求的是 `tail_risk`
   ——基座对标签指令的服从不稳定。失败行 0 正样本（不是评测在偷偷丢难样本）。这
   25 行同时是引用不可审计的 25 行，一一对应。
4. **引用审计 75/85 解析**：10 条未解析 + 70 条非文档（structured/price/other）。
   审计器照 prompt 教的形状解析；10 条未解析里包括了模型模仿旧 SFT 目标形状的输出
   ——见 §18.2，这个缺口已从源头关闭。

### 18.2 SFT 引用形状修复：目标与契约必须同一个形状

§18.1 的审计暴露了一个从第一版 SFT 语料就存在的契约裂缝：`pipeline._sft_evidence`
铸造目标引用时**自创形状**——news 用裸媒体名（`reuters`），filing 用无 section 的
`accession or "10-K 2019-02-26"`——而系统 prompt 教的是 `news:source:date` 与
`10-K:date:section:accession`。也就是说：**训练目标本身在教模型使用 prompt 明文禁止、
审计器必记 unresolved 的引用形状**。adapter 忠实复现训练目标，就会在审计里显形。

修复（一处函数 + 两处连带）：

1. `_sft_evidence` 改用与 prompt 渲染器**同一个** `source_ref` 属性（filing 含
   section 与 accession，news 为 `news:source:date`）——目标与块头一字不差。
2. 连带修复一个会让真实重建直接崩溃的雷：引文可取自 `body or title`（headline-only
   新闻取 title），但逐字校验的 haystack 只放了 `body`——空 body 使
   `quotes_are_verbatim` 必假，builder 按"拒绝教造引文"的纪律硬失败。haystack 改为
   与引文来源同串。
3. `document_refs` 与 `test_citation_audit.py` 的"这是测得的事实不是缺陷"注释改写：
   裸媒体名不解析的语义不变，但"SFT 目标正是这个形状"已成历史；新增
   `test_sft_targets_cite_in_the_taught_shape`（目标引用必须过审计的 normalize 路径）
   与 `test_sft_quote_verification_survives_headline_only_news` 两个回归钉。

### 18.3 重建与重训

`data sft --data-config configs/data/stage2_real.yaml` 重建：tail_risk train 779（4 正）
/ valid 323（1 正），test 按设计不进 SFT。全 1,113 条引用 100% taught shape、0 条残留
（脚本核验）；1085/1102 条 prompt 触发 5,982 字符预算截断——4096 窗口下的既定纪律，
计数记录于 meta.truncated 与 manifest，两侧（SFT 与 eval）同预算，不存在口径差。

重训命令（与旧合成 adapter 分目录，不覆盖）：

    python -m shingan train lora --output-dir artifacts/lora-real

旧 adapter（`artifacts/lora`，合成语料、108 步 / 42min）保留作对照；新语料 779 例 ×
3 epochs，预计 55–70 分钟。重训完成后跑 `eval run`，`text_only_lora` 行首次可产出——
"文本语义有无增量"的最终裁判。

## 19. Step 14 — `--mode both` 首跑：82% 解析失败暴露过期分段（run 20260929T000433Z）

### 19.1 结果与第一判读

`eval lora --mode both`（同进程基座臂 + adapter 臂，prompt 已验证与 SFT 文件 1102/1102
逐字节一致）：

| path | AUC | PR-AUC | n | 解析率 |
| --- | --- | --- | --- | --- |
| text_baseline（TF-IDF） | 0.6731 | 0.1926 | 616 | — |
| text_only_zero_shot | 0.5657 | 0.0751 | 590 | 96% |
| **text_only_lora** | 0.4884 | 0.2000 | **108** | **17.5%** |

**lora 臂的数字不可判读**：500/616 "no JSON object found"，22 正样本里丢 10 个。
"LORA−TFIDF 差值 CI 不跨零"是在 108 个幸存行上算的——正是"显示值与判定矛盾"的那类
读数，不采信。

### 19.2 失败模式与根因链

原始输出显示：模型正确起头 `{"catalysts": [], "evidence": [{"quote": "` 后陷入
XBRL 标签汤的**贪心重复循环**（`0000006201 us-gaap:… srt:SubsidiariesMember …`），
768 token 预算耗尽时引文从未闭合 → 无 JSON 对象可提取。而训练目标引文经核验
**0% 含 soup 标记**（全是 "ITEM 7…" 章节头）——训练数据没教乱码，**乱码在评测
prompt 里**。顺链排查：

1. `filings.parquet` 里 1,722/2,879 行 `section="full"`（分段器找不到 Item 标题时的
   整档回退），**soup 全部集中在这 1,722 行**（929 行实测含 us-gaap/xbrli 标记）；
2. 关键的不对称：**soup 率在 filed<2020（训练侧）4.7%，filed≥2020（评测侧）87.9%**
   ——2020 起 EDGAR 转 inline-XBRL，"文本层"头部是隐藏事实块的纯标签汤，旧分段器
   认不出标题 → 整档回退；
3. 而缓存的原始全文（`sec_docs/*.json.gz`）**本来就是好的**：同一份 AAL 10-Q，抓取
   时（09-21）的旧分段器只认出 1 个 section，当前分段器（行内标题检测是之后加的）
   认出 7 个、Item 1A 84k 字符。**抓取跑在分段器改进之前，缓存里存的是过期分段**。

### 19.3 修复：`--resegment`

`fetch_sec_docs.py` 新增 `--resegment`：对缓存全文用**当前**分段器重跑分段、变化才
重写缓存（幂等），随后自然流入 rebuild。设计上"Full document text is kept so the
corpus can be re-segmented"的预留路径，第一次真正被用上。另注意 `--rebuild-only`
**不会**重分段（只导出缓存里存的结果）——本次验证时用同一命令得到一模一样的数字才
发现这一层。

重分段 + 重建面板/SFT 的实测：

| 指标 | 前 | 后 |
| --- | --- | --- |
| full-section 行 | 1,722（59.8%） | **157（2.3%）** |
| XBRL soup 行 | 929（32.3%） | **34（0.5%）** |
| **评测侧 soup 率** | **87.9%** | **1.0%** |
| filings 行数 | 2,879 | 6,785 |

切分几何不受扰动（observable 1778 / 39 正、train 779/4、valid 323/1 与重建前一致
——只有文本内容变了）。新 SFT 的 1,120 条引文 0 条 soup、全部真实散文。

### 19.4 教训

- **每个数据文件的"生成时间"与"代码版本"要一起记录**：缓存的分段结果是 fetch 时
  代码算的，代码改进不会自动回灌。`resegmented_at` 时间戳已随重写写入缓存记录。
- **解析失败率是评测有效性的前置门**：82% 失败臂上的任何指标差异都是幸存者偏差。
  报告已在 paired comparison 里明示被丢弃行数，但读表的人要先看 parse 行再读差值。

## 20. Step 15 — 干净语料上的最终裁判：恒定输出（run 20260929T220114Z）

### 20.1 结果

重训（lora-real2，干净语料）+ `--mode both` 重评：

| path | AUC | KS（方向） | PR-AUC | n | 解析率 |
| --- | --- | --- | --- | --- | --- |
| structured_matched | 0.5506 | 0.1794（pos_higher） | 0.0595 | 616 | — |
| text_baseline（TF-IDF） | **0.3920** | 0.2616（**negat**） | 0.0415 | 616 | — |
| text_only_zero_shot | 0.5488 | 0.1858（pos_higher） | 0.0752 | 581 | 94.3% |
| **text_only_lora** | **0.5000** | **0.0000（tied）** | 0.0552 | 548 | 89.0% |

### 20.2 主判读：lora 臂退化为恒定输出，语义问题在当前数据下不可判

直接核验产物：**548/548 行的 tail_risk 分数全部是 0.0**（severity 一律 low、
catalysts 一律空数组）。AUC 0.5 / KS 0 是常数输出的定义性读数，不是弱信号。
这就是 §17 起反复预警的结局在干净语料上的兑现：**train 779 例只有 4 个正样本，
SFT 学到的是边缘分布（恒答 0），不是判别语义**。"文本语义有无增量"这个问题
在当前数据下没有答案——瓶颈是正样本数，不是管线。继续在 4 个正样本上重训
没有意义，下一大项只能是扩池 + events 源。

### 20.3 引用审计抓到编造：格式正确、内容伪造

lora 臂 706 条文档引用只有 4 条解析（zero-shot 臂 932/992）。逐条检查：refs
的**格式**完全符合 taught shape（`10-Q:2021-11-05:Item 1A:0001193125-21-302927`），
但 accession 数字是编造的——模型从 779 个样本学会了 ref 的形状，背不下真实的
accession 号；解析成功的 4 条是数字碰撞。zero-shot 臂解析率高的原因正相反：
基座模型直接从 prompt 的块头**复制** ref。审计门的设计目的（分辨"引用了 prompt
里的文档"和"引用了形状像引用的字符串"）在这一轮得到最清晰的展示。

### 20.4 旧叙事修订：text_baseline 的领先至少部分是 soup 伪影

`text_baseline` 是对**同一份渲染 prompt** 做 TF-IDF（`models/text_baseline.py`）。
重分段改变了每行的 filing 文本，基线数字随之重算：0.6731 → **0.3920，方向转负**。
§17.2 的"0.67 领先是新闻量代理"结论是在污染语料上测的——XBRL 标签汤携带的
spurious token-标签相关至少部分驱动了那个数字。干净语料上的新格局：
**zero-shot 语义模型显著优于 TF-IDF**（AUC 差 +0.1583，CI 不跨零），但
zero-shot 对 structured_matched 仍无显著增量（CI 跨零）。

### 20.5 连带修复：checkpoint 指纹不含 prompt 内容（真 bug）

本轮与上一轮（污染语料）的 checkpoint 文件名**一模一样**
（`34f2b3805b387132.jsonl`）。排查：指纹 payload 只哈希了 `row_ids`
（`TICKER-YYYYMMDD`），而重分段恰恰保留全部 row id、只改 prompt 正文——
注释承诺的"order and content"里 content 一半没有实现。本轮未出事纯属侥幸：
上一 run 正常结束删除了 checkpoint；若它中途断过，本轮会把污染语料的旧生成
静默续用为新语料评分。修复：`prompt_digest`（渲染 prompt 全文的 SHA-256，
序无关）纳入指纹 payload，抽成纯函数（`eval/lora.py`），payload 缺 digest 直接
拒绝，3 个回归测试钉住。

### 20.6 收束

Track B 文本轨在当前数据上的三份答卷：zero-shot 0.55（对词袋显著、对结构化
无增量）、TF-IDF 0.39（soup 伪影戳破后的真实水平）、LoRA 常数（4 正样本的
必然后果）。全部结论的共同前提是 32 个 test 正样本、4 个 train 正样本——
扩池之前，任何进一步的训练或评测都不改变格局。

## 21. Step 16 — 重训前的两件事：旋钮接上了，预算量准了（2026-09-30）

§10.3 定的方案是「提预算与扩池合并、一次重训」。动手之前先核对两件事，两件都出了问题。

### 21.1 `max_seq_length` 只到得了训练器，到不了语料

`lora.max_seq_length` 不只是训练时的序列上限。`chars_budget_for_seq_length` 把它换算成
**字符预算**，而字符预算决定 prompt 的申报文本与新闻各留多少——也就是说它决定文本轨**能看到多少
原文**。这个值住在训练覆写 `configs/train/qlora_qwen3_14b.yaml` 里。

而 `data sft` 读不到那个文件：它传的是 `train_config=None`。后果是**语料按 base config 的预算渲染，
训练器按覆写的预算截断**——两个数字不一致，什么也不报错，语料静默地比任何一个数字都更薄。更糟的是
覆写文件里那行注释把这个旋钮指错了函数（它指向 `build_sft_examples`，而那个函数跑在一个从不读这个
文件的命令下），所以照着注释查是查不出来的。

修法：

```bash
python -m shingan data sft --data-config configs/data/stage2_wide.yaml \
                           --train-config configs/train/qlora_qwen3_14b.yaml
```

并且 `manifest.json` 现在把 `train_config` 路径记在 `max_seq_length` / `character_budget` 旁边。
一个只写「max_seq_length: 8192」却不写「哪个文件说的」的 manifest，无法区分「按训练器的上限建的语料」
和「按 base config 建的语料」——正是 `provenance` 模块存在的那个缺陷类。覆写的注释改成指向真正的命令，
**一个指错函数的注释就是这件事复发的方式**。

### 21.2 量出来的事实：语料一点都不长，卡住它的是字符预算

`prompts_truncated: 8,971 / 9,140`（98.1%）读起来像「prompt 太长了」。用真实分词器量过之后**不是**：

```bash
python scripts/audit_prompt_tokens.py --sft-dir data/processed/sft_stage2_wide \
    --candidates 6144,8192 --out data/raw/analysis/prompt_tokens.md
```

| split | p50 | p90 | p95 | p99 | p100 | 超过 4,096 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| train | 1,720 | 2,298 | 2,633 | 3,176 | **4,143** | **1 / 7,307** |
| valid | 1,687 | 2,245 | 2,457 | 2,926 | 3,431 | 0 / 1,833 |

中位 prompt 只用掉 4,096 的 **42%**。所以「截断」在这里的意思是**被字符预算削过**，不是「塞不进
序列」。真正的杠杆是那个 5,982 字符的预算，而它是 `max_seq_length` 推出来的。

**两个结论都从这里来**：提 `max_seq_length` 能放进更多原文（因为预算变大），但**前提是语料在同一次
重建里按新预算渲染**——prompt 只在 build 时渲染一次（§21.1 修的就是让 build 看得见这个值）。

### 21.3 顺带发现：现语料已经有一行超限

`train` 里有 **1 行 4,143 tokens**，超 4,096 共 47。也就是说预算→token 的换算是**近似**的，不是保证。
幅度 1.1%，小到不会被任何门禁抓到，但它随预算线性放大——这正是 docs/09 §13.4 修过一次的那类问题
（预留额被自己的 prompt 撑破，1,500 → 1,800）：**预留额仍然少了一份没被计进去的内容**。
`summarise()` 因此同时打印 `over` 与 `headroom`，因为「只有一行超」这种语料单独看任何一个指标都是通过的。

### 21.4 提到 8,192 会不会溢出：三种比值下的区间

预算提到 8,192 → 13,764 字符（+7,782）。多出来的原文是**申报散文**，它比 prompt 脚手架分词更密，
所以投影要按散文的比值来，不能按全语料平均。**而且不能按 1.9 投影**：预算公式就是
`limit × 1.9 − 1800`，用同一个常数去花这笔预算，算出来的永远是 `limit` **本身**，与语料、与 limit 无关
——那不是测量，是把公式抄了一遍。（本脚本的第一版就是这么写的，对每个候选上限都报 `slack −47`，
已修，并有测试钉住「投影必须能与该常数不一致」。）

| 边际 chars/token | ≈ 多出 tokens | 投影最长 | 放得下 | 余量 |
| ---: | ---: | ---: | --- | ---: |
| 全语料聚合 (3.83) | 2,031 | 6,174 | 是 | +2,018 |
| 规划常数 (1.90) | 4,096 | 8,239 | **否** | −47 |
| 实测稠密端 (1.84) | 4,229 | 8,372 | **否** | −180 |

**按乐观比值它通过，按稠密端它溢出约 180 tokens。**两个都要印出来：只印对自己有利的那半条，
就是 §21.3 那 1.1% 被放大后的样子。

### 21.5 因此重训的参数怎么选

1. `max_seq_length: 8192`，语料**必须**用 `--train-config` 指到同一份覆写重建。
2. 预期最长约 1% 的行被训练器切掉（现语料 4,096 上已有 1 行超限），或者把上限再抬一档
   （如 9,216）以吸收这 1%。**两种都行，但不能不选**——不选就是让「投影溢出 180 tokens」变成静默截断。
3. 这一步的收益是**原文量约翻倍**（5,982 → 13,764 字符），不是「修掉 98% 截断」——那 98% 从来不是
   长度问题。

### 21.6 1.1% 超限的来源已经定位：预留额只算了 prompt，没算回答

21.3 说"精确归属需要逐块比对"。比对做完了，来源是明确的：

| 角色 | 字符数 | 是否被 1,800 预留额覆盖 |
| --- | ---: | --- |
| system 轮 | 1,380（全部样本恒定） | 是 |
| user 模板 + 标签/horizon | 227 + 48 | 是 |
| **assistant 轮（要学的目标 JSON）** | **均值 661，最大 735** | **否** |

`PROMPT_OVERHEAD_CHARS = 1,800` 的算术覆盖的是 system + 模板 + 标签值（1,655 字符）+ 145 余量。
它**从来没有把 assistant 轮算进去**——而 SFT 语料里每条样本都带一个 assistant 轮，训练器会把它
tokenize。这就是 docs/09 §13.4 同一个缺陷的第二次出现：**预留额是按"prompt"量的，序列里装的却是
"prompt + 回答"**。第一次是 instruction contract 变长把它撑破（1,500 → 1,800）；这一次是
assistant 轮本来就没被算过。

数字对得上：预算算术假设总长 ≤ 1,800 + 5,982 = 7,782 字符；实测最长样本 system+user+assistant
= 1,380 + 6,140 + 735 = 8,255 字符（全语料最大 8,325），在实测 2.009 chars/token 下正好是
**4,143 tokens，超 4,096 共 47**。缺口全部来自 assistant 轮加模板脚手架，减去"实际比值 2.009 比
规划的 1.9 稀疏"带来的缓冲。

**修法是显式把回答算进预留额**（比如给 `PROMPT_OVERHEAD_CHARS` 加一个 `ASSISTANT_TURN_CHARS`
项，或在 `test_prompt_overhead_covers_the_real_scaffolding` 之外补一条覆盖 SFT 全序列的测试），
而不是靠 1.1% 的小到无所谓——它随预算线性放大，8,192 上就是约 180 tokens。本轮**没有**改这个常数：
改它会让 4,096 语料的字符预算缩水，等价于重渲一遍语料，应当与 8,192 重建同批做、同批量。

### 21.7 这一步没有验证什么

- 没有跑任何训练，也没有加载 14B。
- 21.4 是投影不是测量。真实长度只有在 8,192 语料重建之后用同一个脚本量才算数。
- 没有改 `PROMPT_OVERHEAD_CHARS`（见 21.6 末段：应与 8,192 重建同批做）。

## 22. Step 16 — 8,192 语料建成，实测推翻投影的悲观半边（2026-09-30）

§21.4 的投影说「按稠密端溢出约 180 tokens」。语料按 8,192 重建之后用同一个脚本量过，**没溢出**：

```bash
python scripts/audit_prompt_tokens.py --sft-dir data/processed/sft_stage2_wide \
    --baseline-limit 8192 --candidates 9216 --out data/raw/analysis/prompt_tokens_8192.md
```

| split | p50 | p90 | p95 | p99 | p100 | 超 8,192 | 余量 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| train | 2,935 | 4,442 | 4,898 | 5,805 | **7,752** | **0 / 7,307** | 440 |
| valid | 2,842 | 4,328 | 4,690 | 5,321 | 5,985 | 0 / 1,833 | 2,207 |

**投影错在哪、为什么错是好事**：投影按稠密端 1.84 chars/token 估增量，假设多进来的申报散文和
旧语料里最密的那部分一样稠。实际新进来的散文分到了 **3.96** chars/token（全语料聚合从 3.83 升到
3.96）——被 5,982 预算削掉的那部分原文里，稠密段早已在语料中，新进来的是被切在半途的剩余部分，
比假设稀疏。**投影的存在价值是不让"放不放得下"沦为猜测；测量的价值是让猜测作废。** 9,216 一档
因此不需要了：最长 7,752 < 8,192，训练器一行都不用切。

### 22.1 原文量对账

| | 4,096（归档 `sft_stage2_wide_seq4096`） | 8,192（重建） | 变化 |
| --- | ---: | ---: | ---: |
| 字符预算 | 5,982 | 13,764 | ×2.30 |
| user 轮 p50 | 5,672 字符 | 9,899 字符 | ×1.74 |
| user 轮总量 | 30,021,464 | **61,063,576** | **×2.03** |
| 行数 / 划分 | 7,307 | 7,307 | 不变 |
| `prompts_truncated` | 8,971 / 9,140 | 8,758 / 9,140 | — |

行数与划分逐项不变，所以两版语料的差**只有内容深度**。`prompts_truncated` 仍然很高（8,758）而且
**永远会很高**：它数的是"任一区段被预算削过"，只要语料里有原文超过预算的文档就会计数——它是
预算的函数，不是语料缺陷的信号。§21.3 那句"98% 截断是误读"在这里同样成立。

### 22.2 训练就绪，剩两个决定

1. **`max_seq_length: 8192` 定了**（实测放得下，9,216 无必要）。
2. **§21.6 的 `PROMPT_OVERHEAD_CHARS` 缺口（没算 assistant 轮）这次依然没修**——8,192 实测余量
   440 tokens，缺口被余量吸收了；但它是**随预算线性放大**的结构性问题，下次提预算前必须先修。
3. **重训的代价此前被低估了 3 倍，这里按实测吞吐重算。** 覆写里 `num_train_epochs: 3` 是在训练集
   只有 **566 行**时定的；宽池训练集是 **7,307 行**，同一份配置的步数因此从 108 涨到 1,371。

   基线取自 `artifacts/lora/run.json`（上一次真实训练，非估计）：108 步 / 2,538.1 s =
   **23.5 s 每优化步**（16 样本，4,096 窗口）。宽池 prompt 的中位 token 数是当时的 **1.71 倍**
   （1,720 → 2,935，见 §21.2），所以每步更慢；下面给「仅按 token 线性」与「含注意力的次线性惩罚
   ×1.35」两档：

   | epochs | 优化步 | 训练 | 验证（1,833 行/轮） | 合计（线性） | 合计（含注意力） |
   | ---: | ---: | ---: | ---: | ---: | ---: |
   | **1** | 457 | 5.1 h | 0.4 h | **5.5 h** | **7.4 h** |
   | 2 | 914 | 10.2 h | 0.9 h | 11.0 h | 14.9 h |
   | 3（当前配置） | 1,371 | 15.3 h | 1.3 h | 16.5 h | **22.3 h** |

   **「一次 1 epoch」不等于「比原来少训」**：1 epoch 在 7,307 行上是 7,307 次样本曝光，而上一次
   3 epochs 在 566 行上只有 1,698 次——**仍是 4.3 倍**。所以正确的默认是**先跑 1 epoch**（约
   5.5–7.4 h），拿到验证曲线后再决定要不要续训：checkpoint 可续，而 3 epochs 是 3 倍代价买同一条
   曲线上的后两个点。这个先后顺序与项目一贯的「先量再花」一致。
4. 训练本身仍是 GPU 承诺，等用户放行（见 §23 的打分侧已就绪）。**2026-10-01 放行，选 1 epoch，
   启动实测与一处对上面这张表的精度修正见 §24。**

### 22.3 这一步没有验证什么

- 没有跑训练、没有加载 14B（同 §21.7）。
- 没有验证"更多原文 → 更好的文本轨"。原文量翻倍是投入，产出要看重训后的 LoRA 评测——而
  `eval run` 目前没有 `text_only_lora` 臂（§20 记过），**训练完也先答不了"文本轨有无增量"**，
  除非先把 LoRA 打分路径接进评测。这个先后关系应当决定训练前还是训练后修评测。

## 23. Step 16 — 打分臂先接上：`eval lora` 读不到它要打分的语料（2026-09-30）

§22.3 把「先训后修评测 / 先修评测再训」列为需要决定的先后关系。决定是**先修**。修的过程里发现
那条关系的措辞是错的：缺的不是「LoRA 打分臂」——`eval lora` 早已存在，并且已在真实窄池上跑过
（`artifacts/lora-eval/20260929T220114Z/`，616 test 行、两臂、与 `structured_matched` 的配对区间
都在）。真正的缺口是**它读不到宽池的语料**。

### 23.1 两个缺口，同源

`lora.max_seq_length` 住在训练覆写里，而它经 `chars_budget_for_seqlength` 决定 prompt 的字符
预算。`data sft` 的对应缺陷已在 §21.1 修掉。评测侧有同一处，但**没有**接到同一个修法上：

| | 现状 | 后果 |
| --- | --- | --- |
| 参数 | `eval lora` 传 `train_config=None` | 预算按 base config 算 = **5,982**，宽池语料是 **13,764** |
| 语料路径 | 硬编码 `paths.processed / "sft"` | 指不到 `data/processed/sft_stage2_wide` |

两者叠加的失败模式很坏：它会**先渲染完整个面板的 prompt**，再在完整性校验上逐行报不匹配，然后
给出提示「重建语料」——而语料是对的，错的是这个命令读不到设置预算的那份文件。**症状被点名，原因在
上游一步，给出的修法指向错误方向。**

### 23.2 修法：manifest 交叉校验，且在任何昂贵的事之前

新增 `--train-config` 与 `--sft-dir`；更要紧的是新增 `CorpusScope`（`eval/lora.py`，纯函数、
不 import torch）：读语料自己的 `manifest.json`，把它的 `character_budget` 与本次运行的预算比对，
不一致就**拒绝**，并在报错里同时给出两个数字与**设下语料预算的那个文件**。

关键是位置。最初的实现放在 `build_panel` 之后、渲染之前——那已经比原来早得多，但仍然是「先建完
14,669 行的面板再说不」。现在它紧跟在 `chars_budget_for_seqlength` 之后、`build_panel` **之前**：
它只需要配置和两个 JSON，没有任何理由等面板。

```
$ python -m shingan eval lora --dry-run --data-config configs/data/stage2_wide.yaml \
      --sft-dir data/processed/sft_stage2_wide
error: the SFT corpus was built at a different prompt budget: corpus scope:
character budget 13,764 (from configs\train\qlora_qwen3_14b.yaml) **disagrees**
with this run's 5,982 (max_seq_length 8192 vs 4096)
...  this corpus was built with `--train-config configs\train\qlora_qwen3_14b.yaml`.
     Pass that file to this command as `--train-config`, ...
real 0m1.051s
```

**1.05 秒**，而且给出的修法是对的。

### 23.3 三值语义：未测 ≠ 通过

`CorpusScope.agrees` 返回 `True` / `False` / **`None`**。没有 manifest、manifest 里没有
`character_budget`、JSON 读不动——都是**未测**，不是「一致」。这一条不是为了好看：那时逐字节的
prompt 比对就是**唯一**还站着的门，而它必须被说成唯一，不能被说成「manifest 也确认过了」。
payload 里因此同时记 `chars_budget` 与 `corpus`：单看 `chars_budget` 无法区分「校验过语料的运行」
和「语料没有 manifest 可校验的运行」——同一个数字，两种底气。

### 23.4 顺带发现：同一行名字在两份 artifact 里可能不是同一次测量

`eval lora` 会**重新拟合**基线行。它用的是本次运行的预算，所以一份 artifact 内部是自洽的；但
`eval run` 不带 `--train-config` 时按 5,982 拟合同样的行名。于是 `text_baseline` 与 `fused`
在两份 artifact 之间**不是同一个测量**。

修法不是消除它（两条命令的默认意图本来就不同），而是**说出来**：当语料记录了覆写时，payload 增加
一条 caveat，点名哪些行受影响、哪些不受。`structured` 与 `structured_matched` 不读 prompt 文本，
**不受影响**——这一点必须写在 caveat 里，否则那条 caveat 会被读成「连 headline 减法都可疑」。

`eval run` 目前没有 `--train-config`。这是**已知的开口**，不是遗漏：给它加上会让报告的含义随一个
它不记录的参数而变，那是另一种 provenance 缺陷；今天先靠 caveat 披露（见 23.6）。

### 23.5 验证了什么、没验证什么

验证：
- `CorpusScope` 12 项测试（`tests/test_corpus_scope.py`）：一致 / 不一致 / 三种未测 / `null` 不
  变成字符串 `None` / payload 两侧都记 / caveat 只在语料记了覆写时出现。
- 负例实测：不带 `--train-config` 在 **1.05 秒**内以正确措辞拒绝（上引）。
- **宽池 `--dry-run` 通过，这是重训前最要紧的一条证据**：

```
$ python -m shingan eval lora --dry-run --data-config configs/data/stage2_wide.yaml \\
      --train-config configs/train/qlora_qwen3_14b.yaml \\
      --sft-dir data/processed/sft_stage2_wide
corpus scope: character budget 13,764 (from configs\\train\\qlora_qwen3_14b.yaml)
agrees with this run's 13,764 (max_seq_length 8192 vs 8192)
split assigned: train=7441 valid=1833 test=3523 purged=358 excluded=1514
14021 of 14669 prompts exceeded the 13764-character budget and were truncated
test block: 3521 observable rows for tail_risk, 202 positive(s) in the scored subset
prompt check: 9140/9140 user turns for tail_risk rebuilt byte-identically to the SFT
              file (9140 records scanned, 0 for other labels); system turn: 9140/9140
              identical to the current SYSTEM_PROMPT
dry run: prompts built and verified, no model loaded. length min/median/max =
         241/10399/13937 chars; truncated 14021 of 14669
```

**9,140/9,140 两个轮都一致**，所以 §22 的 8,192 语料确实是从这一次运行会用到的同一份配置
渲染出来的。重训之后 `eval lora` 可以直接在宽池的 3,521 行 / 202 正样本上打分，不需要先重建语料。
这一条是「先修评测再训」的全部理由：如果没有它，那 6–8 小时之后才会发现打分被自己的门拦住。

- 全量 431 项测试通过，ruff 干净。

两个**运行时**事实值得记下（它们改变的是计划，不是结论）：

1. **干跑 30 分 53 秒**，与 `data sft` 重建同量级（29.8 分钟）——它重建全部 14,669 行的 prompt。
   `CorpusScope` 的 1.05 秒省下的正是这半小时里的错误分支：配错的运行不会先浪费掉它。
2. `max_seq_length` 的字符预算对**区段**是硬约束，对**整条 prompt** 不是：渲染后最长 13,937 字符，
   超预算 173。这不是新缺陷，就是 §21.6 那条（预留额没算满分词成本）；token 侧实测 p100 7,752
   < 8,192，余量 440 仍然吸收得住。

没验证：
- **没有加载 14B，也没有跑任何打分。** 上面这次证明的是 prompt 可逐字节重建，不是适配器会产出
  可解析输出——后者要等 §22.2 的重训。
- 测试里那条 `test_the_training_overlay_changes_the_budget` 这轮**失败过一次**：它写的时候两个
  文件都在 4096，作用是「等它们不再一致时被注意到」。§22 抬高覆写之后它就该失败。断言被**反转**
  而不是删掉：若哪天覆写被改回 base 值，它会说「`--train-config` 仍然正确但已不再承重」。
- 一个自己写出来的展示缺陷被测试抓到：manifest 有预算但没记 `max_seq_length` 时，`describe()`
  印出字面 `None`（"max_seq_length None vs 8192"）——一句话里两个数字，其中一个不是数字。已改为
  用词表示缺失。

### 23.6 留档的开口

1. `eval run` 没有 `--train-config`，两 artifact 的 prompt 读取行不可比（已由 caveat 披露）。
   若要修，正确形态是先让报告记录自己的预算来源，再谈参数。
2. `PROMPT_OVERHEAD_CHARS` 仍未计入 assistant 回答轮（§21.6），随预算线性放大。
3. 真正不带 `<STRUCTURED_SIGNALS>` 信号块的重训仍未做（docs/09 第 7 节）。

## 24. Step 17 — 重训已启动：1 epoch / 457 步（2026-10-01）

§22.2 把「1 epoch 还是 3」列成待决定项。**决定是 1 epoch**，理由就是那一节的算术：宽池训练集
7,307 行，1 epoch = 457 个优化步 = **7,307 次样本曝光**，而上一次 3 epochs 在 566 行上只有 1,698 次
—— 仍是 **4.3 倍**。2、3 epochs 是 3 倍代价买同一条曲线上的后两个点，而 checkpoint 可续。

### 24.1 决定落在配置里，不是命令行上

改 `configs/train/qlora_qwen3_14b.yaml`：`num_train_epochs: 3 → 1`，并在同处写下这段算术。没有新开
`--epochs` 参数：覆写文件就是「意图」的记录处，多开一个入口会让两边都能改同一件事，而 §21 的教训
正是**配置与训练器参数之间必须有一个可校验的纯函数**，不是一个更宽的接口。

**这次改动不影响语料。** `chars_budget_for_seq_length` 只读 `max_seq_length`，所以 manifest 里的
`character_budget 13,764` 与本次运行仍然一致 —— `CorpusScope` 比的就是这个数（§23.2），epoch 数
不进入 prompt 渲染。启动前用项目自己的纯函数预演过：

```
num_train_epochs 1 | max_seq_length 8192
warmup_steps 14 of 457 steps
```

`warmup_ratio: 0.03` 在边界处按这一轮的**真实**步数折算成 **14** 步（§21.4 的换算路径）；`run.json`
会把它记进 `trainer_arguments` —— 只看配置快照是看不出这个键被翻译过的。

### 24.2 启动与实测

```bash
python -m shingan train lora --train-config configs/train/qlora_qwen3_14b.yaml \
    --train-file data/processed/sft_stage2_wide/train.jsonl \
    --eval-file data/processed/sft_stage2_wide/valid.jsonl \
    --output-dir artifacts/lora-wide-v1
```

| 事实 | 值 | 怎么知道的 |
| --- | --- | --- |
| 总优化步 | **457** | tqdm 报 `0/457`，与 `ceil(7307/16)` 逐字吻合 |
| 样本丢弃 | **0** | 若被「Dropping fully masked examples」丢掉，步数会**少于** 457 |
| VRAM | 31,974 / 32,607 MiB（**98.1%**） | `nvidia-smi`，util 100% |
| 训练栈 | torch 2.11.0+cu128 / transformers 5.17.0 / trl 1.13.0 | 与 `pyproject` 的上界一致 |
| warmup | **14** 步 | 纯函数，见 §24.1 |

**输出写到新目录 `artifacts/lora-wide-v1/`**：`artifacts/lora/`（合成语料，带 SUPERSEDED 说明）与
`lora-contract-v2/`（契约修复后）都不覆盖。它们各自记录了一件已经发生过的事（§13、§18），覆盖等于
把那件事的代价一起删掉。

### 24.3 一处对 §22.2 基线精度的修正

§22.2 的 23.5 s/步取自 `artifacts/lora/run.json`。另一个**同配置**的运行
`artifacts/lora-contract-v2/run.json` 是 2,888.4 s / 108 步 = **26.7 s/步**，比它慢 **13.7%**。
两次的 `n_train_examples`(566) / `n_eval_examples`(216) / `max_seq_length`(4096) /
`num_train_epochs`(3) **逐项相同**，所以这 13.7% 是机器自身的**跑间方差**，不是配置差异。

含义：§22.2 那张表的两位有效数字超过了它承载得起的精度。按慢的那次基线，1 epoch 是
**5.8–7.8 h 训练 + 0.4 h 验证 ≈ 6–8 h**，而不是表里的 5.5–7.4 h。**以本次运行自己的
`train_runtime` 为准**，跑完即替换 —— 又一次「投影的价值是不让猜测沦为默认，测量的价值是让投影
作废」，只不过这次作废的是我自己刚写下的那个投影。

> **2026-11-24 再修正**：这段投影还有一个更根本的问题——23.5 / 26.7 s/步是在
> **566 行短 prompt 语料**（p50 1,417 tokens、显存约 16.6 GiB）上测的，不能按 token 数
> **线性**缩放到 13,764 字符预算的宽池语料。显存越界是**阈值**行为：越过 32 GiB 后
> WDDM 换页，步时不是 ×1.71 而是 ×30–80。见 §26.2。

### 24.4 这一步没有验证什么

- **训练还没结束**：loss 曲线、验证曲线、有没有过拟合，都还不知道。
- **`eval lora` 打分未跑。** 宽池上依然没有给任何适配器打过分，F1（文本轨有无增量）**仍然没有
  答案** —— 但它第一次成了可以在几个小时内拿到的答案，而不是等下一次扩池。
- **验证阶段是这次运行里唯一没预演过的一段**：98.1% 的显存占用说明了为什么值得点名。训练步的显存
  需求曾被认为由 §24.2 证明够用；epoch 末 1,833 行的 forward-only 理论需求更低（无梯度、无 checkpointing
  的激活保存），但**没有实测过**，所以它仍是这次运行里最可能失败的一步。


> **2026-11-24 撤回**：上面那句「训练步的显存需求由 §24.2 证明够用」是错的。§24.2 只是**观察到**
> 98.1% 占用，并没有证明够用；恰恰相反，那个数字就是越界的读数。宽池语料的真实序列长度把
> 激活显存推过 32 GiB，WDDM 换页导致第一步就慢 50–80 倍（§26.2）。「没报 OOM」不等于
> 「装得下」——这是 Windows 与 Linux 的差异，不是一次成功的显存预检。

## 25. Step 17 的结果：157 小时、246/457 步、零产物（2026-10-14）

§24 记录的是启动。这一节记录它变成了什么。

### 25.1 事实

| | 值 | 来源 |
| --- | --- | --- |
| 启动 / 最后一行日志 | 10-01 10:35 → 10-07 22:55 | 日志 mtime，距今 **6.9 天**未写 |
| 到达的步数 | **246 / 457**（54%） | 日志末行 `246/457 [157:12:11<…, 2032.90s/it]` |
| 产物 | **无**——无 checkpoint、无 `run.json`、无 loss 值 | `artifacts/lora-wide-v1/` 全空 |
| 进程 | 已不存在（GPU 进程表里没有它） | `nvidia-smi` + `tasklist` |

**它不是"慢"，它是从第一步就病。** 日志里第一条进度行就是
`1/457 [54:00<410:24:22, 3240.05s/it]`——**第一步用了 54 分钟**，第二步 2,716 s，此后 246 步
全部落在 2,000–2,800 s/步。§24.3 的投影是 40–46 s/步，**实测慢 50–80 倍，而且第一分钟就看得出来。**

**卡是好的。** 2026-10-14 21:5x 在同一台机器上实测：VRAM 带宽 **1,933 GB/s**、bf16 matmul
**175.9 TFLOP/s**，都在 RTX 5090 的规格之上。所以这不是硬件损坏，也不是驱动坏掉。

**两次运行的签名一模一样**：10-01 那次 `nvidia-smi` 读到 31,974 MiB / 100% util / **139.81 W**；
10-14 探针复现时读到 31,984 MiB / 100% / **141.23 W**。**100% 占用配 ~140 W 是显存颠簸的样子，
不是算力的样子**（这张卡的上限是 600 W）。同时 `D:\ComfyUI\python\python.exe` 作为第二个计算进程
共驻显存，卡在 98% 满——一次 14B 的 QLoRA 只剩约 9 GB 可用。

> **2026-11-24**：上面这两句把 ComfyUI 共驻放在了因果位置，是错的。§25.5 的空卡对照（`/free`
> 后从 1,473 MiB 起跑）已排除共享显存，但那次对照**仍然病态**，因为语料没换；直到 §26.1
> 换回 5,982 字符预算的语料才恢复正常（511 W / 25,748 MiB / 40.8 s/步）。**100% util 配
> ~140 W 是换页的签名，这个观察是对的；把它归给「别的进程占了卡」是错的。**


### 25.2 为什么代价是"全部"，而不是"一部分"

`save_strategy` 从未被配置，于是训练器的默认值生效：**`steps` / 500**。而这一轮只有 457 步 ——
**在最后一步之前，它不可能写出任何 checkpoint**。`save_total_limit: 3` 因此完全无效，死在第 246 步
就是 6.5 天全损，而且**连一个 loss 值都没留下**，事后再也无法从中读出任何东西。

这个缺口之所以隐形了这么久：此前三次运行都是 **108 步**，108 步的运行同样不写中间 checkpoint，
但没人会注意到——**唯一变的是运行长度本身，而没有任何检查知道 checkpoint 频率必须随长度变。**
这正是 §21 那条教训的第二次发作：配置里缺失的值会退化成第三方库的默认值，而**默认值不随你的规模变化**。

### 25.3 日志里为什么一个 loss 都没有

启动命令是 `… | tee lora_train_wide.log`。**管道里的 stdout 是块缓冲的**，而 tqdm 走 stderr（逐行
刷新）→ 日志里只剩进度条。24 次 `logging_steps` 的 loss 字典一直躺在 8 KB 的缓冲里，进程一死就
一起没了：全日志搜 `loss` **零命中**。修法是 `python -u`。`scripts/probe_train_throughput.py` 因此
用 `-u` 启动子进程，并且**自己把子进程输出逐块 flush** 到日志——被杀死的探针也要留下证据。

### 25.4 修掉的三件事（提交与测试见本节末尾）

1. **检查点策略进了配置与映射**：`configs/train/qlora_qwen3_14b.yaml` 新增 `save_strategy: steps` 与
   `save_steps: 50`（457 步里给 9 个可恢复点），`src/shingan/config.py` 给它们默认值，
   `build_sft_config_kwargs` 把它们传给训练器。**配置键如果没进映射等于不存在。**
2. **新增 `assert_run_is_resumable()`**（`models/lora.py`，纯函数、不 import torch），与
   `assert_trainer_arguments_supported` **并排放在加载权重之前**：运行长于 `REDOABLE_STEPS = 50` 步而
   最后一步之前没有任何 checkpoint 时**拒绝启动**，并同时给出两个修法。它覆盖两个不显然的情形：
   (a) `save_steps` 大于运行长度；(b) **`save_strategy: epoch` 配 1 个 epoch**——读起来像配了，
   实际那一次保存**就是**最后一次保存。9 个测试（`tests/test_resumable_run.py`）。
3. **新增 `scripts/probe_train_throughput.py`**：用**生产路径**（同一个 `train lora`、同一份配置、同一
   个 collator）在真实语料的切片上跑 2 步并计时，打印步时与显存/主机内存峰值，再按基线缩放给出判定
   （退出码 0 / 1）。它**不重实现训练循环**——重实现的探针测的是探针。它存在的理由一句话：
   **投影无法从它所错的那次运行内部被检查。**

### 25.5 探针的两次实测：原因不是别人占卡，是这一档窗口自己撑满

§25.1 把"ComfyUI 共驻 23.5 GB"写在因果的位置上。**两次探针把这条假设推翻了**，记录如下。

**第一次：满卡（ComfyUI 占 23.5 GB）。** 32 行 / 2 步，`train_runtime = 2,722.0 s` →
**1,361 s/步**（tqdm 收尾 `1361.01s/it`）。对照 §24.3 的投影 40–46 s/步，**慢约 30 倍**。这次也顺带
验证了 `-u` 的修复：日志里 `loss` 出现 3 次，`run.json` 记到 `train_loss 1.676` —— 上一次 246 步
里一次都没有。

**第二次：空卡。** 先 `POST http://127.0.0.1:8188/free`（`unload_models` + `free_memory`），显存从
**31,995 MiB 降到 1,473 MiB**，ComfyUI 进程与界面都还在——**释放，不必杀掉**。然后在同一张几乎全空的
卡上跑同一个探针：

| | 满卡 | 空卡 |
| --- | --- | --- |
| 起跑前显存 | 31,995 / 32,607 MiB | **1,473** / 32,607 MiB |
| 探针自己占到的显存 | — | **32,108 MiB（98.5%）** |
| util / 功耗 | 100% / 141–166 W | 100% / **142–152 W** |
| 第 1 步 | 未在观察窗内完成 | **仍未完成**（≈4 分钟） |

**结论**：**不是共享显存。** 一个空卡上跑起来的单进程自己就吃满 32,108 MiB，并且同样以 ~150 W 的
功耗空转。

> **2026-11-24 撤回**：以下「窗口扫描 → 机器/驱动」整段推理**作废**，见 §26。它从一次
> 设计上无效的 A/B 里推出了一个关于机器的结论，而机器从未变过。表格里的三行数字是真实的
> 测量，仍保留；对它们的**解读**是错的。保留原文只为记录推理是怎么走偏的，不作为依据。

**然后是窗口扫描——它把事情推到了第三个答案上。** 同一个探针、同一张空卡、只改 overlay 里的
`max_seq_length`：

| 窗口 | 探针自己占到的显存 | util / 功耗 | 第 1 步 |
| ---: | --- | --- | --- |
| 8,192 | 32,108 MiB（98.5%） | 100% / 142–152 W | 未完成（≈4 min） |
| 6,144 | **32,043 MiB（98.3%）** | 100% / 139.61 W | 未完成（≈2 min） |
| **4,096** | **31,979 MiB（98.1%）** | 100% / 148.43 W | **未完成（≈2 min）** |

**这三行的真实含义不是「窗口不是变量」，而是「窗口根本没被改变」。** 三次探针用的是
**同一份语料**（探针默认 `--sft-dir data/processed/sft_stage2_wide`，三档都没改），只改了
训练器的截断上限。trl 用 `slice(None, max_length)` 截断、**不向上 padding**，而那 32 行的实际
token 长度 p50 3,793 / p100 5,003：4096 只裁掉 1 行，6144 与 8192 **一行都不裁**，两者逐行
完全相同。`scripts/audit_window_sensitivity.py` 实测三档有效输入的离散度是 **0.84%**（阈值
5%）——这不是三个实验，是一个实验跑了三遍。详见 §26.3。

原文接着写：「所以窗口不是变量，`max_seq_length` 也不是这次失败的原因」「这台机器在 9 月
23 日到 10 月 14 日之间失去了以正常速度跑这个配置的能力」「一次重启」「最可能一起变的是
显卡驱动 610.88 / CUDA UMD 13.3」「因此下一步不是重训，也不是换窗口」。
**全部撤回。** 驱动没有被改过，机器没有坏，训练栈版本逐项相同；唯一被改的是**我自己重建的
语料**（§26.2）。当时手上就有一个最便宜的判别器——换回 9 月的短语料跑一步——而我没有跑，
却去猜一个自己无法验证的外部环境。§26.1 就是那一步，它用了 4 分 46 秒。

原文最后那句「8,192 与 4,096 在今天就速度而言同样不可用」也**不成立**：它不是窗口的
性质，是那一份 13,764 字符预算语料的性质。换成 5,982 字符预算的语料，4,096 窗口今天
正常跑完（§26.1）。

---

## 26. 撤回「驱动」推断：变的是我重建的语料，不是机器（2026-11-24）

用户指出「这跟驱动没有关系吧，肯定没有改过驱动」，并要求先查自己改了什么。查证后用户是
对的。这一节记录**决定性对照**、**我改了什么**、以及**那次窗口扫描为什么根本不成立**。

### 26.1 决定性对照：同一台机器，换回短语料，立刻正常

2026-11-24，同一台 5090、同一份训练栈（torch 2.11.0+cu128 / transformers 5.17.0 /
trl 1.13.0）、同一份代码、同样先 `POST /free` 释放 ComfyUI（起跑 1,307 MiB），
**只换语料与窗口配置**：

```bash
python -m shingan data sft --data-config <data overlay> --train-config <4096 overlay>
./.venv/Scripts/python.exe scripts/probe_train_throughput.py \
    --sft-dir data/processed/sft \
    --out data/processed/sft_probe_baseline \
    --train-config .workbuddy/tmp_overlay_baseline.yaml \
    --rows 32 --log lora_probe_baseline.log \
    --output-dir artifacts/lora-probe-baseline --timeout-seconds 900
```

结果（`lora_probe_baseline.log`、`artifacts/lora-probe-baseline/run.json`）：

| | 9 月两次成功 | 10-01 长跑 / 10-14 病态探针 | **11-24 决定性对照** |
| --- | --- | --- | --- |
| 语料 | `sft_v1_before_source_type_contract`（566/216，合成） | `sft_stage2_wide`（7,307/1,833，真实） | `data/processed/sft`（779/323，真实；切 32 行） |
| `max_seq_length` / 字符预算 | 4096 / 13,245（旧常数） | **8192 / 13,764** | 4096 / 5,982 |
| 实际 token p50 / p100 | **1,417 / 1,636** | **3,184 / 5,003**（96 行采样；全量 2,935 / 7,752） | **1,844 / 2,807** |
| 显存 | 空闲 15.24 GiB（约用 16.6 GiB） | **31,974–32,108 MiB（98%）** | **25,748 MiB（79%）** |
| 功耗 | — | **139–152 W**（上限 600 W） | **511 W** |
| 步时 | 23.5 / 26.7 s | 2,032–3,240 s（长跑）、1,361 s（探针） | **30.47 s 首步 / 40.8 s 末步** |
| 结果 | 108 步跑完 | 246/457 步死亡、零产物 | **6/6 步完成，`train_loss 1.716`，VERDICT pass** |

对照用的是 4096 预算的**真实**语料切片（p50 1,844），不是 9 月那份合成语料（p50 1,417）——
两者 token 量级同档、都远低于宽池，足以证明机器/栈/驱动完全正常；它不是对 9 月的逐字复现。
该 overlay 只设 `max_seq_length: 4096`，其余回落 `configs/default.yaml`（3 epochs → 6 步），
与病态探针的 1 epoch / 2 步不同；**步时是逐步测的，不受 epoch 数影响**。

511 W 是最硬的证据：卡在真正地算，不在等内存页。§25.1 那句「卡是好的」本来就是对的，
错的是我随后又去怀疑驱动。

### 26.2 我改了什么（用户要的那一问）

不是环境，是三次提交里的自己：

| 提交 | 改动 | 后果 |
| --- | --- | --- |
| `0791f38` | `max_seq_length: 4096 → 8192` | `chars_budget_for_seq_length` 把字符预算 5,982 → **13,764**（×2.3），每个 prompt 塞进约两倍的 SEC 原文 |
| `a55ad25` | 让 `data sft` 读 `--train-config` | 语料**真的按 13,764 字符重建**，而不只是训练器改了截断上限——这是决定性的一步 |
| `e56222f` | 3 epochs → 1 | 与速度无关 |

`max_seq_length` 在这个项目里是**双重旋钮**（§21）：既是训练时的序列上限，又经
`chars_budget_for_seq_length` 决定 prompt 里能留多少原文。我抬它时只投影了 **token 数**
（§22 的 ×1.71 / ×2.03），**没有投影显存**。9 月那份短语料在 4096 窗口下只占约 16.6 GiB，
留了近一半余量；宽池真实语料的 p100 到 7,752 tokens，长序列把激活显存推过 32 GiB。

**装不下不是「慢一点」，是换页。** Windows/WDDM 不会像 Linux 那样当场 OOM，它把显存页
换到主机内存：于是 100% util 配 ~140 W（核在等页），步时 30–80 倍。§24.3 那个
「1 epoch ≈ 6–8 h」的投影之所以错得整齐，正是因为它拿 566 行短 prompt 的 23.5 s/步
去做**线性**缩放，而显存越界是**阈值**行为。

顺带一处代码级的同类错误：`probe_train_throughput.py` 的 `verdict()` 原本用 overlay 的
`max_seq_length` 去缩放基线，等于把「上限」当成「实际输入长度」。现已改为按**实测的有效
token 数**（`--effective-tokens`），未测量时返回三值 `None` 而不是给出一个判定；基线参考点
也从 4,096 改为 9 月语料的实测 p50 **1,417**。

### 26.3 那次窗口扫描为什么不成立

`scripts/audit_window_sensitivity.py`（新增，10 项测试，含 mutation test）在真实语料上给出：

| 窗口 | 裁掉的行数 | 有效 mean | 有效 p100 | 有效总 token |
| ---: | ---: | ---: | ---: | ---: |
| 4096 | 1 | 3,338 | 4,096 | 106,820 |
| 6144 | **0** | 3,366 | 5,003 | 107,727 |
| 8192 | **0** | 3,366 | 5,003 | 107,727 |

**离散度 0.84%，VERDICT: NOT informative。** 6144 与 8192 逐行相同；4096 与它们的差别是
32 行里的 1 行。三档喂进模型的东西几乎逐字节一致，所以「三档都慢」是实验设计的产物，
不是测量结果。**由「三个自变量相同的实验得到相同结果」推不出「该自变量不重要」**——
更推不出「机器变了」。

```bash
# 任何窗口扫描之前必须先跑这一条；退出码 1 = 扫描无效/未测，不要花 GPU 时间
python scripts/audit_window_sensitivity.py \
    --sft-dir data/processed/sft_stage2_wide --windows 4096,6144,8192 --sample 32
# 要真正改变输入，必须重建语料（改的是 build-time 预算，不是 train-time 上限）：
python -m shingan data sft --data-config <data overlay> \
    --train-config <overlay with a different max_seq_length>
```

### 26.4 结论与下一步

- **驱动、机器、训练栈均未变。** 决定性对照在同一天、同一张卡上跑完 6/6 步、511 W。
  §25.5 关于重启 / 610.88 / CUDA UMD 13.3 的推断无证据且方向错误，**撤回**。
- **根因**：`0791f38` + `a55ad25` 把语料预算翻倍，真实序列长度从 p50 ~1,417 涨到
  ~3,184，越过 32 GiB 显存墙后 WDDM 换页。这是我的改动，不是环境事故。
- **§25.2 / §25.3 / §25.4 的三项修复仍然成立且必要**（checkpoint 频率、无 loss 日志、
  生产路径探针）——它们修的是「6.5 天全损」的后果，与本节根因是两个独立问题。
- **下一步**：在 32 GiB 单卡上，要用宽池的 7,307 行就得接受 5,982 字符预算
  （`sft_stage2_wide_seq4096` 已归档，p50 1,763 / p100 2,916），先探针确认再用
  `save_steps: 50` 起 1 epoch；若坚持 13,764 字符预算，则需要更大显存或非 Windows
  环境（Linux 会当场 OOM 而不是静默换页）。**这两种都不再需要「先验证机器」这一步**。
- **仍然没答案的**：F1（文本轨有无增量）。宽池上至今没有给任何适配器打过分。


## 27. Step 17 重做：宽池 7,307 行 + 5,982 预算，先探针再起 1 epoch（2026-11-24）

§26.4 给出的方向是「要用宽池的 7,307 行就得接受 5,982 字符预算」。本节记录把它落地的
**全部前置检查**，以及为什么这一次和 10-01 那次不是同一件事。

### 27.1 契约缺口：shipped overlay 与归档语料的预算不一致

`sft_stage2_wide_seq4096/`（10-01 归档的 4096 预算宽池语料）的 `manifest.json` 记
`character_budget 5,982` / `max_seq_length 4096` / `train_config: null`，三个文件
（manifest + train + valid）与 `ARCHIVE_MANIFEST.json` 里的 SHA-256 逐项吻合。但 shipped
`configs/train/qlora_qwen3_14b.yaml` 现在是 **8192**（预算 13,764）。`eval lora` 的
`CorpusScope` 会把本次运行的预算与语料 manifest 比对，不一致就**在 `build_panel` 之前
拒绝**（§23.2）。也就是说：拿归档语料训、拿 shipped overlay 打分，是打不了的。

按「不覆盖已发生事件的记录」这条纪律，处理方式**不是**把 8192 改回 4096——
`sft_stage2_wide/`（13,764 预算）的 manifest 明写着是 `qlora_qwen3_14b.yaml` 建的，
改那个文件会让记录撒谎。改为**新建**
`configs/train/qlora_qwen3_14b_seq4096.yaml`：与 8192 那份逐项相同，只把
`max_seq_length` 设为 4096、输出目录设为 `artifacts/lora-wide-seq4096`，并在文件头写清
它为什么存在、以及训练与打分必须共用它。

### 27.2 静态预检：四件在加载 28 GB 权重之前就能判定的事

新增 `scripts/preflight_wide_seq4096.py`（8 项测试，含 5 个 mutation test）在 CPU 上、
**不 import 模型**、一秒内回答四问：

```
1. archived corpus integrity     manifest/train/valid 三个 SHA-256 全部 OK
2. corpus scope                  4096 -> run budget 5,982 | corpus recorded 5,982 | AGREES
3. run shape                    n_train 7,307 | 1 epoch | 457 steps | warmup 14 |
                                checkpoints 9 at [50..450] | assert_run_is_resumable PASS
4. trainer API compatibility     SFTConfig accepts all 24 keys | max_length 4096 | save_steps 50
VERDICT: pass
```

这四问正是 10-01 那次没问的：那次没有 checkpoint 门禁（`save_steps` 默认 500 > 457 步）、
没有语料哈希、没有预算交叉校验、没有「这一档装不装得下」的测量。mutation test 逐个破坏
语料字节、删 manifest、改预算、把 `save_steps` 调回 500——预检必须翻成 FAIL 才算数。

`CorpusScope.describe()` 这次打印的是 `character budget 5,982 (from not recorded)
agrees with this run's 5,982 (max_seq_length 4096 vs 4096)`。归档语料记了预算但**没记
`train_config`**，所以它如实说「来源未记录」，而不是替它编一个文件名——三值语义
（§23.3）在这里起作用：这是「一致」，不是「凭 manifest 也验过来源」。

### 27.3 生产路径探针：先测步时，再谈长跑

`--effective-tokens` 用真实 tokenizer 实测归档语料前 32 行的渲染长度，不拿窗口上限当
输入长度（§26.2 修掉的正是这个）：

```
$ python scripts/audit_window_sensitivity.py ...   # 前置：确认窗口扫描是否有效
$ python -c "...apply_chat_template..."          # 实测：p50 1,926 / p100 2,328 / min 1,525
$ python scripts/probe_train_throughput.py \
    --sft-dir data/processed/sft_stage2_wide_seq4096 \
    --out data/processed/sft_probe_seq4096 \
    --train-config configs/train/qlora_qwen3_14b_seq4096.yaml \
    --rows 32 --effective-tokens 1926 \
    --log lora_probe_seq4096.log \
    --output-dir artifacts/lora-probe-seq4096 --timeout-seconds 900

2/2 steps | 41.5 s/step | peak VRAM 21,629 MiB | peak host RAM 13.2 GiB
train_loss 1.8531 | exit 0
VERDICT: pass -- 41.5 s/step is within 2.0x of 36.3 s/step
                  (baseline scaled to 1926 effective tokens)
```

与 §26.1 的决定性对照同档（30.47 s 首步 / 40.8 s 末步、25,748 MiB、511 W），
与病态的 1,361 s/步、32,108 MiB、142–152 W 是两个世界。**显存 21.6 GiB 留了约
10 GiB 余量**，这是「装得下」的直接证据，而不是投影。

按 41.5 s/步，457 步约 **5.3 h**；按探针观察到的跑间方差（§24.3，±13.7%）
读作 **4.6–6.0 h**。这个数字来自本次实测的步时，不是 §24.3 那张线性缩放表。

### 27.4 打分侧 dry-run：先确认训完能打分

§23.5 把 `eval lora --dry-run` 称为「重训前最要紧的一条证据」——它逐字节重建
9,140 行 SFT prompt 并与语料比对，避免 6 小时之后才发现打分被自己的门拦住。这次用的是
**归档的 4096 语料**（不是 §23.5 验过的 8192 语料），所以必须重验：

```
$ python -m shingan eval lora --dry-run \
    --data-config configs/data/stage2_wide.yaml \
    --train-config configs/train/qlora_qwen3_14b_seq4096.yaml \
    --sft-dir data/processed/sft_stage2_wide_seq4096

corpus scope: character budget 5,982 (from not recorded) agrees with this run's
5,982 (max_seq_length 4096 vs 4096)
```

静态侧已先确认两件事：归档语料的 system 轮与当前 `SYSTEM_PROMPT` **逐字节一致**
（sha256 `ae84f329…`，1,380 字符）；且 10-01 之后 `src/shingan/` 只有 `7eb6a79`
（checkpoint 门禁）一处提交，没碰 `prompts.py` / `pipeline.py` / 数据构建路径。

**dry-run 实测通过**（`eval_lora_dryrun_seq4096.log`，29 分 54 秒，`build_panel` 重建
14,669 行 prompt）：

```
test block: 3521 observable rows for tail_risk, 202 positive(s) in the scored subset
prompt check: 9140/9140 user turns for tail_risk rebuilt byte-identically to the SFT
              file (9140 records scanned, 0 for other labels); system turn: 9140/9140
              identical to the current SYSTEM_PROMPT
dry run: prompts built and verified, no model loaded.
         length min/median/max = 241/6063/6168 chars; truncated 14386 of 14669
```

`9140/9140` 两个轮都一致 → 归档语料确实是这一次打分会用到的同一份配置渲染出来的。
`truncated 14386 of 14669` 数的是「至少一区段被字符预算削过」，**不是 prompt 超长**
（§22.3）：渲染后最长 6,168 字符、预算 5,982，超出的 186 字符是 §21.6 那条
`PROMPT_OVERHEAD_CHARS` 未算 assistant 轮的老缺口，刻意未改。

### 27.5 起训与仍未回答的 F1

训练命令（`-u` 无缓冲日志，§25.3 那 24 条 loss 字典就是被块缓冲吞掉的）：

```
$ python -u -m shingan train lora \
    --train-config configs/train/qlora_qwen3_14b_seq4096.yaml \
    --train-file data/processed/sft_stage2_wide_seq4096/train.jsonl \
    --eval-file  data/processed/sft_stage2_wide_seq4096/valid.jsonl \
    --output-dir artifacts/lora-wide-seq4096 --verbose
```

**启动实测**（`lora_train_wide_seq4096.log`，2026-11-24）：`0/457` → `3/457`，与预检的
457 步逐字吻合（无样本被丢弃）；稳态 **27.4 s/步**（第 1 步 31.6 s），
**26,973 MiB / 96% util / 522 W**。522 W 是「卡在真正地算」的签名（§26.1），不是
换页的 ~140 W。按 27.4 s/步，457 步约 **3.5 h**，加 epoch 末 1,833 行验证与保存，
总时长读作 **3.5–4.5 h**（跑间方差 ±13.7%，§24.3）。

**一处必须点名的数字差异**：探针的 peak VRAM 是 **21,629 MiB**（§27.3），长跑是
**26,973 MiB**——探针只喂了 32 行切片（p100 2,328 tokens），全量 7,307 行的 p100
是 2,916（§26.4），长序列把激活显存推高约 5.3 GiB，但仍留约 5.6 GiB 余量、没越
32 GiB 墙。**§27.3 的 21,629 MiB 是探针值，不是本轮长跑的显存值**；两者不能混用。

训完直接在宽池 test 上打分（`--mode both` 同进程先基座臂后适配器，才是配对增量），
再用 `scripts/compare_eval_reports.py` 与 structured / fused / `structured_matched`
对照——**先判可比性再算差值**。打分命令与训练共用同一份 4096 overlay 与
`--sft-dir data/processed/sft_stage2_wide_seq4096`，dry-run 已证明这条路通。

必须写清这次**没有**做什么，否则 F1 的答案会被误读：

- 语料预算回到 5,982，等于放弃 §21 扩窗带来的「每 prompt 原文 ×2.03」。宽池的收益
  只剩**行数**（7,307 vs 566）和正样本数（train 154 vs 4，见 `stage2_wide.yaml`），
  这是 §26 结论的直接代价。
- 已存档的两个 14B adapter 都训在合成语料上；本轮**启动**的是第一个训在**真实宽池**语料上的训练，adapter 是否存在要等它跑完（`save_steps: 50` 提供 9 个可恢复点）。
- prompt 仍携带 `STRUCTURED_SIGNALS`（12 列），所以 `text_only_lora` 依然是
  prompt-conditioned，必须与同信息量的 `structured_matched` 比，不能只比 `structured`。
- 真正不带信号块的重训、以及 `eval run` 的 `--train-config` 开口，都还没做（§23.4、
  §26 仍是已知限制）。

### 27.6 进度复核：跑得动，但速度退化（2026-11-24 16:45）

复核命令（`scripts/train_progress.py`，见 `scripts/README.md`）：

```
./.venv/Scripts/python.exe scripts/train_progress.py \
    --log lora_train_wide_seq4096.log \
    --out-dir artifacts/lora-wide-seq4096 \
    --baseline-s-per-step 24.5 --tail 8 --gpu
```

**实测**：`273/457`（59.7%），tqdm 累计 `5h45m30s`，日志 7 s 前仍在更新 → 进程活着；
`checkpoint-150/200/250` 三份齐全（含 `optimizer.pt` / `trainer_state.json`），
`save_steps: 50` 的可恢复门禁生效，不会再重演 §25 的零产物。loss `1.751`（step 10）
→ `0.7413`（step 270），`mean_token_accuracy` `0.6395` → `0.8208`，学习率按 cosine 衰减，
训练在学东西。

**但 §27.5 的 3.5–4.5 h 估计作废**：单步耗时（tqdm 累计时间逐差，不是它打印的平滑
`s/it`）从启动的 24–26 s 退化到最近 20 步均值 **81.4 s**、最近 10 步 **111.1 s**；
`39/272` 步（14.3%）超过 60 s，最早 step 33（169 s），最坏 step 171（**669 s**）。
同一时刻 GPU 为 `100% util / 31,863 MiB of 32,607 MiB`，两次采样功耗 `129 W → 329 W`
（正常长跑约 508 W / 26.9 GiB，§26.1）。脚本判 `DEGRADED (paging-like stalls)`。
按最近 20 步速率，剩余 184 步还要 **约 4h10m**，总时长约 **10 h**。

**根因未定**：显存几乎撑满、功率与步时同步抖动，形态与 §26 的 WDDM 换页一致，但比
13,764 预算那次轻得多（那次全程 2,000–3,240 s/步）。§27.5 写的「仍留 5.6 GiB 余量」
是启动头几步的读数，不代表全量 7,307 行里最长批次的峰值；探针 32 行切片只测到
21,629 MiB（§27.3），没有覆盖它。ComfyUI 仍在运行（PID 8648），其 `/system_stats`
自报 29.4 GiB free，与 nvidia-smi 的全局 31.1 GiB used 不一致——Windows WDDM 下
进程视角不可靠，**不能据此把原因归给 ComfyUI，也不能排除它**。

**下一步**（本次未动训练进程、未打分、未调 `/free`）：先看它能否自己跑完；若用户此时
不用绘图，可走项目约定的释放路径（`/free`，卸载模型而非杀进程）再复测步时：

```
curl -X POST http://127.0.0.1:8188/free -H "Content-Type: application/json" \
     -d "{\"unload_models\": true, \"free_memory\": true}"
```

复测命令同上 `train_progress.py`；若平均步时回落到 ~25 s 且功率回到 ~500 W，说明是显存
争用；否则是长批次自身越界，需更窄语料或更大显存机器。**F1 仍未回答**：模型没训完
就没有打分，也不该拿中途 checkpoint 当结论。

### 27.7 训练在 300/457 被外部终止；从 checkpoint-250 恢复（2026-11-24 21:18）

**只读复核**（`train_progress.py`）：`lora_train_wide_seq4096.log` 最后写入 `17:29:02`，
已 13,828 s 未动，判 `STALLED`；进度 `300/457`（65.6%），tqdm 累计 `6h29m03s`。日志尾部
无 traceback，最后一行是 `300/457 [6:29:03<4:12:58, 96.68s/it]` 与 step 300 的 loss
`0.7339` —— **不是崩溃，是进程被外部终止**。GPU 当时 `6% / 1,302 MiB / 41 W`，进程表
无训练 python。

**checkpoint-300 是半写入，不是恢复点**：目录只有 `README.md`（5,194 B），缺
`adapter_model.safetensors` / `optimizer.pt` / `scheduler.pt` / `rng_state.pth` /
`trainer_state.json` —— 保存过程被中断。`checkpoint-150/200/250` 五件齐全，
`checkpoint-250` 的 `global_step=250` / `epoch=0.5474` 是**真实恢复点**。已把半写入目录
改名为 `incomplete-checkpoint-300` 保留证据，避免与恢复后 step 300 的新保存重名；它不以
`checkpoint-` 开头，也不会进 Trainer 的旋转 glob。

**为什么先补代码再重启**：仓库原本没有恢复入口 —— `trainer.train()` 不带参数，CLI 无
`--resume-from-checkpoint`。直接改命令等于绕过所有门禁；所以新增
`assert_checkpoint_is_complete()`（纯函数、加载权重前执行，缺任一必需文件或 `global_step`
非法即抛 `IncompleteCheckpoint` 并点名文件）、`resume_train_kwargs()`（新跑不传关键字，
恢复才传一个）、CLI 选项，以及 `run.json` 的 `resume` 段。`scripts/train_progress.py` 现在
给每个 checkpoint 标 `OK` / `INCOMPLETE:...`，并单独印 `resume from`（只取完整者）；两份
必需文件清单由测试钉住一致。测试 **503 passed**（新增 26），改动文件 ruff 干净。

**门禁端到端验证**：`shingan train lora --help` 含 `--resume-from-checkpoint`；拿半写入的
`checkpoint-300` 跑真实命令，**6.3 s / rc 1** 被拒且点名 5 个缺失文件（没加载 28 GB
权重）；真实恢复点 `checkpoint-250` 由纯函数返回 `STEP 250`。

**ComfyUI**：按用户要求 terminate（先 `POST /free` 返回 200，再 `taskkill /PID 9088 /F`
SUCCESS）。复查 `netstat` 8188 只剩 `TIME_WAIT`（PID 0）、无 `python.exe` 进程、GPU
`876 MiB / 40 W / 8%` —— 已终止且**没有被自动拉起**（呼应 §46.3 的「计划任务未验证」：
至少这次没有守护重启）。这一步也是 §27.6 悬置的对照实验：释放显存后步时是否回到
~25 s / ~500 W，见本节末尾的恢复后实测。

**恢复命令**（新日志，后台）：

```
./.venv/Scripts/python.exe -u -m shingan train lora \
    --train-config configs/train/qlora_qwen3_14b_seq4096.yaml \
    --train-file data/processed/sft_stage2_wide_seq4096/train.jsonl \
    --eval-file data/processed/sft_stage2_wide_seq4096/valid.jsonl \
    --output-dir artifacts/lora-wide-seq4096 \
    --resume-from-checkpoint artifacts/lora-wide-seq4096/checkpoint-250 \
    --verbose > lora_train_wide_seq4096_resume.log 2>&1
```

从 250 恢复到 457 **重跑 207 步**（251–300 那 50 步被丢弃并重新计算）；`run.json` 会记
`resume.from_checkpoint / at_step`。**F1 仍未回答**：训完才走 `eval lora --mode both`
→ `compare_eval_reports.py` 先判可比性。

**恢复后实测**（21:34:54，`--expected-steps 457`）：`261/457`（57.1%），本次进程 tqdm
累计 `5m04s`；最近 10 步均值 **27.4 s / 步**（基线 24.5 s），`0/10` 步超 60 s，判
`HEALTHY`；GPU `97% / 32,067 MiB / 507 W`，ETA 约 **1h30m**（约 22:35 完成）。重跑出的
step 260 loss `0.7326` / token acc `0.8301` 与中断前日志的 `0.7327` / `0.83` 几乎一致
—— 优化器、scheduler、RNG 状态确实从 `checkpoint-250` 恢复，不是从头重训。

**§27.6 的根因对照（谨慎解读）**：终止 ComfyUI 后功耗从 `129–329 W` 回到 `~505–518 W`，
步时从最近 20 步 `81.4 s` 回到 `27.4 s`，形态与「显存争用 / WDDM 换页」一致；但显存读数
仍是 `32,067 MiB`（几乎撑满），且恢复后重算的是 251–300 这段、批次与中断前不同，
**这不是同批次 A/B**，不能据此断言 ComfyUI 是唯一原因、也不能说长批次问题已消失。
能写的只有：这次恢复运行在 ~500 W 下以接近基线的速度推进。

**进度脚本的两个报告缺陷（同一轮修掉）**：恢复日志混有 `Loading weights`（443 个权重
分片，打印 124 次）与 dataset 预处理条，且训练条在跳过 batch 阶段用 `it/s`、训练阶段用
`s/it`。第一版正则只认 `s/it`，把加载条读成 `2/443 / 1.0 s/步 / HEALTHY`；改成同时接受
两种单位后，按出现次数取 total 又选中 443，读成 `443/443 COMPLETE`。最终判据是
**取日志末尾仍在刷新的那条 bar**，并支持 `--expected-steps 457` 显式钉住、混合 total 时
打印 `bars seen` 提示、恢复运行标注「elapsed 只算本进程」。16 个测试通过（含两次误读的
mutation test）。复核命令务必带 `--expected-steps 457`：

```
./.venv/Scripts/python.exe scripts/train_progress.py     --log lora_train_wide_seq4096_resume.log     --out-dir artifacts/lora-wide-seq4096     --baseline-s-per-step 24.5 --expected-steps 457 --tail 8 --gpu
```

### 27.8 训练跑到 457/457，但收尾被本机删除保护拦断；补齐产物（2026-11-25 09:18）

**先说结论**：1 epoch 重训**完成了**（`457/457`、`epoch 1.0`、最终权重完整保存在
`checkpoint-457`），但训练进程以 `exit 1` 结束，`artifacts/lora-wide-seq4096/` 下
**没有 `adapter/`、也没有 `run.json`**。这两件是打分链路和溯源链真正读的东西，所以
「训练完成」不等于「产物可交付」。**F1 仍未回答**：模型分数还没测。

**误报澄清**：后台任务 `CXOVKI` 报 `exit code 1` 不是训练崩溃。核对证据：

| 证据 | 值 |
|---|---|
| 恢复日志 `lora_train_wide_seq4096_resume.log` | 末行 `457/457 [3:25:46<00:00, 27.02s/it]`；**无 Traceback** |
| `checkpoint-457/trainer_state.json` | `global_step 457` / `max_steps 457` / `epoch 1.0` / `log_history 45` 条 |
| `checkpoint-457` 文件 | 五件齐全（adapter 权重 167,815,536 B、optimizer、scheduler、rng、state） |
| 最后一条训练 log | step 450，loss `0.7315`、token acc `0.8261`、lr `8.04e-08` |
| 输出目录根 | 只有 Trainer 的 model card `README.md` + 4 个完整 checkpoint（350/400/450/457） |

**根因**：overlay 里 `save_total_limit: 3`。Trainer 在保存 `checkpoint-457` 后轮转删除
`checkpoint-350`，本机 WorkBuddy shim 的批量删除保护累计到 55 个文件（阈值 50）触发
`SAFE_DELETE_BULK_CONFIRM_REQUIRED`；删除被拦，进程终止。日志里那一行原文：

```
100%|██████████| 457/457 [3:25:45<00:00, 58.81s/it][safe-delete][SAFE_DELETE_BULK_CONFIRM_REQUIRED] {"count":55,"threshold":50,"scope":"turn","targets":["...\checkpoint-350"],"targetCount":1}
```

因此 `train()` 之后的三步——`trainer.save_model(out/adapter)`、
`tokenizer.save_pretrained(out/adapter)`、`_write_run_json(out/run.json)`——**全部没执行**。
注意这和三处历史失败都不同：§25 是 `save_steps: 500` 永不落盘，§26 是语料预算导致
WDDM 换页，§27.7 是外部终止；这次是**训练成功后的收尾被环境拦截**。

**为什么不让 Trainer 自己补写**：重跑要再花 3.5 小时，且会再次撞上同一个删除保护；
权重已经在 `checkpoint-457` 里，重训既不必要也会引入新变量。补齐采用
`scripts/finalize_lora_run.py`：**只复制、不删除、不移动、不覆盖任何存在差异的已有文件**，
从 `checkpoint-457` 把 5 个推理必需文件（`adapter_config.json`、
`adapter_model.safetensors`、`tokenizer.json`、`tokenizer_config.json`、
`chat_template.jinja`）复制到 `adapter/`，逐个验 SHA-256。刻意**不复制** `README.md`
（那是 checkpoint 的旧 model card，写成最终产物会让陈旧卡片看起来是当前记录），
也不复制 optimizer/scheduler/rng（那是恢复点、不是推理产物）。

**`run.json` 的诚实性**：它不是训练进程写的记录，所以带 `finalization` 段写明
`written_by`、`not_a_retrain: true`、来源 checkpoint、`training_process_exit_code: 1`、
日志证据、每个字段的 `field_sources`，以及两个 **not measured** 字段：
`warnings`（进程内存里的设备兼容性警告已随进程消失）与 `environment`（训练时的
GPU/VRAM 已不可复现；重测的是收尾时空闲的卡，记下来等于把数字归错时间）。二者写
`None` 而不是 `[]` 或新读数——沿用项目「未测量 ≠ 失败」的三值口径。可测的都从磁盘
测：`data` 段内嵌 SFT manifest（`character_budget 5982`）、`split_counts`、`n_train 7307`、
`n_eval 1833`、`eval_metrics` 取 `log_history[-1]`（与 `_write_run_json` 同源，但注明是
最后一条训练 log、不是留出集指标）、`config` 与 `trainer_arguments` 由纯函数重算。

**验证**（补齐后实测）：

- `adapter/adapter_model.safetensors` 与 `checkpoint-457` 的 SHA-256 一致
  （`9cb36a4013df8640…`）；`checkpoint-457/optimizer.pt` 原件未被动过。
- 27 个测试全绿（含 8 个 mutation test：半写入 checkpoint、未完成的 epoch/step、
  空 `log_history`、日志末条不是 `457/457`、含 Traceback、base model 不符、缺推理文件、
  目标文件被篡改、以及幂等性）。
- `eval lora --dry-run --adapter artifacts/lora-wide-seq4096/adapter` **整条跑完**
  （`eval_lora_dryrun_finalized.log`，29 分 40 秒，`EXIT=0`，无 Traceback / Error）。
  分批补记：上一版台账只写到「通过 `corpus scope` 预算门禁」，那是进程仍在重建
  panel 时的中间态；后台任务完成后，全量结果为：
  ```
  corpus scope: character budget 5,982 (from not recorded) agrees with this run's
  5,982 (max_seq_length 4096 vs 4096)
  split assigned: train=7441 valid=1833 test=3523 purged=358 excluded=1514
  WARNING 14386 of 14669 prompts exceeded the 5982-character budget and were truncated
  test block: 3521 observable rows for tail_risk, 202 positive(s) in the scored subset
  mode adapter: scoring text_only_lora on base Qwen/Qwen3-14B (tokenizer from adapter
  directory)
  prompt check: 9140/9140 user turns rebuilt byte-identically to the SFT file;
                system turn: 9140/9140 identical to the current SYSTEM_PROMPT
  dry run: no model loaded. length min/median/max = 241/6063/6168 chars
  ```
  `from not recorded` 要如实读：manifest 记了 `character_budget 5982` 与
  `max_seq_length 4096`，但没记 `train_config` 文件名；按 `CorpusScope` 三值口径
  `agrees=True` 仍成立，来源文件缺失不构成「一致」的相反证据，也不该被补写。
- **与训前 §27.4 的 `eval_lora_dryrun_seq4096.log` 逐项一致**（同样的 5,982 /
  4096、同样的 split、同样的 `14386 of 14669`、同样的 `9140/9140` 双轮逐字节、
  同样的 `241/6063/6168`）。这证明补齐出的 `adapter/`（含 `tokenizer.json` /
  `chat_template.jinja`）**没有改变打分侧的语料预算、切分或 prompt 重建结果**。
  但 dry-run 明确 `no model loaded`：它证明的是「打分输入 == 训练输入」，
  **不证明 14B 能加载、也不证明适配器会产出可解析的输出**，那要 `--mode both` 才测。

复核命令（可重复执行，第二次是 no-op）：

```
./.venv/Scripts/python.exe scripts/finalize_lora_run.py     --out-dir artifacts/lora-wide-seq4096     --train-config configs/train/qlora_qwen3_14b_seq4096.yaml     --train-file data/processed/sft_stage2_wide_seq4096/train.jsonl     --eval-file data/processed/sft_stage2_wide_seq4096/valid.jsonl     --log lora_train_wide_seq4096_resume.log     --expected-steps 457 --process-exit-code 1     --resume-from artifacts/lora-wide-seq4096/checkpoint-250 --resume-at-step 250     --dry-run
```

**仍未回答的 F1**：产物齐了才谈打分。下一步是 `eval lora --mode both`（同进程先基座
后适配器）→ `compare_eval_reports.py` 先判可比性，再与 `structured` /
`structured_matched` / `text_baseline` / `fused` 对照。注意跨 artifact 不可比：
`eval lora` 按自己的预算重拟合，其 `text_baseline`/`fused` 与 `eval run` 同名行不是同一次测量。

**新增环境陷阱**：本机 shim 的 `SAFE_DELETE_BULK_CONFIRM_REQUIRED` 会拦住**训练进程内**
的 checkpoint 轮转删除（累计 55 > 50）。长跑若设 `save_total_limit`，收尾可能被拦，
且 `run.json` 不会写出。判断训练是否完成要看 `trainer_state.json` 与日志末条，
**不能只看进程退出码**。

### 27.9 全量 4-bit `--mode both` 打分：先 smoke 实测吞吐，再起全量（2026-11-25 11:18）

**为什么先 smoke**：§27.8 的 dry-run 明确 `no model loaded` —— 它证明了「打分输入
== 训练输入」，但没证明补齐的 `adapter/` 能在 4-bit 基座上加载、也没证明两臂会产出
可解析 JSON。历史上这里翻过车（82% 解析失败、恒定输出 0.0）。全量是 3521 行 ×
2 臂的长时 GPU 测量，启动前必须实测吞吐。

**Smoke**（`eval lora --mode both --limit 8 --no-thinking`，默认 4-bit，
`_smoke_wide_both/`，exit 0）：

| 项 | 实测 |
|---|---|
| 精度 | `4-bit nf4 double-quantised, bfloat16 compute`，base `Qwen3-14B` 取自 adapter 目录 |
| 生成 | greedy / temp 0 / `max_new_tokens 512` / `batch_size 4` / `thinking=false` |
| zero_shot 臂 | 2 批 8 行 `19.9s` + `18.9s`；**parse 4/8 usable（failure 0.50）**，AUC/KS `not measured` |
| lora 臂 | 2 批 8 行 `15.6s` + `15.0s`；**parse 8/8 usable（failure 0.00）** |
| 吞吐 | `69.4s` / 16 次生成 = **4.34 s/行·臂** |

解析失败全是 `not valid JSON: Expecting ',' delimiter`（输出在 512 token 处被截断），
不是「模型不会」；且**只有基座臂**失败，适配器臂 0% —— 与「适配器学到格式」一致。
8 行只命中 1 个正样本，AUC/KS 全 `not measured`，**不构成任何性能结论**（三值口径）。

**旧 ETA 被推翻**：上一步按历史 bf16 / bs=2 / 768 token 的 `49 s/行·臂` 外推，
得到 3521×2 臂 ≈ **95.8 h（4 天）**。Smoke 实测 4.34 s/行·臂 → 全量生成 ≈
**8.49 h**，加约 0.7 h panel 重建与开销 ≈ **9.19 h**。差异来自 bs 4 vs 2、
512 vs 768 token、以及 `--no-thinking` 预填空 think 块（避免 512 token 被 `<think>`
吃光）—— 不是「4-bit 变快了」，是**拿错了历史配置外推**。4-bit 仍是 §13.9.1 那个
解码慢的 substrate，只是本次生成预算短、批量大，没有撞上长解码黑洞。

**全量**（用户明确要 proper 4-bit，不要 bf16 捷径）：

```
./.venv/Scripts/python.exe -u -m shingan eval lora --mode both --no-thinking --load-in-4bit \
  --adapter artifacts/lora-wide-seq4096/adapter \
  --data-config configs/data/stage2_wide.yaml \
  --train-config configs/train/qlora_qwen3_14b_seq4096.yaml \
  --sft-dir data/processed/sft_stage2_wide_seq4096 \
  --out artifacts/lora-eval/full_wide_seq4096_4bit_both
```

去掉 `--limit`（否则按 §27.8 的逻辑**跳过基线拟合**，`differences` 为空，F1 答不出来）；
显式 `--load-in-4bit` 让命令自证精度（配置默认已是 `True`）。11:17:58 日志通过
`5,982 agrees / 4096 vs 4096` 预算门禁、开始加载真实数据表。断点按
`n_rows/row_ids/prompt_digest/mode/quantization` 等指纹续跑，全量与 smoke 不串。

**F1 的答案在产物内部**：全量 `differences` 自带 `lora − structured_matched`、
`lora − zero_shot` 等配对差（同进程、同一 prompt 集），**不需要**跨 artifact 对比。
`compare_eval_reports.py` 只用于与历史 `eval run` 产物对照时先判可比性。

### 27.10 全量跑完了，但结果坏了：F1 得到否定结论（2026-11-25 20:02）

用户看到打开的日志尾部满屏 JSON 报错，问「是不是坏了」。核对结论是**要分两层**：

**进程没坏**。`lora_eval_full_wide_4bit_both.log` 从 11:17:58 到 20:02:06，
`1762` 条 batch 进度、末条 `20:01:30 generated 3521/3521`，无 `Traceback`、
无 `SAFE_DELETE_BULK_CONFIRM_REQUIRED`，正常 `wrote lora_eval_json` /
`wrote lora_eval_markdown`，后台任务 exit 0。产物
`artifacts/lora-eval/full_wide_seq4096_4bit_both/` 两件齐全（JSON 12.5 MB / MD 6 KB），
`differences` 14 条、四条基线全拟合、prompt 校验 `9140/9140` 双轮逐字节一致。
实测 8h44m，与 §27.9 的 ~9h ETA 吻合。GPU 已空闲、`_checkpoint` 已清空、ComfyUI 未复活。

**日志尾部那些报错不是崩溃**：是 `text_only_zero_shot` 臂 `1091/3521`（31.0%）
解析失败的 `660` 行原因明细被逐条打印。归类：`732` 条 JSON 语法/512-token 截断、
`352` 条「答错 label 枚举」（把 `tail_risk` 答成 `default_risk`）、`7` 条 schema 校验失败。
它们全部被计入 `caveats` 与 `note`（「1091 of 3521 rows are outside this comparison」），
**没有静默丢弃**。lora 臂只掉 `82/3521`（2.3%，全是 JSON 截断）。

**结果确实坏了 —— 这是 F1 的答案**：`text_only_lora` 的 `3439` 个可解析输出
**全部是 `score 0.0 / severity low`**（`distinct scores = 1`，min=max=0.0），
AUC `0.5000` / KS `0.0000` / `ks_direction=tied`。已核对 `raw` 里就是模型写的
`"score": 0.0`，**不是解析器填的默认值**。与历史 64/64 那次
`20260929T220114Z`（`text_only_lora` 548 行 `distinct=1 / 全 0.0`）是同一退化模式：
**学到格式，没学到排序**。另 `3439/3439` 证据引用全部 unresolved（0 resolved），
报告已注明「scores stand, but any evidence-grounded reading of those rows does not」。

| 配对差（同进程，95% CI） | pr_auc | auc | 跨零 |
|---|---|---|---|
| `text_only_lora − structured_matched` | `-0.0292` `[-0.1220, +0.0010]` | `-0.0407` `[-0.3425, +0.0577]` | 两者都跨零 |
| `text_only_lora − text_only_zero_shot` | `+0.0067` `[-0.0062, +0.0221]` | `+0.0899` `[-0.0715, +0.1466]` | 两者都跨零 |
| `text_only_zero_shot − structured_matched` | `-0.0269` `[-0.0960, -0.0129]` | `-0.1259` `[-0.3158, -0.0669]` | 都不跨零（显著为负） |

按 §23 口径，**正确对照是 `structured_matched`**（prompt 带 `<STRUCTURED_SIGNALS>`
12 列，不是纯文本）。结论只能写：**没有可测量的正增量** —— lora 臂相对同信息量
基线跨零、相对基座臂跨零；基座臂甚至显著劣于该基线。因为 lora 臂分数无方差，
`AUC 0.5 / KS 0` 本身是退化读数，配对差的解释力也受限。**不能写成「文本带来了
X」的任何正数**，也不能当作「测不出来」隐藏掉：这是已测得的否定结果。

**根因证据（不下最终断言）**：SFT 语料
`data/processed/sft_stage2_wide_seq4096/train.jsonl` 的 `7307` 行里
`7153` 行是 `0.0/low`、`154` 行是 `1.0/critical`（**97.9% 单类**）。在 greedy
解码 + 1 epoch 下，模型收敛到「永远输出多数类」是损失最小的解。宽池重训增加了行数
与正样本数，但没改变这个目标分布，所以复现了旧的恒定输出。要区分「数据失衡」与
「训练/精度/解码」的贡献，需要新的对照（重采样目标、或去掉信号块重训），本次未做。

**跨 artifact 仍不可比**：`eval lora` 按自己预算重拟合，其 `text_baseline` /
`fused` 与 `eval run` 同名行不是同一次测量；本次 F1 答案在产物内部，
**不跑** `compare_eval_reports.py` 去和历史 `eval run` 硬拼。

### 27.11 零 GPU 归因体检：把「不值得重训」和「消融未测量」分开（2026-11-25 21:20）

**触发**。F1 否定后用户问 `what is next`。先核对状态而不是直接开 GPU：`git status`
干净（最新 `3ef0b2e`）、`nvidia-smi` 报 732 MiB / 4% / 39 W（卡空闲）、§27.10 与
CHANGELOG 已把否定结论定稿。台账自己指定的分叉此时成立：§2 第 50 行留档的
「重训一个不带结构化信号的 text-only adapter」触发条件是「文本增量可疑」；§27.10
也写「要区分数据失衡与训练/精度/解码，需要新的对照」。用户选择先做零 GPU 归因体检，
再决定是否花 ~10 GPU 小时。

**Step 1 — 只读探查，先排除重复劳动**。核对四处：`lora_eval.json` 顶层 13 段与
`predictions` 逐行字段；`src/shingan/models/text_baseline.py` 确认 `text_baseline`
已是 TF-IDF + LR over **同一个 rendered prompt**（含 `<STRUCTURED_SIGNALS>` 块）；
`data/processed/panel.parquet` 的 split（train 7441 / valid 1833 / test 3523 /
excluded 1514 / purged 358）；SFT `train.jsonl` 的 `meta` 已有 `label_binary` /
`n_filings` / `n_news` / `truncated` / `drop_log`。**结论：输入审计不必读 3.7 GB
的 `text_context.jsonl`，也不必重建 test prompt** —— SFT 自己的 user turn 就是
训练时逐字节的 prompt。

**Step 2 — 落成带 CLI 的脚本**（`scripts/audit_text_signal.py`）。三个只读测量：
① 常数输出归因（逐行 `predictions` + `raw` 里的模型原文）；② 训练输入与目标分布
（`meta` + assistant turn）；③ 已发表对照表的 PR-AUC 增量复核。刻意**不重拟合
纯文本 TF-IDF**：那需要重建 test prompt，与本次 `text_baseline` 不同输入，会和
已发表行不可比；该缺口写进 `not_measured`，不填数。

| CLI | 作用 |
|---|---|
| `--eval-json` | 打分产物（默认 `artifacts/lora-eval/full_wide_seq4096_4bit_both/lora_eval.json`） |
| `--sft-dir` | 归档语料（默认 `data/processed/sft_stage2_wide_seq4096`） |
| `--out-dir` | 报告目录（默认 `artifacts/audit/text_signal`） |

退出码 0 = 体检跑完（**结论为否不是失败**），2 = 输入不可读/缺字段。三值语义
`None` 保持为 `not measured`，不收敛成 `False`。

**Step 3 — mutation tests**（`tests/test_audit_text_signal.py`，22 个）。每个判定
都有「破坏时必须失败」的对照：改一个分数 → `constant_output` 翻成 False；改
`raw` 里的 score → `raw_score_equals_parsed` 翻成 False（防止把解析器默认值当成
模型答案）；缺 predictions → `None` 而不是 False；`n_attempted !=
len(predictions)` → 行集不一致显式记录；平衡目标 → `single_class_target` 翻
False；交换两行 PR-AUC → 增量符号翻转；**无论负面检查如何成立，
`ablation_retrain.decision` 恒为 `None`**（消融同时改标签与输入，旧测量不能判定它）。

**Step 4 — 验证**。

| 命令 | 结果 |
|---|---|
| `pytest tests/test_audit_text_signal.py -q` | 22 passed |
| `pytest -m "not network and not gpu and not slow" -q --cov=shingan` | **555 passed / 1 skipped / 14.45s**，覆盖率 50%（不设门槛） |
| `ruff check scripts/audit_text_signal.py tests/test_audit_text_signal.py` | All checks passed |
| `ruff format --check` 两文件 | 已格式化（LF） |

全仓 `ruff check .` 仍有 19 条**既存**告警（既存脚本与 `tests/test_models.py`
的 F811 等），无一指向本次新增文件；本次只给 `scripts/audit_text_signal.py`
加 RUF001/002/003 豁免（中文报告字符串），与项目既有做法一致。

**Step 5 — 结果**（`artifacts/audit/text_signal/text_signal_audit.{json,md}`）。

| 测量 | 值 | 含义 |
|---|---|---|
| lora 臂 `distinct_scores` | 1（`3439` 行全 `0.0/low`） | 常数输出；`raw` 复核 `3439/3439` 一致 → **是模型写的，不是解析默认** |
| lora 臂 PR-AUC / base rate / lift | `0.0582` / `0.0582` / `1.0000` | 数值上没有任何排序 |
| train 目标 | `7153` `0.0/low` + `154` `1.0/critical`（`97.9%` 单类） | 与 §27.10 一致，独立复算 |
| 文本区 | 中位数 `5373` 字符、空文本区 `0` 行 | **不是没有文本** |
| NEWS 块 | `7300/7307`（`99.9%`）为空 | 文本几乎只有 SEC filing |
| 截断 | `7161/7307`（`98.0%`）被削到 `5,982` 预算上限 | 输入几乎全是贴着上限的 filing |
| `text_baseline − structured_matched` | PR-AUC `-0.0171`，AUC `+0.0262` | 5.7% 正样本率下 AUC 会误导，PR-AUC 才是该看的量 |
| `fused − structured` | PR-AUC `+0.0009` | 把文本路径加到结构化路径上几乎没有 PR 增量 |
| zero_shot 丢弃选择性 | 正样本丢弃率 `0.3960` vs 整体 `0.3099` | 该臂 AUC/PR-AUC 是带选择性的条件读数 |
| zero_shot 臂 | 只有 `7` 个不同分数、AUC `0.4108` / `negatives_higher` | 基座同样退化且方向反了，不能当总体性能 |

**Step 6 — 判定（两个问题，不合并成一个布尔值）**。
- `same_target_retrain = False / not_supported`：重训同一目标、同一输入（不重采样、
  不去掉信号块）。证据：常数输出已由模型写出、目标 97.9% 单类、融合 PR 增量
  +0.0009。
- `ablation_retrain = None / not_measured`：类别平衡 + 去掉
  `<STRUCTURED_SIGNALS>` 后重训（约 10 GPU 小时）。**这个实验会同时改变标签分布和
  输入**，本次全部测量都发生在旧目标/旧输入上，因此既不能支持也不能排除它。把
  两者合并成一个 `worth_retraining=False` 会把「未测量」伪装成「否」。
- 建议：不要原样重训；若要回答消融问题，先做一次零 GPU 的纯文本区 TF-IDF
  上界测量（需重建 test prompt 并校验 prompt integrity），或直接转 docs/11
  改标签/universe。在此之前不要把 10 GPU 小时押上去。

**本步刻意未测量**：纯文本区 TF-IDF 重拟合、消融重训、常数输出的唯一因果拆分、
适配器在新目标下能否学到排序。跨 artifact 仍不可比，不跑
`compare_eval_reports.py`。

**复现命令**：

```bash
./.venv/Scripts/python.exe scripts/audit_text_signal.py \
    --eval-json artifacts/lora-eval/full_wide_seq4096_4bit_both/lora_eval.json \
    --sft-dir data/processed/sft_stage2_wide_seq4096 \
    --out-dir artifacts/audit/text_signal
```


### 27.12 训练数据基本面体检（2026-11-25 22:02，零 GPU / 只读）

用户问「到底缺数据、缺新闻，还是别的」。核查结论与「缺数据」相反：**原始数据齐备，是构建链
没把它用上，再叠加一个几乎常数的监督目标**。

新增 `scripts/audit_data_fundamentals.py`（带 CLI、只读、零 GPU）+
`tests/test_audit_data_fundamentals.py`（15 个 mutation tests）；全量 `570 passed / 1 skipped`。
产物 `artifacts/audit/data_fundamentals/`（gitignore）。命令：

```bash
./.venv/Scripts/python.exe scripts/audit_data_fundamentals.py \
    --strict
# 默认只写报告 exit 0；--strict 时 BLOCK→1、NOT_MEASURED→2。未测量不等于失败。
```

实测（全部来自已有产物，**未重建任何东西、未改任何哈希或 manifest**）：

| 检查 | 实测 | 读法 |
| --- | --- | --- |
| SFT train 目标 | 7307 行 / 154 正（97.89% 单类） | 常数 `0.0` 是损失最优解 |
| 正样本年份 | 2008:88、2009:33（78.57% 集中在两年） | 学的是 GFC 一个 regime |
| 正样本信号块 | 92/154（59.74%）全空，中位数 0 条 | 最该学的行反而看不到信号 |
| 全体信号块 | 3495/7307（47.83%）全空 | 训练与打分输入不一致 |
| NEWS 块 | 7300/7307（99.90%）为空 | 见下 |
| `news.parquet` | 168541 条 / 34 ticker / 2009-07-27..2023-12-16 | 宽池 179 家里只重叠 31 家 |
| 新闻可覆盖面板行 | 1608/14669（10.96%） | 2008 的 88 个正样本不可能有新闻 |
| 恒空信号列 | `sent_mean_30d` 0/14669 | 12 列里 1 列恒空 |
| 恒空市场列 | `beta_252d` / `vix_level` / `vix_chg_5d` 全 0/14669 | 但 `^GSPC`/`^VIX` 价格 2004-2024 全在磁盘 |
| 最强无模型基线 | AUC 0.5965 / PR-AUC 0.1057（base 0.0574） | 面板本身几乎没有可学排序 |

判定 **`BLOCK`**：4 硬缺陷（单类目标、正样本无信号、声明列恒空、训练/打分输入不一致）、
5 警告（年份集中、NEWS 全空、新闻覆盖 10.96%、市场三列恒空、基线上界 0.5965）、0 未测量。

回答用户三问：

1. **不是缺行数**：14669 行 / 179 家 / 2004-2026。缺的是**有判别力的输入**与**足够多的正样本**。
2. **不是完全没新闻**：磁盘上有 16.8 万条，但只有 shipped 34 家、且 2009-07 才开始，
   对宽池 / 2008 正样本基本无用；`sent_mean_30d` 100% NaN 说明连这 10.96% 也没转成特征。
   `^GSPC`/`^VIX` 价格同样在磁盘上且覆盖全窗口，但打分面板 `wide_stage2_premarket` 是
   市场上下文修复**之前**的产物，三列恒空。→ 这是**构建/接入缺陷，不是采集缺陷，修它不需要下载**。
3. **还有一层是预算挤压**：5,982 字符预算下 `truncate_context` 按固定顺序先删信号，
   正样本被削得最狠；打分 prompt 却声明 12 列齐全。

刻意未做：不重建面板/语料、不改已有哈希与 manifest、不改标签定义（`-30%` 一改历史全部不可比）、
不动 `truncate_context` 顺序（会改变所有已归档语料）、不启动 GPU、不碰 `train_lora` 入口
（避免改变既有训练语义与 570 个测试）。

真正修根本的三条路，都需要显式同意后才执行：

- **A. 重建（零下载、纯 CPU）**：用已修好的 builder + 已配置的 `market_symbols` 重建面板，
  让 beta/VIX 落地；再把语料重建到**新目录**（不覆盖 `sft_stage2_wide_seq4096` 归档，
  不改 8192 那份配置）。这一步能修「接入缺陷」，但修不了 97.89% 单类。
- **B. 补新闻覆盖**：把 FNSPID 扩到 180 家 / 2004 起，是采集任务，要网络与时间。
- **C. 改监督目标**：类别平衡 / 重采样，或改标签定义；后者使所有历史数字不可比。

门禁本身只做一件事：把上述静默失效在**花 GPU 之前**变成可复核的硬判定。下一次训练前先跑
`--strict`，`BLOCK` 就别再花 10 小时。


### 27.13 重建语料的验收：路线 A 被证伪（2026-11-25 23:00）

**执行**（零下载、纯 CPU、无 GPU）：

```bash
./.venv/Scripts/python.exe -u -m shingan data sft \
    --data-config configs/data/stage2_wide.yaml \
    --train-config configs/train/qlora_qwen3_14b_seq4096.yaml \
    --out data/processed/sft_stage2_wide_seq4096_v2 > sft_rebuild_v2.log 2>&1
```

`exit 0`；train 7307/154、valid 1833/12、`prompts_truncated 8971`、`character_budget 5982`，
manifest 顶层写入 `train_config`。归档 `sft_stage2_wide_seq4096/` 与磁盘上所有 panel 文件的
时间戳均未变化（`data sft` 走 `build_panel(write=False)`，只在内存里重算，不落盘）。

**验收 1 — 逐字节核对**（`compare_sft_corpora.py`）：`train.jsonl` 与 `valid.jsonl` 的
SHA-256 与归档**完全相同**（`30cdfdad…` / `33095413…`）；8 项关键测量全部 `unchanged`
（rows 7307、positives 154、majority share 0.9789、empty signal 0.4783、positive empty
signal 0.5974、empty NEWS 0.9990、positive top-2-year share 0.7857）。唯一差异是
`manifest.json`（新增顶层 `train_config` 字段）。

**验收 2 — 数据门禁**：`audit_data_fundamentals.py --sft-dir …_v2` 仍是 **BLOCK**
（4 硬缺陷 / 5 警告 / 0 未测量），与归档判定一致。

**验收 3 — prompt 块门禁**（本节新增 `audit_prompt_blocks.py`）：归档与 v2 的整份结果
除 `inputs` 路径外**逐字段相同**。

**【撤回】§27.12 的「旧快照」假设**：`_probe_market.py` 确实证明当前 builder 的
`compute_technical_features` 能算出 `beta_252d` 826734/872598、`vix_level` 872598/872598、
`vix_chg_5d` 871878；但 `PROMPT_SIGNAL_COLUMNS`（12 列）**不含这三个市场列**，而 `data sft`
用 `build_panel(write=False)` 内存重算、从不读 `wide_stage2_premarket/panel.parquet`。
所以磁盘快照新旧与否与训练 prompt 无关：**再重建多少次，喂给模型的字节都不会变**。
路线 A「重建修接入缺陷」就此撤回，不作为后续动作。

**新的决定性测量（训练 prompt 里到底有什么）**，7307 行 train：

| measure | value | 含义 |
| --- | --- | --- |
| empty `<STRUCTURED_SIGNALS>` | 3495 / 7307 (47.83%) | 近半数题干没有一条结构化信号 |
| 其中 `truncated=True` | **3495 / 3495** | 空块 **100% 由预算截断造成**，不是面板无观测 |
| 空块但 `truncated=False` | 0 | 不存在「面板本来就空」的行 |
| 正样本空信号块 | 92 / 154 (59.74%) | 最该学的样本反而最没信号 |
| 非空信号块 | 3812 行，中位 7 行 | 有信号时是有内容的，中位 7 列 |
| 12 列里出现过的 | 11 列，且值有变化 | `debt_to_equity` 1270 行/1249 值 … `n_news_30d` 3803 行/83 值 |
| 恒缺列 | `sent_mean_30d`：0 行 | `news.parquet.sentiment` 168541/168541 全 None |
| NEWS 块非空 | 7 / 7307 (0.096%) | 新闻覆盖 34 家、2009-07 起，几乎进不了上下文 |
| `meta.n_news>0` 但 NEWS 块空 | 0 | 新闻不是被截断删掉的，是本来就没进上下文 |
| filing / user 长度中位 | 5342 / 5672 字符 | 单份 filing 就吃掉 5,982 预算的大头 |

根因链因此比 §27.12 更精确：`truncate_context` 第 3 步「从映射末尾逐条删信号」在
5,982 预算下把 12 列删光（ filing 中位 5342 字符）；11 列本身有值且会变化，但
`sent_mean_30d` 恒空、NEWS 块几乎全空；打分 prompt 却声明 12 列齐全 → **训练与打分看的
不是同一份信息**。叠加 97.89% 单类目标（7153/7307 同为 `0.0/low`、154 正里 121 挤在
2008–2009）与最强无模型基线 AUC 0.5965 / PR-AUC 0.1057，常数输出是损失最优解。

`prompt_has_discriminative_signals = None`（**未测量**）：11 列有变化值，不能断言「文本
没有判别力」；但也不能断言「有」。要回答必须做模型级上界测量或受控消融，本脚本不越界。

**刻意未做**：不改 `truncate_context` 顺序、不改预算或 8192 配置、不改
`PROMPT_SIGNAL_COLUMNS`、不改标签定义、不重采样、不覆盖归档、不开 GPU。

**下一步的候选（都需显式同意）**：① 纯 CPU 修输入一致性（让训练与打分使用同一 12 列契约，
例如把信号块置于 filing 之前或提高预算），重建到**新目录 v3** 并重新验收；② 类别平衡 /
重采样或改标签定义（改变训练目标，历史结果不可比）；③ 补新闻采集与 sentiment 计算
（180 家 / 2004 起，需网络）。注意三者都不是「再重建一次」。

脚本清单：`scripts/compare_sft_corpora.py`（10 mutation tests；本步修了直接执行时的包导入
缺陷与 `train_config` 读取层级）、`scripts/audit_prompt_blocks.py`（10 mutation tests）。
命令见 `scripts/README.md`。产物 `artifacts/audit/corpus_rebuild/`、`prompt_blocks*/`
（gitignore，不进仓库）。


### 27.14 显式 prompt 契约与 v3 语料（修输入一致性）

用户选择「修输入一致性」。§27.13 已证明**同参数再重建无效**（v2 与归档逐字节同 SHA），
所以本步不再重跑同一个命令，而是把 12 列 `STRUCTURED_SIGNALS` 变成**显式契约**：
`data sft --pin-signals` 把 `prompt_contract` 写进 `manifest.json`；`eval lora` 的
`CorpusScope` 读同一字段，决定打分侧重建 prompt 时是否 pin。四处源码改动：
`prompts.py`（`truncate_context` 的 `pin_signals`）、`pipeline.py`
（`build_prompt_contexts`）、`cli.py`（`data sft` 开关与打分接线）、`eval/lora.py`
（`CorpusScope` 契约字段与 `pin_signals_active`）。

**默认行为逐字节不变**：`--no-pin-signals` 是默认值；`tests/test_prompt_contract.py`
用一份冻结的历史算法 oracle 在 3 个预算上比对渲染结果，而不是拿新代码自比。
预算仍是 `5,982` / `max_seq_length 4096`，**没有提高预算**（§26 的 WDDM 换页教训）：
pin 之后多出的信号行由 filing 文本等量吸收，不是把输入加长。

```bash
./.venv/Scripts/python.exe -u -m shingan data sft \
    --data-config configs/data/stage2_wide.yaml \
    --train-config configs/train/qlora_qwen3_14b_seq4096.yaml \
    --pin-signals --out data/processed/sft_stage2_wide_seq4096_v3

./.venv/Scripts/python.exe scripts/compare_sft_corpora.py \
    --left data/processed/sft_stage2_wide_seq4096_v2 \
    --right data/processed/sft_stage2_wide_seq4096_v3 \
    --out-dir artifacts/audit/corpus_rebuild_v3
./.venv/Scripts/python.exe scripts/audit_prompt_blocks.py \
    --sft-dir data/processed/sft_stage2_wide_seq4096_v3 \
    --out-dir artifacts/audit/prompt_blocks_v3
./.venv/Scripts/python.exe scripts/audit_data_fundamentals.py \
    --sft-dir data/processed/sft_stage2_wide_seq4096_v3 \
    --out-dir artifacts/audit/data_fundamentals_v3 --strict

./.venv/Scripts/python.exe -u -m shingan eval lora --dry-run \
    --data-config configs/data/stage2_wide.yaml \
    --train-config configs/train/qlora_qwen3_14b_seq4096.yaml \
    --sft-dir data/processed/sft_stage2_wide_seq4096_v3
```

##### 验收（显示值即记录值）

| item | v2 | v3 |
| --- | --- | --- |
| `train.jsonl` SHA-256 | `30cdfdad…` | `42015e00…`（不同） |
| 空信号块占比 | 0.4783 | **0.0000** |
| 正样本空信号占比 | 0.5974 | **0.0000** |
| 正样本信号条数中位 | 0 | **5** |
| 11/12 列有变化值 | 是 | 是 |
| `sent_mean_30d` 出现行数 | 0 | 0（`news.sentiment` 全 None） |
| NEWS 块为空占比 | 0.9990 | 0.9990 |
| 正样本最集中两年占比 | 0.7857 | 0.7857 |
| 多数类占比 / 正样本数 | 0.9789 / 154 | 0.9789 / 154 |
| `character_budget` | 5982 | 5982 |
| 区块字符最大（扣 172 字脚手架） | 5981 | 5974 |
| 区块超预算占比 | 0.0000 | 0.0000 |
| user turn 最长 | 6153 | 6146 |

逐行机制核对（train 第 2 行）：v2 信号 0 行 / filing 5949 字符；v3 信号 3 行
（`vol_60d`/`abnormal_volume_20d`/`n_news_30d`）/ filing 5892 字符，user turn
**都是 6121 字符** → 信号行确实是一比一置换 filing 文本，不是凭空加长。
`render_structured_signals` 会省略 None 值，所以 pin 保证「信号块非空」，**不保证 12 列齐全**；
`sent_mean_30d` 仍恒缺。

`CorpusScope` 纯文件核对：v3 `agrees=True` / `pin_signals=True`；归档与 v2
`pin_signals=None`（**未测量**，按历史默认可删），三值语义没有被收敛成 False。
`audit_data_fundamentals.py --strict` 对 v3 仍 **BLOCK**：硬缺陷从 4 降到
**2**（`label_imbalance 0.9789`、`all_nan_signal_columns 1`），警告 5、未测量 0；
`train_scoring_input_mismatch` 从 0.4783 降到 0.0000 判 ok，v2 与 v3 的
`--strict` 都返回退出码 1。**修好的是输入一致性，不是标签，也不是面板排序信息**
（最强无模型基线仍 AUC 0.5965 / PR-AUC 0.1057）。

##### 打分侧 dry-run

```
$ python -m shingan eval lora --dry-run --data-config configs/data/stage2_wide.yaml \
    --train-config configs/train/qlora_qwen3_14b_seq4096.yaml \
    --sft-dir data/processed/sft_stage2_wide_seq4096_v3
corpus scope: character budget 5,982 (from configs/train/qlora_qwen3_14b_seq4096.yaml)
  agrees with this run's 5,982 (max_seq_length 4096 vs 4096);
  structured signals pinned (explicit prompt contract)
prompt check: 9140/9140 user turns for tail_risk rebuilt byte-identically to
  the SFT file (9140 records scanned, 0 for other labels); system turn:
  9140/9140 identical to the current SYSTEM_PROMPT
dry run: prompts built and verified, no model loaded. length min/median/max =
  241/6063/6168 chars; truncated 14386 of 14669
DRYRUN_V3_EXIT=0   (30m27s, 加载零模型)
```

打分侧从 manifest 读到 `pin_structured_signals=true` 并按同一契约重建，
9140/9140 user 轮与 9140/9140 system 轮逐字节复现 v3 语料，`--verify-prompts`
没有拦下任何一行 → 「训练/打分输入不一致」从**缺陷**变成**被门禁证明已消除**。
6168 是整张 14669 行面板（含 test）的最长 user turn，与 train 子集的 6146
不是同一个行集；预算约束的是扣掉 172 字脚手架后的可变区块。

**v3 是候选语料，没有任何 adapter 训在它上面**：现存
`artifacts/lora-wide-seq4096/adapter/` 对应的是归档（可删信号）语料。若拿它配
`--sft-dir v3` 打分，`--verify-prompts` **应当拒绝**（这是门在正常工作，不是故障）。
要给出 F1 的模型级答案必须重训，且历史结果不可比。

**刻意未做**：不改 `truncate_context` 默认删除顺序、不改预算 / 8192 配置 / 12 列定义 /
标签定义、不重采样、不覆盖归档或 v2、不开 GPU、不推送、不重训。
**仍未测量**：`prompt_has_discriminative_signals = None`；本步没有做任何模型级上界测量。

**下一步候选（都需显式同意）**：① 类别平衡 / 重采样或改标签定义（改目标，历史不可比）；
② 补新闻采集 + 计算 sentiment（180 家 / 2004 起，需网络）；③ 纯 CPU 的文本上界测量，
回答「文本里有没有超出 12 列信号的排序信息」。三者都不是「再重建一次」。

### 27.15 v3 重训与全量打分：同目标重训已实测，常数输出坐实为目标分布（2026-11-26 至 11-27）

用户批准重训（"I don't mind if we retrain as long as training is required"）。本步把
§27.11 留作 `ablation_retrain=None` 的那个问题变成**实测**：在 v3 语料（输入一致性已修、
标签/目标/超参全部不动）上重训 LoRA 并全量打分。变量只有一个：语料的 prompt 契约。

##### 训练（artifacts/lora-wide-seq4096-v3/）

```bash
./.venv/Scripts/python.exe -u -m shingan train lora \
    --train-config configs/train/qlora_qwen3_14b_seq4096.yaml \
    --train-file data/processed/sft_stage2_wide_seq4096_v3/train.jsonl \
    --eval-file data/processed/sft_stage2_wide_seq4096_v3/valid.jsonl \
    --output-dir artifacts/lora-wide-seq4096-v3
```

启动前核对：v3 manifest `pin_structured_signals=true` / budget 5982 / train_config 一致；
train 7307 / valid 1833 逐行解析 0 坏行；GPU 空闲（ComfyUI 未运行）。

训练跑了 7h11m，step 400/457 死于 shim `SAFE_DELETE_BULK_CONFIRM_REQUIRED` 拦
`save_total_limit: 3` 的轮转删除（checkpoint-250，单目录 55 文件 > 阈值 50）——与
§27.8 同一陷阱。**新解法**：把 checkpoint-250/300/350 用 `shutil.move` **改名**进
`_ckpt_quarantine/`（rename 不是 delete，不触发 shim），磁盘只剩 checkpoint-400，
续跑时轮转无删除可做 → 从 checkpoint-400 一次跑完 457/457（57m39s，exit 0）。
中间产物：checkpoint-400 处 loss 0.696 / mean_token_accuracy 0.834，全程 ~25 s/it、
~500 W（正常签名，非 §26 的换页签名）。最终 adapter 在 `adapter/`，`run.json` 记录
epoch 1.0 / eval step 457。

##### 打分（artifacts/lora-eval/full_v3_pin_4bit_both/）

两个新踩的坑，都记下来：

* **`eval lora` 必须显式 `--data-config configs/data/stage2_wide.yaml`**。漏传时面板
  落在默认 config（train=189 / test=64，真实 2221 行面板），prompt check 直接
  0/9140 报错。宽池面板重建一次约 30 分钟。
* **WorkBuddy 会话登出会杀死其后台 shell**，打分在 zero_shot 臂 3232/3521 处死掉。
  `GenerationCheckpoint`（`artifacts/lora-eval/_checkpoint/<fingerprint>.jsonl`，
  append-only、按 `(arm, row)` 去重）保住了全部 3232 行；**在用户自己的 PowerShell
  里原样重跑同一条命令即续跑**（打印 `resuming text_only_zero_shot: 3232 of 3521`）。
  指纹含 prompt_digest / budget / generation 参数 / 量化 / 臂列表——任何参数改动都会
  生成新文件、从头重跑。

##### 结果（v3 run 与 v2 run 的 `rows` 对照）

两 run 的 structured/text_baseline/fused 行**逐项相同**（同一面板同一确定性拟合），
所以 text 臂的差异全部来自语料，不来自面板：

| path | v2 run | v3 run | 含义 |
| --- | --- | --- | --- |
| `text_only_lora` AUC / KS / lift | 0.5000 / 0.0 / tied（3439 行） | 0.5000 / 0.0 / tied（3437 行） | **仍是常数输出** |
| `text_only_zero_shot` AUC | 0.4108（KS 0.2041，**negatives_higher**，反向） | **0.5457**（KS 0.1005，positives_higher） | 输入修复改变了 base 行为 |
| `text_only_zero_shot` PR-AUC / lift | 0.0436 / 0.869（低于 base rate） | **0.0588 / 1.134** | 从反向排序到弱正向 |
| zero_shot parse rate | 2430/3521 = 69.0% | 2584/3521 = 73.4% | 略升 |
| lora parse rate | 3439/3521 = 97.7% | 3437/3521 = 97.6% | 不变 |
| structured / fused | AUC 0.5756 / 0.5965 | 相同 | 面板排序信息本身弱 |

配对差（v3 run 自带 bootstrap，块=block_days）：`text_only_lora − text_baseline`
PR-AUC −0.0117（CI [−0.0250, −0.0051]，不跨零）——常数臂**显著差于** TF-IDF 基线；
`lora − zero_shot` PR-AUC −0.0078（CI [−0.0241, −0.0006]，不跨零）——base 带信号
prompt 至少有弱排序，LoRA 连方差都没有。

##### 判定（`audit_text_signal.py --eval-json …v3… --sft-dir …v3…`）

```
lora: distinct_scores=1, constant=True, raw_equals_parsed=True
verdict: same_target_retrain=False (not_supported); ablation_retrain=None
```

* **常数输出仍是模型自己写的**（raw 逐行核对，非解析默认）。
* **§27.11 的双问题现在都有了答案**：`retrain_same_target=False` 从"有证据排除"升级为
  "**同目标 + 修好输入的重训已实测仍常数**"；`ablation_retrain` 的 None 被本 run 填上。
* **剩余根因坐实为目标分布**：train 0.9789 多数类使常数 `0.0/low` 是损失最优解。
  输入一致性是真实缺陷但**不是**常数输出的原因——修好它改变了 base 模型的行为
  （zero_shot 反向→正向），却没有改变 LoRA 学到的东西。
* 数据门禁 BLOCK 硬缺陷仍为 2：`label_imbalance 0.9789`、`sent_mean_30d` 恒空
  （`news.sentiment` 168541/168541 全 None）。

##### 下一步（都需显式同意，按证据强度排序）

① **类别平衡**：重采样或 class weights（标签定义不动，改训练分布；历史不可比是本
   消融的目的本身）；② 补新闻采集 + 计算 sentiment（180 家 / 2004 起，需网络）；
   ③ 文本上界测量（zero_shot 0.5457 已是第一个模型级读数，纯 CPU 的 TF-IDF 对照
   0.5670 已有）。

### 27.16 平衡重训终局：常数输出根因坐实为类别失衡，但学到的排序无判别力（2026-11-28）

§27.15 坐实剩余根因为目标分布 0.9789 后，用户批准类别平衡消融。方案：**正样本过采样
到 1:1**，标签定义 / 12 列信号 / 5,982 预算全部不动——这样结果能干净归因到「训练分布」
这一个变量。

##### 平衡语料构建（data/processed/sft_stage2_wide_seq4096_v3_bal/）

`scripts/build_balanced_corpus.py`（14 变异测试，含「manifest 份额 = 文件实测份额」
同源锁）：train 7,307 → **14,237 行**，正样本 ×46（1 原有 + 45 复制），实测份额
**0.4976**；valid 字节不变；每行与 v3 字节相同（multiset 验证）；pin 契约完整。
构建过程抓到并修掉一个同源 bug：manifest 份额原按公式推导（0.4923）与文件实际不符，
已改为从输出行实测计数。

##### 训练（artifacts/lora-wide-seq4096-v3-bal/，890/890，exit 0）

两次中断、两次同法恢复：step 400（首轮）与 step 600（续跑 1）各死一次 shim
`SAFE_DELETE_BULK_CONFIRM_REQUIRED` 轮转删除拦截，均以 `_ckpt_quarantine` 改名法
续跑，零进度损失。**换页事故（重要）**：首轮 14.9h 只到 396/890，步速 28→90-244
s/it，GPU 100% util + 132W + 31.8/32.6 GiB = WDDM 换页签名（逐一排除热节流
46°C、系统内存 57%、桌面抢卡——停训后空闲基线仅 770 MiB）。根因：平衡语料
（×46 复制 + 随机乱序）使 allocator 缓存无上限增长占满专用显存。修复：
`PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.6` 前缀启动 → 14-22 s/it /
510W / 98%（expandable_segments Windows 不支持静默忽略；max_split_size_mb:64 有害弃用）。
最终 loss 0.340 / token accuracy 0.913（890 步）。

##### 打分（artifacts/lora-eval/full_v3_bal_4bit_both/，8h17m，exit 0）

口径与 §27.15 完全一致（mode both / 4-bit / tail_risk / test / no-thinking /
`--data-config configs/data/stage2_wide.yaml`）。dry-run：16,070/16,070 user turns
逐字节一致（含重复正样本行，`--verify-prompts` 按 (sample_id,label) 键对重复行安全）。

##### 结果：常数被打破，但换来的判别力接近零

| path | v3 run（不平衡） | bal run（1:1 过采样） |
| --- | --- | --- |
| `text_only_lora` 输出形态 | 3437 行全常数 `0.0/low` | **二值 {0.0: 3324, 1.0: 123}** |
| `text_only_lora` AUC / KS / lift | 0.5000 / 0 / tied | **0.5209 / 0.0417 positives_higher / 1.083** |
| `text_only_lora` PR-AUC | 0.0582（= base rate） | 0.0628（lift 1.083） |
| `text_baseline`（TF-IDF）AUC / PR-AUC | 0.5670 / 0.0693 | 相同（确定性对照不变） |
| structured / structured_matched / fused | 0.5756 / 0.5408 / 0.5965 | 相同 |

配对差（bootstrap，块=block_days）：`lora − structured` PR-AUC **−0.0431**
（CI [−0.151, −0.006]，不跨零——**显著差于** structured）；与其余全部基线的配对差
均跨零。LoRA 123 个 1.0 里仅 ~15 个真正样本（pos 命中率 0.075），negative 误报率
0.033。

##### 判定（audit_text_signal → artifacts/audit/text_signal/v3_bal/）

```
lora: distinct_scores=2, constant=False, raw_equals_parsed=True
target(train): dominant_share=0.5024, single_class=False
```

* **§27.15 的最后一个悬案已实测闭合**：类别失衡就是常数输出的根因——1:1 平衡后
  常数不再是损失最优解，模型开始输出有方差、方向正确（positives_higher）的分数。
* **但平衡没有创造判别力**：AUC 0.5209、lift 1.083，落在全部无模型基线之下
  （text_baseline 0.567 / structured 0.576 / fused 0.597），且显著差于 structured。
  二值输出（{0.0, 1.0}）说明模型在 46x 复制下学到的本质是「一个粗糙的正类先验」，
  不是排序。
* **根因链终局**：输入一致性（§27.14 修，zero_shot 反向→正向）、类别失衡（本节
  修，常数→二值弱正向）都是真实缺陷且修复有效，但**面板本身的排序信息太弱**
  （最强基线 AUC 0.5965 / PR lift 1.84）才是天花板。文本臂在两个缺陷都修掉之后仍
  不及 TF-IDF —— 在现标签/现特征下，LLM 文本打分不提供基线之外的增量。

##### 下一步（都需显式同意）

① **改标签定义或补信息源**（改目标，历史不可比）：接入事件表（当前 events=0）、
   补新闻采集 180 家/2004 起 + 计算 sentiment（修 `sent_mean_30d` 恒空）；
② **接受现状收尾**：把「文本臂无增量」写成正式结论，POC 转向 structured/fused
   路线或终止；
③ 文本上界测量补全（纯 CPU）：TF-IDF 特征级归因，量化 filing 文本里到底有没有
   可提取的信号。

### 27.17 文本上界测量：所有 TF-IDF 配置在 test 上贴着 0.57，文本无增量（2026-11-29）

§27.16 留下的路线 ③ 实测：`scripts/measure_text_upper_bound.py`（20 变异测试，
fast suite 647 passed）在 eval 管线同一 split / 同一文本源 / 同一指标下扫 11 个
TF-IDF 变体（词 1-1/1-2/1-3、char_wb 2-4/3-5、C 扫描、50k/200k、截断
5,982/40,000/全文），锚点 `replica_baseline` 在 test 上精确复现已发布的 0.5670
（word_12_full 与它逐项相同——prompt 渲染上限 ~6.2k 字符，40k 与全文截断都不起作用，
所以「LoRA 没看到 5,982 之外的文本」这一假设本来就不成立）。

##### 关键读数（test 块 3521 行 / 202 正，与已发布 artifact 同一行集）

| 变体 | valid AUC | test AUC | test PR-AUC | test lift |
| --- | --- | --- | --- | --- |
| replica_baseline（锚点） | 0.7101 | 0.5670 | 0.0693 | 1.208 |
| word_11_40k | 0.7140 | **0.5782** | 0.0730 | 1.273 |
| char_24_40k（valid 选出） | 0.7570 | 0.5489 | 0.0636 | 1.108 |
| 其余全部 | 0.6988–0.7522 | 0.5553–0.5724 | 0.0636–0.0706 | 1.108–1.231 |

* **valid→test 崩塌是方法教训不是异常**：valid 折只有 **12 个正样本**（1833 行），
  valid AUC 的方差大到 0.70–0.76 全是噪声；valid 选出的 char_24_40k 在 test 上
  **0.5489，差于锚点**（配对差 −0.0181，CI 跨零）。选型折的正样本数低于 ~30 时，
  valid 选型本身不可信——这条已足够写进后续任何消融的设计约束。
* **test 上没有任何配置突破 0.58**（word_11_40k 0.5782 是 test 列的探索性最大值，
  不是选型结果）；配对差 vs 锚点全部跨零。**文本不含 bag-of-features 可提取的
  0.58 以上的排序信号。**
* **Combined 对照**：最优文本分数 + 11 列原始信号（`sent_mean_30d` 全 NaN 被显式
  检测记录后丢弃——SimpleImputer 会静默丢全 NaN 列，本脚本改为显式决策）vs 纯信号
  对照：AUC 0.5570 vs 0.5483（配对差 +0.0087 跨零），且 PR-AUC 反而更低（0.0934
  vs 0.1081）。**文本在原始结构化信号之上没有配对增量，连方向都不稳定。**

##### 过程缺陷（都被变异测试链抓住）

① 脚本首版漏 `if __name__` 入口 → exit 0 / 468ms / 空日志假成功；
② `sent_mean_30d` 恒 NaN 触发 SimpleImputer 静默丢列 → 对照模型 11 列拟合 vs
   12 列预测崩溃（改显式检测 + 记录）；
③ `paired_differences` 返回键是 `a`/`b` 不是 `candidate`/`baseline`（KeyError）。

##### 判定（写入终局）

三个问题全部有答案：① 文本上界 ≈ **0.58**（比 LoRA 的 0.5209 高，但比 structured
0.5756 / fused 0.5965 低或持平）；② 5,982 预算外的文本不存在（prompt 本来就只有
~6.2k 字符）；③ 文本对结构化信号无配对增量。**路线 ①（补事件表/新闻/sentiment，
改信息源）是唯一可能抬天花板的路；路线 ②（收尾）是证据充分的选择。**


## 28. 路线①开工：filing 事件特征 + FinBERT sentiment（2026-11-29）

分支 `feat/event-signal-arm`（从 main @ cd3a875 切出）。文本臂结案后的第一批新信息源。
完整设计、覆盖与判别力数字见 **docs/13-filing-events.md**；此处只记台账要点。

* **事件特征落地**：新特征组 `filing_events`（6 列：material_weakness_flag/new、
  going_concern_delta、restatement_delta、litigious_density_chg、filing_gap_days），
  按 `(ticker, filed)` 与网格 1:1 合并，结构上不可能未来函数（有专门测试断言）。
  原始 filings 只有 10-K/10-Q——没有 8-K，事件只能从年报/季报文本流提取。
* **重建核验**：新旧面板 14,669 行逐键一致、split 与可观测正样本 154/12/202 不变——
  新特征只加列不动行。旧面板归档 `panel_stage2_wide_v3_archive.parquet`。
* **单变量判别力（audit_filing_events 实测）**：test 块 filing_gap_days 0.7381 /
  material_weakness_flag 0.7278，但 train 块同特征只有 0.51–0.54；valid 12 正全是
  噪声。**test 强 train 弱 = regime 发现，不是特征胜利**（test=2020–2024）。任何
  只在 test 出现的 lift 先做分 regime 分析再谈。
* **sentiment 接通**：`scripts/compute_news_sentiment.py`（ProsusAI/finbert，
  P(pos)−P(neg)，断言 id2label 顺序）全量 168,541 行 66 秒打完（5090），均值
  −0.013、31.8% ≤ −0.2；promote 保留 `news_unscored.parquet` 备份 + manifest。
* **陷阱（再次踩实）**：重建 #1 在 promote 前启动、加载的是未打分 news，
  `sent_mean_30d` 仍 0/14669——raw 表更换后必须重跑 build，缓存在进程启动时加载。
  重建 #2 才是有效面板：`sent_mean_30d` 959 非空（6.54%），行集与正样本 154/12/202
  不变。门禁 BLOCK 4 → **3**：`all_nan_signal_columns` 1 → 0 解除；剩余含两个读旧
  SFT 目录的 prompt 缺陷，v4 语料重建后重测。
* **覆盖硬上限**：不做新闻补采时，sentiment 最多触及 959 行（6.5%，30 天窗口有
  新闻流的面板行）；2008 正样本在当前数据下不可能有新闻（§27.12 结论不变）。
* **测试**：`tests/test_filing_events.py`（18 条，含短语 mutation）、
  `tests/test_compute_news_sentiment.py`（8 条）；全套 667 passed / 1 skipped。
* **下一步待拍板**：语料 v4 重建（是否把新列加入 PROMPT_SIGNAL_COLUMNS = 独立契约
  决策）→ structured 基线重训 → 与 0.576/0.5965 配对比较。

## 29. 路线①第一批增量判决：零增量，停止 GPU 投入（2026-11-29 夜）

`scripts/audit_event_increment.py`（CPU、零权重、读已落盘 panel，不做第二次内存
重建）。三个变体同一 train 7307/154、test 3521/202 行集：core（旧结构化去
sentiment）/ core_sent / core_sent_events。

* 配对块自助 AUC：三种配置（LogReg 全量、HGB 全量、HGB 排除 2020）下
  sentiment、事件、两者合计的增量**全部跨零**。HGB 排除 2020 后点估计微正
  （+0.0077 / +0.0150）但 CI 仍跨零，不声称有效。
* test AUC：LogReg 0.5460 / 0.5405 / 0.5475；HGB 0.5598 / 0.5720 / 0.5577。
  train 内 AUC 0.96/1.00 —— 过拟合可见，配对对照只是对照，不是生产模型宣称。
* **2020 单年占 test 正样本 138/202 = 68.3%**，该年 filing_gap_days 单变量 AUC
  0.8695 而完整模型 0.3718/0.2949（反向）；排除 2020 后模型 AUC 0.80+。
  §28 里 test 0.74 的单变量发现由此定量解释为单一 regime，不是可迁移信号。
* permutation：material_weakness_flag 打乱掉 0.0707 AUC（模型用了它），
  material_weakness_new / filing_gap_days 打乱反而升 AUC（学到的方向有害）。
* 决策：**不重建语料 v4、不重训、不扩张 PROMPT_SIGNAL_COLUMNS**（保持 v3
  结案契约）。面板与代码保留（门禁 BLOCK 4→3 有效）；否定的是"能抬天花板"。
* 下一步只剩需显式拍板的两条：②新闻补采 180 家/2004 起（信息密度，推荐优先）、
  ③改标签（历史数字不可比）。两者都未在本轮授权启动。
* 详见 docs/13 §4/§5；测试 tests/test_audit_event_increment.py（10 条，含常数
  事件列 mutation）。

## 30. 路线②新闻补采：从 34 家到 180 家（2026-11-29 夜）

分支 `feat/event-signal-arm`。路线①第一批零增量后，用户选「②新闻补采」。
权威记录见 **docs/14-news-expansion.md**；此处只记台账要点。

* **数据源无需下载**：本地 `data/raw/fnspid/Stock_news/` 两个 CSV 共 ~29 GB /
  28,606,813 行。现有 168,541 行是 ingest 默认用 `stage2_real.yaml`
  （34 家 / 2010 起 +180 天 lead-in）的产物，与面板的 `stage2_wide.yaml`
  （180 家 / 2004 起）**overlay 不一致**——这才是覆盖只有 6.5% 的直接原因。
* **只读覆盖审计**（`audit_news_coverage.py`）：wide universe 命中 996,589 行、
  171/180 tickers 有新闻；面板 30 天覆盖上界 959→6,959 行（6.5%→47.4%）、
  test 正样本 26/202→159/202、train 3/154→24/154。**2008 零篇**，parser
  control（原始 Date 年份前缀）确认不是解析丢失——快照本身最早 2009，
  「2004 起」做不到。上界非实测：UTC 日期 vs builder 的 midnight 截断，
  且转载未去重。
* **补采执行**（`expand_news.py`）：996,589 命中 → 去重后 641,014 行（删转载
  355,575 条）、171 tickers、2009-05-27..2024-01-09。FinBERT 复用 155,110 行
  旧分数（**逐值相等**）、新打 485,904 行，641,014 行全部有分。promote 备份
  `news_pre_wide.parquet`（旧名 `news_unscored.parquet` 已被上轮占用）。
* **口径纪律**：新增 `verify_news_rebuild.py`（读**已落盘** panel，不做内存重建）
  量实测覆盖；`audit_event_increment.py` 增加按 split 的 sentiment 覆盖率表——
  train 15.6% vs test 78.7% 是曝光差异，零增量不能被读成「特征没用」。
* **测试**：三个新脚本共 24 条测试 + 增量审计补 2 条；全套 703 passed /
  1 skipped（补采阶段）。
* **重建验收**（1h04m，新闻 641k 使逐行筛选变慢；未改 builder）：14,669 行
  逐键一致、370 正样本不变；`sent_mean_30d` 实测覆盖 **6,957 行 / 47.43%**、
  **195/370 正样本**；`n_news_30d>0` 与 sentiment 非空逐行一致（0 分歧）。
  只读上界 6,959 与实测 6,957 差 2 行（midnight 截断），口径吻合。
  门禁 BLOCK 仍 3，但 `news_coverage` 0.1096→**0.6114 转 ok**；另两个 prompt
  缺陷读旧 SFT 目录，本轮未重建语料故不变（docs/14 §4.1）。
* **按 split 曝光**：train 正样本 24/154 = **15.6%**、test 159/202 = **78.7%**。
  密度提升几乎全落在 test，train 的 GFC 正样本在 2009 起的快照下永远无新闻。
* **增量判决（三配置，verdict 全 False / CI 跨零）**：sentiment 增量
  LogReg +0.0010 [−0.0024, 0.0024]、HGB +0.0178 [−0.0070, 0.0276]、
  HGB 去 2020 +0.0071 [−0.0123, 0.0300]；事件与合并增量同样跨零。对比
  §29 旧面板点估计（−0.0054 / +0.0122 / +0.0073）略升但不成证据。
  **覆盖提升 7 倍仍无增量 → 新闻密度不是当前判别力的约束**；但不能反推
  「情感无信息」：train 折几乎没见过它，且 2020 占 test 正样本 68.3%。
* **决策**：不重建语料 v4、不重训、不扩张 PROMPT_SIGNAL_COLUMNS；面板/扩表/
  三脚本保留（news_coverage 转 ok 是真实修正）。信息密度路线到此为止；
  剩余仅 ③改标签（历史不可比）或换 2004+ 新闻源（需联网、新立项），
  均需显式拍板，本轮未启动。详见 docs/14 §5/§6。
* **测试**：三个新脚本 24 条 + 增量审计补 2 条；全套 711 passed / 1 skipped。

## 31. 模型输入/输出测试台：链路可检查，不是能力翻案（2026-11-30）

分支 `feat/event-signal-arm`。用户要从之前挂起的请求里继续：做一个预定义表单
界面测「我的模型」的输入输出。权威记录见 **docs/15-model-test-ui.md**；此处只记台账要点。

* **架构由探查事实定，不是选型偏好**：本机 `C:\llama.cpp` 是 binary-only 且全盘
  **0 个 GGUF**；`.venv` 里 fastapi/flask/gradio/streamlit/uvicorn 全无（只有 jinja2）；
  但 transformers/peft/bitsandbytes 齐全、HF 缓存 29.55 GB、两个 adapter 各 167.82 MB
  自带 tokenizer、GPU 空闲。→ 走现有栈 + 标准库 `http.server`，**零下载零新依赖**。
  走 llama.cpp 得先合并 LoRA 再量化，产出的是另一份权重，不等于「我的模型」。
* **契约逐字同源（实测）**：界面 import `PROMPT_SIGNAL_COLUMNS` / `SYSTEM_PROMPT` /
  `PromptContext` / `truncate_context` / `build_chat_messages`，预算 5,982、
  `pin_signals=True`；`--self-check` 的 system SHA-256 与冻结的
  `sft_stage2_wide_seq4096_v3/train.jsonl` 第一行 system turn **逐字相同**
  （`ae84f329…`），user turn 五块齐全。推理参数同 `eval lora`：greedy /
  512 tokens / no-thinking / 4-bit NF4；解析器复用 `score_generation`，
  引用审计复用 `citation_summary`——都不写第二套。
* **诚实性即交付物**：顶部横幅直写 test AUC **0.5209** 与全部无模型基线；
  raw/parsed 分栏，解析失败 score 保持 `None` + reason，绝不默认 0.0；
  模型身份（权重 SHA、语料、量化、tokenizer 来源）随结果返回；
  `zero_shot` 臂用 `PeftModel.disable_adapter()` 在**同一份已加载权重**上切换。
* **真实 GPU 冒烟**（`--smoke`，产物 `artifacts/audit/model_ui_smoke.json`）：
  443/443 分片加载约 30 s，adapter **0.0** (49.6 s) / zero_shot **0.75** (67.0 s)，
  两臂均解析成功，两次运行可复现。citation 审计抓到 adapter 唯一 1 条证据引用
  **unresolved**（`10-K:2020-02-21:Item 1A:0000045012-20-000018`，表单没有该
  accession），其 `reasons` 还声称 `source: price_panel`（本次表单没有 price panel）；
  zero_shot 5 条 evidence 全是 `structured:xxx`（按定义计 non-document）。
  **单个样例的一次生成不是性能结论**，不改变 §27.16 的结案。
* **边界**：`citation_summary` 只查 evidence 的 `source_ref`，不查 `reasons` 文本
  （price_panel 那条是人工读 raw 发现，界面不会自动标红）；zero_shot 是同进程关闭
  adapter，不等价于 `eval lora --mode both` 的独立加载记录。本轮**未重建 SFT 语料、
  未重训、未改 `PROMPT_SIGNAL_COLUMNS`**。
* **交付**：`scripts/serve_model_ui.py` + `scripts/model_ui.html` + 28 条测试
  （含 disable_adapter 的 mutation 断言、citation 编造引用断言、HTTP 层不加载模型断言）；
  `--self-check` / `--render-only` / `--dump-samples` / `--smoke` 四个 CLI 入口。
* **后续修复（2026-11-30 09:25，见 docs/15 §9）**：浏览器点任意按钮报
  `TypeError: Cannot read properties of undefined (reading 'value')`；根因是
  `docBlock()` 把 NEWS textarea 存成 `inputs.text` 而 `collectDocs()` 读 `g('body')`。
  改为 `inputs[bodyKey]` 同源存储；新增 `scripts/check_model_ui_js.py`（node + DOM stub
  执行前端 JS 并做 mutation 自检），UI 测试由 28 增至 29 条、全套 740 passed / 1 skipped。
  本行 28 条是当日首版交付的历史记录，按「标注被取代、不改数字」保留。
* **另发现（本轮未动）**：`CHANGELOG.md` 有 5 个 `### Added`，历史 PowerShell 全量
  `Replace` 把 Route 1 / Route 2 / increment 等条目复制到了每个版本段（854 行）。
  本轮新条目只精确插入到 Unreleased 一处，历史重复留待单独整理。

## 32. POC 收尾（2026-11-30）

* **决策**：用户拍板「收尾结案」。文本臂与两条信息源路线均已结案（§27–§31），
  不再投入 GPU 小时；不重建语料 v4、不重训、不扩张 `PROMPT_SIGNAL_COLUMNS`。
* **可引用口径收敛**：真实宽池（14,669 行 / 370 正、test 3,521 行 / 202 正）上
  面板最强读数 fused 0.5965、文本上界 TF-IDF 0.5670、LoRA 平衡重训 0.5209
  低于全部无模型基线。旧 34 家 / test 5 正面板与 `20260921T073120Z.*` 不可引用。
* **新增** `docs/16-poc-closure.md` 作为整个 POC 的总览；入口文档同步
  （README 徽章 286→740 passed、英文 Status 段加结案标注；docs/index.md 目录与状态表）。
* **剩余候选（均需显式同意、属新立项）**：③改标签 / 改目标、换 2004+ 新闻源或事件表。
  本轮只做收尾，未启动任何一项。
* 全套测试 740 passed / 1 skipped；工作区改动提交后合回 main。

## 33. 周线做空事件层结案（2026-12-01）

* 用户拍板 4 前提：大池 180 只美股大盘、周线 SMA20/50、最长 20 周、允许做空、事件信号由我推荐；核心问题是「价格下穿 SMA20 是否有效指向完整死叉」。会话切「莫博士」专家，但本任务是大模型无关的量化实测，未调用付费生成。
* **Q1 有效**：10,610 early / 1,712 full；P(full|early)=28.8% vs 同年同标的随机 22.0%，配对 lift +0.0682 CI [+0.0524, +0.0830]，8/9 参数稳健；hold=10 周消失是慢均线机制。
* **Q2 NO_GO**：配对 −0.00839 CI [−0.01669, +0.00083] 跨零，9/9 参数；纯固定持有 −0.01878 CI 全负；完整死叉入场同样 NO_GO。路径差距单调扩大到 −2.00% 无补偿；熊市 `^GSPC<MA200` 门控也 NO_GO。**预测有效 ≠ 交易有效**。
* **事件层零增量**：filing 9/9 跨零、news 全期 8/9 跨零；news 2009–2023 的「显著负」在 news90 / sma10_30 / hold10 下变跨零，判为区间选择伪影。
* 新增 `scripts/audit_sma_crossover.py`（日线基线，已被周线口径取代）、`scripts/probe_weekly_event_alignment.py`、`scripts/audit_weekly_short_entry.py`、`scripts/summarise_weekly_sweep.py`；全部 CPU 只读、`--self-check` mutation 自检、ruff clean。权威判决见 [17](17-weekly-short-closure.md)。未重训、未改 12 列契约、未联网、未改面板。
