# 12 文本臂终局结论（closure）

**状态：结案（2026-11-29）。** 本文回答 docs/05 §10 的三条证伪条件在真实数据宽池上的
最终判定，并把散落在 [09 LoRA 评测接入](09-lora-evaluation.md) §27.9–§27.17 的
实验链收束成一个可引用的结论。**权威口径仍是 [05 评测](05-evaluation.md)；本文只做
「已经测到什么、因此项目论点成立与否」的判决。**

## 1. 证据基线（唯一可引用的行集）

所有数字来自同一行集：`configs/data/stage2_wide.yaml` 宽池面板，
`sources = [prices_yfinance, edgar]`、`is_synthetic = false`、179 家公司、
14,669 行；`tail_risk` / test 块 **3,521 行 / 202 个正样本**。

> 这与早期真实面板（34 家 / test 492 行 / 5 正）不同：宽池把正样本量从 5 提到 202，
> 满足 docs/05 §10 F8 的「≥20 正样本」门槛，因此**本轮数字是可判定的**，不再受
> 「证据不足」豁免。宽池是真实数据（合成标记 false），不是合成数据。

完整报告：`artifacts/lora-eval/full_v3_bal_4bit_both/lora_eval.json`（另三份对照 run：
`full_wide_seq4096_4bit_both`、`full_v3_pin_4bit_both`、`20260923T071547Z`）。
所有 run 的 prompt 完整性校验均为 16,070/16,070 或 9,140/9,140 逐字节一致；
无模型基线、structured、text_baseline、structured_matched、fused 五行齐全。

## 2. 三份 run 的因果链（每一步只换一个变量）

| 步骤 | 唯一变量 | 结果 | 判决 |
| --- | --- | --- | --- |
| v2 全量（`full_wide_seq4096_4bit_both`） | 基线语料 | LoRA 3,439 行全常数 `0.0/low`，AUC 0.5 / KS 0 / lift 1；raw 逐行=解析值（模型自己写的，不是解析默认） | F1 否定：常数臂不是一个结果 |
| v3（`full_v3_pin_4bit_both`） | pin-signals 输入一致性契约 | LoRA 仍常数（3,437 行）；但 zero_shot AUC 0.4108→0.5457、KS 方向**反转为正** | 输入缺陷真实存在且修好了，但**不是**常数输出的原因 |
| bal（`full_v3_bal_4bit_both`） | 1:1 正样本过采样（154×46，14,237 行） | LoRA 由常数转二值 {0:3324, 1:123}，AUC 0.5209 / KS 0.0417 / lift 1.083 | 类别失衡 0.9789 **就是**常数输出根因；但换来的判别力接近零 |
| 文本上界（`artifacts/audit/text_upper_bound/`） | 11 个 TF-IDF 变体（词/字符级、C/词表/截断扫描） | test 全部 0.5489–0.5782，锚点精确复现 0.5670；combined 0.5570 vs signals-only 0.5483，配对差跨零 | 文本里没有 0.58 以上的可提取排序信号，对结构化信号无增量 |

## 3. docs/05 §10 证伪条件的逐条判定

| # | 条件 | 判定 | 证据 |
| --- | --- | --- | --- |
| F1 | fused 的 PR-AUC 与 structured_only 无显著差异 → 文本轨无增量 | **成立（无增量已坐实）** | 同 run 的 fused PR-AUC 0.1057 vs structured 0.1048（点差 +0.0009）；更关键的是三种文本臂与 structured_matched 的配对差全部 ≤0：`lora − structured` PR-AUC **−0.0431**（CI [−0.151, −0.006]，不跨零）、tfidf 0.0693 < structured 0.1048。注：fused−structured 的**配对** CI 未在本轮 artifact 中发布，此处按「点差 + 文本臂配对差」判定，不声称 fused 的 CI 已测 |
| F2 | 打乱文本后指标不下降 → 模型没在用文本 | **未测量（not measured）** | 本轮没有做文本打乱对照；F1/F3 已经给出否定结论，不需要再花 GPU 小时补一个不改变判决的臂。按「未测量 ≠ 失败」纪律，此处不编造结论 |
| F3 | `text_only_tfidf` 追平 `text_only_lora` → LLM 相对词袋无增量 | **成立（LLM 无增量）** | TF-IDF 0.5670 / PR 0.0693 **高于** LoRA 0.5209 / PR 0.0628；文本上界扫描 11 个配置无一低于 LoRA。**不是「追平」，是 LLM 更差** |
| F8 | 全部指标优于基线但正样本 <20 → 证据不足 | **不适用** | test 202 正样本，门槛已过 |

## 4. 根因链（全部实测闭合，不再是假设）

1. **指令契约缺口**（§27.12）：`SYSTEM_PROMPT` 漏枚举 `source_type` 造成解析失败；
   修的是指令，不是放宽解析器。
2. **输入一致性**（§27.14）：`truncate_context` 在 5,982 预算下逐条删信号块
   （空信号块 47.83%、正样本 59.74%）；pin-signals 显式契约使训练/打分 prompt
   逐字节一致。修复真实改变了 base 行为（zero_shot 反向→正向），但**不是**常数输出的原因。
3. **类别失衡**（§27.16）：train 97.89% 单类使常数 `0.0/low` 成为损失最优解；
   1:1 过采样后常数消失（转二值弱正向），但 AUC 0.5209 仍低于全部基线。
4. **面板信息量**（§27.17）：文本上界 ≈0.58、最强 fused 0.5965——两个缺陷都修掉后
   文本臂仍无增量，天花板是**信息源本身**。

结论不是「模型训练失败」，而是**在现标签、现信息源下，LLM 文本轨不承担可度量的
增量**。训练链路可用（4-bit QLoRA 在 32 GB 单卡跑满、两次中断零损失恢复），
失败的是项目论点。

## 5. 决策

* **接受 F1/F3 证伪，文本臂结案**。不继续在文本臂上投入 GPU 小时；后续任何
  LoRA 结果在改变信息源之前都不可比、不可引用为能力声明。
* **唯一可能抬天花板的路是路线 ①（改信息源）**：接事件表（当前 `events=0`）、
  扩新闻覆盖（34 家 / 2009-07 起 → 180 家 / 2004 起）并计算 sentiment
  （`sent_mean_30d` 在 168,541 行新闻里全 None，恒空列）。**这会改变标签与数据分布，
  属新项目立项，不在本 POC 的收尾范围。**
* POC 的可引用结论 = structured / fused 两路（fused 0.5965 是面板最强读数，
  增益来自结构化信息的组合，不是 LLM 文本）。

## 6. 复现命令与产物索引

```bash
# 文本上界（CPU，~32 min，锚点必须复现 0.5670）
./.venv/Scripts/python.exe scripts/measure_text_upper_bound.py \
  --data-config configs/data/stage2_wide.yaml \
  --train-config configs/train/qlora_qwen3_14b_seq4096.yaml \
  --label tail_risk --out-dir artifacts/audit/text_upper_bound

# 常数输出归因（CPU，秒级）
./.venv/Scripts/python.exe scripts/audit_text_signal.py \
  --eval-json artifacts/lora-eval/full_v3_bal_4bit_both/lora_eval.json \
  --sft-dir data/processed/sft_stage2_wide_seq4096_v3_bal \
  --out-dir artifacts/audit/text_signal/v3_bal
```

分析脚本清单见 `scripts/README.md`（新增 `build_balanced_corpus.py`、
`measure_text_upper_bound.py`）。完整证据链：09 §27.9–§27.17；
CHANGELOG 对应条目；工作日志 `.workbuddy/memory/2026-11-26.md`。
