# 13 — Filing-event features and news sentiment (路线① 第一批信息源)

> 2026-11-29。分支 `feat/event-signal-arm`。文本臂结案（docs/12）的结论是：现有面板的
> 排序信息本身弱，唯一可能抬天花板的是**换信息源**而不是换模型。本文记录第一批两个新
> 信息源的落地与测量：①从 filing 文本流提取的事件特征（`filing_events` 特征组）；
> ②用 FinBERT 把 168,541 条新闻的 `sentiment` 算出来，接通断线的 `sent_mean_30d`。

## 1. 事件特征（`filing_events` 特征组）

### 1.1 为什么是这六列

原始 filings 表只有 10-K/10-Q 两种 doc_type（45,768 个 section 行）——**没有 8-K**，
"事件表"只能从年报/季报文本流里提取。`text_counts` 组已经测了"当前 filing 说了多少
风险语言"（`going_concern_hits`、`restatement_hits` 是**计数**）；新组测的是**状态与
变化**，这是人类分析师真正标记的东西：同样的 going-concern 措辞，每季度都有是模板，
第一次出现或陡增才是事件。

| 列 | 定义 | NaN 约定 |
| --- | --- | --- |
| `material_weakness_flag` | 当前 filing 文本含 "material weakness" | 无文本 → NaN |
| `material_weakness_new` | flag=1 且上一次 filing flag≠1 | 首次 filing → NaN |
| `going_concern_delta` | 当前 hits − 上一次 hits | 首次 filing → NaN |
| `restatement_delta` | 当前 hits − 上一次 hits | 首次 filing → NaN |
| `litigious_density_chg` | 当前密度 − 上一次密度 | 首次 filing → NaN |
| `filing_gap_days` | 距上一次 filing 的天数 | 首次 filing → NaN |

时点合规：面板网格本身就是 `(ticker, filed)` 去重，事件特征按同一键 1:1 合并——
一行只能看见自己这次 filing 和之前的，**结构上不可能未来函数**（tests/
test_filing_events.py 有专门断言：追加更晚的 filing 不改变更早行的任何值）。
`event_` 前缀是标签事件列的保留前缀，故组名用 `filing_events`。

### 1.2 覆盖率（14,669 行，audit_filing_events 实测）

六列非空率 100%（flag）/ 98.78%（其余，缺的是每只股票的第一次 filing）。
`material_weakness_flag` 非零 2,973 行（20.3%）——不是稀有事件，有学习空间。
`filing_gap_days` 均值 91.2 天、std 16.5。

### 1.3 单变量判别力：test 强、train 弱，先记录再解读

对 `label_tail_risk`（可观测行）的单变量 ROC AUC：

| 列 | train (154+) | valid (12+) | test (202+) |
| --- | --- | --- | --- |
| filing_gap_days | 0.5109 | 0.4612 | **0.7381** |
| material_weakness_flag | 0.5443 | 0.4148 | **0.7278** |
| restatement_delta | 0.5177 | 0.3825 | 0.6907 |
| material_weakness_new | 0.5062 | 0.3888 | 0.6984 |
| going_concern_delta | 0.5431 | 0.5417 | 0.6269 |
| litigious_density_chg | 0.5327 | 0.4049 | 0.6221 |

方向全部 positives_higher。三条诚实的解读，缺一条就会误读：

1. **test 上 0.70+ 不是"事件特征有效"的结论**。test 块是 2020–2024（疫情/高波动
   期），train（2004–2016）同样的特征只有 0.51–0.54。同一特征跨 regime 翻脸，
   最可能的解释是 2020 后延期 filing/内控缺陷与暴跌的伴随关系变了——这正是
   docs/09 §27 里 regime_diagnostic 反复提示的标签含义漂移问题。任何多变量训练
   如果只在 test 上看到 lift 而 train 不 lift，按本仓库纪律一律视为可疑而非胜利。
2. **valid 折 12 个正样本，0.38–0.54 全是噪声**（docs/09 §27.17 的教训），不参与
   任何选型。
3. `material_weakness_new` 与 `material_weakness_flag` 的 Pearson r = 0.9188——
   基本冗余；两个 delta 与对应 level 列 r = 0.56/0.66，有部分新信息。特征选择时
   `material_weakness_new` 是第一个该被消融掉的候选。

### 1.4 与既有最强基线的关系（未测量，如实标注）

test 单变量 0.7381 高于无模型最强基线 0.5965 与 structured 0.576，但这是**单变量
AUC 与多变量模型在不同行集上的数字，不可直接比较**；事件特征进 structured/fused
之后的配对增量是下一步（重建语料 v4 → 重训 structured 基线）要测的，本文不预设结论。

## 2. 新闻 sentiment（FinBERT）

### 2.1 修的是什么

`news.parquet` 的 `sentiment` 列是 null 类型全空，导致 `sent_mean_30d`/
`sent_std_30d`/`sent_neg_share_30d` 全面板结构性 NaN（门禁硬缺陷 all_nan_signal_columns
= 1）。聚合代码 `aggregate_news_features` 本来就消费该列——**算出来写回，链路自动
接通**，零 schema、零 builder 改动。

### 2.2 实现

`scripts/compute_news_sentiment.py`：`ProsusAI/finbert`（BERT-base，金融文本微调，
3 类），分数 = P(positive) − P(negative) ∈ [−1, 1]，与管道 −0.2 负面阈值匹配。
脚本断言模型的 id2label 顺序（0=positive/1=negative/2=neutral），指向别的模型会
大声失败而不是写出一个反向分数。无 title 且无 body 的行得 NaN（"没得打分"≠
"中性"）；实测 168,541 行全部有可用文本、全部有分。

- 冒烟 200 行：负面新闻 −0.93~−0.97（金价下跌/希腊赤字类标题），分布 std 0.71，
  33% ≤ −0.2。方向与常识一致。
- 全量 168,541 行：66 秒（RTX 5090，batch 256 / 128 token）。均值 −0.013，
  31.8% ≤ −0.2。
- promote：原表保留为 `news_unscored.parquet`，manifest
  `news_scored_manifest.json` 记录模型、行数、分布，使打分后的表可被识别而不靠
  文件名。
- 已知陷阱（本次就踩了）：重建 #1 在 promote 前启动，加载的是未打分的 news，
  `sent_mean_30d` 仍 0/14669。**改 raw 表后必须重跑 build**，表加载发生在进程启动。

### 2.3 sentiment 能覆盖多少面板行——硬上限

不做新闻补采（路线①候选 2 被搁置）的前提下：news 只覆盖 34 个 ticker（与面板交集
31 个）、2009-07-27 起。重建 #2 后实测：`sent_mean_30d` 非空 **959 行（6.54%）**，
均值 −0.0019 / std 0.173 / min −0.962 / max 0.804。门禁 `news_coverage` 0.1096 量
的是同一件事（可达 ticker×日期格）。所以 sentiment 修复的是**列的正确性**（有新闻
的行不再假空，门禁 `all_nan_signal_columns` 1 → 0），不是**覆盖面**——2008 年的
正样本在当前数据下不可能有新闻，这与 docs/09 §27.12 的结论一致。

## 3. 重建与验收记录

- 重建命令：`./.venv/Scripts/python.exe -u -m shingan data build --data-config
  configs/data/stage2_wide.yaml`（两次，见 2.2 的陷阱；各 ~40 分钟，事件特征
  token 化使重建比旧版约翻倍）。
- 重建 #2（news 已打分）后核验：新旧面板 14,669 行逐键一致、split 计数一致
  （train 7441 / valid 1833 / test 3523 / excluded 1514 / purged 358）、可观测
  正样本 154/12/202 不变——**新特征与 sentiment 只加列，不动行**。
  `sent_mean_30d` 959 非空（§2.3）。
- 门禁（`artifacts/audit/data_fundamentals_v4/`，--strict）：BLOCK 4 → **3**。
  解除的硬缺陷：`all_nan_signal_columns` 1 → 0。剩余 3 个：label_imbalance
  （0.9789，训练目标分布）、prompt_signal_coverage 0.5974 与
  train_scoring_input_mismatch 0.4783（**这两个读的是旧 SFT 目录**，v4 语料重建
  后重测才有意义）。
- 审计产物：`artifacts/audit/filing_events/filing_events.{md,json}`（两次运行
  数字逐位一致，事件特征与 news 无关）。
- 旧面板归档为 `data/processed/panel_stage2_wide_v3_archive.parquet`。
- 测试：`tests/test_filing_events.py`（18 条，含 mutation：删掉短语 flag 必须翻转）、
  `tests/test_compute_news_sentiment.py`（8 条）。全套 667 passed / 1 skipped。

## 4. 下一步（需显式拍板）

1. `data sft --pin-signals` 重建语料 v4（面板现在是 12+6=18 列信号；是否把新列加进
   `PROMPT_SIGNAL_COLUMNS` 是一个独立决策——加了会改变 prompt 契约，旧 corpus 不可比）。
2. 重训 structured 基线（hist_gbdt，`filing_events` 已进默认 feature_groups），与
   v3 面板上的 structured 0.576 / fused 0.597 做同行集配对比较。
3. 若 test 块 lift 复现而 train 不复现，按 §1.3 第 1 条处理：先做分 regime 分析，
   不直接庆祝。
