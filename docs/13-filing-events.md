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

### 1.4 与既有最强基线的关系（已测量：零增量，见 §5）

test 单变量 0.7381 高于无模型最强基线 0.5965 与 structured 0.576，但这是**单变量
AUC 与多变量模型在不同行集上的数字，不可直接比较**。§5 用同一行集的三个配对对照
实测：事件特征与 sentiment 都没有可测的配对增量。本节不再留白。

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

> **2026-11-30 更正**：本节 959 行 / 6.54% 是**路线②补采之前**的实测，仅作历史
> 记录。补采后（[docs/14 §5](14-news-expansion.md)）实测为 **6,957 行 / 47.43%**、
> 正样本 195/370。但「2008 正样本不可能有新闻」这一条**依然成立**：本地 FNSPID
> 快照最早 2009，这是换数据源之前无法突破的硬上限。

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

## 4. 增量判决：路线①第一批（事件特征 + sentiment）零增量（2026-11-29 夜）

`scripts/audit_event_increment.py`（CPU、零权重、读**已落盘的** panel，不做第二次
内存重建）。三个变体共用同一 train（7307/154）与 test（3521/202）行集：

| 变体 | 特征 | test AUC（LogReg / HGB） |
| --- | --- | --- |
| `core` | 旧结构化 46 列去掉 3 个 sentiment 列 | 0.5460 / 0.5598 |
| `core_sent` | + FinBERT sentiment | 0.5405 / 0.5720 |
| `core_sent_events` | + 6 个事件列 | 0.5475 / 0.5577 |

配对块自助（AUC，α=0.05）三组对照**全部跨零**：

| 对照 | LogReg | HGB 全量 | HGB 排除 2020 |
| --- | --- | --- | --- |
| sentiment（core_sent − core） | −0.0054 [−0.0117, 0.0097] | +0.0122 [−0.0043, 0.0180] | +0.0073 [−0.0016, 0.0164] |
| 事件（core_sent_events − core_sent） | +0.0069 [−0.0210, 0.0161] | −0.0143 [−0.0268, 0.0216] | +0.0077 [−0.0135, 0.0248] |
| 两者（core_sent_events − core） | +0.0015 [−0.0302, 0.0205] | −0.0021 [−0.0122, 0.0255] | +0.0150 [−0.0064, 0.0319] |

排除 2020 后点估计微正但 CI 仍跨零 → **不能声称有效**。三个配置（线性、树、
树去主导年）结论一致，所以这不是"模型选错"的问题。

**2020 是全部故事的来源**：test 202 个正样本中 **138（68.3%）在 2020 一年**；
该年 `filing_gap_days` 单变量 AUC 0.8695，但完整模型 AUC 0.3718（LogReg）/
0.2949（HGB）——**反向**。§1.3 观察到的 test 0.74 是单一疫情 regime 的同期
伴随关系，不是可迁移排序信号。排除 2020 后模型 AUC 升到 0.80+，也印证这一点。
train 内 AUC ≈ 0.96/1.00 对 test 0.55 —— 严重过拟合，与"154 个正样本、
面板信息弱"一致；这是配对对照的局限，报告里刻意保留可见，不拿来当生产模型。

测试块 permutation（LogReg）：`material_weakness_flag` 打乱掉 0.0707 AUC（模型
确实用了它），而 `material_weakness_new`（−0.0576）与 `filing_gap_days`（−0.0100）
打乱反而**升** AUC —— 学到的方向在 test 上是有害的，是 regime 警告。

产物：`artifacts/audit/event_increment/{,hist_gbdt/,hist_gbdt_no2020/}
event_increment.{md,json}`（artifacts 被 gitignore，数字以本节为准）。测试
`tests/test_audit_event_increment.py`（10 条，含"事件列置常数则两臂分数必须相同"
的 mutation）。

## 5. 决策：停止在这两个信息源上投入 GPU

证据充分，结论明确：

1. **不重建语料 v4**（40 分钟）**也不重训 LoRA/structured**（8 小时）来测这两类
   信息源——三个配对对照已给出否定答案，再训练只是把同一结论用更贵的方式复述。
2. **不扩张 `PROMPT_SIGNAL_COLUMNS`**：12 列契约保持 v3 结案口径，历史可比性不被
   无证据的改动破坏。
3. 面板与代码保留（`filing_events` 组、sentiment 列、新脚本）——它们是已验收的
   数据修正，门禁 BLOCK 4→3 仍然有效；否定的是"能抬天花板"，不是"做错了"。

**下一步只剩两条需要显式拍板的路**（都属于新立项，本轮不擅自启动）：

> **2026-11-30 结案更正**：下表 ② 已在本文件结案后执行并结案——见
> [docs/14 路线②新闻补采](14-news-expansion.md)。结果：本地快照无需联网即把
> sentiment 覆盖从 6.5% 提到 47.4%（641,014 行、171 家），但三配置配对增量
> **仍全部跨零**；且快照最早 2009、2008 零篇，「2004 起」是硬上限。下表
> 「需要网络采集」的判断也被证否（原始快照本就在本地）。以下表格与「推荐先②后③」
> 仅作**当时的决策记录**保留；当前状态以 docs/14 为准，③ 仍是唯一未启动的候选。

| 候选 | 为什么是它 | 代价 / 风险 |
| --- | --- | --- |
| ② 新闻补采：180 家 / 2004 起 + 事件表 | sentiment 现在只覆盖 6.5% 行，2008 正样本根本没有新闻；这是**信息密度**问题，不是模型问题 | 需要网络采集，~新项目规模；本轮用户明确选了 1+3，未授权 |
| ③ 改标签 / 改目标 | train 只有 154 正、97.89% 一类，且 68% test 正挤在 2020；目标定义才是当前最紧的约束 | 改标签后所有历史数字不可比（记忆中"需显式同意"） |

推荐（当时的顺序）：**先②后③**。②补的是真实缺失的信息源，③改的是问题的定义；
在补信息源之前改标签，等于把"数据不够"伪装成"目标不同"。②完成后再按同一套
配对增量脚本（本脚本可直接复用）判断是否有 lift。**该顺序已执行完毕**，② 的
判决见 [docs/14 §6](14-news-expansion.md)：零增量。

复现本轮三条命令：

```powershell
./.venv/Scripts/python.exe scripts/audit_event_increment.py
./.venv/Scripts/python.exe scripts/audit_event_increment.py --model hist_gbdt `
    --out-dir artifacts/audit/event_increment/hist_gbdt
./.venv/Scripts/python.exe scripts/audit_event_increment.py --model hist_gbdt `
    --exclude-year 2020 --out-dir artifacts/audit/event_increment/hist_gbdt_no2020
```
