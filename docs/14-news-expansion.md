# 14. 路线②：新闻补采（wide universe / 2009–2024）

> 状态：**已结案（2026-11-30）**。分支 `feat/event-signal-arm`。本文件是路线②的
> 权威记录；`docs/13` 是路线①第一批（事件特征 + sentiment）的权威记录，`docs/09
> §28/§29/§30` 是台账。
>
> 一句话结论：**「180 家」本地零下载已完成，实测覆盖 959 → 6,957 行（6.5% →
> 47.4%）、test 正样本 26/202 → 159/202；「2004 起」做不到——本地 FNSPID 快照
> 最早 2009，2008 年零篇。但覆盖提升 7 倍后，三配置配对增量仍全部跨零：
> 新闻密度不是当前判别力的约束。**

## 1. 为什么会有这次补采

`docs/13 §4/§5` 的第一批增量判决是零增量，但留了一个明确的替代解释：sentiment
只覆盖 959 行（6.5%），2008 年的正样本在当前数据下不可能有新闻。于是路线②
「新闻补采（180 家 / 2004 起）」被提出，目标是提升**信息密度**，再测一次增量。

用户选择路线②后，第一步不是重跑 ingest，而是先查数据源。结论：

- **原始快照就在本地**：`data/raw/fnspid/Stock_news/` 两个 CSV 共 ~29 GB
  （`All_external.csv` 5.7 GB、`nasdaq_exteral_data.csv` 23.2 GB），共 28,606,813 行。
  `scripts/ingest_fnspid.py` 是现成的流式 ingest（列映射、universe/window 过滤、
  转载去重都已实现并通过测试）。**不需要联网下载任何东西。**
- **现有 168,541 行是怎么来的**：ingest 的默认 `--overlay` 是
  `configs/data/stage2_real.yaml`（34 家 / `start: 2010-01-01` / +180 天 lead-in
  = 2009-07-05），而面板用的是 `configs/data/stage2_wide.yaml`（180 家 / 2004 起）。
  **两个 overlay 不一致，是覆盖率只有 6.5% 的直接原因**——不是新闻源本身稀疏。
- `data/raw/real/news.parquet` 才是 `build_panel` 读的表（`load_cached_tables` 读
  `data.cache_dir`）；`data/processed/news.parquet` 是历史副本，不参与。

## 2. 只读覆盖审计：先量上限，再动数据

`scripts/audit_news_coverage.py`（CLI + 8 条测试，只读，产物
`artifacts/audit/news_coverage/`）流式扫 28,606,813 行，统计 wide universe × 年份
的可用新闻，以及面板 30 天窗口覆盖的**上界**。

| 项 | 结果 |
| --- | --- |
| 原始行读取 | 28,606,813 |
| 命中 wide universe + 窗口 | 996,589 |
| 有新闻的 ticker | **171 / 180**（无新闻：HON, IRM, META, MRNA, MUR, PARA, RTX, STT, WBD） |
| 面板 30 天窗口覆盖 | **959 → 6,959 / 14,669 行**（6.5% → 47.4%） |
| 可观测正样本覆盖 | **32/370 → 195/370** |
| test 正样本覆盖 | **26/202 → 159/202** |
| train 正样本覆盖 | 3/154 → 24/154 |
| valid 正样本覆盖 | 1/12 → 10/12 |

### 2.1 「2004 起」是硬上限，不是配置问题

年份分布里 **2004–2008 全为 0，2009 只有 2,545 行，2008 单独为 0**。为排除
「日期格式不同被解析器静默丢弃」，审计加了一张 **parser control 表**：直接读原始
`Date` 字符串前 4 位（不解析、不过窗口），结果**同样没有 2008 及更早的年份**。

所以：HF `Zihan1004/FNSPID` 的这两份新闻 CSV 本身就从 2009 年起；`docs/02-data.md`
写的「1999–2023」是 FNSPID 论文对完整数据集的描述，**不是本地这份快照的事实**。
GFC（2008 占 88 个正样本）无法被这个源覆盖。要 2004 起必须换数据源并联网下载，
属于新立项，本轮未启动。

### 2.2 覆盖数字是上界，不是实测列值

- 审计按 **UTC 日期**归一化，而 `build_panel` 过滤 `published <= as_of`（`as_of`
  是当天 00:00:00）：决策日白天发布的新闻在审计里算进、在真实特征里被排除。
  ingest 链路也没有调用 `align_news_to_trading_day`（FNSPID 时间戳是 UTC，filing
  日期是美国日历日）。**权威覆盖以重建后面板的 `n_news_30d` 列为准。**
- 审计计的是**原始行**，转载未去重；实际 ingest 去重掉 355,575 条（见 §3）。
- 快照止于 2023-12-16，2024 年只有 70 行，test 尾部无法从该源获益。

## 3. 补采执行：只加新闻，不动既有分数

`scripts/expand_news.py`（CLI + 10 条测试）。三个刻意的设计：

1. **不丢既有 FinBERT 分数**：当前 168,541 行已有分数，按
   `(ticker, published, title, source)` 左连接**逐值复用**，只给新增行打分。
   重算旧行会悄悄改变 `docs/13` 已经引用的数字。
2. **分阶段、不覆盖线上表**：宽表先写 `news_wide.parquet`（未打分）→
   `news_wide_scored.parquet`，只有显式 `--promote` 才碰 `news.parquet`，备份名
   `news_pre_wide.parquet`（因为上轮 promote 已占用 `news_unscored.parquet`）。
3. **幂等可恢复**：staging 表存在就复用（除非 `--force-ingest`），
   `--promote-only` 可在打分完成后只做切换，smoke 跑（`--limit-chunks`）永远
   不 promote。长阶段可在用户自己的 PowerShell 跑（WorkBuddy 登出会杀后台 shell）。

实测三步（产物均带 manifest）：

| 阶段 | 结果 |
| --- | --- |
| ingest（wide overlay，13m52s） | 996,589 命中 → 去重后 **641,014 行**，删除转载 355,575 条；171 tickers；2009-05-27 .. 2024-01-09 |
| FinBERT 打分（2m56s） | 复用 **155,110** 行、新打分 **485,904** 行；641,014 行全部有分数、0 无文本行 |
| 复用保真度 | 匹配键 155,110 行 **浮点逐值相等**（max abs diff = 0.0） |
| 分数分布 | mean +0.0426 / std 0.6105 / 26.85% ≤ −0.2 |
| promote | `news.parquet` 886.59 MB；备份 `news_pre_wide.parquet` 272.84 MB |

旧表 34 tickers / 168,541 行 / 2009-07-27 .. 2023-12-16 → 新表 171 tickers /
641,014 行 / 2009-05-27 .. 2024-01-09。`news_wide.parquet` 的 sentiment 全为 NaN
（staging），`news_wide_scored.parquet` 全有值，去重键无重复，43% 行无正文但标题
齐全（FinBERT 用 title+body，因此仍可打分）。

## 4. 面板重建

命令（~40 分钟，用户 PowerShell 兜底以防登出）：

```powershell
.venv\Scripts\python.exe -u -m shingan data build --data-config configs/data/stage2_wide.yaml
```

重建前把上一版面板归档为 `data/processed/panel_pre_wide_news_archive.parquet`。
重建结果（行集 / 正样本 / 列覆盖 / 门禁）在 §5 补入。

### 4.1 边界：这次没有重建 SFT 语料

`shingan data build` 写 `panel.parquet` / `text_context.jsonl` / `split_report` 等，
**不写** `data/processed/sft_*`（已核验 `sft_stage2_wide_seq4096_v3/` 的 mtime 仍为
11-26）。所以：

- 本次补采改变的是**结构化轨**的 `n_news_*` / `sent_*` 列，以及供未来重建语料用的
  `text_context.jsonl`；
- 冻结的 v3 SFT 语料里，LLM prompt 的 `<NEWS>` 块**仍是旧的 34 家稀疏新闻**。
  本轮所有结论只针对结构化配对增量，**不能**表述为「LLM 现在看到了更多新闻」；
- `audit_data_fundamentals` 里两个 prompt 相关硬缺陷读的是旧 SFT 目录，本轮不会变，
  与 `docs/13 §3` 的记录一致。要动它们需要一次独立的「语料 v4」决策（另行拍板）。

## 5. 重建验收与覆盖实测

重建耗时 **1h04m**（新闻表 641,014 行使逐行窗口筛选从 40 分钟涨到 64 分钟；
未改 builder，避免动已结案的历史算法契约）。`scripts/verify_news_rebuild.py`
读**已落盘**面板与归档（不做第二次内存重建）：

| 检查 | 结果 |
| --- | --- |
| 行集 | **14,669 逐键一致**（keys only in new/old = 0/0） |
| split 计数 | train 7,441 / valid 1,833 / test 3,523 / excluded 1,514 / purged 358 |
| 可观测正样本 | **370 不变**（154 / 12 / 202） |
| `sent_mean_30d` 实测覆盖 | **6,957 / 14,669 行（47.43%）**、**195/370 正样本** |
| `n_news_30d > 0` vs sentiment 非空 | **逐行一致，0 分歧** |
| 结构性空列 | 无 |

覆盖审计的只读上界 6,959 行与实测 6,957 只差 2 行（决策日白天发布的文章被
builder 的 midnight 截断排除），**口径吻合，上界可信**。按 split 的实测覆盖：

| split | 行 | 有 sentiment 的行 | 正样本 | 有 sentiment 的正样本 | 正样本曝光率 |
| --- | ---: | ---: | ---: | ---: | ---: |
| train | 7,307 | 3,110 | 154 | **24** | **15.6%** |
| valid | 1,833 | 1,591 | 12 | 10 | 83.3% |
| test | 3,521 | 1,963 | 202 | **159** | **78.7%** |

**train 15.6% vs test 78.7% 是硬的曝光不对称**：新闻密度提升几乎全落在
test（2020–2024），而 train 的 GFC 正样本在 2009 起的快照下永远没有新闻。
这个不对称是 §6 判读的前提，不是可以优化掉的工程细节。

门禁（`audit_data_fundamentals --strict`，`artifacts/audit/data_fundamentals_v5/`）：
**BLOCK 3**（与上轮相同的 3 项），但 **`news_coverage` 0.1096 → 0.6114，由
block 转 ok**——这是本轮唯一解掉的硬缺陷。剩余 3 项：label_imbalance
0.9789（训练目标分布）、prompt_signal_coverage 0.5974 与
train_scoring_input_mismatch 0.4783（**这两个读的是旧 SFT 目录**，本轮未重建语料，
见 §4.1，数字不变是预期而非遗漏）。

## 6. 增量判决：密度提升 7 倍，增量仍为零

`scripts/audit_event_increment.py` 三配置（同一 train 7,307/154 → test 3,521/202
行集），对照 `docs/13 §4` 旧面板（sentiment 覆盖 6.5%）的点估计：

| sentiment 增量（core_sent − core，AUC） | 旧面板（6.5%） | 新面板（47.4%） | 新面板 95% CI |
| --- | ---: | ---: | --- |
| LogReg | −0.0054 | **+0.0010** | [−0.0024, 0.0024] |
| HGB | +0.0122 | **+0.0178** | [−0.0070, 0.0276] |
| HGB 排除 2020 | +0.0073 | **+0.0071** | [−0.0123, 0.0300] |

**三配置 verdict 全为 `False`（CI 跨零，不能声称有效）**；事件特征与合并增量
同样全部跨零。点估计比旧面板略升（HGB +0.0122 → +0.0178）但幅度小于 CI
宽度，不构成证据。test AUC：LogReg 0.5365 / 0.5375 / 0.5453，HGB
0.5575 / 0.5753 / 0.5625，HGB 去 2020 后 0.7953 / 0.8024 / 0.8045（2020
反向 regime 依旧，与 `docs/13 §4` 一致）。train 内 AUC 0.96/1.00 是过拟合，
三臂只是配对对照，不是生产模型宣称。

### 6.1 判读：为什么「零增量」不等于「特征没用」

`audit_event_increment.py` 现在输出按 split 的 sentiment 覆盖率表：train 正样本
只有 15.6% 见过 sentiment 值，test 有 78.7%。所以本轮正确的结论是：

- **在现有标签与切分下，把新闻密度提高 7 倍仍不足以产生可度量的增量**；
- 不能反推「新闻情感本身无信息」——train 折几乎没见过它，且 2020 占 test
  正样本 68.3%、该年模型方向本就反向（§6 的 HGB 去 2020 后 AUC 0.80+ 印证）。

### 6.2 决策

1. **不重建语料 v4、不重训、不扩张 `PROMPT_SIGNAL_COLUMNS`**：三配置否定结论
   一致，本轮 SFT 语料未重建（§4.1），再训练只是用更贵的方式复述同一结论。
2. 面板、扩表与三个脚本**保留**：`news_coverage` 由 block 转 ok 是真实的数据
   修正；被证伪的是「密度能抬天花板」。
3. **信息密度路线到此为止**。剩下两条都需显式拍板、且都改变可比性或需联网：
   - **③ 改标签**：train 只有 154 正、97.89% 一类，是常数输出的根因（§27.16），
     但改了所有历史数字不可比；
   - **换真正的 2004+ 新闻源 / 事件表**：本地快照 2008 零篇，要覆盖 GFC 必须
     联网下载新数据源（新立项，非本轮授权）。

## 7. 复现命令

```powershell
# 只读覆盖审计（2m41s，扫 29 GB）
.venv\Scripts\python.exe -u scripts/audit_news_coverage.py
# 补采三阶段（长任务，建议各自在自己的终端跑）
.venv\Scripts\python.exe -u scripts/expand_news.py --skip-score
.venv\Scripts\python.exe -u scripts/expand_news.py --score-only
.venv\Scripts\python.exe -u scripts/expand_news.py --promote-only
# 重建 + 验收 + 门禁 + 三配置增量判决
.venv\Scripts\python.exe -u -m shingan data build --data-config configs/data/stage2_wide.yaml
.venv\Scripts\python.exe scripts/verify_news_rebuild.py
.venv\Scripts\python.exe scripts/audit_data_fundamentals.py --panel data/processed/panel.parquet --news data/raw/real/news.parquet --prices data/raw/real/prices.parquet --out-dir artifacts/audit/data_fundamentals_v5 --strict
.venv\Scripts\python.exe scripts/audit_event_increment.py
.venv\Scripts\python.exe scripts/audit_event_increment.py --model hist_gbdt --out-dir artifacts/audit/event_increment/hist_gbdt
.venv\Scripts\python.exe scripts/audit_event_increment.py --model hist_gbdt --exclude-year 2020 --out-dir artifacts/audit/event_increment/hist_gbdt_no2020
```

产物 `artifacts/` 按仓库惯例被 gitignore，所以**判决数字必须写进本文档**（§5/§6），
不能只留在本地 artifact 里。
