# 16 · POC 结案（2026-11-30）

> **状态：已结案**。分支 `feat/event-signal-arm`。本文件是整个 POC 的**总览与收尾口径**；
> 分论证据在 [12 文本臂终局结论](12-text-arm-closure.md)、
> [13 事件特征](13-filing-events.md)、[14 新闻补采](14-news-expansion.md)、
> [15 模型测试台](15-model-test-ui.md)，逐日步骤日志在 [09](09-lora-evaluation.md) §21–§32。
> 按项目纪律，历史判决书只标注「被取代」，不改写其中的数字。
> **后续（2026-12-01）**：用户另问周线 SMA20/50 做空 × 事件信号层，这是与 POC 标签 / 行集不同的问题；实测判决见 [17 周线做空事件层结案](17-weekly-short-closure.md)。本文的 POC 读数不变。

---

## 1. 一句话结论

**在现标签（`tail_risk`，30 交易日回撤劣于 −30%）与现信息源（SEC filing 文本 + 本地
FNSPID 新闻）下，LLM 文本轨不承担可度量的增量信息。** 被证伪的是项目论点，不是训练链路：
4-bit QLoRA 在 32 GB 单卡上跑通、两次中断零损失恢复、全量打分完成。
「链路在单卡可用」成立；「训出了金融风险模型」不成立。

## 2. 唯一可引用的性能读数（真实宽池）

行集：`stage2_wide.yaml` 宽池 14,669 行 / 370 正样本；
train 7,307 / **154 正**、valid 1,833 / 12、test 3,521 / **202 正**。

| 读数 | AUC | 含义 |
| --- | --- | --- |
| 面板最强读数（fused） | **0.5965** | 增益来自结构化信息的组合，**不是 LLM 文本** |
| 文本上界（TF-IDF 锚点） | 0.5670 | 11 个变体 test 全贴 0.55–0.58，对结构化信号无配对增量 |
| LoRA（1:1 平衡重训后） | **0.5209** | 低于全部无模型基线（structured 0.576 / text 0.567 / fused 0.597，四舍五入口径）；`lora − structured` PR-AUC −0.0431，CI 不跨零 |

**不可引用**：旧真实面板（34 家 / 39 正 / test 仅 5 正、`structured_matched` 0.7497）
是**不同行集**且正样本太少；`artifacts/stage2/20260921T073120Z.*` 整表作废
（7 个文本特征全 NaN）。任何「有效」声明必须同时给 structured / text-only / fused
+ 无模型基线 + 同信息量基线 `structured_matched`。

## 3. 根因链（别再找模型的错）

指令契约缺口（`SYSTEM_PROMPT` 漏枚举 `source_type`，**绝不放宽解析器**）
→ 输入一致性（v3 `--pin-signals` 已修，但非常数输出的根因）
→ 类别失衡（1:1 过采样使 LoRA 由常数转二值 `{0.0, 1.0}`，坐实为常数输出根因）
→ **面板排序信息本身弱**。

三条独立证据把天花板钉死：

- 11 个 TF-IDF 变体 test 全贴 0.5489–0.5782；combined 0.5570 vs signals-only 0.5483
  配对差跨零 → 文本不含 0.58 以上的可提取排序信号。
- `valid` 折只有 12 个正样本，valid AUC 0.70–0.76 全是噪声；**选型折正样本 <30 时
  valid 选型不可信**。
- prompt 渲染上限 ~6.2k 字符，「LoRA 没看到更多文本」的假设本来就不成立。

## 4. 两条「抬天花板」路线都已结案，配对增量全跨零

| 路线 | 做了什么 | 判决 |
| --- | --- | --- |
| ① 第一批（[13](13-filing-events.md) @ `e51b4af`） | `filing_events` 6 列 + FinBERT sentiment 落地面板，门禁 BLOCK 4→3 | 三配置配对增量全跨零；2020 占 test 正样本 138/202 = 68.3%，单变量 test 0.74 是**单一 regime**，不是可迁移信号 |
| ② 新闻补采（[14](14-news-expansion.md) @ `1fdb01c`） | 本地 29 GB FNSPID 快照无需联网，补采 641,014 行 / 171 家；sentiment 覆盖 959 → 6,957 行（6.5% → 47.4%）、正样本 195/370；`news_coverage` 0.1096 → 0.6114 转 ok | 覆盖提升 7 倍，**三配置增量仍全跨零**（+0.0010 / +0.0178 / +0.0071）。train 正样本曝光 15.6% vs test 78.7% → 零增量是**曝光问题**，不能反推「情感无信息」 |

本地快照最早 2009、**2008 零篇**；docs/02 的 1999–2023 是论文描述，不是这份快照。
「2004 起」必须换数据源 + 联网（新立项）。

## 5. 交付物（保留，不是做错了）

- 面板与特征：`filing_events` 6 列、`sent_mean_30d`、扩表后的 `news.parquet`——
  它们是**已验收的数据修正**，被证伪的是「能抬天花板」。
- 全部带 CLI 的审计 / 测量 / 验收脚本，清单见 [scripts/README.md](../scripts/README.md)。
- Qwen3-14B 底座与存档 LoRA adapter 权重、冻结的 v3 SFT 语料（11-26）、
  12 列 `PROMPT_SIGNAL_COLUMNS` 契约——保留作复现证据。
- [15 模型测试台](15-model-test-ui.md)：逐字复刻冻结契约、raw/parsed 分离、
  横幅直写 0.5209；只检查链路，不构成风险判断。

## 6. 明确不做（本 POC 收尾范围之外）

- 不重建语料 v4、不重训、不扩张 12 列 `PROMPT_SIGNAL_COLUMNS`（改了契约变、历史不可比）。
- 不继续在文本臂投入 GPU 小时；不做 GGUF / llama.cpp 部署（要先合并量化成**另一份权重**，
  且模型没有可部署价值）。
- 不把单个样例的生成（adapter 0.0 / zero_shot 0.75）当性能结论。

**剩余候选（均需显式同意，属新立项）**：
③ 改标签 / 改目标（train 154 正、97.89% 一类；改完全部历史数字不可比）；
换真正的 2004+ 新闻源 / 事件表（联网、新数据源）。

## 7. 复现

```powershell
# 全套测试（跑前清 .coverage*，否则 shim 拦成 INTERNALERROR）
./.venv/Scripts/python.exe -m pytest -m "not network and not gpu and not slow" -q --cov=shingan
# 文本上界（CPU ~32 min，锚点必须复现 0.5670）
./.venv/Scripts/python.exe scripts/measure_text_upper_bound.py --data-config configs/data/stage2_wide.yaml --train-config configs/train/qlora_qwen3_14b_seq4096.yaml --label tail_risk --out-dir artifacts/audit/text_upper_bound
# 前端 JS 契约（node + DOM stub + mutation 自检）
./.venv/Scripts/python.exe scripts/check_model_ui_js.py
```

全套测试 **740 passed / 1 skipped**（2026-11-30）。
