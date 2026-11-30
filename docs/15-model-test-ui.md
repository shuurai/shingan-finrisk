# 15 · 模型输入/输出测试台（预定义表单）

> **状态：已实现、已实测（2026-11-30）**。分支 `feat/event-signal-arm`。本文件是这个界面的
> 权威记录；项目结论仍以 [12 文本臂终局结论](12-text-arm-closure.md)、
> [13 事件特征](13-filing-events.md)、[14 新闻补采](14-news-expansion.md) 为准。
>
> **一句话结论**：做了一个可本地打开的预定义表单，用**已训练的 adapter 真实推理**，
> 逐字复刻训练 prompt 契约，把 raw 输出、解析结果、模型身份和引用可追溯性并排显示。
> 它证明的是**链路可检查**，不是模型可用——项目的否定结论没有被这个界面改变。

---

## 1. 为什么是它，不是别的

用户请求：「if the model is done, please build a simple interface with pre defined form
me to test the input and output using my model」，并提到本机有 llama.cpp。开工前先做了
只读探查，三个事实决定了架构：

| 探查结果 | 推论 |
| --- | --- |
| `C:\llama.cpp` 是 binary-only（CUDA `llama-server` 等），**全盘 0 个 `.gguf`** | llama.cpp 只吃 GGUF；要用它得先把 Qwen3-14B（29.55 GB safetensors）合并 LoRA 再量化，约 1–2 小时，且产出的是**另一份权重**，不是「我的模型」 |
| `.venv` 里 `fastapi` / `flask` / `gradio` / `streamlit` / `uvicorn` **全部没有**，只有 `jinja2` | 为一个页面引入新依赖 = 新的供应链，收益为零。用标准库 `http.server` |
| `transformers` / `peft` / `bitsandbytes` / `torch` 齐全；HF 缓存里 `Qwen3-14B` 快照 29.55 GB；两个 adapter 各 167.82 MB 且自带 tokenizer；GPU 空闲 547 MiB | **现有栈 + 本地权重，零下载、零新增依赖即可跑真实推理** |

所以后端是 `shingan.models.lora_inference` 的现成推理链，界面是标准库 HTTP server +
单文件 HTML（`scripts/model_ui.html`，无 CDN、无外部资源）。**没有走 llama.cpp**，
因为那需要先造一份新的量化模型，与「测试我的模型」相悖。

## 2. 契约复刻（这是界面最核心的正确性）

界面**不重写 prompt**，全部 import 现有实现：

```
PROMPT_SIGNAL_COLUMNS (12 列)  →  context_from_form()
PromptContext / FilingExcerpt / NewsItem
truncate_context(budget_chars=5982, pin_signals=True)   # chars_budget_for_seq_length(4096)
build_chat_messages()  →  SYSTEM_PROMPT + USER_TEMPLATE
generate_texts(max_new_tokens=512, temperature=0, enable_thinking=False, batch_size=1)
score_generation(expected_label, expected_horizon_days)  # 与 eval lora 同一个解析器
citation_summary(assessment, context)                    # 与 eval lora 同一个引用审计
```

**逐字同源的实测证据**：`--self-check` 与 `--render-only` 产出的 system turn SHA-256 为
`ae84f329a2535ec54d4596d712d28687dbaed2fb8849c646bc7a58d3f5c8dd2b`；从冻结的
`sft_stage2_wide_seq4096_v3/train.jsonl` 读第一行，其 system turn **逐字相同、SHA 相同**，
user turn 五个块（`<AS_OF>` / `<TASK>` / `<STRUCTURED_SIGNALS>` / `<FILING_EXCERPTS>` /
`<NEWS>`）齐全。即界面渲染的确实是训练/打分用的那份契约，不是近似。

其它固定口径：`label=tail_risk`、`horizon_days=30`、预算 5982 字符；表单里留空的信号
保持 `None`，`render_structured_signals` 按契约**省略该行**而不是写 "None"（避免模型
为缺口编理由）；未知信号列名**直接拒绝**（400），不静默丢弃。

## 3. 预定义表单与样例

表单字段：`as_of` / `label`（只读）/ `horizon_days`（只读）、12 个数值输入、
可增删的 FILING_EXCERPTS（doc_type / filed / section / text）与 NEWS（published /
source / title / body）。三个一键载入的样例取自**真实面板**：

| 样例 | 来源 | 特征 |
| --- | --- | --- |
| 2020 正样本 · AA 2020-02-21 (test) | panel + filings + news（30 天窗口） | 10/12 信号有值、1 段 10-K Item 1A、1 条新闻 |
| 2008 正样本 · AAL 2008-02-20 (train) | 同上 | **0 条新闻**——本地快照 2009 起（[14 §2](14-news-expansion.md)），界面如实显示空 NEWS 块 |
| 2020 负样本 · AA 2020-04-29 (test) | 同上 | 对照用 |

样例里的 label 只作为**出处标注**记录在 `source` 字段，界面**不作为期望答案展示**；
filing / news 原文截断到 700 / 400 字符并在标题里写明（6k 预算装不下整份 10-K）。
parquet 缺失时回退到内置信号值样例，标题会带「内置回退：无原文摘录」，不编造文档。

`--dump-samples artifacts/audit/model_ui_samples.json` 可随时从当前落盘数据重新生成复核。

## 4. 诚实性设计（不是装饰，是交付物本身）

项目已经证伪了这个模型（宽池 test 202 正样本上 LoRA AUC **0.5209**，低于 text 0.567 /
structured 0.576 / fused 0.597；平衡重训后输出为二值 `{0.0, 1.0}`）。一个把输出包装成
「风险评估」的漂亮界面，等于把已推翻的结论换个说法再说一遍。因此：

1. **顶部固定警示横幅**，直接写出 0.5209 与全部无模型基线，声明「只用于核对输入契约与
   原始输出，不构成风险判断」；`/api/config` 里同文案，测试断言其含 `0.5209`。
2. **raw / parsed 分栏**：raw 是模型原样输出；解析失败时 score 显示 `None` 并给出
   `parse_reason`，**绝不默认 0.0**（这是 §27.10 用惨痛代价换来的纪律）。
3. **模型身份**：adapter 目录、权重 SHA-256 / 字节数、base model、4-bit NF4 量化、
   tokenizer 来源、训练语料（`sft_stage2_wide_seq4096_v3_bal`，14,237 行过采样）、
   实测 test AUC 全部随结果返回。
4. **adapter / zero_shot 对照**：两臂在**同一进程、同一份已加载权重**上跑，zero_shot 用
   `PeftModel.disable_adapter()` 上下文切换，量化/tokenizer/设备完全一致。
   `tests` 里有一条 mutation 断言：删掉这个上下文管理器，测试必须失败。
5. **引用可追溯性**：复用 `eval.lora.citation_summary`，显示
   `n_resolved / n_unresolved / n_non_document` 并列出未解析引用。按该审计的设计，
   `structured` / `price` / `other` 类引用单列为 non-document，不算编造也不算 resolved。

## 5. 实测结果（`--smoke`，真实 GPU，2026-11-30）

命令：`./.venv/Scripts/python.exe -u scripts/serve_model_ui.py --smoke`
（加载 443/443 权重分片约 30 秒；两臂各生成一次；产物 `artifacts/audit/model_ui_smoke.json`）

| 臂 | score | severity | 解析 | 单次耗时 | citation |
| --- | --- | --- | --- | --- | --- |
| `adapter` | **0.0** | low | ok | 49.6 s | **1 条引用、0 resolved / 1 unresolved** |
| `zero_shot` | **0.75** | high | ok | 67.0 s | 0 条文档引用 / 5 条 `structured`（non-document） |

两次运行可复现（0.0 / 0.75，总耗时 152.6 s / 141.9 s）。这个对照本身就是界面的价值：
同一 prompt 下 adapter 把 base 的 0.75 压成了 0.0，而项目的正式结论是这种二值输出
**AUC 0.5209、低于全部无模型基线**。

**现场抓到的两个契约问题**（都写进产物，不隐藏）：

- adapter 的 evidence 引用是
  `10-K:2020-02-21:Item 1A:0000045012-20-000018`——带 accession，但表单里的 filing
  片段没有 accession，prompt 中**不存在**这个文档标识，故 citation 判 unresolved。
  它的 `reasons` 里还写了 `source: price_panel`，而本次表单**没有 price panel**。
- zero_shot 的 5 条 evidence 全是 `structured:revenue_yoy` 之类，逐条引用了表单里的
  信号值（-0.2715 / -0.3825 / -0.4803 / 0.8742 / -0.2093），说明 base 模型确实读到了
  结构化信号。输出格式也与训练 target 不同：adapter 是紧凑单行 JSON，zero_shot 是
  pretty JSON。

> **边界（必须一起读）**：这是**一个样例的一次生成**，不是性能结论，不能用来推断
> AUC、判别力或「adapter 比 base 差」。`citation_summary` 只检查 `evidence` 里的
> `source_ref`，**不检查 `reasons` 文本里的来源声称**——上面 `price_panel` 那条是人工
> 读 raw 发现的，界面不会自动标红它。zero_shot 臂是同一进程内关闭 adapter，不等价于
> `eval lora --mode both` 的独立权重加载记录。本轮**没有重建 SFT 语料、没有重训、
> 没有改 `PROMPT_SIGNAL_COLUMNS`**，冻结的 v3 契约保持不动。

## 6. 怎么跑

界面（推荐在你自己的 PowerShell 里跑，WorkBuddy 登出会杀后台 shell）：

```powershell
cd D:\workspace\shingan-finrisk
.venv\Scripts\python.exe -u scripts\serve_model_ui.py --port 7860
# 浏览器打开 http://127.0.0.1:7860/
# 需要启动即加载权重：加 --preload
```

首次点「运行推理」时才加载 14B（约 1 分钟）；之后常驻。单次生成约 50–70 秒，
两臂对照约 2 分钟。默认只监听 `127.0.0.1`，不对外暴露。

不加载模型的检查（CPU，秒级）：

```powershell
.venv\Scripts\python.exe scripts\serve_model_ui.py --self-check
.venv\Scripts\python.exe scripts\serve_model_ui.py --render-only --input artifacts\audit\model_ui_form.json --out artifacts\audit\model_ui_prompt.txt
.venv\Scripts\python.exe scripts\serve_model_ui.py --dump-samples artifacts\audit\model_ui_samples.json
```

换 adapter：`--adapter artifacts\lora-wide-seq4096\adapter`（那个训在合成/宽池语料上，
身份会随结果一起显示，避免把两份权重搞混）。

## 7. 已知限制

- **不是 llama.cpp 界面**。若确实要用 llama.cpp，需要先合并 LoRA → 转 GGUF → 量化，
  产出的是另一份模型；本轮未做，理由见 §1。
- 单线程串行推理（一个 `threading.Lock`），并发请求排队；14B 4-bit 不适合并发解码。
- 表单输入上限 20,000 字符/文档、请求体 512 KB；超长会被 400 拒绝而不是打爆显存。
- `zero_shot` 与 `adapter` 共用一次加载，无法测「两次独立加载」带来的差异；
  需要那种严格配对请用 `shingan eval lora --mode both`。
- 三个样例里的 2020 正样本来自 test 折，2020 年占 test 正样本 68.3%（[13 §4](13-filing-events.md)），
  单个样例恰好落在这个 regime 里，读结果时别忘了这一点。

## 8. 交付物

| 文件 | 作用 |
| --- | --- |
| `scripts/serve_model_ui.py` | CLI + HTTP server + 纯契约函数 + 懒加载 `ModelSession` |
| `scripts/model_ui.html` | 预定义表单、结果/ prompt / 身份三栏、警示横幅 |
| `scripts/check_model_ui_js.py` | node + DOM stub 执行前端 JS，`readForm()` 契约 + mutation 自检 |
| `tests/test_serve_model_ui.py` | 29 条测试（契约、解析、citation、HTTP、CLI、mutation、前端 JS） |
| `artifacts/audit/model_ui_smoke.json` | 真实 GPU 冒烟产物（被 gitignore，故结论写进本文件） |
| `artifacts/audit/model_ui_samples.json` / `model_ui_form.json` / `model_ui_prompt.txt` | 样例、表单、渲染 prompt（复核用，被 gitignore） |

复现全套：`./.venv/Scripts/python.exe -m pytest tests/test_serve_model_ui.py -q`

---

## 9. 修复：前端 `undefined (reading 'value')`（2026-11-30）

首版上线后，浏览器点「运行推理」/「对照」/「仅渲染 prompt」任意按钮都报
`TypeError: Cannot read properties of undefined (reading 'value')`。

**根因**：`model_ui.html` 的 `docBlock()` 把 NEWS 的 textarea 存成 `inputs.text`，
而 `collectDocs()` 对 news 读 `g('body')` → `box._inputs['body']` 是 `undefined`，
一取 `.value` 就抛错。默认载入的第一个样例（2020 正样本）带 1 条新闻，所以**必现**；
filing 块因为键名恰好都是 `text` 反而正常。Python 侧 28 条测试只覆盖 HTTP handler
与 prompt 契约，**从未执行浏览器 JS**，这是漏网原因——不是后端契约问题，
`/api/render` 用同一份表单 POST 一直是 200。

**修复**：`docBlock()` 用 `const bodyKey = kind === 'filing' ? 'text' : 'body';`
并以 `inputs[bodyKey]` 存储，写入键与 `collectDocs()` 读取键同源（与本项目
「显示值 = 判定值 = 记录值同源」同一条纪律）。服务每次请求都读磁盘上的 HTML，
改完无需重启，刷新页面即可。

**回归检查**：新增 `scripts/check_model_ui_js.py`，用 node（本机 22.22.2）+ 最小 DOM stub
执行页面 `<script>`（跳过 `init()` 的 fetch），构造 filing + news 各一条并调用
`readForm()`，断言 `text` / `body` / 数值信号 / 空信号为 null / `as_of` 全部正确；
再把修复行改回坏键做 mutation，**要求检查必须失败**。实测 mutation 精确复现了
用户看到的那条错误文本。

```powershell
.venv\Scripts\python.exe scripts\check_model_ui_js.py
```

`tests/test_serve_model_ui.py` 增 1 条测试调用同一 CLI（无 node 时 skip），现 29 条。
本轮未重建 SFT、未重训、未改 12 列 prompt 契约。
