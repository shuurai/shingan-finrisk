# scripts/

Wrapper scripts for the two things you cannot do with a one-line `pip` command: set up an
environment on Windows, and run the POC without remembering the argument order. Plus one
script that is not a wrapper: [`smoke_train.py`](#smoke_trainpy-does-the-training-path-still-run-on-this-machine),
which runs the whole training path on a tiny model so a broken one is found in a minute
rather than after a model download.

They are thin. Every one of them ends up calling `python -m shingan`, and the command it
ran is printed before it runs, so the script is never the only record of what happened.

## The wrapper scripts

| Script | What it does |
| --- | --- |
| `bootstrap.ps1` / `bootstrap.sh` | Creates the virtual environment and installs dependencies, including the CUDA PyTorch wheel. |
| `run_poc.ps1` / `run_poc.sh` | Runs `data build` → `train structured` → `eval run` → `eval report`. |

Both come in a PowerShell and a POSIX flavour. The PowerShell pair is the supported path on
the Windows 11 + RTX 5090 training box; `docs/06-windows-setup.md` is the long-form version
of what `bootstrap.ps1` automates.

```powershell
# Windows, first time
powershell -ExecutionPolicy ByPass -File scripts\bootstrap.ps1
powershell -ExecutionPolicy ByPass -File scripts\bootstrap.ps1 -Train   # before training the LoRA
powershell -ExecutionPolicy ByPass -File scripts\run_poc.ps1
```

```bash
# macOS / Linux
bash scripts/bootstrap.sh
bash scripts/run_poc.sh
```

## `smoke_train.py`: does the training path still run on this machine?

Not a wrapper — a check. It is also the one script here with no PowerShell/POSIX pair,
because it has no platform-specific work to do.

```powershell
.venv\Scripts\python.exe scripts\smoke_train.py --keep
```

The trainer's arguments belong to `transformers`/`trl`; this project's YAML belongs to us.
When the two disagree, the error arrives at `SFTConfig(...)` — which in a real run happens
*after* the base model has been downloaded and quantised. That cost one run: `transformers`
v5 removed `warmup_ratio`, and the symptom was a `TypeError` 2h05m in.

The script slices a few rows from the real SFT files, writes an overlay pointing at
`trl-internal-testing/tiny-Qwen3ForCausalLM` (same model family as the base model, a few MB),
and runs `python -m shingan train lora` on it: configuration merge → argument mapping →
`SFTTrainer` → one optimiser step → adapter → `run.json`. About a minute, no GPU.

It then checks the artifacts rather than the exit code — `run.json` must report
`warmup_steps` and no `warmup_ratio`, the adapter weights must exist, and the training-stack
versions must be recorded — because a run that trained nothing must not report success.
`--keep` leaves the temporary directory in place for inspection.

Reasoning and the class of bug this closes: section 2.6 of
[`docs/04-training.md`](../docs/04-training.md).

## `probe_train_throughput.py`: what one optimisation step actually costs

A check, not a wrapper, and the second one that exists because of a specific lost run.

```bash
.venv/Scripts/python.exe scripts/probe_train_throughput.py \
    --sft-dir data/processed/sft_stage2_wide \
    --train-config configs/train/qlora_qwen3_14b.yaml --rows 32
```

The 2026-10-01 wide-pool retrain was launched on a projection — 23.5 s/step measured once at
a 4,096-token window, scaled by the new corpus's 1.71x median token ratio. The run's first
step took **54 minutes**, and every one of the 246 steps it managed before dying landed
between 2,032 and 3,240 s/step: **50 to 80 times the projection, visible in the first
minute.** A projection cannot be checked from inside the run it is wrong about. This script
is that check, and it costs two steps instead of 6.5 days.

It slices the real corpus to `--rows` examples, runs the **production** command
(`python -m shingan train lora`, `-u`) with the same data and training overlays, and reports
what the trainer itself measured — not a stopwatch over the whole process, which would be
dominated by loading 28 GB of weights. It also samples VRAM and host-memory high-water marks
while the child runs, because on this machine those decide whether the card can host the run
at all: `D:\ComfyUI\python\python.exe` is a second compute process holding ~23.5 GB, which
leaves a 14B QLoRA about 9 GB of a 32 GB card.

The verdict scales the measured baseline to the `max_seq_length` in the overlay it was
given and passes only within 2x. The band is a factor rather than a number because two runs
of the *same* configuration differ by 13.7% (23.5 vs 26.7 s/step); a 2x band still catches a
50x pathology on its first step. Exit status is 0 inside the band and 1 outside, so a
runbook can gate on it.

It deliberately re-implements nothing: a probe that reimplements the training loop measures
the probe. What it adds is the slice, the sampling, and the verdict.

Reasoning, and the post-mortem this closes: section 25 of
[`docs/09-lora-evaluation.md`](../docs/09-lora-evaluation.md).

## The analysis scripts: the ones that decide something

These do not run the pipeline. They read what it produced and decide whether a claim holds,
which is why each one prints a verdict next to the numbers it printed them from — a
displayed value and a judgement that can disagree is the failure mode they exist to avoid.

| Script | The question it decides |
| --- | --- |
| `audit_panel.py` | Did the universe expansion meet the acceptance criteria, counted over the blocks a model can actually reach? |
| `audit_prompt_tokens.py` | Does the built SFT corpus fit the sequence limit, and what would a larger budget admit? Measures with the real tokenizer; no GPU, no model load. |
| `regime_diagnostic.py` | Is `tail_risk` a company event or a market event, and has the label's *meaning* changed between train and test? |
| `compare_eval_reports.py` | Did the change under test move any metric — and are the two runs even comparable? |
| `stage2_auc_audit.py` | Is the first Stage 2 AUC a measurement or an artefact of five positives? |
| `card_values.py` | What goes on the model card, read from the artifacts rather than typed in? |
| `probe_train_throughput.py` | What does one optimisation step actually cost here — and is the card free enough to host the run at all? Two steps, production path. |
| `audit_window_sensitivity.py` | Would varying `max_seq_length` actually change what the model is fed? Decides whether a window scan is informative **before** any GPU time is spent. |
| `preflight_wide_seq4096.py` | Is the wide-pool 4096 run what the docs claim -- corpus hashes, budget agreement, step/checkpoint count, trainer API? Four CPU-only checks before 28 GB is loaded. |
| `audit_text_signal.py` | Did the LoRA actually write constant outputs, or did the parser default them? Also: is a retrain justified, or is the target distribution the cause? |
| `audit_data_fundamentals.py` | Are the data and the build chain sound enough to spend GPU hours on? `--strict` exits 1 on BLOCK. |
| `audit_prompt_blocks.py` | Were structured signals present in the training prompts, and what deleted them? |
| `compare_sft_corpora.py` | Are two SFT corpora byte-identical, and if not, which measurements moved? |
| `build_balanced_corpus.py` | Oversample positives to a target share without touching labels, signals or the prompt contract; writes an audited manifest with measured (not formula-derived) share. |
| `measure_text_upper_bound.py` | Does the filing text hold more extractable ranking signal than the published TF-IDF baseline? 11 variants on the same split, selected on valid, paired bootstrap on test. |
| `audit_filing_events.py` | Do the filing-event features have coverage and univariate separation, and how much do the "new"/delta columns add over the level columns they were derived from? |
| `compute_news_sentiment.py` | Score the news table with FinBERT and fill the null `sentiment` column; `--promote` swaps it in with an unscored backup and a manifest. |
| `audit_event_increment.py` | Do the route-1 information sources add *anything* to a structured model? Three paired arms (core / +sentiment / +events), two model families, optional `--exclude-year`, paired bootstrap and per-year regime table. Verdict: zero increment — docs/13 sections 4-5. |

Two conventions they share, both learned the hard way:

**A missing value is `not measured`, never `0`.** `passed=None`, `not evaluated` and
`undefined` are deliberate third states. Collapsing them into pass/fail invents a finding
out of absent data — `audit_panel.py` once reported a hollow pass because a criterion a
model could not reach was counted as if it could.

**Uncertainty is quoted with the count that produced it.** A point estimate on a rare-event
label is a statement about the sample as much as the model, so the positive count travels
with every metric.

```bash
# the runbook that uses these, in order
#   docs/11-universe-expansion.md, section 7
python scripts/audit_panel.py --panel data/processed/panel.parquet
python scripts/audit_panel.py --help          # acceptance criteria and their baselines
```

`compare_eval_reports.py` takes a baseline and a candidate report, plus each run's
evaluation panel dump when the per-year breakdown is wanted. It checks the split definition
and the test-block counts *before* printing any delta; when they differ the report opens
with "**No.**" and says the deltas describe two datasets rather than one change.

## Make equivalence

The `Makefile` targets do the same work, but GNU Make is not installed on Windows by
default. Use whichever you have.

| Make target | Script equivalent |
| --- | --- |
| `make bootstrap` | `bootstrap.ps1` / `bootstrap.sh` |
| `make build train-structured eval report` | `run_poc.ps1` / `run_poc.sh` |
| `make doctor` | `python -m shingan doctor` |
| `make lint typecheck test` | no wrapper; see the `Makefile` |

## What `bootstrap` does that `pip install` does not

**It installs PyTorch with `--index-url`, not `--extra-index-url`.** The extra-index form
appends a candidate source instead of replacing it, so pip still sees PyPI's higher-numbered
CPU-only wheel and prefers it. The install then succeeds, `import torch` works, and the
failure appears much later as `CUDA error: no kernel image is available` — or, more
confusingly, `torch.cuda.is_available() == False` on a machine with a perfectly good GPU.

**It refuses a `+cpu` build.** After installing, it checks `torch.version.cuda` and exits
non-zero with the fix if PyTorch is a CPU-only build. This is worth the extra step because
the symptom is so far from the cause. `-Cpu` (`--cpu`) skips both the CUDA install and the
check, for machines with no NVIDIA GPU.

**It uses `.venv\Scripts\python.exe` rather than activating the environment.** Activation
is subject to the PowerShell execution policy, which is a per-machine setting this script
cannot assume; calling the interpreter by path sidesteps it entirely.

## Selecting a data configuration

`run_poc` takes `--data-config` (`-DataConfig`). The two that ship are not equivalent, and
the difference matters for how you read the report:

| Overlay | Universe | `default_risk` | `fraud_risk` | `tail_risk` |
| --- | --- | --- | --- | --- |
| `configs/data/poc_largecap10.yaml` (default) | 10 large caps, full span | not evaluated (valid fold has 0 positives) | not evaluated (no positives anywhere) | evaluated |
| `configs/data/demo.yaml` | 10 names, raised event rates | evaluated | evaluated | evaluated |

So **the default configuration produces a report in which only one of the three labels is
evaluated.** That is not a failure: a 10-name universe with a 3-year validation block and a
1-year horizon does not contain enough downgrades to calibrate on, and the report says so in
its Caveats section, quoting the positive counts. The demo overlay exists to exercise the
whole pipeline end to end, and it pays for that by using event rates that are higher than
the label documentation specifies — which is why it is a separate file rather than the
default.

```bash
# the demonstration stack, every label fits
bash scripts/run_poc.sh --data-config configs/data/demo.yaml --out artifacts/demo

# one label only, when the others cannot fit
bash scripts/run_poc.sh --labels tail_risk
```

## Reading the output

`run_poc` ends with `eval report`, which re-runs the pipeline from the configuration
snapshot stored in the run's JSON and compares the headline AUCs against the stored ones. It
prints `re-rendered metrics match the stored JSON` when they agree. The JSON is the record;
the Markdown is a rendering of it.

Anything the report could not evaluate reads as `not evaluated` or `undefined` with a
reason, never as a blank cell. A blank cell reads as a pass, so the report never leaves one.

## `train_progress.py`: is the long run actually healthy?

A live tqdm bar is not evidence of healthy training: the 2026-10-01 run printed updates
for 6.5 days while thrashing at ~140 W with an empty output directory (docs/09 section 25).
This check reads the log, the checkpoints and (optionally) `nvidia-smi`, then prints one
verdict: `COMPLETE`, `HEALTHY`, `DEGRADED (paging-like stalls)` or `STALLED`.

```powershell
.venv\Scripts\python.exe scripts\train_progress.py `
    --log lora_train_wide_seq4096.log `
    --out-dir artifacts/lora-wide-seq4096 `
    --baseline-s-per-step 24.5 --tail 8 --gpu
```

Per-step timing is the **difference between cumulative tqdm elapsed values**, not the
smoothed `s/it` the bar prints: a step that really took 169 s can be displayed as
`69.22s/it`. Console loss rows omit `step`, so it is inferred as
`round(epoch * total_steps)` and labelled as inferred. Two thresholds decide `DEGRADED`:
`--degrade-factor` (default 1.5x the measured healthy baseline) and
`--max-stall-fraction` (default 0.2 of steps above `--stall-threshold`, default 60 s).
Both are pinned by mutation tests in `tests/test_train_progress.py`. The GPU snapshot is a
cross-check, not the verdict: normal long runs draw ~500 W / 26 GiB, paging shows 100%
util at ~140 W with ~32 GiB used.

A checkpoint directory is not automatically a resume point. On 2026-11-24 the run was
stopped mid-save at step 300 and `checkpoint-300` contained only `README.md`. `checkpoints()`
therefore checks the five files a resume needs, reports each one as `OK` or
`INCOMPLETE:<missing files>`, and prints a separate `resume from` line that only ever
names a complete checkpoint. The two required-file lists are pinned equal by a test.

A resumed log mixes several tqdm bars: "Loading weights" (443 shards, printed 124
times before training), dataset preparation (7307/1833 rows) and the training bar
(`N/457`, which switches from `it/s` while skipping already-trained batches to `s/it`
while training). `parse_progress` keeps the bar still being refreshed at the end of the
log and accepts both rate units. Pass `--expected-steps 457` to pin the total
explicitly; without it the report prints a `bars seen` caveat. A resumed run is
labelled as such because tqdm's clock restarts while the step numbers stay global.

Resume a stopped run with a **complete** checkpoint (a half-written one is refused before
any weight is loaded):

```powershell
.venv\Scripts\python.exe -u -m shingan train lora `
    --train-config configs\train\qlora_qwen3_14b_seq4096.yaml `
    --train-file data\processed\sft_stage2_wide_seq4096\train.jsonl `
    --eval-file data\processed\sft_stage2_wide_seq4096\valid.jsonl `
    --output-dir artifacts\lora-wide-seq4096 `
    --resume-from-checkpoint artifacts\lora-wide-seq4096\checkpoint-250
```


`finalize_lora_run.py` — finish a run whose trainer reached 100% but died before
writing `adapter/` and `run.json`. The 2026-11-25 wide-pool run ended at 457/457 with a
complete `checkpoint-457`, but this host's bulk-delete guard refused the trainer's
checkpoint rotation (`SAFE_DELETE_BULK_CONFIRM_REQUIRED`), so `save_model()` and
`_write_run_json()` never ran. Re-training would cost 3.5 hours and hit the same guard.
The script promotes the finished checkpoint into the expected layout; it is **copy-only**
(no delete, no move, no overwrite of a differing file) and SHA-256 verifies each copy.

The reconstructed `run.json` is explicitly not the trainer's own record: a `finalization`
block states the source checkpoint, the exit code, the log evidence, per-field
`field_sources`, and two `not_measured` fields (`warnings`, `environment`) kept as
`None`. A fresh GPU reading or an empty warning list would silently misattribute a
number to a process that never wrote one. `--dry-run` verifies and prints the plan
without writing; a second real run is an idempotent no-op.

```powershell
.venv\Scripts\python.exe scripts\finalize_lora_run.py `
    --out-dir artifacts\lora-wide-seq4096 `
    --train-config configs\train\qlora_qwen3_14b_seq4096.yaml `
    --train-file data\processed\sft_stage2_wide_seq4096\train.jsonl `
    --eval-file data\processed\sft_stage2_wide_seq4096\valid.jsonl `
    --log lora_train_wide_seq4096_resume.log `
    --expected-steps 457 --process-exit-code 1 `
    --resume-from artifacts\lora-wide-seq4096\checkpoint-250 --resume-at-step 250
```

Gates (each has a mutation test): the checkpoint must be complete with
`global_step == max_steps` and `epoch >= 1.0`; the last refreshed log bar must be
`457/457` with no `Traceback`; `adapter_config.json` must name the train-config's base
model; every inference file must be present and non-empty. `README.md` is deliberately
not promoted (it is the stale checkpoint card, not the final adapter's record).
A subsequent `eval lora --dry-run --adapter artifacts/lora-wide-seq4096/adapter`
completed with exit 0: `9140/9140` user and system turns rebuilt byte-identically,
corpus budget `5,982` agrees at `max_seq_length 4096`, `3521` scored rows / `202`
positives, and every figure matches the pre-training dry-run. This verifies the
promoted layout is scorable at the same inputs; it loads no model, so adapter output
quality remains unmeasured.

### Full 4-bit `--mode both` scoring (docs/09 section 27.9)

An 8-row smoke (`--limit 8 --no-thinking`, default 4-bit) ran before the full run.
It loads the promoted `adapter/` on the 4-bit NF4 base; the LoRA arm parses 8/8 and
the zero_shot arm 4/8 (every failure is 512-token JSON truncation, not malformed
model logic). Measured `4.34 s/row/arm` at `batch_size 4` / `max_new_tokens 512` =>
about 9 h for 3521 rows x 2 arms, not the ~4 days estimated from a bf16 / bs=2 /
768-token historical run. The full command omits `--limit` (otherwise the baseline
rows are skipped and `differences` is empty, so F1 cannot be answered) and passes
`--load-in-4bit` explicitly even though it is the config default. F1 lives inside
the artifact's `differences` as same-process paired deltas such as
`lora - structured_matched`; no cross-artifact comparison is needed to answer it.

**Result (2026-11-25 20:02, docs/09 section 27.10)**: the full run finished
(8h44m, `3521/3521`, exit 0) but answered F1 negatively. The LoRA arm emits a
constant `0.0` on all 3439 parseable rows (`distinct scores = 1`, confirmed in the
raw JSON -- not a parser default), so AUC 0.5000 / KS 0.0000 / tied. Paired deltas
against `structured_matched` and `text_only_zero_shot` both cross zero: **no
measurable positive increment**. The 660-line JSON-error dump at the tail of the
log is the zero_shot arm's 1091 parse-failure reasons (31%), all accounted for in
`caveats` and each difference's `note`; it is not a Traceback. The most likely
driver is the SFT target being 97.9% one class (`7153/7307` are `0.0/low`), but no
ablation was run, so this stays evidence rather than a proven cause. `eval lora`
refits on its own budget, so its `text_baseline` / `fused` rows must not be
compared with `eval run` output via `compare_eval_reports.py`.

## `audit_text_signal.py`: is another 10 GPU hours justified?

```bash
.venv/Scripts/python.exe scripts/audit_text_signal.py \
    --eval-json artifacts/lora-eval/full_wide_seq4096_4bit_both/lora_eval.json \
    --sft-dir data/processed/sft_stage2_wide_seq4096 \
    --out-dir artifacts/audit/text_signal
```

A read-only, CPU-only check run after the full 4-bit `--mode both` scoring answered F1
negatively (docs/09 section 27.10). It does not load weights, render prompts, fit a new
model, or read the 3.7 GB `text_context.jsonl`: the SFT files already carry the exact
user prompt and the builder's `meta` (`label_binary`, `n_filings`, `n_news`,
`truncated`), so the input audit needs no reconstruction.

Three measurements: constant-output attribution (verified against the model's own
`raw` JSON, not the parser), the SFT target / text-region distribution, and a
restatement of the already-fitted PR-AUC increments. It deliberately does **not**
refit a pure-text TF-IDF baseline: that would need rebuilt test prompts and would not
be comparable to the published `text_baseline` row. That gap is written into
`not_measured` rather than filled with a number.

Two different questions stay separate in the verdict: `same_target_retrain` is ruled
out, while `ablation_retrain` (rebalance + remove `<STRUCTURED_SIGNALS>`, ~10 GPU
hours) is `not_measured` -- it changes both the label and the input, so none of these
measurements are about it. Exit 0 means the audit completed, whatever the conclusion;
a negative verdict is a result, not a failure. Exit 2 means an input was unreadable.
See `artifacts/audit/text_signal/text_signal_audit.md` and docs/09 section 27.11.


## `audit_data_fundamentals.py` -- is the training data worth GPU time?

```bash
./.venv/Scripts/python.exe scripts/audit_data_fundamentals.py \
    --panel data/processed/wide_stage2_premarket/panel.parquet \
    --news data/raw/real/news.parquet \
    --prices data/raw/real/prices.parquet \
    --sft-dir data/processed/sft_stage2_wide_seq4096 \
    --eval-json artifacts/lora-eval/full_wide_seq4096_4bit_both/lora_eval.json \
    --out-dir artifacts/audit/data_fundamentals --strict
```

Read-only, CPU-only, no weights loaded. It answers four questions before a GPU run:
is the supervision target almost constant; are the declared signal columns actually
populated; does the news source reach the panel's tickers and dates; and do training
and scoring prompts carry the same information. Each check is `measured` or
`not_measured` and `ok` / `warn` / `block` / `not_measured` -- a missing input is
never turned into a pass or a failure. Exit 0 means the report was written; with
`--strict`, `BLOCK` is 1 and `NOT_MEASURED` is 2. The archived/v2 wide-pool corpus
scores `BLOCK` (4 hard defects / 5 warnings); the v3
pinned-contract corpus scores `BLOCK` (2 / 5), so a retrain on it is ruled out by
the data, not by the model. See `artifacts/audit/data_fundamentals/data_fundamentals.md`
and docs/09 section 27.12.


## `compare_sft_corpora.py`

Post-rebuild acceptance: hash first, then reconcile. It diffs two SFT corpus
directories on the measurements behind the constant-output result and records
per-file SHA-256 so the archive can be shown untouched.

```bash
./.venv/Scripts/python.exe scripts/compare_sft_corpora.py \
    --left data/processed/sft_stage2_wide_seq4096 \
    --right data/processed/sft_stage2_wide_seq4096_v2 \
    --out-dir artifacts/audit/corpus_rebuild
```

It never decides whether a rebuild was worth doing; that is the data gate's
job. Missing inputs stay `not measured`. See docs/09 section 27.13, where this
script proved the rebuild was byte-identical to the archive.

## `audit_prompt_blocks.py`

What does a training prompt actually contain? Counts which of the declared
`STRUCTURED_SIGNALS` columns are rendered and whether their values vary,
attributes empty signal blocks to budget truncation / no observation / unknown
(three-valued), and measures the NEWS and FILING blocks. Declaration comes from
`shingan.data.builder.PROMPT_SIGNAL_COLUMNS` so display and contract share one
source; `--declared-columns` overrides it. Read-only, CPU-only, no weights.

```bash
./.venv/Scripts/python.exe scripts/audit_prompt_blocks.py \
    --sft-dir data/processed/sft_stage2_wide_seq4096_v2 \
    --out-dir artifacts/audit/prompt_blocks
```

`prompt_has_discriminative_signals` is `None` when the evidence does not
support a negative finding; the script deliberately does not claim the text has
or lacks incremental signal. See docs/09 section 27.13.


## `data sft --pin-signals` and the v3 acceptance chain

The twelve declared `STRUCTURED_SIGNALS` columns used to be deletable under the
5,982-character budget: 47.83% of training prompts lost the whole block while
scoring declared all twelve. `--pin-signals` makes the block part of the prompt
contract and writes `prompt_contract` into `manifest.json`; `eval lora` reads
that same field via `CorpusScope`, so training and scoring rebuild prompts under
one contract. The default is `--no-pin-signals` (byte-identical to history).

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

`compare_sft_corpora.py` now also reports user-turn and variable-block lengths
(172 characters of fixed scaffolding are subtracted before comparing against the
budget), per-file SHA-256 and the recorded `prompt_contract`. A corpus with no
recorded contract stays `not measured`. See docs/09 sections 27.13 and 27.14.


## audit_filing_events.py

Coverage, univariate AUC and increment correlations for the filing_events
feature group (docs/13). Read-only, CPU-only, reads the processed panel.

```bash
./.venv/Scripts/python.exe scripts/audit_filing_events.py
```

The univariate table quotes train, valid and test side by side on purpose: a
column that separates in one block and not the others is a regime finding, not
a feature win, and printing only the strong block would hide exactly that.

## compute_news_sentiment.py

Fills the null sentiment column of the news table (FinBERT,
P(positive) - P(negative) in [-1, 1]) so sent_mean_30d and its siblings stop
being structurally empty. Smoke first, then full, then promote:

```powershell
.venv\Scripts\python.exe scripts\compute_news_sentiment.py --limit 200
.venv\Scripts\python.exe scripts\compute_news_sentiment.py
.venv\Scripts\python.exe scripts\compute_news_sentiment.py --promote
```

--promote swaps the scored table into news.parquet, keeps the original as
news_unscored.parquet, and refuses to run if that backup already exists.
The manifest written next to the output records the model and the score
distribution. A rebuild launched **before** the promote still reads the
unscored table - the cache is loaded when the process starts.
## audit_event_increment.py -- is a retrain worth it?

Built because docs/13 section 1.4 left the increment question explicitly
unmeasured. It reads the **written** panel (not an in-memory rebuild) and fits
three arms on the same train rows, scoring the same test rows: `core` (the old
structured set minus the three sentiment columns), `core_sent`, and
`core_sent_events`. Differences are paired block-bootstrapped; all-NaN columns
are recorded rather than silently dropped; a verdict keeps the third state
`None` when a difference could not be measured.

```powershell
./.venv/Scripts/python.exe scripts/audit_event_increment.py
./.venv/Scripts/python.exe scripts/audit_event_increment.py --model hist_gbdt --out-dir artifacts/audit/event_increment/hist_gbdt
./.venv/Scripts/python.exe scripts/audit_event_increment.py --model hist_gbdt --exclude-year 2020 --out-dir artifacts/audit/event_increment/hist_gbdt_no2020
```

The 2026-11-29 answer: sentiment, event and combined increments all cross zero
under all three configurations. 2020 alone holds 68.3% of test positives and
the full model's AUC in that year is inverted (0.29-0.37) while
`filing_gap_days` alone reaches 0.87 -- the test-block univariate strength was
one regime, not a transferable signal. Conclusion recorded in docs/13 section
5: no corpus v4 rebuild, no retrain, no prompt-contract expansion on this
evidence.

## audit_news_coverage.py -- how much news is actually in the snapshot?

Read-only. Streams the two local FNSPID CSVs (~29 GB, ~28.6M rows) once and
measures the *ceiling* of a universe/window expansion before any data is
written: raw hits by year, tickers with news, and the panel's 30-day news-flow
coverage before/after, by split and by observable positives. It also prints a
parser-control table (raw Date year prefixes, no parsing, no window) so a
different early-years date format cannot masquerade as "no news in 2008".

```powershell
.venv\Scripts\python.exe scripts/audit_news_coverage.py
.venv\Scripts\python.exe scripts/audit_news_coverage.py --limit-chunks 3
```

2026-11-29 finding: expanding to the wide universe (180 names) lifts panel
coverage 959 -> 6,959 rows and test positives 26/202 -> 159/202. But the local
snapshot starts in 2009 even at the raw-string level: 2008 has zero articles,
so the GFC positives that motivated the 2004 window cannot be covered by this
source. See docs/14.

## expand_news.py -- fill the news without losing existing scores

Re-ingests the local FNSPID snapshot with the wide overlay into a *staged*
table, reuses the 168,541 existing FinBERT scores verbatim by
(ticker, published, title, source), and scores only the new rows. Nothing
touches the live news.parquet until an explicit --promote, which keeps a
distinctly named backup (news_pre_wide.parquet) because the earlier promote
already used news_unscored.parquet.

```powershell
.venv\Scripts\python.exe -u scripts/expand_news.py --skip-score
.venv\Scripts\python.exe -u scripts/expand_news.py --score-only
.venv\Scripts\python.exe -u scripts/expand_news.py --promote-only
```

Each stage is idempotent: an existing staging table is reused unless
--force-ingest is passed, and --promote-only resumes a promotion without
re-scoring. Smoke runs (--limit-chunks) can never promote. Manifests next to
each parquet record rows, tickers, date range, the sentiment join counts and
the score distribution. Long stages are safe to run in your own PowerShell --
WorkBuddy logout kills background shells.

## verify_news_rebuild.py -- what actually landed in the panel?

Reads the **written** panel plus a pre-change archive (no second in-memory
rebuild). Reports whether the row set / splits / positive counts survived (they
must: a news change may only change values), the *measured* sentiment coverage
(`sent_mean_30d.notna()` by split and among positives), and any disagreement
between `n_news_30d > 0` and a non-null score. The raw-article ceiling from
`audit_news_coverage.py` is deliberately not the authoritative number here.

```powershell
.venv\Scripts\python.exe scripts/verify_news_rebuild.py
```

The train/test coverage split in its output is the exposure check for the
paired-increment verdict: if train positives rarely have a score while test
positives usually do, a null increment is about exposure, not about the signal.

## serve_model_ui.py -- a predefined form for the trained adapter

Local test bench for inspecting input/output, not a risk product (docs/15). It
reproduces the frozen v3 chat contract verbatim (12 PROMPT_SIGNAL_COLUMNS,
SYSTEM_PROMPT, truncate_context with the 5,982-char budget, pin_signals=True),
scores the submitted prompt with the 4-bit Qwen3-14B LoRA adapter, and shows the
raw generation, its parse result, model identity and citation resolution. A
fixed banner states the project's negative verdict (LoRA test AUC 0.5209, below
every model-free baseline) so an output can never be mistaken for an assessment.

No new dependency: the machine has no GGUF and no web framework, so this uses
the existing transformers/peft/bitsandbytes stack and the standard-library
http.server. Loading 14B weights happens lazily on the first inference; the
zero_shot arm disables the adapter on the very same loaded weights.

```powershell
.venv\Scripts\python.exe -u scripts\serve_model_ui.py --port 7860
.venv\Scripts\python.exe -u scripts\serve_model_ui.py --smoke
.venv\Scripts\python.exe scripts\serve_model_ui.py --self-check
.venv\Scripts\python.exe scripts\serve_model_ui.py --render-only --input form.json --out prompt.txt
.venv\Scripts\python.exe scripts\serve_model_ui.py --dump-samples samples.json
```

Open http://127.0.0.1:7860/ . --self-check / --render-only / --dump-samples never
import torch, so the contract can be verified without a GPU. --smoke writes
artifacts/audit/model_ui_smoke.json (gitignored, so the numbers are recorded in
docs/15). Three one-click samples come from real panel rows; the 2008 positive
has zero news items because the local snapshot starts in 2009 (docs/14), and the
form shows that empty NEWS block rather than inventing an article.

Long first loads are safest in your own PowerShell -- WorkBuddy logout kills
background shells. Single generation takes roughly 50-70 s; the two-arm
comparison roughly 2 minutes.

## check_model_ui_js.py -- execute the page's browser JS without a browser

The pytest suite covers the HTTP handler and the prompt contract, but it does
not run the `<script>` inside `model_ui.html`. A key mismatch there once shipped
as `TypeError: Cannot read properties of undefined (reading 'value')` on the
first click: `docBlock()` filed a NEWS textarea under `inputs.text` while
`collectDocs()` read `g('body')`. This checker runs the page script under node
with a minimal DOM stub, builds both a filing and a news block, calls
`readForm()`, and asserts the collected payload (text / body / signals / as_of).
It then mutates the fixed key back to the broken one and **requires the check to
fail**, so the guard cannot silently pass. Node is the only extra requirement;
no new Python dependency.

```powershell
.venv\Scripts\python.exe scripts\check_model_ui_js.py
.venv\Scripts\python.exe scripts\check_model_ui_js.py --html scripts\model_ui.html
```

`tests/test_serve_model_ui.py::test_frontend_read_form_collects_news_body` calls
the same CLI (skipped when node is not on PATH). Output is one JSON object;
exit 0 = pass, 1 = failed.

## audit_sma_crossover.py -- read-only daily SMA20/50 baseline audit

Diagnoses whether a *daily* 20/50 golden cross has any after-cost timing edge
before a secondary model is considered. Uses the local daily panel, triple-barrier
outcomes, a random-timing paired control and a year-block bootstrap; a positive
raw mean is treated as market drift, not skill. The verdict is three-valued
(NOT_MEASURED / NO_GO / GO_CANDIDATE) with a single-year concentration gate.
Measured 2026-11-30: 9,375 crosses, paired excess +0.35% with 95% CI
[-1.12%, +2.15%] crossing zero, 8/8 parameter sweeps NO_GO.
**Superseded for the actual strategy**: the user's SMA is weekly, not daily.
This script stays as a reproducible probe, not a strategy deliverable.

```powershell
.venv\Scripts\python.exe scripts\audit_sma_crossover.py --self-check
.venv\Scripts\python.exe scripts\audit_sma_crossover.py
```

## probe_weekly_event_alignment.py -- weekly SMA20/50 x event-signal feasibility

Read-only coverage probe for the clarified objective: a financial-event signal
layer supporting a **weekly** 20/50 crossover. Aggregates daily bars to W-FRI
weekly bars, detects golden/death crosses, then joins strictly backward-looking
news sentiment (recomputed at the cross date) and filing-event state (as-of
join with explicit staleness). Reports how many crosses can carry an event
signal at all, and where coverage breaks down. No returns, no labels, no
forward columns, and no verdict on edge. `--self-check` includes a look-ahead
mutation: shifting the cutoff forward must change the answer.

```powershell
.venv\Scripts\python.exe scripts\probe_weekly_event_alignment.py --self-check
.venv\Scripts\python.exe scripts\probe_weekly_event_alignment.py
.venv\Scripts\python.exe scripts\probe_weekly_event_alignment.py --news-window 90 --out-dir artifacts\audit\weekly_event_probe_w90
```

Measured 2026-11-30: 3,436 weekly crosses (1,723 golden / 1,713 death);
recomputed news coverage 55.8% (30 d) / 58.0% (90 d); filing-state staleness
median 44 d, p90 85 d; news coverage 0.0% for 2004-2008, ~72% for 2009-2023,
3.4% for 2024 (the local news snapshot ends 2024-01-09). Reusing the panel's
`sent_mean_30d` column would anchor the window to the quarterly filing date
instead of the cross date -- a semantic mismatch, not just a 2 pp coverage gap.

## audit_weekly_short_entry.py -- weekly short entry vs full death cross

Falsifiable event study for the clarified objective: a **weekly** SMA20/50 short
strategy on the larger equity pool (180 tradable tickers), max 20-week hold,
short allowed. It separates two questions that look like one:

* Q1: does price crossing below SMA20 front-run a full death cross (SMA20 below
  SMA50) within the hold window? The control is a random week on the same ticker
  in the same year, because death crosses cluster in bear regimes.
* Q2: does shorting at that early entry beat shorting at the paired random time,
  with the same horizon, cost and triple barrier?

Entry is the open of the next weekly bar (no same-bar fill); barrier width is
weekly volatility x sqrt(hold). Both a barrier and a pure fixed-hold return are
computed. The event layer joins filing-event state as-of the cross week's last
trading day (with explicit staleness) and recomputes news sentiment at the cross
date. A path diagnostic and a `^GSPC < MA200` regime split explain why Q1 and
Q2 can disagree. `--self-check` has 7 assertion groups incl. sign, PIT, path
and regime mutations.

Measured 2026-11-30 (main run): 10,610 early entries, 1,712 full crosses;
P(full|early)=28.8% vs P(full|random)=22.0%, lift +0.0682 CI [+0.0524, +0.0830];
paired excess -0.00839 CI [-0.01669, +0.00083] -> NO_GO; fixed hold -0.01878
CI [-0.02989, -0.00666]. **9/9 parameter runs NO_GO**; filing layer 9/9 crossing
zero; bear-regime subset also NO_GO. No retrain, no SFT rebuild, no contract
change.

```powershell
.venv\Scripts\python.exe scripts\audit_weekly_short_entry.py --self-check
.venv\Scripts\python.exe scripts\audit_weekly_short_entry.py
.venv\Scripts\python.exe scripts\audit_weekly_short_entry.py --hold 10 --out-dir artifacts\audit\weekly_short_entry_sweep\hold10
```

## summarise_weekly_sweep.py -- consolidate all parameter runs

Reads `report.json` from the main run and every sweep subdirectory, and renders
`sensitivity.md` with Q1 lift, Q2 paired excess, verdict and event-layer CIs
side by side. Run it after any sweep so no conclusion rests on one parameter set.

```powershell
.venv\Scripts\python.exe scripts\summarise_weekly_sweep.py
```