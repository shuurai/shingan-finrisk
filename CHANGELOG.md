# Changelog

All notable changes to this project are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this
project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

While the version is `0.x`, the public Python API may change between minor releases.
The dataset schema and the label definitions are versioned separately via the
`data_version` field written into every processed dataset.

## [Unreleased]

### Added
- Two read-only feasibility probes for the clarified **weekly** SMA20/50 plus
  financial-event-signal objective (not a new strategy and not a retrain):
  `scripts/audit_sma_crossover.py` (daily baseline, superseded by the weekly
  clarification) and `scripts/probe_weekly_event_alignment.py` (W-FRI weekly
  crosses vs point-in-time news / filing-event coverage). The latter measures
  3,436 weekly crosses, 55.8% recomputed news coverage, 44 d median filing
  staleness, and structural gaps (2004-2008 at 0%, 2024 at 3.4%). Both carry
  `--self-check` with look-ahead / mutation assertions. No SFT rebuild, no
  adapter retrain, no change to the 12-column prompt contract, no network.
- Weekly short-entry event study on the larger pool (180 tradable tickers,
  W-FRI SMA20/50 **weeks**, max 20-week hold, short allowed):
  `scripts/audit_weekly_short_entry.py` and `scripts/summarise_weekly_sweep.py`.
  Measured 10,610 early entries (price crossing below SMA20) and 1,712 full
  death crosses. Q1 front-running lift **+0.0682** (95% CI [+0.0524, +0.0830])
  over a same-year same-ticker random control, robust in 8/9 parameter runs and
  absent only at a 10-week horizon (a slow death cross needs time to form).
  Q2 tradeable edge: paired excess **-0.00839** (CI [-0.01669, +0.00083]) ->
  **NO_GO in 9/9 runs**; the fixed-hold run is significantly negative at
  -0.01878 (CI [-0.02989, -0.00666]). The path diagnostic shows the
  early-vs-random gap widening monotonically to -2.00% at week 20 with no
  recovery; a bear-market (`^GSPC` < MA200) subset is also NO_GO (-0.00488,
  CI [-0.03491, +0.02149]). Financial-event layer: filing negative-state
  increment crosses zero in 9/9 runs, news sentiment in 8/9. An apparent
  "significant" news 2009-2023 result flips to crossing zero under three
  parameter changes and contradicts the all-years row, so it is recorded as an
  interval-selection artefact, not a finding. Conclusion: the early entry does
  predict the death cross but is not a valid short entry; a filter cannot
  manufacture edge the primary does not have. `--self-check` has 7 assertion
  groups with sign, PIT, path and regime mutations. No retrain, no SFT rebuild,
  no 12-column contract change, no network.

### Closed
- Weekly short-entry decision is finalised in `docs/17-weekly-short-closure.md`
  (2026-12-01): Q1 front-running lift is real (+0.0682, CI [+0.0524, +0.0830]),
  but the tradeable Q2 is NO_GO in 9/9 runs and both filing/news event layers
  produce zero paired increment. Read-only closure, no retrain, no contract change,
  no network; entry docs and the project memory were synchronised. Stop investing
  in this direction; any new universe / target / primary signal needs explicit approval.

### Fixed
- Entry-document status sync to the 2026-11-29 text-arm closure. `README.md`,
  `docs/index.md`, `docs/04-training.md` and `docs/05-evaluation.md` still said
  the text arm's contribution was "unknown", the adapter "never scored on real
  text", the test block had "only 5 positives", and `docs/10` was "pending" —
  all contradicted by the closure. Replaced those verdicts with the measured
  conclusion (F1/F3 falsified on the 202-positive wide pool, LLM worse than
  TF-IDF, fused 0.5965 the strongest read), kept every historical number as an
  explicitly labelled historical record, and added closure pointers. No code
  or measured numbers changed; this fixes "the lower-fidelity copy is the
  defect" — a reader starting from README used to get the opposite of the
  closure verdict.
- Model test bench front-end JS: `docBlock()` stored a NEWS textarea under
  `inputs.text` while `collectDocs()` read `g('body')`, so clicking any button
  on the default sample (which contains one news item) threw `TypeError: Cannot
  read properties of undefined (reading 'value')`. Fixed by storing the textarea
  under the same `bodyKey` the collector reads. Added
  `scripts/check_model_ui_js.py` (node + a minimal DOM stub executes the page
  script, asserts `readForm()` collects filing text / news body / signals, and
  requires a mutated copy with the broken key to fail) plus one pytest calling
  that CLI. The Python suite never executed the browser JS, which is why the
  original 28 tests missed it.

### Added
- POC closure (docs/16): a single overview of the final verdict. Under the
  current `tail_risk` label and information sources the LLM text track has no
  measurable increment; the citable result is the structured/fused track
  (strongest panel read fused 0.5965), with LoRA at 0.5209 below every
  model-free baseline. Both information-source routes (filing events +
  FinBERT sentiment, then a 7x news-coverage expansion) returned paired
  increments crossing zero. Nothing is rebuilt, retrained, or added to the
  12-column prompt contract; the two remaining candidates (change the label,
  or fetch a genuinely 2004+ news source) are explicitly new projects that
  require separate approval. Entry documents synced: README badges/status,
  docs/index.md status table, docs/09 section 32.
- Local model test bench with a predefined form (docs/15, branch
  feat/event-signal-arm): scripts/serve_model_ui.py + scripts/model_ui.html +
  tests/test_serve_model_ui.py (28 tests). It serves a form reproducing the
  frozen v3 SFT chat contract verbatim (12 PROMPT_SIGNAL_COLUMNS, SYSTEM_PROMPT,
  truncate_context with the 5,982-character training budget, pin_signals=True),
  scores the submitted prompt with the trained 4-bit Qwen3-14B LoRA adapter, and
  shows the raw generation, its parse result, model identity (weights SHA-256,
  quantisation, tokenizer source, training corpus) and citation resolution side
  by side. --smoke loads the model once and scores both adapter and zero_shot
  arms in the same process (the latter via PeftModel.disable_adapter),
  --render-only / --self-check verify the contract without a GPU, --dump-samples
  rebuilds the three real panel samples. No new dependency: the machine has no
  GGUF and no web framework, so this uses the existing transformers/peft/
  bitsandbytes stack and the standard-library http.server; llama.cpp would
  require quantising a different set of weights first. The page carries a fixed
  banner stating the project negative verdict (LoRA test AUC 0.5209, below every
  model-free baseline) and never presents an output as a risk assessment. Real
  GPU smoke (2026-11-30, artifacts/audit/model_ui_smoke.json): adapter score 0.0
  vs zero_shot 0.75 on the same prompt, both parsed; the adapter single evidence
  citation was unresolved (fabricated accession), 5 zero-shot citations were
  structured non-document. One sample is not a performance result. The SFT
  corpus was not rebuilt, nothing was retrained, and PROMPT_SIGNAL_COLUMNS was
  not changed.
- Route 2 news expansion verdict (docs/14 sections 5-6, docs/09 section 30):
  the promoted 641,014-row table was rebuilt into the panel (1h04m; the wider
  news table makes the per-row window scan slower but row set and 370 positives
  are unchanged). Measured `sent_mean_30d` coverage is 6,957/14,669 rows
  (47.43%) and 195/370 positives, with `n_news_30d > 0` agreeing on every row;
  the read-only ceiling 6,959 differs by only the 2 midnight-cutoff rows. The
  gate's `news_coverage` moves 0.1096 -> 0.6114 (block -> ok); the other three
  BLOCK items are unchanged, two of them reading the old SFT corpus which this
  run deliberately did not rebuild. Paired increments remain **all crossing
  zero** under logistic, hist_gbdt and hist_gbdt-without-2020 (sentiment
  +0.0010 / +0.0178 / +0.0071 AUC), so a 7x density increase did not produce
  measurable lift. Train positives see sentiment only 24/154 (15.6%) vs test
  159/202 (78.7%) -- a null verdict here is about exposure, not proof that
  sentiment carries no information. Decision: no corpus v4 rebuild, no
  retrain, no PROMPT_SIGNAL_COLUMNS expansion; the data fix and all scripts
  are kept. The 2004 window remains impossible with this snapshot (2008 has
  zero articles). Full suite 711 passed / 1 skipped.
- Route 2 news expansion, part 1 (branch `feat/event-signal-arm`, docs/14):
  `scripts/audit_news_coverage.py` (+8 tests) streams the local ~29 GB FNSPID
  snapshot read-only and measures the coverage ceiling before touching data --
  expanding to the wide universe (180 names) lifts 30-day news-flow coverage
  from 959 to 6,959 panel rows and test positives from 26/202 to 159/202. A
  parser-control table (raw `Date` year prefixes, no parsing/window) confirms
  the local snapshot starts in 2009: 2008 has zero articles, so the 2004 window
  the overlay requests cannot be satisfied by this source (docs/02's 1999-2023
  is the paper's description, not this snapshot). Coverage numbers are an upper
  bound: UTC-date granularity vs the builder's midnight `published <= as_of`,
  and syndicated copies are counted before de-duplication.
- `scripts/expand_news.py` (+10 tests): re-ingests the local snapshot with the
  wide overlay into a staged table, reuses the 168,541 existing FinBERT scores
  verbatim by (ticker, published, title, source), and scores only new rows.
  Measured: 996,589 raw hits -> 641,014 de-duplicated rows (355,575 syndicated
  copies dropped), 171 tickers, 2009-05-27..2024-01-09; 155,110 scores reused
  with exact float equality (max abs diff 0.0), 485,904 newly scored, all
  641,014 rows scored. Live `news.parquet` changes only on an explicit
  `--promote`, which keeps `news_pre_wide.parquet` as backup (the earlier
  promote already occupies `news_unscored.parquet`). Staging/idempotent stages
  are safe to run in a user PowerShell session.
- `scripts/verify_news_rebuild.py` (+6 tests): reads the written panel plus a
  pre-change archive and reports row-set/split/positive preservation, measured
  `sent_mean_30d` coverage by split and among positives, and any disagreement
  between `n_news_30d > 0` and a non-null score. The authoritative coverage is
  the rebuilt panel's columns, not the raw-article ceiling.
- `scripts/audit_event_increment.py` now records a by-split sentiment coverage
  table (+2 tests). A column can survive the all-NaN guard yet be almost absent
  from training positives; without this table a null increment would be
  misread as "the feature is useless" instead of "the train fold never saw it".
- `scripts/audit_event_increment.py` + `tests/test_audit_event_increment.py`
  (10 mutation tests): paired within-script audit of whether route-1
  information sources change a structured model's ranking. Three arms (core /
  +sentiment / +events) x two model families (logistic, hist_gbdt), paired
  block bootstrap, per-year regime table, permutation deltas, and a
  `--exclude-year` switch. Measured 2026-11-29: all increments cross zero,
  including with 2020 removed; 2020 holds 138/202 (68.3%) test positives and
  the full model is inverted there while `filing_gap_days` alone is 0.8695.
  Verdict recorded in docs/13 sections 4-5 and docs/09 section 29: no corpus
  v4 rebuild, no retrain, no `PROMPT_SIGNAL_COLUMNS` expansion on this
  evidence. Next candidates (both need explicit sign-off): dense news
  collection for 180 names from 2004, or a label/target change.
- Route 1 information sources, part 1 (branch `feat/event-signal-arm`, docs/13,
  docs/09 section 28): a new `filing_events` feature group (6 columns —
  material_weakness_flag/new, going_concern_delta, restatement_delta,
  litigious_density_chg, filing_gap_days) computed per `(ticker, filed)` and
  joined 1:1 onto the decision grid, so a row can only ever see its own filing
  and earlier ones. Enabling the group in `structured.feature_groups` changes
  the structured feature matrix; pre-change structured results are not
  comparable feature-for-feature.
- `scripts/compute_news_sentiment.py`: scores the news table with
  ProsusAI/finbert (`P(positive) - P(negative)` in [-1, 1], label order
  asserted at load) and fills the null `sentiment` column, un-blocking
  `sent_mean_30d` / `sent_std_30d` / `sent_neg_share_30d`. Promote keeps an
  unscored backup and a manifest. Coverage ceiling without news re-collection:
  ~959 panel rows (6.5%) have any 30-day news flow.
- `scripts/audit_filing_events.py` + `artifacts/audit/filing_events/`:
  coverage, univariate AUC by split and increment correlations. Headline
  finding recorded honestly: test-block AUC 0.74/0.73 (filing_gap_days /
  material_weakness_flag) but train-block 0.51-0.54 — a regime observation,
  not a validated feature win.
- docs/12-text-arm-closure.md: formal closure of the text arm on the real wide pool
  (179 companies, 202 test positives). F1 (text adds no increment) and F3 (LLM worse
  than TF-IDF) are measured; F2 (text shuffle) is explicitly not measured. The root
  cause chain closes: instruction contract, input consistency, class imbalance, then
  the panel's information ceiling. Text-arm GPU work is stopped; changing the
  information sources is a new project, not a continuation of this POC.
- Full retrain + rescore of the v3 pinned corpus (`docs/09` section 27.15):
  the adapter trained on `sft_stage2_wide_seq4096_v3` still emits a constant
  score (AUC 0.5000, KS 0.0, lift 1.0, 3437/3521 parsed, constant confirmed in
  the raw output), so the same-target retrain question left open in section
  27.11 is now measured negative. The input fix *did* change the base model:
  `text_only_zero_shot` moved from AUC 0.4108 with an inverted KS direction to
  AUC 0.5457 / PR-AUC 0.0588 (lift 1.134) with a positive direction. Remaining
  root cause is the 0.9789 target imbalance; the data gate still reports the
  same 2 hard defects. Artifacts: `artifacts/lora-wide-seq4096-v3/`,
  `artifacts/lora-eval/full_v3_pin_4bit_both/`,
  `artifacts/audit/text_signal/v3/`.
- Explicit prompt contract for the twelve `STRUCTURED_SIGNALS` columns:
  `data sft --pin-signals` records `prompt_contract` in `manifest.json`, and
  `eval lora` reads the same field through `CorpusScope.pin_signals_active` when
  rebuilding prompts. The default (`--no-pin-signals`) is byte-identical to the
  historical `truncate_context` behaviour, checked by a frozen-algorithm oracle
  on three budgets. Changes in `prompts.py`, `pipeline.py`, `cli.py` and
  `eval/lora.py`, with 18 mutation tests in `tests/test_prompt_contract.py`.
- `scripts/compare_sft_corpora.py`: prompt-length acceptance measures for the
  whole user turn and for the variable blocks after subtracting the fixed
  172-character scaffolding, so a pinned rebuild cannot silently exceed the
  5,982-character budget. 17 mutation tests.
- docs/09 §27.17：文本上界测量——11 个 TF-IDF 变体 test 全部贴 0.57（锚点精确复现 0.5670），无配置突破 0.58；文本对原始信号无配对增量（combined 0.5570 vs signals-only 0.5483，跨零）；valid 折 12 正样本使选型不可信（方法教训）。新增 scripts/measure_text_upper_bound.py（20 tests）、artifacts/audit/text_upper_bound/。
- docs/09 §27.16：平衡重训终局——类别失衡坐实为常数输出根因（1:1 过采样后 LoRA 由常数转二值弱正向，AUC 0.5209/lift 1.083），但不及全部无模型基线且显著差于 structured；新增 scripts/build_balanced_corpus.py（14 tests）、平衡语料 sft_stage2_wide_seq4096_v3_bal、artifacts/lora-wide-seq4096-v3-bal、artifacts/lora-eval/full_v3_bal_4bit_both、artifacts/audit/text_signal/v3_bal。
- docs/09 section 27.14: rebuild the wide corpus into the new
  `sft_stage2_wide_seq4096_v3/` directory under the pinned contract. Empty
  signal blocks 0.4783 -> 0.0000, positive empty signals 0.5974 -> 0.0000,
  positive median signal lines 0 -> 5; the 7307/154 split, 0.9990 empty NEWS
  share, 0.7857 positive-year concentration and the 5982 budget are unchanged.
  The data gate still returns `BLOCK` (2 hard defects / 5 warnings, down from
  4 / 5) because label imbalance and the all-null sentiment column remain.
  v3 has no trained adapter; scoring it requires a retrain and is not comparable
  with historical artifacts. See `artifacts/audit/corpus_rebuild_v3/`,
  `prompt_blocks_v3/` and `data_fundamentals_v3/`.
- `scripts/audit_prompt_blocks.py` + `tests/test_audit_prompt_blocks.py`
  (10 mutation tests): a read-only, CPU-only audit of what a training prompt actually
  renders. It separates empty signal blocks caused by budget truncation from those
  with no panel observation (three-valued), reports per-column presence/variance,
  and refuses to collapse an unmeasured prompt contract into a verdict.
- `scripts/compare_sft_corpora.py` + `tests/test_compare_sft_corpora.py`
  (10 mutation tests): post-rebuild corpus acceptance with per-file SHA-256 and
  eight supervision/input measurements. Fixed two defects found while running it:
  direct execution no longer fails on a package-style import, and `train_config`
  is read from the manifest's top level instead of being displayed as
  `not measured`.
- docs/09 section 27.13: accept the rebuilt wide corpus and **retract route A**.
  `data sft` recomputes the panel in memory (`build_panel(write=False)`), and the
  market-context columns it fixes are not in `PROMPT_SIGNAL_COLUMNS`; the rebuilt
  `train.jsonl` / `valid.jsonl` are byte-identical to the archive (same SHA-256),
  all eight measurements are unchanged, and the data gate still returns `BLOCK`.
  New evidence: 3495/3495 empty signal blocks are caused by `truncated=True`
  (the 5,982-character budget deletes signal lines after a median 5,342-character
  filing), 11/12 declared columns do appear with varying values, `sent_mean_30d`
  never appears (news sentiment is entirely null), and only 7/7307 NEWS blocks
  are non-empty. A retrain is ruled out by the training input/target, not by the
  model (docs/09 section 27.13).
- `scripts/audit_data_fundamentals.py` + `tests/test_audit_data_fundamentals.py`
  (15 mutation tests): a zero-GPU, read-only pre-training data fundamentals gate. It
  measures the supervision target, per-column signal and market coverage, news
  reachability by ticker and date, and the train-vs-scoring prompt mismatch, and
  returns `BLOCK` / `WARN` / `NOT_MEASURED` / `OK` without collapsing missing inputs
  into a pass. The current wide-pool corpus scores `BLOCK` (4 hard defects): 97.89%
  one-class target, 59.74% of positives with an empty signal block, a declared signal
  column with zero observations, and 47.83% of training prompts empty while scoring
  declares all 12 columns. Crucially the raw data is present -- 168,541 news rows and
  2004-2024 `^GSPC`/`^VIX` prices -- but the news covers only 34 tickers from
  2009-07 and the scoring panel predates the market-context fix. This explains the
  constant `0.0` LoRA output as a data/build defect rather than model capability
  (docs/09 section 27.12). `--strict` exits 1 on BLOCK, 2 on NOT_MEASURED.

- `scripts/audit_text_signal.py` + `tests/test_audit_text_signal.py` (22 tests,
  incl. a mutation test for every gate): a zero-GPU, read-only attribution audit run
  after the full 4-bit `--mode both` scoring answered F1 negatively. It re-derives the
  constant `0.0` from the model's own `raw` JSON (3439/3439 match, so not a parser
  default), measures the SFT target from `meta` / assistant turns (97.9% one class;
  NEWS empty on 99.9% of 7307 rows; 98% of prompts truncated at the 5,982 budget;
  text present, not absent), and restates the published PR-AUC increments
  (`text_baseline - structured_matched` -0.0171 despite AUC +0.0262;
  `fused - structured` +0.0009). The verdict deliberately keeps **two** questions
  separate: `same_target_retrain` is ruled out, while `ablation_retrain` (rebalance +
  drop the signal block, ~10 GPU hours) is `not_measured` because it changes both the
  label and the input. Refitting a pure-text TF-IDF baseline is reported as not
  measured rather than smuggled in as a third, non-comparable measurement. `None`
  stays a real three-valued state and is never collapsed to False (docs/09 section
  27.11).
- Full 4-bit `eval lora --mode both` scoring launched after an 8-row smoke measured
  real throughput (`4.34 s/row/arm` at `batch_size 4`, `max_new_tokens 512`,
  `--no-thinking`), replacing a ~4-day estimate that came from extrapolating a
  bf16 / bs=2 / 768-token historical run. The smoke also established what the §27.8
  dry-run could not (`no model loaded`): the promoted `adapter/` loads on the 4-bit
  NF4 base and the LoRA arm parses 8/8 (zero_shot arm 4/8, every failure a 512-token
  JSON truncation). The full run omits `--limit` so baselines are fitted and
  `differences` carry the F1 answer; `--load-in-4bit` is passed explicitly even though
  it is the config default, so the recorded precision is unambiguous (docs/09 §27.9).
- Full 4-bit `--mode both` scoring completed (8h44m, `3521/3521`, exit 0) and
  answered F1 negatively. The process did not break: the LoRA arm emits a
  constant `0.0` on all 3439 parseable rows (`distinct scores = 1`, verified in the
  raw model output, not a parser default), giving AUC 0.5000 / KS 0.0000 / tied --
  the same 'learned the format, not the ranking' degeneracy as the earlier 64/64 run.
  Paired deltas `lora - structured_matched` (pr_auc -0.0292, auc -0.0407) and
  `lora - zero_shot` (+0.0067, +0.0899) both cross zero: no measurable positive
  increment, not 'unmeasured'. Evidence points at the SFT target being 97.9% one
  class (7153 of 7307 rows are `0.0/low`); no ablation was run, so this is not a
  final causal claim. The 660-line JSON-error dump at the end of the log is the
  zero_shot arm's 1091 parse-failure reasons (31%), all recorded in caveats/notes --
  not a crash. Cross-artifact comparison with `eval run` remains invalid (docs/09
  §27.10).
- `scripts/finalize_lora_run.py` + 27 tests (incl. mutation tests): promote a finished checkpoint into the `adapter/` + `run.json` layout when the trainer reached 100% but died before `save_model()` wrote them. Copy-only (no delete, move, or overwrite of a differing file), SHA-256 verifies every copied file, and refuses an intermediate checkpoint, a crashed log, a mismatched base model or an empty `log_history`. The reconstructed `run.json` carries a `finalization` block naming which fields were measured/derived and which were **not measured** (`warnings`, `environment` stay `None` rather than an empty list or a fresh GPU reading). Used on 2026-11-25 after the host's bulk-delete guard interrupted the trainer's checkpoint rotation at 457/457 (docs/09 section 27.8). A post-finalize `eval lora --dry-run` then ran to completion (exit 0): the rebuilt prompts are 9140/9140 byte-identical on both user and system turns, the corpus budget agrees at 5,982/4096, and every number matches the pre-training dry-run — promoting the checkpoint did not change the scoring inputs. The dry-run loads no model, so it does not establish that the adapter produces parseable output.
- `scripts/train_progress.py` + 10 tests (incl. mutation tests): a CLI status check for a
  long LoRA run. Per-step wall clock comes from tqdm elapsed deltas, not the smoothed
  `s/it` the bar prints; loss-row steps are inferred from `epoch * total_steps` and marked
  as inferred; checkpoints are read from `trainer_state.json`. Prints one of
  `COMPLETE` / `HEALTHY` / `DEGRADED (paging-like stalls)` / `STALLED`. Used on 2026-11-24
  to catch that the 4096-budget wide-pool retrain is alive but ~3.3x slower than its
  start-up baseline (docs/09 section 27.6).
- `configs/train/qlora_qwen3_14b_seq4096.yaml`: a 4096 / 5,982-character-budget training
  overlay for the wide pool, derived from the shipped 8192 overlay without editing it (the
  13,764-budget corpus's manifest names that file, so changing it would falsify a record).
  Train and score must both use this file: `eval lora`'s `CorpusScope` compares its implied
  budget with the SFT manifest and refuses on disagreement.
- `scripts/preflight_wide_seq4096.py` + 8 tests (5 mutation tests): verifies the archived
  corpus's SHA-256, the corpus/overlay budget agreement, the 457-step / 9-checkpoint run
  shape and `assert_run_is_resumable`, and `SFTConfig` argument compatibility -- all on CPU
  before any weights are loaded.
- `--resume-from-checkpoint` on `shingan train lora`, plus a pre-weight
  `assert_checkpoint_is_complete()` gate. On 2026-11-24 the 4096 wide-pool run was stopped
  at 300/457 while writing `checkpoint-300`; that directory held only `README.md`. A
  "newest checkpoint" resume would have picked it and failed after loading 28 GB of
  weights. The gate names every missing file, `train_progress.py` labels each checkpoint
  OK/INCOMPLETE and prints `resume from` (complete ones only), and `run.json` records the
  resume point. 26 new tests (incl. per-file mutation tests), 503 passed total
  (docs/09 section 27.7).


### Fixed
- `train_progress.py` no longer mistakes "Loading weights" (443 shards, printed 124
  times) for the training bar on a resumed run, and accepts tqdm's `it/s` rate while
  batches are skipped. Two wrong readings were caught and pinned by mutation tests:
  "2/443, 1.0 s/step, HEALTHY" and "443/443 COMPLETE". The checker now keeps the
  last-refreshed bar, honours `--expected-steps 457`, prints a `bars seen` caveat for
  mixed totals and marks resumed runs (whose elapsed clock restarts). 16 tests pass.
- Retracted the 2026-10-14 "driver/machine changed" hypothesis about the 6.5-day QLoRA
  run (docs/09 section 25.5). The machine, driver and training stack never changed: a
  2026-11-24 control probe on the 5,982-character-budget corpus finished 6/6 steps at
  30-41 s/step, 25,748 MiB, 511 W. The variable was our own corpus rebuild in `0791f38`
  + `a55ad25`, which doubled the character budget (5,982 -> 13,764) and pushed real
  sequence lengths from p50 1,417 to p50 3,184 tokens past the 32 GiB VRAM wall; WDDM
  paging then produced 100% util at ~140 W and 30-80x slower steps.
- The 4,096 / 6,144 / 8,192 "window scan" was not an experiment: all three probes used
  the same already-built corpus and only moved a truncation ceiling that clipped 1, 0
  and 0 of 32 rows respectively (0.84% spread). "Three slow results" was an experiment
  design artifact, not evidence about the window or the machine.
- `probe_train_throughput.py` no longer scales its baseline by the configured
  `max_seq_length` (a ceiling, not the input length). It now takes a measured
  `--effective-tokens`, returns a three-valued verdict when that measurement is absent,
  and prints the corpus's build-time budget next to the ceiling.

### Added
- Route 2 news expansion verdict (docs/14 sections 5-6, docs/09 section 30):
  the promoted 641,014-row table was rebuilt into the panel (1h04m; the wider
  news table makes the per-row window scan slower but row set and 370 positives
  are unchanged). Measured `sent_mean_30d` coverage is 6,957/14,669 rows
  (47.43%) and 195/370 positives, with `n_news_30d > 0` agreeing on every row;
  the read-only ceiling 6,959 differs by only the 2 midnight-cutoff rows. The
  gate's `news_coverage` moves 0.1096 -> 0.6114 (block -> ok); the other three
  BLOCK items are unchanged, two of them reading the old SFT corpus which this
  run deliberately did not rebuild. Paired increments remain **all crossing
  zero** under logistic, hist_gbdt and hist_gbdt-without-2020 (sentiment
  +0.0010 / +0.0178 / +0.0071 AUC), so a 7x density increase did not produce
  measurable lift. Train positives see sentiment only 24/154 (15.6%) vs test
  159/202 (78.7%) -- a null verdict here is about exposure, not proof that
  sentiment carries no information. Decision: no corpus v4 rebuild, no
  retrain, no PROMPT_SIGNAL_COLUMNS expansion; the data fix and all scripts
  are kept. The 2004 window remains impossible with this snapshot (2008 has
  zero articles). Full suite 711 passed / 1 skipped.
- Route 2 news expansion, part 1 (branch `feat/event-signal-arm`, docs/14):
  `scripts/audit_news_coverage.py` (+8 tests) streams the local ~29 GB FNSPID
  snapshot read-only and measures the coverage ceiling before touching data --
  expanding to the wide universe (180 names) lifts 30-day news-flow coverage
  from 959 to 6,959 panel rows and test positives from 26/202 to 159/202. A
  parser-control table (raw `Date` year prefixes, no parsing/window) confirms
  the local snapshot starts in 2009: 2008 has zero articles, so the 2004 window
  the overlay requests cannot be satisfied by this source (docs/02's 1999-2023
  is the paper's description, not this snapshot). Coverage numbers are an upper
  bound: UTC-date granularity vs the builder's midnight `published <= as_of`,
  and syndicated copies are counted before de-duplication.
- `scripts/expand_news.py` (+10 tests): re-ingests the local snapshot with the
  wide overlay into a staged table, reuses the 168,541 existing FinBERT scores
  verbatim by (ticker, published, title, source), and scores only new rows.
  Measured: 996,589 raw hits -> 641,014 de-duplicated rows (355,575 syndicated
  copies dropped), 171 tickers, 2009-05-27..2024-01-09; 155,110 scores reused
  with exact float equality (max abs diff 0.0), 485,904 newly scored, all
  641,014 rows scored. Live `news.parquet` changes only on an explicit
  `--promote`, which keeps `news_pre_wide.parquet` as backup (the earlier
  promote already occupies `news_unscored.parquet`). Staging/idempotent stages
  are safe to run in a user PowerShell session.
- `scripts/verify_news_rebuild.py` (+6 tests): reads the written panel plus a
  pre-change archive and reports row-set/split/positive preservation, measured
  `sent_mean_30d` coverage by split and among positives, and any disagreement
  between `n_news_30d > 0` and a non-null score. The authoritative coverage is
  the rebuilt panel's columns, not the raw-article ceiling.
- `scripts/audit_event_increment.py` now records a by-split sentiment coverage
  table (+2 tests). A column can survive the all-NaN guard yet be almost absent
  from training positives; without this table a null increment would be
  misread as "the feature is useless" instead of "the train fold never saw it".
- `scripts/audit_event_increment.py` + `tests/test_audit_event_increment.py`
  (10 mutation tests): paired within-script audit of whether route-1
  information sources change a structured model's ranking. Three arms (core /
  +sentiment / +events) x two model families (logistic, hist_gbdt), paired
  block bootstrap, per-year regime table, permutation deltas, and a
  `--exclude-year` switch. Measured 2026-11-29: all increments cross zero,
  including with 2020 removed; 2020 holds 138/202 (68.3%) test positives and
  the full model is inverted there while `filing_gap_days` alone is 0.8695.
  Verdict recorded in docs/13 sections 4-5 and docs/09 section 29: no corpus
  v4 rebuild, no retrain, no `PROMPT_SIGNAL_COLUMNS` expansion on this
  evidence. Next candidates (both need explicit sign-off): dense news
  collection for 180 names from 2004, or a label/target change.
- Route 1 information sources, part 1 (branch `feat/event-signal-arm`, docs/13,
  docs/09 section 28): a new `filing_events` feature group (6 columns —
  material_weakness_flag/new, going_concern_delta, restatement_delta,
  litigious_density_chg, filing_gap_days) computed per `(ticker, filed)` and
  joined 1:1 onto the decision grid, so a row can only ever see its own filing
  and earlier ones. Enabling the group in `structured.feature_groups` changes
  the structured feature matrix; pre-change structured results are not
  comparable feature-for-feature.
- `scripts/compute_news_sentiment.py`: scores the news table with
  ProsusAI/finbert (`P(positive) - P(negative)` in [-1, 1], label order
  asserted at load) and fills the null `sentiment` column, un-blocking
  `sent_mean_30d` / `sent_std_30d` / `sent_neg_share_30d`. Promote keeps an
  unscored backup and a manifest. Coverage ceiling without news re-collection:
  ~959 panel rows (6.5%) have any 30-day news flow.
- `scripts/audit_filing_events.py` + `artifacts/audit/filing_events/`:
  coverage, univariate AUC by split and increment correlations. Headline
  finding recorded honestly: test-block AUC 0.74/0.73 (filing_gap_days /
  material_weakness_flag) but train-block 0.51-0.54 — a regime observation,
  not a validated feature win.
- `scripts/audit_window_sensitivity.py` + 10 tests: measures real token lengths under
  candidate windows, reports clipped rows and effective-token spread, and refuses to
  endorse a window scan that cannot vary the input (exit 1). Includes a mutation test
  proving the verdict flips when truncation is disabled.
- `tests/test_probe_train_throughput.py` + 9 tests for the corrected verdict.

### Added
- Route 2 news expansion verdict (docs/14 sections 5-6, docs/09 section 30):
  the promoted 641,014-row table was rebuilt into the panel (1h04m; the wider
  news table makes the per-row window scan slower but row set and 370 positives
  are unchanged). Measured `sent_mean_30d` coverage is 6,957/14,669 rows
  (47.43%) and 195/370 positives, with `n_news_30d > 0` agreeing on every row;
  the read-only ceiling 6,959 differs by only the 2 midnight-cutoff rows. The
  gate's `news_coverage` moves 0.1096 -> 0.6114 (block -> ok); the other three
  BLOCK items are unchanged, two of them reading the old SFT corpus which this
  run deliberately did not rebuild. Paired increments remain **all crossing
  zero** under logistic, hist_gbdt and hist_gbdt-without-2020 (sentiment
  +0.0010 / +0.0178 / +0.0071 AUC), so a 7x density increase did not produce
  measurable lift. Train positives see sentiment only 24/154 (15.6%) vs test
  159/202 (78.7%) -- a null verdict here is about exposure, not proof that
  sentiment carries no information. Decision: no corpus v4 rebuild, no
  retrain, no PROMPT_SIGNAL_COLUMNS expansion; the data fix and all scripts
  are kept. The 2004 window remains impossible with this snapshot (2008 has
  zero articles). Full suite 711 passed / 1 skipped.
- Route 2 news expansion, part 1 (branch `feat/event-signal-arm`, docs/14):
  `scripts/audit_news_coverage.py` (+8 tests) streams the local ~29 GB FNSPID
  snapshot read-only and measures the coverage ceiling before touching data --
  expanding to the wide universe (180 names) lifts 30-day news-flow coverage
  from 959 to 6,959 panel rows and test positives from 26/202 to 159/202. A
  parser-control table (raw `Date` year prefixes, no parsing/window) confirms
  the local snapshot starts in 2009: 2008 has zero articles, so the 2004 window
  the overlay requests cannot be satisfied by this source (docs/02's 1999-2023
  is the paper's description, not this snapshot). Coverage numbers are an upper
  bound: UTC-date granularity vs the builder's midnight `published <= as_of`,
  and syndicated copies are counted before de-duplication.
- `scripts/expand_news.py` (+10 tests): re-ingests the local snapshot with the
  wide overlay into a staged table, reuses the 168,541 existing FinBERT scores
  verbatim by (ticker, published, title, source), and scores only new rows.
  Measured: 996,589 raw hits -> 641,014 de-duplicated rows (355,575 syndicated
  copies dropped), 171 tickers, 2009-05-27..2024-01-09; 155,110 scores reused
  with exact float equality (max abs diff 0.0), 485,904 newly scored, all
  641,014 rows scored. Live `news.parquet` changes only on an explicit
  `--promote`, which keeps `news_pre_wide.parquet` as backup (the earlier
  promote already occupies `news_unscored.parquet`). Staging/idempotent stages
  are safe to run in a user PowerShell session.
- `scripts/verify_news_rebuild.py` (+6 tests): reads the written panel plus a
  pre-change archive and reports row-set/split/positive preservation, measured
  `sent_mean_30d` coverage by split and among positives, and any disagreement
  between `n_news_30d > 0` and a non-null score. The authoritative coverage is
  the rebuilt panel's columns, not the raw-article ceiling.
- `scripts/audit_event_increment.py` now records a by-split sentiment coverage
  table (+2 tests). A column can survive the all-NaN guard yet be almost absent
  from training positives; without this table a null increment would be
  misread as "the feature is useless" instead of "the train fold never saw it".
- `scripts/audit_event_increment.py` + `tests/test_audit_event_increment.py`
  (10 mutation tests): paired within-script audit of whether route-1
  information sources change a structured model's ranking. Three arms (core /
  +sentiment / +events) x two model families (logistic, hist_gbdt), paired
  block bootstrap, per-year regime table, permutation deltas, and a
  `--exclude-year` switch. Measured 2026-11-29: all increments cross zero,
  including with 2020 removed; 2020 holds 138/202 (68.3%) test positives and
  the full model is inverted there while `filing_gap_days` alone is 0.8695.
  Verdict recorded in docs/13 sections 4-5 and docs/09 section 29: no corpus
  v4 rebuild, no retrain, no `PROMPT_SIGNAL_COLUMNS` expansion on this
  evidence. Next candidates (both need explicit sign-off): dense news
  collection for 180 names from 2004, or a label/target change.
- Route 1 information sources, part 1 (branch `feat/event-signal-arm`, docs/13,
  docs/09 section 28): a new `filing_events` feature group (6 columns —
  material_weakness_flag/new, going_concern_delta, restatement_delta,
  litigious_density_chg, filing_gap_days) computed per `(ticker, filed)` and
  joined 1:1 onto the decision grid, so a row can only ever see its own filing
  and earlier ones. Enabling the group in `structured.feature_groups` changes
  the structured feature matrix; pre-change structured results are not
  comparable feature-for-feature.
- `scripts/compute_news_sentiment.py`: scores the news table with
  ProsusAI/finbert (`P(positive) - P(negative)` in [-1, 1], label order
  asserted at load) and fills the null `sentiment` column, un-blocking
  `sent_mean_30d` / `sent_std_30d` / `sent_neg_share_30d`. Promote keeps an
  unscored backup and a manifest. Coverage ceiling without news re-collection:
  ~959 panel rows (6.5%) have any 30-day news flow.
- `scripts/audit_filing_events.py` + `artifacts/audit/filing_events/`:
  coverage, univariate AUC by split and increment correlations. Headline
  finding recorded honestly: test-block AUC 0.74/0.73 (filing_gap_days /
  material_weakness_flag) but train-block 0.51-0.54 — a regime observation,
  not a validated feature win.
- `configs/data/stage2_wide.yaml` + `configs/universes/wide_stage2.txt`: the positives
  expansion. The shipped configuration trains on 4 usable positives and a 14B SFT run on
  that count produced a constant answer (docs/09 section 20), so the corpus is rebuilt
  with 180 names over 2004-2024 instead of 34 over 2010-2024 -- measured at 12,984
  observable filing-grid rows and 370 positives (train 9,463/168, test 3,521/202)
  versus 1,671/37 today. The label definition (-30%, 30 trading days) and split
  geometry A are deliberately unchanged, and the survivorship bias the wider universe
  cannot escape (yfinance serves listed names only, SEC's current ticker map drops
  delisted symbols, eleven union names therefore resolve to no CIK) is disclosed in
  docs/11 rather than papered over.
- `scripts/universe_options.py`: measures each "more positives" lever -- threshold, grid
  density, window, universe -- against the cached tables and validates itself against the
  shipped panel (1,776 rows / 39 positives, zero label disagreements). It fetches
  candidate prices into a scratch directory and, with `--filing-grid`, enumerates the
  union's real 10-K/10-Q dates from EDGAR metadata so the reported arithmetic is the
  arithmetic the panel would have, at one request per filer and no document downloads.
- `prompt_digest` / `run_fingerprint` in `shingan.eval.lora`: the eval checkpoint's
  fingerprint now covers a SHA-256 over the rendered prompts themselves, not only the
  row ids. Re-segmenting the corpus keeps every `TICKER-DATE` id while changing every
  prompt body, and the two runs' fingerprints collided -- had the earlier run been
  interrupted instead of completing, its checkpoint would have been served as scores
  for the new corpus. A payload without the digest is rejected.
- `scripts/fetch_sec_docs.py --resegment` re-runs the *current* segmenter over every
  cached document's full text before rebuilding `filings.parquet`. The cache stores the
  segmentation computed at fetch time, so a segmenter improvement never reached the
  parquet on its own -- 1,722 of 2,879 filing rows fell back to the unsplit `full`
  label, and because inline-XBRL filings (2020 onwards) begin with a hidden-facts tag
  block, 87.9% of evaluation-side filings carried that soup while the training side
  carried 4.7%. An adapter scored against such prompts quoted the soup and looped on
  it: 82% of its generations never produced a parseable JSON object. Re-segmentation
  cuts the soup rate to 1.0% and the `full` fallback to 2.3%; `--rebuild-only` is
  unchanged (it re-exports the stored segmentation and does not re-segment).
- `shingan eval lora --thinking/--no-thinking` forwards `enable_thinking` to the
  chat template (only when the template itself supports the variable). A bf16
  re-run of a corpus the 4-bit run parsed 64/64 produced 0/64 parseable rows:
  the base model's <think> block grew under the other substrate and the 512-token
  budget ended mid-JSON. Disabling thinking spends the budget on the answer and
  matches the SFT target shape; the choice is recorded in the artifact.
- SFT evidence targets now cite in the taught shape. The builder minted its own
  `source_ref` shapes (a bare outlet name for news, a section-less filing ref) while
  the system prompt teaches `news:source:date` and `10-K:date:section:accession` --
  so the training targets themselves taught a citation form the prompt forbids and
  the citation audit records as unresolved. `_sft_evidence` now uses the same
  `source_ref` property the prompt renderer prints, and a regression test pins
  target refs through the audit's own normalisation path.
### Fixed
- `scripts/fetch_real.py` could not have fetched a widened window: both filing fetches
  passed a fixed `limit_per_ticker` (80 for documents, 120 for dates) and
  `list_filings` returns the *newest* matches, so a 2004-2024 window would have
  silently dropped the oldest filings -- precisely the GFC-years documents an extended
  window is fetched for -- with no error anywhere. The limit is now derived from the
  configured window, and the helper docstrings say why it is a truncation hazard rather
  than a performance knob. The same file now resolves CIKs from SEC's own ticker map
  (10,431 symbols, cached) with the bundled 24-name candidate table kept as the
  fallback for when `www.sec.gov` refuses, which is what limits any universe wider than
  that table today.
- The prompt character budget translated max_seq_length with a prose density constant
  (3.6 chars/token); the real corpus measures 1.84-2.05, so "within budget" prompts
  were ~7,000 tokens against a 4,096 limit. The constant is now 1.9, measured; SFT
  corpora must be rebuilt at the next retrain.
- SFT quote verification used the news body as its only haystack while the quote can
  be sliced from `body or title`: a headline-only article (common in the FNSPID
  snapshot) failed its own verbatim check, which the builder escalates to a hard
  error -- the real corpus could not have been rebuilt at all. The haystack now is
  the same string the quote was sliced from.
- `eval lora` placed bf16 weights on the CPU unless `lora.device_map` was exactly
  "auto": "single" is training semantics (the Trainer moves the model itself),
  but inference passes device_map straight to `from_pretrained`, whose default
  is CPU. 4-bit runs never noticed because bitsandbytes forces CUDA. Eval now
  maps only an explicit "cpu" to CPU and records the weights' actual device in
  the artifact payload.
- `eval lora` per-batch progress lines reported ~0.0s: the timer started after
  `generate()` returned. It now brackets the generation call.
- `EvaluationReport.text_corpus` carries the raw text-source row counts (news rows,
  filing sections) into the report payload, and the section-9 note about what the
  TF-IDF baseline actually sees is now generated from them instead of asserting
  "no news source wired" -- a claim that became false the day the FNSPID snapshot
  was ingested.
- `scripts/ingest_fnspid.py` streams the FNSPID news snapshot (29 GB of CSV) into
  `data/raw/real/news.parquet`: chunked reads, universe/window filtering, the
  `NEWS_COLUMNS` contract, syndication de-duplication (71k dropped of 240k kept),
  and a per-drop audit log. `load_cached_tables` already reads that path, so
  `data build` picks news up with no further wiring.
- `shingan publish hf --data-file` uploads data files into the dataset
  repository alongside the card (repeatable). Every file is pre-flighted
  locally before anything reaches the network: a parquet whose row count
  contradicts the card's `n_rows` refuses the whole publish. The labelled
  panel is now published to `shuurai2000/shingan-finrisk-labels` and verified
  end to end with `load_dataset` (2,221 rows, tail_risk 39 positives in 1,778
  mask-true rows — matching the card).
- The dataset card's label inventory is now a rendered value
  (`{{label_columns}}`, derived from the panel's actual label columns) instead
  of a hardcoded "3 labels"; the fields table and the usage example name the
  real flat columns (`label_tail_risk`, `label_mask_tail_risk`) rather than a
  hierarchical naming the panel never used.
- `shingan eval lora` accepts `--load-in-4bit/--no-load-in-4bit`, overriding the
  config default. Unquantised bf16 loading decodes several times faster than
  bitsandbytes 4-bit on Blackwell (the 4-bit decode kernels are unoptimised
  there); the resolved value is recorded in the artifact's `quantization` field,
  and scoring an adapter arm on a different substrate from its training config
  prints a warning — the delta is then not a paired measurement.
- `scripts/placebo_corpus.py` writes a deterministic `manifest.json` (seed,
  source and output SHA-256s, per-split counts) into the placebo corpus
  directory, so a placebo training run's `run.json` embeds the same provenance
  chain as a real one. Rebuilding with the same seed is byte-identical; the
  already-produced placebo `run.json` keeps its "no manifest" note rather than
  being rewritten.
- Data provenance that travels with the artifacts: `sft/manifest.json` and the
  training `run.json` now carry a `data` block (source set, `is_synthetic`,
  panel shape, raw-table SHA-256s, and — for training — the hashes of the SFT
  files plus the embedded SFT manifest). The model card template no longer
  asserts a source list in prose; its provenance slots must be filled from the
  run's own record.
- A citation audit on every `eval lora` arm: each `source_ref` a parsed
  assessment emits is checked against the documents actually rendered into
  *that row's* prompt. It is a disclosure, not a gate — unresolved citations
  never drop rows — reported per arm in `lora_eval.json` and per row in every
  prediction record.

### Planned
- Split-geometry revision so 2020 sits inside the evaluation blocks, then
  positive-sample expansion — in that order: the bottleneck is supervision
  density plus split geometry, not data provenance.
- Model card publication, now that the provenance fields exist in the template.
- SEC enforcement-action and Item 4.02 restatement parsers to replace the
  proxy events currently used for `fraud_risk`.
- Point-in-time S&P 500 membership, which is a hard blocker for Stage 4.

## [0.2.0] - 2026-09-23

Second release. The pipeline has run once against real SEC and market data,
the LoRA track has an in-distribution scoring path with a paired zero-shot
control, and the instruction-contract gap that made the first zero-shot
attempt unmeasurable is fixed and pinned by tests. The real-data result rests
on 5 test positives: it is a measurement of the pipeline, not a performance
claim, and every table that carries it says so.

### Added
- Route 2 news expansion verdict (docs/14 sections 5-6, docs/09 section 30):
  the promoted 641,014-row table was rebuilt into the panel (1h04m; the wider
  news table makes the per-row window scan slower but row set and 370 positives
  are unchanged). Measured `sent_mean_30d` coverage is 6,957/14,669 rows
  (47.43%) and 195/370 positives, with `n_news_30d > 0` agreeing on every row;
  the read-only ceiling 6,959 differs by only the 2 midnight-cutoff rows. The
  gate's `news_coverage` moves 0.1096 -> 0.6114 (block -> ok); the other three
  BLOCK items are unchanged, two of them reading the old SFT corpus which this
  run deliberately did not rebuild. Paired increments remain **all crossing
  zero** under logistic, hist_gbdt and hist_gbdt-without-2020 (sentiment
  +0.0010 / +0.0178 / +0.0071 AUC), so a 7x density increase did not produce
  measurable lift. Train positives see sentiment only 24/154 (15.6%) vs test
  159/202 (78.7%) -- a null verdict here is about exposure, not proof that
  sentiment carries no information. Decision: no corpus v4 rebuild, no
  retrain, no PROMPT_SIGNAL_COLUMNS expansion; the data fix and all scripts
  are kept. The 2004 window remains impossible with this snapshot (2008 has
  zero articles). Full suite 711 passed / 1 skipped.
- Route 2 news expansion, part 1 (branch `feat/event-signal-arm`, docs/14):
  `scripts/audit_news_coverage.py` (+8 tests) streams the local ~29 GB FNSPID
  snapshot read-only and measures the coverage ceiling before touching data --
  expanding to the wide universe (180 names) lifts 30-day news-flow coverage
  from 959 to 6,959 panel rows and test positives from 26/202 to 159/202. A
  parser-control table (raw `Date` year prefixes, no parsing/window) confirms
  the local snapshot starts in 2009: 2008 has zero articles, so the 2004 window
  the overlay requests cannot be satisfied by this source (docs/02's 1999-2023
  is the paper's description, not this snapshot). Coverage numbers are an upper
  bound: UTC-date granularity vs the builder's midnight `published <= as_of`,
  and syndicated copies are counted before de-duplication.
- `scripts/expand_news.py` (+10 tests): re-ingests the local snapshot with the
  wide overlay into a staged table, reuses the 168,541 existing FinBERT scores
  verbatim by (ticker, published, title, source), and scores only new rows.
  Measured: 996,589 raw hits -> 641,014 de-duplicated rows (355,575 syndicated
  copies dropped), 171 tickers, 2009-05-27..2024-01-09; 155,110 scores reused
  with exact float equality (max abs diff 0.0), 485,904 newly scored, all
  641,014 rows scored. Live `news.parquet` changes only on an explicit
  `--promote`, which keeps `news_pre_wide.parquet` as backup (the earlier
  promote already occupies `news_unscored.parquet`). Staging/idempotent stages
  are safe to run in a user PowerShell session.
- `scripts/verify_news_rebuild.py` (+6 tests): reads the written panel plus a
  pre-change archive and reports row-set/split/positive preservation, measured
  `sent_mean_30d` coverage by split and among positives, and any disagreement
  between `n_news_30d > 0` and a non-null score. The authoritative coverage is
  the rebuilt panel's columns, not the raw-article ceiling.
- `scripts/audit_event_increment.py` now records a by-split sentiment coverage
  table (+2 tests). A column can survive the all-NaN guard yet be almost absent
  from training positives; without this table a null increment would be
  misread as "the feature is useless" instead of "the train fold never saw it".
- `scripts/audit_event_increment.py` + `tests/test_audit_event_increment.py`
  (10 mutation tests): paired within-script audit of whether route-1
  information sources change a structured model's ranking. Three arms (core /
  +sentiment / +events) x two model families (logistic, hist_gbdt), paired
  block bootstrap, per-year regime table, permutation deltas, and a
  `--exclude-year` switch. Measured 2026-11-29: all increments cross zero,
  including with 2020 removed; 2020 holds 138/202 (68.3%) test positives and
  the full model is inverted there while `filing_gap_days` alone is 0.8695.
  Verdict recorded in docs/13 sections 4-5 and docs/09 section 29: no corpus
  v4 rebuild, no retrain, no `PROMPT_SIGNAL_COLUMNS` expansion on this
  evidence. Next candidates (both need explicit sign-off): dense news
  collection for 180 names from 2004, or a label/target change.
- Route 1 information sources, part 1 (branch `feat/event-signal-arm`, docs/13,
  docs/09 section 28): a new `filing_events` feature group (6 columns —
  material_weakness_flag/new, going_concern_delta, restatement_delta,
  litigious_density_chg, filing_gap_days) computed per `(ticker, filed)` and
  joined 1:1 onto the decision grid, so a row can only ever see its own filing
  and earlier ones. Enabling the group in `structured.feature_groups` changes
  the structured feature matrix; pre-change structured results are not
  comparable feature-for-feature.
- `scripts/compute_news_sentiment.py`: scores the news table with
  ProsusAI/finbert (`P(positive) - P(negative)` in [-1, 1], label order
  asserted at load) and fills the null `sentiment` column, un-blocking
  `sent_mean_30d` / `sent_std_30d` / `sent_neg_share_30d`. Promote keeps an
  unscored backup and a manifest. Coverage ceiling without news re-collection:
  ~959 panel rows (6.5%) have any 30-day news flow.
- `scripts/audit_filing_events.py` + `artifacts/audit/filing_events/`:
  coverage, univariate AUC by split and increment correlations. Headline
  finding recorded honestly: test-block AUC 0.74/0.73 (filing_gap_days /
  material_weakness_flag) but train-block 0.51-0.54 — a regime observation,
  not a validated feature win.
- **Real-data Stage 2.** A 34-company universe and a 2,221-row panel, with the
  SEC filing body corpus (2,222 primary documents, ~10 GB) fetched by a
  caching, resuming downloader after a `403 Undeclared Automated Tool` whose
  root cause turned out to be the contact e-mail's domain rather than the
  User-Agent's shape. First three-track comparison on real data —
  `structured` 0.6294, `structured_matched` 0.7497, `text_baseline` 0.3281,
  `fused` 0.6924 on 492 test rows holding 5 positives — published with the
  sample-size statement attached, because a number that cannot support a
  performance claim is still a number that needs its boundary printed next
  to it.
- **Same-information control `structured_matched`**: the same estimator
  restricted to the twelve structured signals the text prompt actually
  carries. Subtracting text-only from the full-feature `structured` mixes
  information sets with model classes, so it looks like an answer without
  being one; `text-only − structured_matched` is the subtraction that means
  something. Fourth row of the standard comparison as of this release.
- **`shingan eval lora`** with three `--mode` values (`adapter` default,
  `zero_shot`, `both`). The two arms run in one process, on one set of base
  weights, one tokenizer and one prompt set, because the difference between
  them is the measurement; `--verify-prompts` rebuilds the training prompts
  byte-identically (260/260 user turns and 782/782 system turns) before any
  scoring happens.
- **Trainer-argument boundary.** The config→trainer mapping is a pure
  function, validated against the installed trainer's signature *before* the
  model loads — `transformers` v5 removed `warmup_ratio`, and the previous
  failure mode was a `TypeError` after a 25 GB download. Removed keys are
  translated at the boundary (`warmup_steps`), and `run.json` records the
  translation plus the six training-library versions.
- **Instruction-contract tests** (`tests/test_instruction_contract.py`): every
  closed set the prompt requires is compared for equality against the schema
  enums in both directions; the `source_ref` examples are pinned to what the
  renderers actually emit; the truncation budget's overhead reserve is pinned
  by an inequality, with a test proving the previous reserve silently
  overflowed.
- **HF publisher values channel** (`--values-file`) and a live-published
  dataset card. `--only` lets the dataset card ship while the model card
  waits for an evaluation section worth publishing.
- `ModelIdentity` on every artifact: base model, tokenizer source and adapter
  weights sha256 travel with the numbers.

### Changed
- Text prompts interpolate the label being asked (`text_inputs(..., label)`).
  Previously every label's prompt asked about `default_risk` over 365 days, so
  the TF-IDF baseline was scored on `tail_risk` while reading a `default_risk`
  question (`tail_risk` text-only PR-AUC moved 0.2400 → 0.2956).
- Comparison tables print `ks_direction` beside `ks`. An inverted ranking
  (AUC 0.3281) with a direction-agnostic KS (0.5692) read as the strongest
  separation in the table.
- Truncation budget `chars_budget_for_seq_length(4096)` is 12,945 characters:
  the overhead reserve rose 1,500 → 1,800 because the expanded instruction
  contract had quietly overflowed it — a quiet overflow, not an error, which
  is why it is now pinned by a test rather than by a comment.
- Documentation is self-contained and English-primary. The internal design
  notes that preceded the repository are excluded, every statement carries
  its own reason, and every number carries its sample size.
- Test suite: 286 tests across 16 files (~6 s), coverage 44% (`prompts.py`
  73%). CI remains Linux-only, single job.

### Notes
- **The 14B adapter is trained on synthetic data only**, and its
  in-distribution output is a constant (AUC exactly 0.5000; 64 rows, 1
  distinct score). With the contract fixed, the paired difference
  `lora − zero_shot` is −0.0172 AUC with an interval crossing zero: no
  measurable positive increment from fine-tuning on this sample, and
  fine-tuning turned a non-degenerate ranking into a constant. That is
  evidence the training stack works on 32 GB, not evidence of predictive
  power, and the adapter artifact says so on its face.
- **74% of the real panel's 39 observable `tail_risk` positives fall in the
  split gap** — the whole of 2020 sits between the validation and test
  blocks. The walk-forward configuration covers that year, so this is a
  split-geometry choice, and revising it is the next work item, ahead of
  expanding the stock pool.


## [0.1.0] - 2026-09-21

First public scaffold. This release establishes the structure, the evaluation
contract and a runnable offline pipeline. It does **not** yet contain real-data
results, and no claim of predictive skill on real companies is made.

### Added
- Route 2 news expansion verdict (docs/14 sections 5-6, docs/09 section 30):
  the promoted 641,014-row table was rebuilt into the panel (1h04m; the wider
  news table makes the per-row window scan slower but row set and 370 positives
  are unchanged). Measured `sent_mean_30d` coverage is 6,957/14,669 rows
  (47.43%) and 195/370 positives, with `n_news_30d > 0` agreeing on every row;
  the read-only ceiling 6,959 differs by only the 2 midnight-cutoff rows. The
  gate's `news_coverage` moves 0.1096 -> 0.6114 (block -> ok); the other three
  BLOCK items are unchanged, two of them reading the old SFT corpus which this
  run deliberately did not rebuild. Paired increments remain **all crossing
  zero** under logistic, hist_gbdt and hist_gbdt-without-2020 (sentiment
  +0.0010 / +0.0178 / +0.0071 AUC), so a 7x density increase did not produce
  measurable lift. Train positives see sentiment only 24/154 (15.6%) vs test
  159/202 (78.7%) -- a null verdict here is about exposure, not proof that
  sentiment carries no information. Decision: no corpus v4 rebuild, no
  retrain, no PROMPT_SIGNAL_COLUMNS expansion; the data fix and all scripts
  are kept. The 2004 window remains impossible with this snapshot (2008 has
  zero articles). Full suite 711 passed / 1 skipped.
- Route 2 news expansion, part 1 (branch `feat/event-signal-arm`, docs/14):
  `scripts/audit_news_coverage.py` (+8 tests) streams the local ~29 GB FNSPID
  snapshot read-only and measures the coverage ceiling before touching data --
  expanding to the wide universe (180 names) lifts 30-day news-flow coverage
  from 959 to 6,959 panel rows and test positives from 26/202 to 159/202. A
  parser-control table (raw `Date` year prefixes, no parsing/window) confirms
  the local snapshot starts in 2009: 2008 has zero articles, so the 2004 window
  the overlay requests cannot be satisfied by this source (docs/02's 1999-2023
  is the paper's description, not this snapshot). Coverage numbers are an upper
  bound: UTC-date granularity vs the builder's midnight `published <= as_of`,
  and syndicated copies are counted before de-duplication.
- `scripts/expand_news.py` (+10 tests): re-ingests the local snapshot with the
  wide overlay into a staged table, reuses the 168,541 existing FinBERT scores
  verbatim by (ticker, published, title, source), and scores only new rows.
  Measured: 996,589 raw hits -> 641,014 de-duplicated rows (355,575 syndicated
  copies dropped), 171 tickers, 2009-05-27..2024-01-09; 155,110 scores reused
  with exact float equality (max abs diff 0.0), 485,904 newly scored, all
  641,014 rows scored. Live `news.parquet` changes only on an explicit
  `--promote`, which keeps `news_pre_wide.parquet` as backup (the earlier
  promote already occupies `news_unscored.parquet`). Staging/idempotent stages
  are safe to run in a user PowerShell session.
- `scripts/verify_news_rebuild.py` (+6 tests): reads the written panel plus a
  pre-change archive and reports row-set/split/positive preservation, measured
  `sent_mean_30d` coverage by split and among positives, and any disagreement
  between `n_news_30d > 0` and a non-null score. The authoritative coverage is
  the rebuilt panel's columns, not the raw-article ceiling.
- `scripts/audit_event_increment.py` now records a by-split sentiment coverage
  table (+2 tests). A column can survive the all-NaN guard yet be almost absent
  from training positives; without this table a null increment would be
  misread as "the feature is useless" instead of "the train fold never saw it".
- `scripts/audit_event_increment.py` + `tests/test_audit_event_increment.py`
  (10 mutation tests): paired within-script audit of whether route-1
  information sources change a structured model's ranking. Three arms (core /
  +sentiment / +events) x two model families (logistic, hist_gbdt), paired
  block bootstrap, per-year regime table, permutation deltas, and a
  `--exclude-year` switch. Measured 2026-11-29: all increments cross zero,
  including with 2020 removed; 2020 holds 138/202 (68.3%) test positives and
  the full model is inverted there while `filing_gap_days` alone is 0.8695.
  Verdict recorded in docs/13 sections 4-5 and docs/09 section 29: no corpus
  v4 rebuild, no retrain, no `PROMPT_SIGNAL_COLUMNS` expansion on this
  evidence. Next candidates (both need explicit sign-off): dense news
  collection for 180 names from 2004, or a label/target change.
- Route 1 information sources, part 1 (branch `feat/event-signal-arm`, docs/13,
  docs/09 section 28): a new `filing_events` feature group (6 columns —
  material_weakness_flag/new, going_concern_delta, restatement_delta,
  litigious_density_chg, filing_gap_days) computed per `(ticker, filed)` and
  joined 1:1 onto the decision grid, so a row can only ever see its own filing
  and earlier ones. Enabling the group in `structured.feature_groups` changes
  the structured feature matrix; pre-change structured results are not
  comparable feature-for-feature.
- `scripts/compute_news_sentiment.py`: scores the news table with
  ProsusAI/finbert (`P(positive) - P(negative)` in [-1, 1], label order
  asserted at load) and fills the null `sentiment` column, un-blocking
  `sent_mean_30d` / `sent_std_30d` / `sent_neg_share_30d`. Promote keeps an
  unscored backup and a manifest. Coverage ceiling without news re-collection:
  ~959 panel rows (6.5%) have any 30-day news flow.
- `scripts/audit_filing_events.py` + `artifacts/audit/filing_events/`:
  coverage, univariate AUC by split and increment correlations. Headline
  finding recorded honestly: test-block AUC 0.74/0.73 (filing_gap_days /
  material_weakness_flag) but train-block 0.51-0.54 — a regime observation,
  not a validated feature win.
- Project structure, packaging (`hatchling` + `pyproject.toml`) and a
  CPU-only core dependency set so the pipeline runs without a GPU or network.
- `shingan` CLI with `doctor`, `data synth`, `data build`, `data sft`,
  `train structured`, `train lora`, `eval run`, `eval report`, `demo`,
  `publish hf` and `version`.
- Dual-track architecture: a calibrated gradient-boosted structured track, a
  text track, and an explicit fusion layer — see
  `docs/adr/0003-dual-track-over-single-lora.md`.
- Risk label definitions for `default_risk`, `fraud_risk` and `tail_risk`, with
  explicit `label_mask_*` observability flags so a sample whose label window has
  not finished is never silently treated as a negative.
- Point-in-time discipline: as-of joins in the builder, a `leakage.py` guard
  with a column-name blacklist (`label_` / `fwd_` / `event_`), timestamp
  monotonicity checks and a high-correlation heuristic.
- Purged walk-forward cross-validation with an embargo
  (`eval/splits.py`), configured by `purge_days` / `embargo_days` /
  `test_block_years` / `step_years`, plus per-label split support.
- Evaluation suite: AUC, KS, PR-AUC and its random baseline, F-beta, CAP/AR,
  risk-decile monotonicity, IC/ICIR (against a continuous forward quantity,
  never a binary label), ECE / MCE / Brier with reliability curves, per-date
  cross-sectional quantile backtests with Sharpe / Sortino / Calmar / max
  drawdown, PSI/CSI drift, and a markdown report generator.
- Explicit validation-fold-only calibration (isotonic or Platt) and an
  explicit validation-fold-only fusion stacker, avoiding the deprecated
  `prefit` calibration API.
- Deterministic synthetic data generator with a controlled latent structure
  that puts signal in the text that the structured features cannot observe, so
  the fusion comparison is a meaningful regression test rather than a
  tautology. Synthetic rows are always flagged `is_synthetic = true`.
- Test suite covering known-value metrics, split/embargo correctness, label
  window boundaries, feature look-ahead, configuration loading, a static
  Windows-compatibility scan and a full end-to-end demo run.
- Documentation set under `docs/`, including the consolidated design docs, ADRs,
  a Windows + RTX 5090 setup guide, and Hugging Face model/dataset card templates.

### Notes
- The SEC EDGAR, news and price adapters are thin, unvalidated adapters. They
  implement request construction, pagination, rate limiting and field mapping,
  but have not been exercised against live endpoints. Treat them as interfaces,
  not as working data sources.
- The highest-fidelity local configuration this was designed for is Windows 11
  with an RTX 5090 (32 GB, sm_120), which requires PyTorch built for CUDA 12.8
  and a bitsandbytes build from the 12.8-12.9 line.

[Unreleased]: https://github.com/shuurai/shingan-finrisk/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/shuurai/shingan-finrisk/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/shuurai/shingan-finrisk/releases/tag/v0.1.0
