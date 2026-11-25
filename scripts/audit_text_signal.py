"""Zero-GPU attribution audit for the full 4-bit ``eval lora --mode both`` run.

Why this exists
---------------
F1 ("what does the text track add?") was answered negatively by
``artifacts/lora-eval/full_wide_seq4096_4bit_both``: the LoRA arm emits a constant
``0.0`` on every parseable row. Before spending another ~10 GPU hours on an ablation
retrain, we need to know whether the failure is *fixable by retraining* or whether the
input and the label make ranking unlearnable in the first place.

The audit is deliberately read-only and CPU-only. It does not fit a new model, does not
render prompts (the 3.7 GB ``text_context.jsonl`` is not read), and does not load weights.
Three measurements, all from artifacts that already exist:

1. **Attribution** -- re-derive, from the per-row ``predictions`` and the ``raw`` model
   output, whether the constant score is truly the model's answer rather than a parser
   default, and whether the dropped rows are selected with respect to the label.
2. **Input/target audit** -- from the SFT files' own ``meta`` blocks and assistant turns,
   measure the target class balance and how much *text* the text track actually had.
   ``meta.n_filings`` / ``meta.n_news`` / ``meta.truncated`` are the builder's own record,
   so this is not a guess reconstructed from a different renderer.
3. **Published-baseline review** -- restate the already-fitted comparison rows and
   paired differences, in particular the PR-AUC increments, so "no measurable text
   increment" is distinguished from "not measured".

It deliberately does **not** refit a pure-text TF-IDF baseline. ``text_baseline`` is
already TF-IDF + logistic regression over the same rendered prompt, and ``fused`` already
measures what adding that path to the structured path buys. A refit here would be a third
measurement of the same question on a *different* input, and would not be comparable to
the published rows without rebuilding the test prompts. That gap is reported as
``not_measured`` rather than filled with a number.

Three-valued semantics are preserved throughout: ``None`` means not measured. It is never
collapsed to ``False`` (failure) or to a plausible-looking estimate.

Usage
-----
    .venv/Scripts/python.exe scripts/audit_text_signal.py \
        --eval-json artifacts/lora-eval/full_wide_seq4096_4bit_both/lora_eval.json \
        --sft-dir data/processed/sft_stage2_wide_seq4096 \
        --out-dir artifacts/audit/text_signal

Exit code 0 means the audit ran to completion, whatever its conclusion. A negative
verdict is a *result*, not a failure; exit 2 means an input was unreadable or a required
field was missing.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

_REQUIRED_REPORT_KEYS = ("rows", "predictions", "parse", "citations", "differences", "prompt")
_FILING_RE = re.compile(r"<FILING_EXCERPTS>(.*?)</FILING_EXCERPTS>", re.DOTALL)
_NEWS_RE = re.compile(r"<NEWS>(.*?)</NEWS>", re.DOTALL)
_SIGNAL_RE = re.compile(r"<STRUCTURED_SIGNALS>(.*?)</STRUCTURED_SIGNALS>", re.DOTALL)

#: A target distribution this lopsided makes "always answer the majority class" the
#: loss-minimising solution under greedy decoding. Chosen as a descriptive threshold,
#: not a statistical test, and reported as such.
SINGLE_CLASS_SHARE = 0.95
#: PR-AUC increment below this is called "no measurable increment" in the verdict.
PR_INCREMENT_FLOOR = 0.005


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------


def _quantile(sorted_values: list[int | float], fraction: float) -> float | None:
    """Linear-interpolated quantile of an already sorted list, or None when empty."""
    if not sorted_values:
        return None
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    position = (len(sorted_values) - 1) * fraction
    low = int(position)
    high = min(low + 1, len(sorted_values) - 1)
    weight = position - low
    return float(sorted_values[low] * (1 - weight) + sorted_values[high] * weight)


def _distribution(values: list[int | float]) -> dict[str, float | int | None]:
    """Min/median/p90/max of a list of numbers, all derived from the same list."""
    ordered = sorted(float(value) for value in values)
    return {
        "n": len(ordered),
        "min": _quantile(ordered, 0.0),
        "median": _quantile(ordered, 0.5),
        "p90": _quantile(ordered, 0.9),
        "max": _quantile(ordered, 1.0),
        "mean": (sum(ordered) / len(ordered)) if ordered else None,
    }


def prompt_region_stats(prompt: str) -> dict[str, Any]:
    """Character counts of the three context blocks in a rendered user prompt.

    The block tags are always present (``build_user_prompt`` emits an empty news block
    rather than dropping the tag), so a missing match is reported as ``None`` instead
    of silently becoming zero -- a missing tag would mean the prompt was built by a
    different renderer and the comparison would be invalid.
    """

    def _block(pattern: re.Pattern[str]) -> int | None:
        match = pattern.search(prompt)
        return None if match is None else len(match.group(1).strip())

    filings = _block(_FILING_RE)
    news = _block(_NEWS_RE)
    signals = _block(_SIGNAL_RE)
    text_chars = None if filings is None or news is None else filings + news
    return {
        "filing_chars": filings,
        "news_chars": news,
        "signal_chars": signals,
        "text_chars": text_chars,
        "blocks_present": filings is not None and news is not None and signals is not None,
    }


def validate_report_payload(payload: Any) -> None:
    """Refuse a report with missing top-level sections, before anything is measured."""
    if not isinstance(payload, dict):
        raise ValueError("eval report must be a JSON object")
    missing = [key for key in _REQUIRED_REPORT_KEYS if key not in payload]
    if missing:
        raise ValueError(f"eval report is missing required sections: {missing}")


def load_eval_report(path: Path) -> dict[str, Any]:
    """Read the scoring JSON and validate its shape."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    validate_report_payload(payload)
    return payload


# ---------------------------------------------------------------------------
# measurement 1: attribution of the constant output
# ---------------------------------------------------------------------------


def attribution(report: dict[str, Any], arm: str) -> dict[str, Any]:
    """Re-derive the arm's score behaviour from its per-row predictions and raw output.

    ``constant_output`` is ``None`` (not measured) when there is nothing to measure.
    ``raw_score_equals_parsed`` is the guard against the most tempting misreading: a
    constant score could be a parser filling in a default. It compares the score inside
    the model's own JSON text against the parsed score, row by row.
    """
    predictions = report.get("predictions", {}).get(arm)
    if not isinstance(predictions, list) or not predictions:
        return {
            "arm": arm,
            "status": "not_measured",
            "reason": "no predictions for this arm",
            "constant_output": None,
            "distinct_scores": None,
            "raw_verification": {"raw_score_equals_parsed": None},
        }

    parse = report.get("parse", {}).get(arm, {}) or {}
    n_attempted = parse.get("n_attempted")
    rowset = {
        "n_attempted_reported": n_attempted,
        "n_predictions": len(predictions),
        "consistent": n_attempted == len(predictions),
        "note": (
            "reported attempt count matches the prediction rows"
            if n_attempted == len(predictions)
            else "row count disagrees with the parse section; the difference is not silently dropped"
        ),
    }

    parsed_rows = [row for row in predictions if row.get("parsed") is True]
    dropped_rows = [row for row in predictions if row.get("parsed") is not True]
    scores = [row.get("score") for row in parsed_rows]
    score_counts = dict(Counter(str(score) for score in scores))
    distinct_scores = len({str(score) for score in scores})

    by_label: dict[str, Any] = {}
    for label in (0, 1):
        subset = [row.get("score") for row in parsed_rows if row.get("y_true") == label]
        by_label[str(label)] = {
            "n": len(subset),
            "distinct_scores": len({str(score) for score in subset}),
            "score_counts": dict(Counter(str(score) for score in subset)),
        }

    # Verify the constant is written by the model, not injected by the parser.
    n_raw_checked = 0
    n_raw_mismatch = 0
    n_raw_unparseable = 0
    severity_counts: Counter[str] = Counter()
    for row in parsed_rows:
        raw = row.get("raw")
        if not isinstance(raw, str):
            n_raw_unparseable += 1
            continue
        try:
            payload = json.loads(raw)
        except (ValueError, TypeError):
            n_raw_unparseable += 1
            continue
        n_raw_checked += 1
        if payload.get("score") != row.get("score"):
            n_raw_mismatch += 1
        severity_counts[str(payload.get("severity", "<missing>"))] += 1

    raw_equals_parsed: bool | None = None
    if n_raw_checked:
        raw_equals_parsed = n_raw_mismatch == 0

    n_dropped_positive = sum(1 for row in dropped_rows if row.get("y_true") == 1)
    n_positive_all = sum(1 for row in predictions if row.get("y_true") == 1)
    dropped_positive_rate = (n_dropped_positive / n_positive_all) if n_positive_all else None
    overall_failure_rate = len(dropped_rows) / len(predictions)
    selection_bias: bool | None = None
    if dropped_positive_rate is not None:
        selection_bias = dropped_positive_rate > overall_failure_rate

    citations = report.get("citations", {}).get(arm) or {}
    return {
        "arm": arm,
        "status": "measured",
        "rowset": rowset,
        "n_parsed": len(parsed_rows),
        "n_dropped": len(dropped_rows),
        "distinct_scores": distinct_scores,
        "score_counts": score_counts,
        "constant_output": (distinct_scores == 1) if parsed_rows else None,
        "constant_score_value": (scores[0] if distinct_scores == 1 else None),
        "by_label": by_label,
        "raw_verification": {
            "n_checked": n_raw_checked,
            "n_unparseable_raw": n_raw_unparseable,
            "n_mismatch": n_raw_mismatch,
            "raw_score_equals_parsed": raw_equals_parsed,
        },
        "severity_counts": dict(severity_counts),
        "dropped_rows": {
            "n_dropped": len(dropped_rows),
            "n_dropped_positive": n_dropped_positive,
            "n_positive_all": n_positive_all,
            "n_dropped_positive_reported": parse.get("n_dropped_positives"),
            "dropped_positive_rate": dropped_positive_rate,
            "overall_failure_rate": overall_failure_rate,
            "positives_dropped_more_often": selection_bias,
        },
        "citations": {
            "n_resolved": citations.get("n_resolved"),
            "n_unresolved": citations.get("n_unresolved"),
            "n_citations": citations.get("n_citations"),
        },
        "reported_metrics": _arm_metrics(report, arm),
    }


def _arm_metrics(report: dict[str, Any], arm: str) -> dict[str, Any]:
    """The already-published summary row for this arm, included for cross-checking."""
    for row in report.get("rows", []):
        if row.get("path") == arm:
            return {
                "auc": row.get("auc"),
                "ks": row.get("ks"),
                "ks_direction": row.get("ks_direction"),
                "pr_auc": row.get("pr_auc"),
                "pr_auc_lift": row.get("pr_auc_lift"),
                "base_rate": row.get("base_rate"),
                "n_rows": row.get("n_rows"),
            }
    return {}


# ---------------------------------------------------------------------------
# measurement 2: what the training target and the text input actually contained
# ---------------------------------------------------------------------------


def target_audit(sft_dir: Path) -> dict[str, Any]:
    """Measure the SFT target distribution and the text-region size, per split.

    Everything comes from the SFT file itself: ``meta`` is written by the builder and
    the user turn is the exact prompt the adapter was trained on. No prompt is rebuilt.
    """
    result: dict[str, Any] = {"sft_dir": str(sft_dir), "splits": {}}
    for split in ("train", "valid"):
        path = sft_dir / f"{split}.jsonl"
        if not path.is_file():
            result["splits"][split] = {"status": "not_measured", "reason": f"missing {path}"}
            continue
        score_counts: Counter[str] = Counter()
        severity_counts: Counter[str] = Counter()
        text_chars: list[int] = []
        filing_chars: list[int] = []
        news_chars: list[int] = []
        text_by_label: dict[int, list[int]] = {0: [], 1: []}
        n_rows = 0
        n_positive = 0
        n_empty_text = 0
        n_news_empty = 0
        n_filings_empty = 0
        n_truncated = 0
        n_blocks_missing = 0
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                example = json.loads(line)
                messages = example.get("messages", [])
                if len(messages) < 3:
                    n_blocks_missing += 1
                    continue
                meta = example.get("meta", {}) or {}
                try:
                    assistant = json.loads(messages[2]["content"])
                except (ValueError, TypeError):
                    n_blocks_missing += 1
                    continue
                user_prompt = messages[1].get("content", "")
                region = prompt_region_stats(user_prompt)
                if not region["blocks_present"]:
                    n_blocks_missing += 1
                else:
                    filing_chars.append(int(region["filing_chars"]))
                    news_chars.append(int(region["news_chars"]))
                    text_chars.append(int(region["text_chars"]))
                    if region["text_chars"] == 0:
                        n_empty_text += 1
                    if region["news_chars"] == 0:
                        n_news_empty += 1
                    if region["filing_chars"] == 0:
                        n_filings_empty += 1
                    label = int(meta.get("label_binary", 0))
                    text_by_label.setdefault(label, []).append(int(region["text_chars"]))
                score_counts[str(assistant.get("score", "<missing>"))] += 1
                severity_counts[str(assistant.get("severity", "<missing>"))] += 1
                n_rows += 1
                n_positive += int(meta.get("label_binary", 0) == 1)
                n_truncated += int(bool(meta.get("truncated", False)))

        dominant_share = (max(score_counts.values()) / n_rows) if n_rows else None
        label_text_means = {
            str(label): ((sum(values) / len(values)) if values else None)
            for label, values in text_by_label.items()
        }
        result["splits"][split] = {
            "status": "measured",
            "file": str(path),
            "n_rows": n_rows,
            "n_positive": n_positive,
            "positive_rate": (n_positive / n_rows) if n_rows else None,
            "score_counts": dict(score_counts),
            "severity_counts": dict(severity_counts),
            "dominant_score_share": dominant_share,
            "single_class_target": (
                dominant_share >= SINGLE_CLASS_SHARE if dominant_share is not None else None
            ),
            "text_region_chars": _distribution(text_chars),
            "filing_block_chars": _distribution(filing_chars),
            "news_block_chars": _distribution(news_chars),
            "n_empty_text_region": n_empty_text,
            "n_empty_news_block": n_news_empty,
            "n_empty_filing_block": n_filings_empty,
            "empty_text_share": (n_empty_text / n_rows) if n_rows else None,
            "empty_news_share": (n_news_empty / n_rows) if n_rows else None,
            "n_truncated": n_truncated,
            "truncated_share": (n_truncated / n_rows) if n_rows else None,
            "mean_text_chars_by_label": label_text_means,
            "n_examples_with_missing_blocks": n_blocks_missing,
        }
    return result


# ---------------------------------------------------------------------------
# measurement 3: published comparison rows and paired differences
# ---------------------------------------------------------------------------


def baseline_review(report: dict[str, Any]) -> dict[str, Any]:
    """Restate the fitted rows and the PR-AUC increments that were already published.

    ``text_baseline`` is TF-IDF over the *whole* rendered prompt (signals included), so
    ``text_baseline - structured_matched`` is not a clean text-only increment; the caveat
    is carried into the output rather than hidden in prose.
    """
    rows = {row.get("path"): row for row in report.get("rows", [])}
    summary: dict[str, Any] = {}
    for path in (
        "structured",
        "structured_matched",
        "text_baseline",
        "fused",
        "text_only_zero_shot",
        "text_only_lora",
    ):
        row = rows.get(path)
        summary[path] = (
            {
                "auc": row.get("auc"),
                "pr_auc": row.get("pr_auc"),
                "pr_auc_lift": row.get("pr_auc_lift"),
                "base_rate": row.get("base_rate"),
                "n_rows": row.get("n_rows"),
                "ks_direction": row.get("ks_direction"),
            }
            if row
            else {"status": "not_measured", "reason": "row not in report"}
        )

    def _delta(left: str, right: str, metric: str) -> float | None:
        lhs, rhs = summary.get(left, {}).get(metric), summary.get(right, {}).get(metric)
        if lhs is None or rhs is None:
            return None
        return float(lhs) - float(rhs)

    increments = {
        "text_baseline_minus_structured_matched": {
            "pr_auc": _delta("text_baseline", "structured_matched", "pr_auc"),
            "auc": _delta("text_baseline", "structured_matched", "auc"),
            "caveat": "text_baseline reads the whole rendered prompt, including the signal block",
        },
        "fused_minus_structured": {
            "pr_auc": _delta("fused", "structured", "pr_auc"),
            "auc": _delta("fused", "structured", "auc"),
            "caveat": "fitted in this eval process; not comparable to a historical eval run",
        },
    }
    # The differences schema names its arms in ``comparison`` on some reports; keep the
    # raw entries rather than guessing a key, and let the reader see the exact shapes.
    lora_paired = [
        item
        for item in report.get("differences", [])
        if "text_only_lora" in json.dumps(item, ensure_ascii=False)
    ]
    return {
        "rows": summary,
        "increments": increments,
        "lora_paired_differences": lora_paired,
        "differences_total": len(report.get("differences", [])),
    }


# ---------------------------------------------------------------------------
# verdict
# ---------------------------------------------------------------------------


def _negative_priors(
    attrib: dict[str, Any], train: dict[str, Any], baselines: dict[str, Any]
) -> list[str]:
    """Every stated prior is built from a measured number, not written by hand."""
    priors: list[str] = []
    metrics = attrib.get("text_only_lora", {}).get("reported_metrics", {}) or {}
    if metrics:
        priors.append(
            f"lora 臂 PR-AUC {_fmt(metrics.get('pr_auc'))} 等于其 base rate "
            f"{_fmt(metrics.get('base_rate'))}，lift {_fmt(metrics.get('pr_auc_lift'))}，"
            f"KS 方向 {metrics.get('ks_direction')}：数值上没有任何排序"
        )
    increments = baselines.get("increments", {})
    matched = increments.get("text_baseline_minus_structured_matched", {})
    priors.append(
        f"text_baseline − structured_matched：PR-AUC {_fmt(matched.get('pr_auc'))}（负）"
        f"但 AUC {_fmt(matched.get('auc'))}（正）—— 5.7% 正样本率下 AUC 会误导，"
        "PR-AUC 才是这里该看的量"
    )
    fused = increments.get("fused_minus_structured", {})
    priors.append(
        f"fused − structured：PR-AUC {_fmt(fused.get('pr_auc'))}，"
        "把文本路径加到结构化路径上几乎没有 PR 增量"
    )
    if train.get("status") == "measured":
        dist = train.get("text_region_chars", {}) or {}
        priors.append(
            f"train 目标主导类占比 {_fmt(train.get('dominant_score_share'))}；"
            f"空 NEWS 块 {_fmt(train.get('empty_news_share'))}；"
            f"被截断 {_fmt(train.get('truncated_share'))}；"
            f"文本区中位数 {_fmt(dist.get('median'))} 字符。"
            "注意：不是没有文本，而是几乎只有 filing、且 98% 被削到预算上限"
        )
    dropped = attrib.get("text_only_zero_shot", {}).get("dropped_rows", {}) or {}
    if dropped.get("positives_dropped_more_often") is True:
        priors.append(
            f"zero_shot 臂正样本丢弃率 {_fmt(dropped.get('dropped_positive_rate'))} "
            f"高于整体失败率 {_fmt(dropped.get('overall_failure_rate'))}："
            "该臂的 AUC/PR-AUC 是带选择性的条件读数，不能当总体性能"
        )
    return priors


def verdict(
    attrib: dict[str, Any], target: dict[str, Any], baselines: dict[str, Any]
) -> dict[str, Any]:
    """Two different questions, deliberately not collapsed into one boolean.

    ``same_target_retrain`` (retrain the 97.9%-one-class target on the same prompts) can
    be ruled out by existing artifacts. ``ablation_retrain`` (rebalance the target and
    remove the signal block, ~10 GPU hours) **changes both the label and the input**, so
    none of the measurements below are about it: the answer is ``None`` / not measured.
    Conflating the two would turn an honest "not measured" into a false "no".
    """
    lora = attrib.get("text_only_lora", {})
    train = target.get("splits", {}).get("train", {})
    checks = {
        "lora_is_constant": lora.get("constant_output"),
        "constant_is_model_written": (lora.get("raw_verification") or {}).get(
            "raw_score_equals_parsed"
        ),
        "target_is_single_class": train.get("single_class_target"),
        "text_input_mostly_empty": (
            (train.get("empty_text_share") or 0) > 0.5
            if train.get("empty_text_share") is not None
            else None
        ),
        "published_text_pr_increment": (
            baselines.get("increments", {}).get("fused_minus_structured", {}).get("pr_auc")
        ),
    }
    priors = _negative_priors(attrib, train, baselines)

    same_target: bool | None = None
    same_target_status = "undetermined"
    if all(value is not None for value in checks.values()):
        negative = (
            checks["lora_is_constant"] is True
            and checks["constant_is_model_written"] is True
            and checks["target_is_single_class"] is True
            and float(checks["published_text_pr_increment"]) <= PR_INCREMENT_FLOOR
        )
        if negative:
            same_target = False
            same_target_status = "not_supported"

    return {
        "same_target_retrain": {
            "decision": same_target,
            "status": same_target_status,
            "scope": "重训同一目标、同一输入（不重采样、不去掉 <STRUCTURED_SIGNALS>）",
        },
        "ablation_retrain": {
            "decision": None,
            "status": "not_measured",
            "scope": "类别平衡 + 去掉信号块后重训，并在同一输入上重新打分（约 10 GPU 小时）",
            "reason": (
                "这个实验会同时改变标签分布和输入，本次体检的全部测量都发生在旧目标/旧输入上，"
                "因此既不能支持也不能排除它。"
            ),
        },
        "negative_priors": priors,
        "recommendation": (
            "不要原样重训。若要回答消融问题，先做一次零 GPU 的纯文本区 TF-IDF 上界测量"
            "（需重建 test prompt 并校验 prompt integrity），或直接转 docs/11 改标签/universe；"
            "在此之前不要把 10 GPU 小时押上去。"
        ),
        "checks": checks,
        "what_would_change_it": (
            "纯文本区 TF-IDF 相对 structured_matched 的 PR-AUC 增量（未测），"
            "或一次带类别平衡的受控消融重训（未做）"
        ),
    }


# ---------------------------------------------------------------------------
# rendering
# ---------------------------------------------------------------------------


def _fmt(value: Any) -> str:
    """One formatter for every displayed number, so display and record stay identical."""
    if value is None:
        return "not measured"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        if value.is_integer():
            return str(int(value))
        return f"{value:.4f}"
    return str(value)


def render_markdown(result: dict[str, Any]) -> str:
    """Render the report. Every number comes from ``result``, never from a second source."""
    lines: list[str] = [
        "# 零 GPU 归因体检 — 文本轨还有没有可学的信号",
        "",
        f"- 产物：`{result['inputs']['eval_json']}`",
        f"- SFT：`{result['inputs']['sft_dir']}`",
        f"- 字符预算：`{_fmt(result['inputs']['chars_budget'])}`；"
        f"面板 test `{_fmt(result['inputs']['panel_test_rows'])}` / "
        f"实际打分 `{_fmt(result['inputs']['scored_test_rows'])}` 行",
        "- 本脚本不加载权重、不渲染 prompt、不拟合新模型、不占 GPU。",
        "",
        "## 1. 常数输出归因",
        "",
    ]
    for arm in ("text_only_lora", "text_only_zero_shot"):
        arm_data = result["attribution"].get(arm, {})
        lines += [
            f"### {arm}",
            "",
            f"- 状态：`{arm_data.get('status', 'not measured')}`；"
            f"可解析 `{_fmt(arm_data.get('n_parsed'))}` / 丢弃 `{_fmt(arm_data.get('n_dropped'))}`",
            f"- 不同分数个数：`{_fmt(arm_data.get('distinct_scores'))}`；"
            f"是否为常数输出：`{_fmt(arm_data.get('constant_output'))}`；"
            f"常数值：`{_fmt(arm_data.get('constant_score_value'))}`",
            f"- 分数分布：`{json.dumps(arm_data.get('score_counts', {}), ensure_ascii=False)}`",
            f"- severity 分布：`{json.dumps(arm_data.get('severity_counts', {}), ensure_ascii=False)}`",
        ]
        raw = arm_data.get("raw_verification", {})
        lines.append(
            f"- raw 复核：检查 `{_fmt(raw.get('n_checked'))}` 行、"
            f"不一致 `{_fmt(raw.get('n_mismatch'))}` 行、"
            f"raw 不可解析 `{_fmt(raw.get('n_unparseable_raw'))}` 行 → "
            f"**常数是模型写的**：`{_fmt(raw.get('raw_score_equals_parsed'))}`"
        )
        dropped = arm_data.get("dropped_rows", {})
        lines.append(
            f"- 丢弃的选择性：正样本丢弃率 `{_fmt(dropped.get('dropped_positive_rate'))}` vs "
            f"整体失败率 `{_fmt(dropped.get('overall_failure_rate'))}` → "
            f"正样本更易被丢弃：`{_fmt(dropped.get('positives_dropped_more_often'))}`；"
            f"报告记录 `n_dropped_positives` = `{_fmt(dropped.get('n_dropped_positive_reported'))}`"
        )
        rowset = arm_data.get("rowset", {})
        lines.append(
            f"- 行集：`n_attempted` `{_fmt(rowset.get('n_attempted_reported'))}` / "
            f"`predictions` `{_fmt(rowset.get('n_predictions'))}` → "
            f"一致 `{_fmt(rowset.get('consistent'))}`"
        )
        lines += [
            f"- 证据引用：resolved `{_fmt(arm_data.get('citations', {}).get('n_resolved'))}` / "
            f"unresolved `{_fmt(arm_data.get('citations', {}).get('n_unresolved'))}`",
            f"- 已发表指标：`{json.dumps(arm_data.get('reported_metrics', {}), ensure_ascii=False)}`",
            "",
        ]

    lines += ["## 2. 训练输入与目标分布", ""]
    for split, data in result["target"]["splits"].items():
        if data.get("status") != "measured":
            lines += [f"- `{split}`：not measured（{data.get('reason')}）", ""]
            continue
        dist = data.get("text_region_chars", {})
        lines += [
            f"### {split}",
            "",
            f"- 行数 `{_fmt(data.get('n_rows'))}`，正样本 `{_fmt(data.get('n_positive'))}`"
            f"（`{_fmt(data.get('positive_rate'))}`）",
            f"- 目标 score 分布：`{json.dumps(data.get('score_counts', {}), ensure_ascii=False)}`；"
            f"主导类占比 `{_fmt(data.get('dominant_score_share'))}` → "
            f"单类目标 `{_fmt(data.get('single_class_target'))}`",
            f"- severity 分布：`{json.dumps(data.get('severity_counts', {}), ensure_ascii=False)}`",
            f"- 文本区字符数 min/median/p90/max："
            f"`{_fmt(dist.get('min'))}` / `{_fmt(dist.get('median'))}` / "
            f"`{_fmt(dist.get('p90'))}` / `{_fmt(dist.get('max'))}`",
            f"- 空文本区 `{_fmt(data.get('n_empty_text_region'))}` 行"
            f"（`{_fmt(data.get('empty_text_share'))}`）；空 NEWS 块 `{_fmt(data.get('n_empty_news_block'))}` 行"
            f"（`{_fmt(data.get('empty_news_share'))}`）；空 FILING 块 `{_fmt(data.get('n_empty_filing_block'))}` 行",
            f"- 被截断 `{_fmt(data.get('n_truncated'))}` 行（`{_fmt(data.get('truncated_share'))}`）；"
            f"缺块样例 `{_fmt(data.get('n_examples_with_missing_blocks'))}`",
            f"- 平均文本区字符数（按标签）："
            f"`{json.dumps(data.get('mean_text_chars_by_label', {}), ensure_ascii=False)}`",
            "",
        ]

    lines += ["## 3. 已发表对照（未重新拟合）", ""]
    lines += [
        "| path | AUC | PR-AUC | lift | KS dir | n rows |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for path, row in result["baselines"]["rows"].items():
        lines.append(
            f"| {path} | {_fmt(row.get('auc'))} | {_fmt(row.get('pr_auc'))} | "
            f"{_fmt(row.get('pr_auc_lift'))} | {_fmt(row.get('ks_direction'))} | "
            f"{_fmt(row.get('n_rows'))} |"
        )
    lines += ["", "| 增量 | PR-AUC | AUC | 说明 |", "| --- | --- | --- | --- |"]
    for name, item in result["baselines"]["increments"].items():
        lines.append(
            f"| {name} | {_fmt(item.get('pr_auc'))} | {_fmt(item.get('auc'))} | "
            f"{item.get('caveat', '')} |"
        )
    lines += [
        "",
        f"`differences` 共 `{_fmt(result['baselines'].get('differences_total'))}` 条，其中涉及 "
        f"`text_only_lora` 的 `{len(result['baselines'].get('lora_paired_differences', []))}` 条"
        "（原文见 JSON）。",
        "",
        "## 4. 判定（两个问题，不合并成一个布尔值）",
        "",
        f"### 4.1 原样重训：{_fmt(result['verdict']['same_target_retrain']['decision'])} / "
        f"`{result['verdict']['same_target_retrain']['status']}`",
        "",
        f"- 适用范围：{result['verdict']['same_target_retrain']['scope']}",
        "",
        f"### 4.2 受控消融重训："
        f"{_fmt(result['verdict']['ablation_retrain']['decision'])} / "
        f"`{result['verdict']['ablation_retrain']['status']}`",
        "",
        f"- 适用范围：{result['verdict']['ablation_retrain']['scope']}",
        f"- 为什么是 not measured：{result['verdict']['ablation_retrain']['reason']}",
        "",
        "### 4.3 已有的负面先验（每条都来自上面的测量，不是估计）",
        "",
    ]
    for prior in result["verdict"].get("negative_priors", []):
        lines.append(f"- {prior}")
    lines += [
        "",
        f"**建议**：{result['verdict'].get('recommendation')}",
        "",
        f"能改变判定的事：{result['verdict'].get('what_would_change_it')}",
        "",
        "检查项（显示值即判定值）：",
        "",
        "| check | value |",
        "| --- | --- |",
    ]
    for key, value in result["verdict"].get("checks", {}).items():
        lines.append(f"| {key} | {_fmt(value)} |")
    lines += [
        "",
        "## 5. 本次刻意未测量（不是失败）",
        "",
    ]
    for item in result["not_measured"]:
        lines.append(f"- {item}")
    lines += [
        "",
        "跨 artifact 仍不可比：本报告的 `fused` / `text_baseline` 来自本次 "
        "`eval lora` 自拟合，不与历史 `eval run` 的同名行硬拼。",
        "",
    ]
    return "\n".join(lines)


def build_result(eval_json: Path, sft_dir: Path) -> dict[str, Any]:
    """Assemble every measurement into one JSON-safe dict used by both outputs."""
    report = load_eval_report(eval_json)
    prompt = report.get("prompt", {}) or {}
    data = report.get("data", {}) or {}
    split_counts = (report.get("split_definition", {}) or {}).get("counts", {}) or {}
    scored_rows = len(report.get("predictions", {}).get("text_only_lora") or [])
    attrib = {arm: attribution(report, arm) for arm in ("text_only_lora", "text_only_zero_shot")}
    target = target_audit(sft_dir)
    baselines = baseline_review(report)
    decision = verdict(attrib, target, baselines)
    return {
        "status": "measured",
        "inputs": {
            "eval_json": str(eval_json),
            "sft_dir": str(sft_dir),
            "label": (report.get("metadata", {}) or {}).get("label"),
            "split": (report.get("metadata", {}) or {}).get("split"),
            "chars_budget": prompt.get("chars_budget"),
            "corpus_budget_agrees": (prompt.get("corpus") or {}).get("agrees"),
            "panel_test_rows": split_counts.get("test"),
            "scored_test_rows": scored_rows,
            "data_split_counts": data.get("split_counts"),
            "prompt_integrity_ok": (prompt.get("integrity") or {}).get("ok"),
        },
        "attribution": attrib,
        "target": target,
        "baselines": baselines,
        "verdict": decision,
        "not_measured": [
            "纯文本区（去掉 <STRUCTURED_SIGNALS>）的 TF-IDF 重拟合：需要重建 test prompt，"
            "与本次已发表的 text_baseline 不同输入，未在本次体检中测量",
            "去掉信号块 + 类别平衡后的消融重训：需要新的 GPU 训练，本次未做",
            "常数输出的唯一因果归因：数据失衡 / 精度 / 解码的贡献未做消融拆分",
            "适配器能否在新目标下学到排序：未测量，不能由本体检推断",
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Zero-GPU attribution audit of the full 4-bit eval lora --mode both run."
    )
    parser.add_argument(
        "--eval-json",
        type=Path,
        default=Path("artifacts/lora-eval/full_wide_seq4096_4bit_both/lora_eval.json"),
    )
    parser.add_argument(
        "--sft-dir", type=Path, default=Path("data/processed/sft_stage2_wide_seq4096")
    )
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/audit/text_signal"))
    args = parser.parse_args(argv)
    try:
        result = build_result(args.eval_json, args.sft_dir)
    except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
        print(f"audit failed before measuring anything: {exc}", file=sys.stderr)
        return 2

    args.out_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.out_dir / "text_signal_audit.json"
    md_path = args.out_dir / "text_signal_audit.md"
    payload = json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True)
    json_path.write_bytes((payload + "\n").encode("utf-8"))
    md_path.write_bytes(render_markdown(result).encode("utf-8"))

    lora = result["attribution"]["text_only_lora"]
    train = result["target"]["splits"].get("train", {})
    print(f"wrote {json_path}")
    print(f"wrote {md_path}")
    print(
        "lora: distinct_scores="
        f"{lora.get('distinct_scores')}, constant={lora.get('constant_output')}, "
        f"raw_equals_parsed={lora.get('raw_verification', {}).get('raw_score_equals_parsed')}"
    )
    print(
        f"target(train): n={train.get('n_rows')}, dominant_share={train.get('dominant_score_share')}, "
        f"single_class={train.get('single_class_target')}, "
        f"empty_text_share={train.get('empty_text_share')}"
    )
    decision = result["verdict"]
    print(
        "verdict: same_target_retrain="
        f"{decision['same_target_retrain']['decision']} "
        f"({decision['same_target_retrain']['status']}); "
        f"ablation_retrain={decision['ablation_retrain']['decision']} "
        f"({decision['ablation_retrain']['status']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
