#!/usr/bin/env python3
"""Read-only audit of the DATA fundamentals behind a LoRA training run.

Answers four questions before any GPU is spent:

  1. Is the supervision target almost constant?
  2. Are the structured-signal columns actually populated in the panel?
  3. Does the news source cover the panel's universe and decision window?
  4. Do training prompts and scoring prompts carry the same information?

Every check is deliberately expressed as ``measured`` / ``not_measured`` and
``ok`` / ``warn`` / ``block`` / ``not_measured``. A missing input is never
silently turned into a pass or a failure (docs/09 section 27.11).

This script never loads model weights and never starts a GPU process.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

#: The twelve columns the scoring prompt claims to expose (eval report ``prompt``
#: section and ``src/shingan/pipeline.py`` STRUCTURED_SIGNALS_COLUMNS).
SIGNAL_COLUMNS: tuple[str, ...] = (
    "debt_to_equity",
    "interest_coverage",
    "current_ratio",
    "altman_z",
    "accruals_ratio",
    "revenue_yoy",
    "vol_60d",
    "max_drawdown_60d",
    "dist_52w_high",
    "abnormal_volume_20d",
    "n_news_30d",
    "sent_mean_30d",
)

#: Market-context features that are structurally NaN when the index symbols were
#: not joined into the technical block (configs/default.yaml documents this).
MARKET_COLUMNS: tuple[str, ...] = ("beta_252d", "vix_level", "vix_chg_5d")

MAX_DOMINANT_SHARE = 0.95
MIN_TRAIN_POSITIVES = 20
MAX_EMPTY_SIGNAL_BLOCK_SHARE = 0.50
MIN_NEWS_COVERAGE = 0.50
MAX_ALL_NAN_SIGNAL_COLUMNS = 0
BASELINE_AUC_FLOOR = 0.65

_SIGNAL_BLOCK = re.compile(r"<STRUCTURED_SIGNALS>(.*?)</STRUCTURED_SIGNALS>", re.S)
_NEWS_BLOCK = re.compile(r"<NEWS>(.*?)</NEWS>", re.S)


def _fmt(value: Any) -> str:
    """One formatter for every displayed number, so display and record stay identical."""
    if value is None:
        return "not measured"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _not_measured(reason: str) -> dict[str, Any]:
    return {
        "status": "not_measured",
        "value": None,
        "threshold": None,
        "verdict": "not_measured",
        "why": reason,
    }


def _check(value: Any, threshold: Any, verdict: str, why: str) -> dict[str, Any]:
    return {
        "status": "measured",
        "value": value,
        "threshold": threshold,
        "verdict": verdict,
        "why": why,
    }


def read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return payload


def sft_stats(sft_dir: Path) -> dict[str, Any]:
    """Measure the supervision target and prompt coverage from the SFT train file."""
    path = sft_dir / "train.jsonl"
    if not path.is_file():
        return {"status": "not_measured", "reason": f"missing {path}"}

    total = 0
    positives = 0
    empty_signal = 0
    positive_empty_signal = 0
    positive_signal_counts: list[int] = []
    empty_news = 0
    years: Counter[str] = Counter()
    positive_years: Counter[str] = Counter()

    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            meta = row.get("meta") or {}
            label = int(meta.get("label_binary", 0))
            user = row["messages"][1]["content"]
            block = _SIGNAL_BLOCK.search(user)
            n_signals = len(
                [x for x in (block.group(1) if block else "").splitlines() if x.strip()]
            )
            news = _NEWS_BLOCK.search(user)
            has_news = bool(news and news.group(1).strip())
            year = str(meta.get("as_of", ""))[:4]

            total += 1
            years[year] += 1
            if n_signals == 0:
                empty_signal += 1
            if not has_news:
                empty_news += 1
            if label == 1:
                positives += 1
                positive_years[year] += 1
                positive_signal_counts.append(n_signals)
                if n_signals == 0:
                    positive_empty_signal += 1

    if total == 0:
        return {"status": "not_measured", "reason": f"{path} has no rows"}

    dominant = (total - positives) / total
    top2 = sum(count for _, count in positive_years.most_common(2))
    positive_signal_counts.sort()
    median_signals = (
        positive_signal_counts[len(positive_signal_counts) // 2] if positive_signal_counts else None
    )
    return {
        "status": "measured",
        "path": str(path),
        "n_rows": total,
        "n_positive": positives,
        "dominant_score_share": dominant,
        "empty_signal_block_share": empty_signal / total,
        "positive_empty_signal_block_share": (
            positive_empty_signal / positives if positives else None
        ),
        "positive_median_signals": median_signals,
        "empty_news_share": empty_news / total,
        "positive_top2_year_share": (top2 / positives if positives else None),
        "positive_years": dict(positive_years.most_common()),
        "years": dict(sorted(years.items())),
    }


def panel_coverage(panel_path: Path) -> dict[str, Any]:
    """Non-null share of every signal and market column in the scoring panel."""
    if not panel_path.is_file():
        return {"status": "not_measured", "reason": f"missing {panel_path}"}
    names = list(SIGNAL_COLUMNS) + list(MARKET_COLUMNS)
    table = pq.read_table(panel_path, columns=[c for c in names if c])
    frame = table.to_pandas()
    n_rows = len(frame)
    columns: dict[str, dict[str, Any]] = {}
    for name in names:
        if name not in frame.columns:
            columns[name] = {"status": "not_measured", "reason": "column absent"}
            continue
        non_null = int(frame[name].notna().sum())
        columns[name] = {
            "status": "measured",
            "non_null": non_null,
            "share": non_null / n_rows if n_rows else None,
        }
    all_nan = sorted(
        name
        for name, info in columns.items()
        if info["status"] == "measured" and info["share"] == 0.0
    )
    signal_all_nan = [name for name in all_nan if name in SIGNAL_COLUMNS]
    market_all_nan = [name for name in all_nan if name in MARKET_COLUMNS]
    return {
        "status": "measured",
        "path": str(panel_path),
        "n_rows": n_rows,
        "columns": columns,
        "all_nan_columns": all_nan,
        "all_nan_signal_columns": signal_all_nan,
        "all_nan_market_columns": market_all_nan,
    }


def news_coverage(news_path: Path, panel_path: Path) -> dict[str, Any]:
    """How many panel rows a news item could possibly reach, by ticker and date."""
    if not news_path.is_file() or not panel_path.is_file():
        return {
            "status": "not_measured",
            "reason": f"missing {news_path} or {panel_path}",
        }
    news = pq.read_table(news_path, columns=["ticker", "published"]).to_pandas()
    panel = pq.read_table(panel_path, columns=["ticker", "as_of"]).to_pandas()
    if news.empty or panel.empty:
        return {"status": "not_measured", "reason": "news or panel table is empty"}

    news_tickers = set(news["ticker"].astype(str).unique())
    date_min = str(news["published"].min())[:10]
    date_max = str(news["published"].max())[:10]
    panel_tickers = set(panel["ticker"].astype(str).unique())
    as_of = panel["as_of"].astype(str).str[:10]
    coverable = int(
        (
            panel["ticker"].astype(str).isin(news_tickers)
            & (as_of >= date_min)
            & (as_of <= date_max)
        ).sum()
    )
    n_rows = len(panel)
    return {
        "status": "measured",
        "path": str(news_path),
        "n_news_rows": len(news),
        "n_news_tickers": len(news_tickers),
        "n_panel_tickers": len(panel_tickers),
        "ticker_overlap": len(news_tickers & panel_tickers),
        "news_date_min": date_min,
        "news_date_max": date_max,
        "n_panel_rows": n_rows,
        "n_coverable_rows": coverable,
        "coverage_share": coverable / n_rows if n_rows else None,
    }


def market_coverage(prices_path: Path, panel_path: Path) -> dict[str, Any]:
    """Whether the configured index symbols exist in the price table at all."""
    if not prices_path.is_file() or not panel_path.is_file():
        return {
            "status": "not_measured",
            "reason": f"missing {prices_path} or {panel_path}",
        }
    prices = pq.read_table(prices_path, columns=["ticker", "date"]).to_pandas()
    symbols: dict[str, Any] = {}
    for symbol in ("^GSPC", "^VIX"):
        rows = prices.loc[prices["ticker"].astype(str) == symbol, "date"]
        symbols[symbol] = (
            {
                "n_rows": len(rows),
                "date_min": str(rows.min())[:10],
                "date_max": str(rows.max())[:10],
            }
            if len(rows)
            else {"n_rows": 0, "date_min": None, "date_max": None}
        )
    return {"status": "measured", "path": str(prices_path), "symbols": symbols}


def eval_ceiling(eval_json: Path) -> dict[str, Any]:
    """Strongest no-model baseline and the prompt's declared signal columns."""
    if not eval_json.is_file():
        return {"status": "not_measured", "reason": f"missing {eval_json}"}
    payload = read_json(eval_json)
    rows = payload.get("rows") or []
    baselines = [
        row
        for row in rows
        if row.get("path") in ("structured", "structured_matched", "text_baseline", "fused")
    ]
    best_auc = max(
        (row.get("auc") for row in baselines if row.get("auc") is not None), default=None
    )
    best_pr = max(
        (row.get("pr_auc") for row in baselines if row.get("pr_auc") is not None),
        default=None,
    )
    prompt = payload.get("prompt") or {}
    return {
        "status": "measured",
        "path": str(eval_json),
        "n_baseline_arms": len(baselines),
        "best_baseline_auc": best_auc,
        "best_baseline_pr_auc": best_pr,
        "base_rate": next((row.get("base_rate") for row in rows), None),
        "includes_structured_signals": prompt.get("includes_structured_signals"),
        "declared_signal_columns": len(prompt.get("structured_signals") or []),
        "chars_budget": prompt.get("chars_budget"),
    }


def assess(
    *,
    sft: dict[str, Any],
    panel: dict[str, Any],
    news: dict[str, Any],
    market: dict[str, Any],
    ceiling: dict[str, Any],
) -> dict[str, Any]:
    """Pure function: turn measured statistics into explicit, auditable verdicts."""
    checks: dict[str, dict[str, Any]] = {}
    if sft.get("status") != "measured":
        for key in (
            "label_imbalance",
            "n_train_positives",
            "positive_year_concentration",
            "prompt_signal_coverage",
            "news_block_coverage",
        ):
            checks[key] = _not_measured(sft.get("reason", "SFT train file not measured"))
    else:
        share = sft["dominant_score_share"]
        checks["label_imbalance"] = _check(
            share,
            MAX_DOMINANT_SHARE,
            "block" if share >= MAX_DOMINANT_SHARE else "ok",
            "a majority class above this share makes a constant answer loss-optimal",
        )
        n_pos = sft["n_positive"]
        checks["n_train_positives"] = _check(
            n_pos,
            MIN_TRAIN_POSITIVES,
            "block" if n_pos < MIN_TRAIN_POSITIVES else "ok",
            "the project floor only makes metrics computable; it does not imply balance",
        )
        pos_empty = sft["positive_empty_signal_block_share"]
        if pos_empty is None:
            checks["prompt_signal_coverage"] = _not_measured("no positive rows in train file")
        else:
            checks["prompt_signal_coverage"] = _check(
                pos_empty,
                MAX_EMPTY_SIGNAL_BLOCK_SHARE,
                "block" if pos_empty >= MAX_EMPTY_SIGNAL_BLOCK_SHARE else "ok",
                "share of positive rows whose signal block is empty",
            )
        concentration = sft["positive_top2_year_share"]
        if concentration is None:
            checks["positive_year_concentration"] = _not_measured("no positive rows")
        else:
            checks["positive_year_concentration"] = _check(
                concentration,
                0.60,
                "warn" if concentration >= 0.60 else "ok",
                "share of positives falling in the two busiest years",
            )
        checks["news_block_coverage"] = _check(
            sft["empty_news_share"],
            0.50,
            "warn" if sft["empty_news_share"] >= 0.50 else "ok",
            "share of training prompts with an empty NEWS block",
        )

    if panel.get("status") != "measured":
        checks["all_nan_signal_columns"] = _not_measured(panel.get("reason", "panel not measured"))
        checks["all_nan_market_columns"] = _not_measured(panel.get("reason", "panel not measured"))
    else:
        n_signal = len(panel["all_nan_signal_columns"])
        checks["all_nan_signal_columns"] = _check(
            n_signal,
            MAX_ALL_NAN_SIGNAL_COLUMNS,
            "block" if n_signal > MAX_ALL_NAN_SIGNAL_COLUMNS else "ok",
            "number of declared signal columns with zero observations",
        )
        n_market = len(panel["all_nan_market_columns"])
        checks["all_nan_market_columns"] = _check(
            n_market,
            MAX_ALL_NAN_SIGNAL_COLUMNS,
            "warn" if n_market > 0 else "ok",
            "number of market-context columns with zero observations",
        )

    if news.get("status") != "measured":
        checks["news_coverage"] = _not_measured(news.get("reason", "news not measured"))
    else:
        coverage = news["coverage_share"]
        checks["news_coverage"] = _check(
            coverage,
            MIN_NEWS_COVERAGE,
            "warn" if coverage < MIN_NEWS_COVERAGE else "ok",
            "share of panel rows reachable by the news source's tickers and dates",
        )

    if ceiling.get("status") != "measured":
        checks["baseline_ceiling"] = _not_measured(
            ceiling.get("reason", "eval report not measured")
        )
        checks["train_scoring_input_mismatch"] = _not_measured(
            ceiling.get("reason", "eval report not measured")
        )
    else:
        best = ceiling["best_baseline_auc"]
        if best is None:
            checks["baseline_ceiling"] = _not_measured("no baseline metrics in eval report")
        else:
            checks["baseline_ceiling"] = _check(
                best,
                BASELINE_AUC_FLOOR,
                "warn" if best < BASELINE_AUC_FLOOR else "ok",
                "strongest no-model baseline AUC; below this floor there is little ranking to learn",
            )
        if (
            sft.get("status") == "measured"
            and ceiling.get("includes_structured_signals") is True
            and ceiling.get("declared_signal_columns")
        ):
            empty = sft["empty_signal_block_share"]
            checks["train_scoring_input_mismatch"] = _check(
                empty,
                0.20,
                "block" if empty > 0.20 else "ok",
                "share of training prompts with an empty signal block while scoring declares all columns",
            )
        else:
            checks["train_scoring_input_mismatch"] = _not_measured(
                "SFT or scoring prompt metadata unavailable"
            )

    verdicts = [item["verdict"] for item in checks.values()]
    if "block" in verdicts:
        overall = "BLOCK"
        reason = "at least one hard data defect was measured"
    elif "not_measured" in verdicts:
        overall = "NOT_MEASURED"
        reason = "at least one check was not measured; refusing to fill it with an estimate"
    elif "warn" in verdicts:
        overall = "WARN"
        reason = "no hard defect, but measured coverage or baseline caveats remain"
    else:
        overall = "OK"
        reason = "all checks measured and within thresholds"

    return {
        "overall": overall,
        "reason": reason,
        "n_not_measured": verdicts.count("not_measured"),
        "n_block": verdicts.count("block"),
        "n_warn": verdicts.count("warn"),
        "checks": checks,
        "evidence": {
            "sft": sft,
            "panel": panel,
            "news": news,
            "market": market,
            "ceiling": ceiling,
        },
    }


def render_markdown(result: dict[str, Any]) -> str:
    sft = result["evidence"]["sft"]
    panel = result["evidence"]["panel"]
    news = result["evidence"]["news"]
    market = result["evidence"]["market"]
    ceiling = result["evidence"]["ceiling"]

    lines = [
        "# 训练数据基本面体检（零 GPU / 只读）",
        "",
        f"总判定：**{result['overall']}** —— "
        f"{ {'BLOCK': '至少一项硬缺陷已被测量', 'WARN': '无硬缺陷但有覆盖或基线警告', 'NOT_MEASURED': '至少一项未测量，拒绝用估计值填补', 'OK': '全部检查已测量且在阈值内'}[result['overall']] }。",
        f"硬缺陷 {result['n_block']} 项、警告 {result['n_warn']} 项、未测量 "
        f"{result['n_not_measured']} 项（未测量不等于失败）。",
        "",
        "## 1. 检查项（显示值即判定值）",
        "",
        "| check | value | threshold | verdict | 阈值含义 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for name, item in result["checks"].items():
        lines.append(
            f"| {name} | {_fmt(item['value'])} | {_fmt(item['threshold'])} | "
            f"{item['verdict']} | {item['why']} |"
        )

    lines += ["", "## 2. 训练目标", ""]
    if sft.get("status") == "measured":
        lines += [
            f"- train 行数 `{sft['n_rows']}`，正样本 `{sft['n_positive']}`，"
            f"多数类占比 `{_fmt(sft['dominant_score_share'])}`",
            f"- 信号块全空占比 `{_fmt(sft['empty_signal_block_share'])}`；"
            f"正样本里信号块全空 `{_fmt(sft['positive_empty_signal_block_share'])}`，"
            f"正样本信号条数中位数 `{_fmt(sft['positive_median_signals'])}`",
            f"- NEWS 块为空占比 `{_fmt(sft['empty_news_share'])}`；"
            f"正样本最集中的两个年份占比 `{_fmt(sft['positive_top2_year_share'])}`",
            f"- 正样本年份分布：`{json.dumps(sft['positive_years'], ensure_ascii=False)}`",
        ]
    else:
        lines.append(f"- 未测量：{sft.get('reason')}")

    lines += ["", "## 3. 面板特征覆盖率", ""]
    if panel.get("status") == "measured":
        lines += [
            f"- 面板行数 `{panel['n_rows']}`；恒空列 "
            f"`{json.dumps(panel['all_nan_columns'], ensure_ascii=False)}`",
            "",
            "| column | non-null / rows | share |",
            "| --- | --- | --- |",
        ]
        for name, info in panel["columns"].items():
            if info["status"] == "measured":
                lines.append(
                    f"| {name} | {info['non_null']} / {panel['n_rows']} | {_fmt(info['share'])} |"
                )
            else:
                lines.append(f"| {name} | not measured | not measured |")
    else:
        lines.append(f"- 未测量：{panel.get('reason')}")

    lines += ["", "## 4. 新闻与市场上下文源", ""]
    if news.get("status") == "measured":
        lines += [
            f"- `news.parquet` {news['n_news_rows']} 条 / {news['n_news_tickers']} 个 ticker，"
            f"日期 `{news['news_date_min']} .. {news['news_date_max']}`；"
            f"面板 {news['n_panel_tickers']} 个 ticker，重叠 {news['ticker_overlap']}",
            f"- ticker 与日期同时可覆盖 `{news['n_coverable_rows']} / {news['n_panel_rows']}` 行"
            f"（`{_fmt(news['coverage_share'])}`）",
        ]
    else:
        lines.append(f"- 新闻未测量：{news.get('reason')}")
    if market.get("status") == "measured":
        lines.append(f"- 指数价格：`{json.dumps(market['symbols'], ensure_ascii=False)}`")
    else:
        lines.append(f"- 指数价格未测量：{market.get('reason')}")

    lines += ["", "## 5. 无模型基线上界", ""]
    if ceiling.get("status") == "measured":
        lines += [
            f"- 最强基线 AUC `{_fmt(ceiling['best_baseline_auc'])}` / "
            f"PR-AUC `{_fmt(ceiling['best_baseline_pr_auc'])}`，"
            f"base rate `{_fmt(ceiling['base_rate'])}`",
            f"- 打分 prompt 声明 `{ceiling['declared_signal_columns']}` 列信号，"
            f"字符预算 `{_fmt(ceiling['chars_budget'])}`",
        ]
    else:
        lines.append(f"- 未测量：{ceiling.get('reason')}")

    lines += [
        "",
        "## 6. 这份报告不回答什么",
        "",
        "- 不重建面板或语料，不改任何已有产物的哈希与 manifest。",
        "- 不判断模型精度、量化、解码或 LoRA 超参是否有问题。",
        "- 不把「未测量」写成 0、False 或失败；缺失的输入会在上表里单列。",
        "- 跨 artifact 仍不可比：基线数字来自本次 `eval lora` 自拟合报告。",
        "",
    ]
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--panel", type=Path, default=Path("data/processed/wide_stage2_premarket/panel.parquet")
    )
    parser.add_argument("--news", type=Path, default=Path("data/raw/real/news.parquet"))
    parser.add_argument("--prices", type=Path, default=Path("data/raw/real/prices.parquet"))
    parser.add_argument(
        "--sft-dir", type=Path, default=Path("data/processed/sft_stage2_wide_seq4096")
    )
    parser.add_argument(
        "--eval-json",
        type=Path,
        default=Path("artifacts/lora-eval/full_wide_seq4096_4bit_both/lora_eval.json"),
    )
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/audit/data_fundamentals"))
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit 1 on BLOCK and 2 on NOT_MEASURED. Without it, a report is always written and exit is 0.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    sft = sft_stats(args.sft_dir)
    panel = panel_coverage(args.panel)
    news = news_coverage(args.news, args.panel)
    market = market_coverage(args.prices, args.panel)
    ceiling = eval_ceiling(args.eval_json)
    result = assess(sft=sft, panel=panel, news=news, market=market, ceiling=ceiling)
    result["inputs"] = {
        "panel": str(args.panel),
        "news": str(args.news),
        "prices": str(args.prices),
        "sft_dir": str(args.sft_dir),
        "eval_json": str(args.eval_json),
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "data_fundamentals.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (args.out_dir / "data_fundamentals.md").write_text(
        render_markdown(result) + "\n", encoding="utf-8"
    )
    print(
        f"overall={result['overall']} block={result['n_block']} "
        f"warn={result['n_warn']} not_measured={result['n_not_measured']} "
        f"out={args.out_dir}"
    )
    if args.strict and result["overall"] == "BLOCK":
        return 1
    if args.strict and result["overall"] == "NOT_MEASURED":
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
