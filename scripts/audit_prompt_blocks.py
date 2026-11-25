#!/usr/bin/env python3
"""Audit what a TRAINING prompt actually contains, block by block.

The scoring prompt declares twelve ``STRUCTURED_SIGNALS`` columns. This script
measures, for every SFT row, which of those columns are really rendered, whether
their values vary at all, whether the empty blocks were caused by the character
budget (``truncate_context`` step 3) or by the panel having no observation, and
whether the NEWS block carries anything. It never loads model weights.

All checks keep a three-valued semantic: a missing field is ``not measured`` and
is never filled with zero or False. Read-only, CPU-only.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

BLOCK_RES: dict[str, re.Pattern[str]] = {
    "signals": re.compile(r"<STRUCTURED_SIGNALS>(.*?)</STRUCTURED_SIGNALS>", re.S),
    "filings": re.compile(r"<FILING_EXCERPTS>(.*?)</FILING_EXCERPTS>", re.S),
    "news": re.compile(r"<NEWS>(.*?)</NEWS>", re.S),
}


def declared_columns() -> tuple[str, ...] | None:
    """The scoring prompt's contract, read from the builder (single source of truth).

    Returns None (not measured) if the package is unavailable, rather than a
    hard-coded list that could silently drift away from the prompt.
    """
    try:
        from shingan.data.builder import PROMPT_SIGNAL_COLUMNS
    except ImportError:
        return None
    return tuple(PROMPT_SIGNAL_COLUMNS)


def block_text(user: str, name: str) -> str | None:
    match = BLOCK_RES[name].search(user)
    return match.group(1).strip() if match else None


def signal_lines(text: str, allowed: tuple[str, ...] | None) -> dict[str, str]:
    """Parse ``key: value`` lines; unknown keys are ignored but counted separately."""
    parsed: dict[str, str] = {}
    for line in text.splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        key, value = key.strip(), value.strip()
        if key and (allowed is None or key in allowed):
            parsed[key] = value
    return parsed


def _share(numerator: int, denominator: int) -> float | None:
    return None if denominator == 0 else numerator / denominator


def audit(sft_dir: Path, split: str, declared: tuple[str, ...] | None) -> dict[str, Any]:
    path = sft_dir / f"{split}.jsonl"
    if not path.is_file():
        return {"status": "not_measured", "reason": f"missing {path}"}

    n_rows = 0
    n_missing_user = 0
    n_missing_label = 0
    n_missing_truncated = 0
    empty_signal = 0
    empty_signal_and_truncated = 0
    empty_signal_without_truncation = 0
    empty_signal_unknown_truncation = 0
    positive_rows = 0
    positive_empty_signal = 0
    news_nonempty = 0
    news_meta_positive_block_empty = 0
    column_counts: dict[str, int] = dict.fromkeys(declared or (), 0)
    column_values: dict[str, set[str]] = {key: set() for key in (declared or ())}
    unexpected_keys: dict[str, int] = {}
    filing_lengths: list[int] = []
    user_lengths: list[int] = []
    nonempty_signal_line_counts: list[int] = []

    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            n_rows += 1
            row = json.loads(line)
            messages = row.get("messages") or []
            user = next((m.get("content") for m in messages if m.get("role") == "user"), None)
            if user is None:
                n_missing_user += 1
                continue
            user_lengths.append(len(user))
            meta = row.get("meta") or {}
            label = meta.get("label_binary")
            truncated = meta.get("truncated")
            if label is None:
                n_missing_label += 1
            if truncated is None:
                n_missing_truncated += 1
            is_positive = label in (1, 1.0, True, "1", "1.0")
            if is_positive:
                positive_rows += 1

            signal_text = block_text(user, "signals")
            if signal_text is None:
                empty_signal += 1
                empty_signal_unknown_truncation += 1
                continue
            parsed = signal_lines(signal_text, declared)
            for key, value in parsed.items():
                if key in column_counts:
                    column_counts[key] += 1
                    column_values[key].add(value)
                else:
                    unexpected_keys[key] = unexpected_keys.get(key, 0) + 1
            if not parsed:
                empty_signal += 1
                if is_positive:
                    positive_empty_signal += 1
                if truncated is True:
                    empty_signal_and_truncated += 1
                elif truncated is False:
                    empty_signal_without_truncation += 1
                else:
                    empty_signal_unknown_truncation += 1
            else:
                nonempty_signal_line_counts.append(len(parsed))

            filing_text = block_text(user, "filings")
            filing_lengths.append(len(filing_text or ""))
            news_text = block_text(user, "news")
            if news_text:
                news_nonempty += 1
            elif isinstance(meta.get("n_news"), (int, float)) and meta["n_news"] > 0:
                news_meta_positive_block_empty += 1

    present = [k for k, n in column_counts.items() if n > 0]
    absent = [k for k, n in column_counts.items() if n == 0]
    constant = [k for k in present if len(column_values[k]) == 1]
    varying = [k for k in present if len(column_values[k]) > 1]

    if declared is None:
        verdict: bool | None = None
        verdict_reason = "declared columns not measured; refusing to guess the prompt contract"
    elif n_rows == 0:
        verdict = None
        verdict_reason = "no rows measured; refusing to judge an empty corpus"
    elif not varying:
        verdict = False
        verdict_reason = (
            "no declared signal column has more than one observed value; the signal "
            "block cannot rank two rows (this says nothing about model capability)"
        )
    else:
        verdict = None
        verdict_reason = (
            "no negative finding; a positive claim would need a model-level measurement"
        )

    return {
        "status": "measured",
        "inputs": {"sft_dir": str(sft_dir), "split": split},
        "declared_columns": list(declared) if declared is not None else None,
        "n_rows": n_rows,
        "n_missing_user": n_missing_user,
        "n_missing_label": n_missing_label,
        "n_missing_truncated": n_missing_truncated,
        "empty_signal_block": {
            "n": empty_signal,
            "share": _share(empty_signal, n_rows),
            "caused_by_truncation": empty_signal_and_truncated,
            "not_caused_by_truncation": empty_signal_without_truncation,
            "truncation_unknown": empty_signal_unknown_truncation,
        },
        "positive": {
            "n": positive_rows if n_missing_label == 0 else None,
            "n_empty_signal": positive_empty_signal if n_missing_label == 0 else None,
            "empty_signal_share": (
                _share(positive_empty_signal, positive_rows) if n_missing_label == 0 else None
            ),
        },
        "columns": {
            "present": present,
            "absent": absent,
            "constant": constant,
            "varying": varying,
            "row_counts": column_counts,
            "distinct_value_counts": {k: len(v) for k, v in column_values.items()},
        },
        "unexpected_signal_keys": unexpected_keys,
        "news": {
            "n_nonempty_block": news_nonempty,
            "share": _share(news_nonempty, n_rows),
            "n_meta_positive_but_block_empty": news_meta_positive_block_empty,
        },
        "lengths": {
            "filing_chars_median": (
                sorted(filing_lengths)[len(filing_lengths) // 2] if filing_lengths else None
            ),
            "user_chars_median": (
                sorted(user_lengths)[len(user_lengths) // 2] if user_lengths else None
            ),
            "nonempty_signal_line_counts": {
                "n": len(nonempty_signal_line_counts),
                "median": (
                    sorted(nonempty_signal_line_counts)[len(nonempty_signal_line_counts) // 2]
                    if nonempty_signal_line_counts
                    else None
                ),
            },
        },
        "verdict": {
            "prompt_has_discriminative_signals": verdict,
            "reason": verdict_reason,
        },
    }


def _fmt(value: Any) -> str:
    if value is None:
        return "not measured"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.4f}"
    if isinstance(value, (list, tuple)):
        return ", ".join(str(v) for v in value) if value else "(none)"
    return str(value)


def render_markdown(result: dict[str, Any]) -> str:
    if result["status"] != "measured":
        return f"# 训练 prompt 块体检\n\n状态：`{result['status']}`；原因：{result['reason']}\n"
    es = result["empty_signal_block"]
    pos = result["positive"]
    col = result["columns"]
    news = result["news"]
    lines = [
        "# 训练 prompt 块体检",
        "",
        f"- 语料：`{result['inputs']['sft_dir']}`；split `{result['inputs']['split']}`",
        f"- 行数 `{result['n_rows']}`；缺 user 轮 `{result['n_missing_user']}`、"
        f"缺 label `{result['n_missing_label']}`、缺 truncated `{result['n_missing_truncated']}`",
        "",
        "## 1. 声明的 12 列 vs 实际渲染（显示值即记录值）",
        "",
        "| item | value |",
        "| --- | --- |",
        f"| declared | {_fmt(result['declared_columns'])} |",
        f"| present | {_fmt(col['present'])} |",
        f"| absent | {_fmt(col['absent'])} |",
        f"| constant | {_fmt(col['constant'])} |",
        f"| varying | {_fmt(col['varying'])} |",
        "",
        "每列出现行数 / 不同值数：",
        "",
        "| column | rows | distinct values |",
        "| --- | --- | --- |",
    ]
    for key in result["declared_columns"] or []:
        lines.append(
            f"| {key} | {col['row_counts'].get(key, 0)} | "
            f"{col['distinct_value_counts'].get(key, 0)} |"
        )
    lines += [
        "",
        "## 2. 空信号块的归因",
        "",
        "| measure | value |",
        "| --- | --- |",
        f"| empty signal blocks | {es['n']} / {result['n_rows']} ({_fmt(es['share'])}) |",
        f"| empty and truncated | {es['caused_by_truncation']} |",
        f"| empty but NOT truncated | {es['not_caused_by_truncation']} |",
        f"| truncation flag missing | {es['truncation_unknown']} |",
        f"| positive rows | {_fmt(pos['n'])} |",
        f"| positive with empty signals | {_fmt(pos['n_empty_signal'])} "
        f"({_fmt(pos['empty_signal_share'])}) |",
        "",
        "## 3. 新闻与长度",
        "",
        "| measure | value |",
        "| --- | --- |",
        f"| NEWS block non-empty | {news['n_nonempty_block']} / {result['n_rows']} "
        f"({_fmt(news['share'])}) |",
        f"| meta.n_news > 0 but NEWS block empty | {news['n_meta_positive_but_block_empty']} |",
        f"| filing chars (median) | {_fmt(result['lengths']['filing_chars_median'])} |",
        f"| user chars (median) | {_fmt(result['lengths']['user_chars_median'])} |",
        f"| non-empty signal blocks / median lines | "
        f"{result['lengths']['nonempty_signal_line_counts']['n']} / "
        f"{_fmt(result['lengths']['nonempty_signal_line_counts']['median'])} |",
        "",
        "## 4. 判定",
        "",
        f"- `prompt_has_discriminative_signals` = "
        f"`{_fmt(result['verdict']['prompt_has_discriminative_signals'])}`",
        f"- 理由：{result['verdict']['reason']}",
        "",
        "刻意不回答：不判断模型能力、不判断重训是否值得、不改任何语料。",
        "",
    ]
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sft-dir", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "valid"), default="train")
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/audit/prompt_blocks"))
    parser.add_argument(
        "--declared-columns",
        default=None,
        help="Comma-separated override; by default read from shingan.data.builder.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.declared_columns is not None:
        declared = tuple(k.strip() for k in args.declared_columns.split(",") if k.strip())
    else:
        declared = declared_columns()
    result = audit(args.sft_dir, args.split, declared)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"prompt_blocks_{args.split}"
    (args.out_dir / f"{stem}.json").write_bytes(
        (json.dumps(result, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    )
    (args.out_dir / f"{stem}.md").write_bytes((render_markdown(result) + "\n").encode("utf-8"))
    print(
        f"status={result['status']} rows={result.get('n_rows')} "
        f"verdict={result.get('verdict', {}).get('prompt_has_discriminative_signals')} "
        f"out={args.out_dir}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
