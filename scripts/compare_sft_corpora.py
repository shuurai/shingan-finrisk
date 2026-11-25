#!/usr/bin/env python3
"""Compare two SFT corpora directory-by-directory after a rebuild.

The project rule is "hash first, then reconcile": a rebuilt corpus must not be
trusted just because the command exited zero. This script diffs the two corpora
on the measurements that caused the constant-output result -- supervision
balance, signal-block coverage, NEWS-block coverage -- and records per-file
SHA-256 so the archived corpus can be shown to be untouched.

Read-only, CPU-only, no GPU and no model weights.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

try:
    from scripts.audit_data_fundamentals import sft_stats
except ModuleNotFoundError:  # direct execution puts scripts/ on sys.path[0]
    from audit_data_fundamentals import sft_stats

FILES: tuple[str, ...] = ("train.jsonl", "valid.jsonl", "manifest.json")
_MEASURES: tuple[tuple[str, str], ...] = (
    ("n_rows", "rows"),
    ("n_positive", "positives"),
    ("dominant_score_share", "majority class share"),
    ("empty_signal_block_share", "empty signal block share"),
    ("positive_empty_signal_block_share", "positive empty signal share"),
    ("positive_median_signals", "positive median signal lines"),
    ("empty_news_share", "empty NEWS share"),
    ("positive_top2_year_share", "positive top-2-year share"),
)


def _fmt(value: Any) -> str:
    if value is None:
        return "not measured"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inspect(directory: Path) -> dict[str, Any]:
    stats = sft_stats(directory)
    hashes = {name: sha256(directory / name) for name in FILES}
    manifest_path = directory / "manifest.json"
    manifest: dict[str, Any] = {}
    if manifest_path.is_file():
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest = {
            "character_budget": raw.get("character_budget"),
            "max_seq_length": raw.get("max_seq_length"),
            "include_news": raw.get("include_news"),
            "train_config": raw.get("train_config") or (raw.get("data") or {}).get("train_config"),
            "prompts_truncated": raw.get("prompts_truncated"),
            "per_label": raw.get("per_label"),
            "sources": (raw.get("data") or {}).get("sources"),
        }
    return {"status": stats.get("status"), "stats": stats, "hashes": hashes, "manifest": manifest}


def compare(left: dict[str, Any], right: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    ls, rs = left["stats"], right["stats"]
    for key, label in _MEASURES:
        lv = ls.get(key) if ls.get("status") == "measured" else None
        rv = rs.get(key) if rs.get("status") == "measured" else None
        if lv is None or rv is None:
            verdict = "not_measured"
            delta = None
        else:
            delta = rv - lv
            verdict = "changed" if abs(delta) > 1e-9 else "unchanged"
        rows.append(
            {
                "key": key,
                "label": label,
                "left": lv,
                "right": rv,
                "delta": delta,
                "verdict": verdict,
            }
        )
    return rows


def render_markdown(left_path: Path, right_path: Path, result: dict[str, Any]) -> str:
    lines = [
        "# SFT 语料重建对比",
        "",
        f"- 归档：`{left_path}`",
        f"- 重建：`{right_path}`",
        "",
        "## 1. 关键测量（显示值即记录值）",
        "",
        "| measure | archived | rebuilt | delta | verdict |",
        "| --- | --- | --- | --- | --- |",
    ]
    for row in result["comparison"]:
        lines.append(
            f"| {row['label']} | {_fmt(row['left'])} | {_fmt(row['right'])} | "
            f"{_fmt(row['delta'])} | {row['verdict']} |"
        )
    lines += [
        "",
        "## 2. 逐文件 SHA-256",
        "",
        "| file | archived | rebuilt | same |",
        "| --- | --- | --- | --- |",
    ]
    for name in FILES:
        a = result["left"]["hashes"].get(name)
        b = result["right"]["hashes"].get(name)
        same = "not measured" if a is None or b is None else ("yes" if a == b else "no")
        lines.append(f"| {name} | {a or 'not measured'} | {b or 'not measured'} | {same} |")
    lines += [
        "",
        "## 3. manifest 关键字段",
        "",
        "| field | archived | rebuilt |",
        "| --- | --- | --- |",
    ]
    for key in (
        "character_budget",
        "max_seq_length",
        "include_news",
        "train_config",
        "prompts_truncated",
        "sources",
    ):
        lines.append(
            f"| {key} | {_fmt(result['left']['manifest'].get(key))} | "
            f"{_fmt(result['right']['manifest'].get(key))} |"
        )
    lines += [
        "",
        "## 4. 刻意不回答的事",
        "",
        "- 不判断重建后的语料是否值得重训；那是 `audit_data_fundamentals.py --strict` 的职责。",
        "- 不修改任何语料、不覆盖归档、不重算模型指标。",
        "- 未测量项保持 `not_measured`，不用 0 或 False 填补。",
        "",
    ]
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--left", type=Path, required=True, help="Archived corpus directory.")
    parser.add_argument("--right", type=Path, required=True, help="Rebuilt corpus directory.")
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/audit/corpus_rebuild"))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    left, right = inspect(args.left), inspect(args.right)
    result = {
        "inputs": {"left": str(args.left), "right": str(args.right)},
        "left": left,
        "right": right,
        "comparison": compare(left, right),
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "corpus_rebuild.json").write_bytes(
        (json.dumps(result, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    )
    (args.out_dir / "corpus_rebuild.md").write_bytes(
        (render_markdown(args.left, args.right, result) + "\n").encode("utf-8")
    )
    changed = [row["key"] for row in result["comparison"] if row["verdict"] == "changed"]
    missing = [row["key"] for row in result["comparison"] if row["verdict"] == "not_measured"]
    print(f"changed={changed} not_measured={missing} out={args.out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
