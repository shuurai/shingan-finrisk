#!/usr/bin/env python3
"""Verify a panel rebuild after a news-table change.

Why this exists: a coverage *ceiling* (``audit_news_coverage.py``) counts raw
articles by UTC date, but the authoritative number is what actually landed in
the rebuilt panel's ``n_news_30d`` / ``sent_mean_30d`` columns -- those are
computed by ``build_panel`` with ``published <= as_of`` (midnight cutoff) and
after syndication de-duplication. This script reads only the written panel and
a pre-change archive, and answers four questions without a second in-memory
rebuild:

1. Did the row set / splits / positive counts change? They must not: changing a
   news table may only change *values*, never which decisions exist.
2. How many rows, and how many observable positives, now have a real
   ``sent_mean_30d`` value, by split? This is the measured coverage, not the
   ceiling.
3. Do ``n_news_30d > 0`` and ``sent_mean_30d.notna()`` agree? A disagreement is
   a defect (a scored article that produced no count, or a count with no score).
4. Is the sentiment column structurally empty anywhere (the old hard defect)?

Writes ``news_rebuild.md`` / ``news_rebuild.json`` under ``--out-dir``.

Usage::

    ./.venv/Scripts/python.exe scripts/verify_news_rebuild.py
    ./.venv/Scripts/python.exe scripts/verify_news_rebuild.py \
        --panel data/processed/panel.parquet \
        --archive data/processed/panel_pre_wide_news_archive.parquet
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

KEY_COLUMNS = ("ticker", "as_of")
REQUIRED = (
    "ticker", "as_of", "split", "label_tail_risk", "label_mask_tail_risk",
    "n_news_30d", "sent_mean_30d",
)


def split_table(panel: pd.DataFrame) -> list[dict]:
    """Measured coverage per split, overall and among observable positives."""
    mask = panel["label_mask_tail_risk"].astype(bool)
    positives = mask & (panel["label_tail_risk"].astype(float).fillna(0) > 0)
    count_rows = panel["n_news_30d"].fillna(0) > 0
    scored = panel["sent_mean_30d"].notna()
    out: list[dict] = []
    for split in sorted(panel["split"].astype(str).unique()):
        s = panel["split"].astype(str) == split
        out.append(
            {
                "split": split,
                "rows": int(s.sum()),
                "observable": int((s & mask).sum()),
                "positives": int((s & positives).sum()),
                "news_count_positive_rows": int((s & count_rows).sum()),
                "sentiment_non_null_rows": int((s & scored).sum()),
                "sentiment_non_null_positives": int((s & positives & scored).sum()),
                "count_vs_score_disagreement": int((s & (count_rows != scored)).sum()),
            }
        )
    return out


def compare_keys(new: pd.DataFrame, old: pd.DataFrame) -> dict:
    """Row-set identity on (ticker, as_of), plus split and positive counts."""
    def keys(frame: pd.DataFrame) -> set[tuple[str, str]]:
        return set(
            map(
                tuple,
                frame[list(KEY_COLUMNS)].astype(str).to_numpy().tolist(),
            )
        )

    nk, ok = keys(new), keys(old)
    mask_new = new["label_mask_tail_risk"].astype(bool)
    mask_old = old["label_mask_tail_risk"].astype(bool)
    return {
        "new_rows": int(len(new)),
        "old_rows": int(len(old)),
        "keys_only_in_new": len(nk - ok),
        "keys_only_in_old": len(ok - nk),
        "keys_identical": nk == ok,
        "new_positives": int(
            (mask_new & (new["label_tail_risk"].astype(float).fillna(0) > 0)).sum()
        ),
        "old_positives": int(
            (mask_old & (old["label_tail_risk"].astype(float).fillna(0) > 0)).sum()
        ),
        "split_counts_new": new["split"].astype(str).value_counts().to_dict(),
        "split_counts_old": old["split"].astype(str).value_counts().to_dict(),
    }


def audit(panel: pd.DataFrame, archive: pd.DataFrame) -> dict:
    missing = [c for c in REQUIRED if c not in panel.columns]
    if missing:
        raise SystemExit(f"panel is missing required columns: {missing}")
    missing_old = [c for c in REQUIRED if c not in archive.columns]
    if missing_old:
        raise SystemExit(f"archive is missing required columns: {missing_old}")

    key_check = compare_keys(panel, archive)
    splits = split_table(panel)
    total_observable = int(panel["label_mask_tail_risk"].astype(bool).sum())
    total_positives = sum(row["positives"] for row in splits)
    scored_rows = int(panel["sent_mean_30d"].notna().sum())
    verdict = {
        "row_set_preserved": bool(key_check["keys_identical"]),
        "positives_preserved": key_check["new_positives"] == key_check["old_positives"],
        "sentiment_structurally_empty": scored_rows == 0,
        "count_vs_score_agrees": all(
            row["count_vs_score_disagreement"] == 0 for row in splits
        ),
    }
    return {
        "date": date.today().isoformat(),
        "key_check": key_check,
        "splits": splits,
        "totals": {
            "rows": int(len(panel)),
            "observable": total_observable,
            "positives": total_positives,
            "sentiment_non_null_rows": scored_rows,
            "sentiment_non_null_share": round(scored_rows / max(len(panel), 1), 4),
            "sentiment_non_null_positives": sum(
                row["sentiment_non_null_positives"] for row in splits
            ),
        },
        "verdict": verdict,
    }


def render(payload: dict) -> str:
    k = payload["key_check"]
    t = payload["totals"]
    v = payload["verdict"]
    lines = [
        "# News rebuild verification (measured panel columns)",
        "",
        f"*Generated {payload['date']}. Reads the written panel and its archive; "
        "no in-memory rebuild. Coverage here is ``sent_mean_30d.notna()``, "
        "which is what the model actually sees -- not the raw-article ceiling.*",
        "",
        "## Verdict",
        "",
        f"- row set preserved: **{v['row_set_preserved']}** "
        f"({k['new_rows']:,} vs {k['old_rows']:,} rows; "
        f"keys only in new/old = {k['keys_only_in_new']}/{k['keys_only_in_old']})",
        f"- positives preserved: **{v['positives_preserved']}** "
        f"({k['new_positives']} vs {k['old_positives']})",
        f"- sentiment structurally empty: **{v['sentiment_structurally_empty']}**",
        f"- n_news_30d > 0 agrees with sentiment non-null: **{v['count_vs_score_agrees']}**",
        "",
        f"Measured coverage: **{t['sentiment_non_null_rows']:,}/{t['rows']:,}** rows "
        f"({t['sentiment_non_null_share']}), and "
        f"**{t['sentiment_non_null_positives']}/{t['positives']}** observable positives.",
        "",
        "## By split",
        "",
        "| split | rows | observable | positives | n_news_30d>0 | sent non-null | sent non-null positives | disagreements |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in payload["splits"]:
        lines.append(
            f"| {row['split']} | {row['rows']:,} | {row['observable']:,} | "
            f"{row['positives']} | {row['news_count_positive_rows']:,} | "
            f"{row['sentiment_non_null_rows']:,} | "
            f"{row['sentiment_non_null_positives']} | "
            f"{row['count_vs_score_disagreement']} |"
        )
    lines += [
        "",
        "## Reading guide",
        "",
        "- A `False` on row set / positives preserved is a hard blocker: a news "
        "table change must never create or delete decision rows.",
        "- A disagreement between the count and the score means some articles "
        "were counted but carried no sentiment (or vice versa); investigate "
        "before quoting any coverage number.",
        "- The train/test split of this table is the exposure check for the "
        "paired-increment verdict: if train positives rarely have a score while "
        "test positives usually do, a null increment is about exposure, not "
        "about the signal.",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--panel", type=Path, default=ROOT / "data" / "processed" / "panel.parquet")
    parser.add_argument(
        "--archive", type=Path,
        default=ROOT / "data" / "processed" / "panel_pre_wide_news_archive.parquet",
    )
    parser.add_argument(
        "--out-dir", type=Path,
        default=ROOT / "artifacts" / "audit" / "news_rebuild",
    )
    args = parser.parse_args(argv)
    for path in (args.panel, args.archive):
        if not path.is_file():
            raise SystemExit(f"table not found: {path}")

    panel = pd.read_parquet(args.panel)
    archive = pd.read_parquet(args.archive)
    payload = audit(panel, archive)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "news_rebuild.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (args.out_dir / "news_rebuild.md").write_text(render(payload), encoding="utf-8")
    print(f"wrote {args.out_dir / 'news_rebuild.md'}")
    print(f"verdict: {payload['verdict']}")
    print(
        f"coverage: {payload['totals']['sentiment_non_null_rows']:,}/"
        f"{payload['totals']['rows']:,} rows, positives "
        f"{payload['totals']['sentiment_non_null_positives']}/"
        f"{payload['totals']['positives']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
