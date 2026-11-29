#!/usr/bin/env python
"""Audit the filing-event features: coverage, univariate separation, increment.

Reads the processed panel and answers three questions about the
``filing_events`` group, in increasing order of importance:

1. **Coverage** — how many grid rows actually carry each feature. A flag that is
   NaN everywhere is a defect like the structurally-empty ``sent_mean_30d`` was;
   the audit prints the count rather than letting a downstream model silently
   drop the column.
2. **Univariate separation** — ROC AUC of each column against ``label_tail_risk``
   on the observable rows of each split block, with the direction stated. This is
   a ceiling, not a promise: a univariate AUC of 0.5 does not preclude
   multivariate value, and a good univariate AUC says nothing about increments.
3. **Increment over the base counts** — correlation of each delta/new column with
   the corresponding level column it was derived from (``going_concern_delta`` vs
   ``going_concern_hits``). A delta that is 0.99 correlated with its level adds a
   direction, not new information; that is worth knowing before a retrain.

Usage::

    ./.venv/Scripts/python.exe scripts/audit_filing_events.py
    ./.venv/Scripts/python.exe scripts/audit_filing_events.py --panel <path>

Writes ``artifacts/audit/filing_events/filing_events.md`` and a JSON payload next
to it. The markdown is the record; the JSON exists for diffing between runs.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from shingan.data.schema import FILING_EVENT_COLUMNS  # noqa: E402

DEFAULT_PANEL = ROOT / "data" / "processed" / "panel.parquet"
OUTPUT_DIR = ROOT / "artifacts" / "audit" / "filing_events"

#: Columns and the level column each was derived from; a missing entry means the
#: column is a level, not a change.
DERIVED_FROM: dict[str, str] = {
    "material_weakness_new": "material_weakness_flag",
    "going_concern_delta": "going_concern_hits",
    "restatement_delta": "restatement_hits",
}

SPLITS = ("train", "valid", "test")


def coverage(panel: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for column in FILING_EVENT_COLUMNS:
        series = panel[column]
        rows.append(
            {
                "column": column,
                "n_rows": int(len(panel)),
                "n_notna": int(series.notna().sum()),
                "share_notna": round(float(series.notna().mean()), 4),
                "n_nonzero": int((series.fillna(0) != 0).sum()),
                "mean": round(float(series.mean()), 4) if series.notna().any() else None,
                "std": round(float(series.std()), 4) if series.notna().sum() > 1 else None,
            }
        )
    return pd.DataFrame(rows)


def univariate_auc(panel: pd.DataFrame, label: str, mask: str) -> pd.DataFrame:
    rows = []
    for split in SPLITS:
        block = panel.loc[panel["split"] == split]
        observable = block.loc[block[mask].fillna(False).astype(bool)]
        y = observable[label].astype(int)
        if y.nunique() < 2:
            for column in FILING_EVENT_COLUMNS:
                rows.append({"split": split, "column": column, "auc": None, "direction": "n/a",
                             "n_positives": int(y.sum()), "n_rows": int(len(observable))})
            continue
        for column in FILING_EVENT_COLUMNS:
            pair = observable[[column]].assign(_y=y.values).dropna()
            if len(pair) < 10 or pair["_y"].nunique() < 2:
                rows.append({"split": split, "column": column, "auc": None,
                             "direction": "not measurable", "n_positives": int(y.sum()),
                             "n_rows": int(len(observable))})
                continue
            auc = roc_auc_score(pair["_y"], pair[column])
            rows.append(
                {
                    "split": split,
                    "column": column,
                    "auc": round(float(auc), 4),
                    "direction": "positives_higher" if auc >= 0.5 else "negatives_higher",
                    "n_positives": int(pair["_y"].sum()),
                    "n_rows": int(len(pair)),
                }
            )
    return pd.DataFrame(rows)


def increment_correlations(panel: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for change, level in DERIVED_FROM.items():
        pair = panel[[change, level]].dropna()
        if len(pair) < 10:
            rows.append({"change": change, "level": level, "pearson_r": None, "n": int(len(pair))})
            continue
        rows.append(
            {
                "change": change,
                "level": level,
                "pearson_r": round(float(pair[change].corr(pair[level])), 4),
                "n": int(len(pair)),
            }
        )
    return pd.DataFrame(rows)


def render_markdown(
    cov: pd.DataFrame, aucs: pd.DataFrame, incs: pd.DataFrame, panel_path: Path
) -> str:
    lines = [
        "# Filing-event features — coverage and univariate audit",
        "",
        f"*Generated {date.today().isoformat()} from `{panel_path}`. "
        "Univariate AUC against `label_tail_risk` on label-observable rows; it is a "
        "per-column ceiling, not a model result. A `not measurable` row means the "
        "block has fewer than 10 scored rows or one class — recorded, not hidden.*",
        "",
        "## Coverage",
        "",
        cov.to_markdown(index=False),
        "",
        "## Univariate AUC by split",
        "",
        aucs.pivot_table(index="column", columns="split", values="auc", dropna=False)
        .reindex(columns=SPLITS)
        .to_markdown(),
        "",
        "Directions and row counts (test block):",
        "",
        aucs.loc[aucs["split"] == "test", ["column", "auc", "direction", "n_positives", "n_rows"]]
        .to_markdown(index=False),
        "",
        "## Increment over the derived-from level columns",
        "",
        incs.to_markdown(index=False),
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--panel", type=Path, default=DEFAULT_PANEL)
    parser.add_argument("--label", default="label_tail_risk")
    args = parser.parse_args(argv)

    panel = pd.read_parquet(args.panel)
    missing = [c for c in FILING_EVENT_COLUMNS if c not in panel.columns]
    if missing:
        raise SystemExit(
            f"panel {args.panel} lacks the filing-event columns {missing}; rebuild "
            "with a builder that computes them (step 4.5) before auditing."
        )
    mask = f"label_mask_{args.label.removeprefix('label_')}"

    cov = coverage(panel)
    aucs = univariate_auc(panel, args.label, mask)
    incs = increment_correlations(panel)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    markdown = render_markdown(cov, aucs, incs, args.panel)
    md_path = OUTPUT_DIR / "filing_events.md"
    md_path.write_text(markdown, encoding="utf-8", newline="\n")
    payload = {
        "date": date.today().isoformat(),
        "panel": str(args.panel),
        "coverage": cov.to_dict(orient="records"),
        "univariate_auc": aucs.to_dict(orient="records"),
        "increment_correlations": incs.to_dict(orient="records"),
    }
    json_path = OUTPUT_DIR / "filing_events.json"
    json_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(md_path)
    print(cov.to_string(index=False))
    print(aucs.pivot_table(index="column", columns="split", values="auc", dropna=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
