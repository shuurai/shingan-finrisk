#!/usr/bin/env python
"""Does the route-1 information actually add anything to a structured model?

docs/13 section 1.4 left this explicitly unmeasured: the filing-event columns
separate tail_risk on the test block (univariate AUC 0.74/0.73) but barely on
train (0.51-0.54), and sentiment covers only 959 panel rows. A GPU retrain and
a 40-minute corpus rebuild are both premature until "does the extra information
change a model's ranking on the same rows?" has an answer.

This script answers it CPU-only, in one pass over the **written** panel (not an
in-memory rebuild — the disk panel is the artifact that was accepted, and a
second reconstruction would be a second result wearing the same name):

* Three variants, all fitted on the same observable train rows and scored on the
  same observable test rows, so every comparison is paired:
    - ``core``           — ratios + technical + text_counts, minus the 3 sentiment
      columns (the pre-route-1 information set)
    - ``core_sent``      — the same plus FinBERT sentiment aggregates
    - ``core_sent_events`` — the same plus the 6 filing-event columns
* Paired block-bootstrap differences (``core_sent - core`` = sentiment increment,
  ``core_sent_events - core_sent`` = event increment), with three-valued verdicts:
  a difference that could not be measured is ``None``, never ``False``.
* Per-year AUC of the full variant and of ``filing_gap_days`` alone, to check
  whether the test-block univariate strength is a regime effect rather than a
  transferable signal.
* Test-block permutation deltas for the 6 event columns — did the fitted model
  actually use them, or are they dead weight?

The numbers here are **within-script paired controls**, not replicas of the
published ``structured`` / ``fused`` rows (different feature matrix and fitting
path). Comparing them directly would be exactly the error the project's
comparability discipline forbids.

Usage::

    ./.venv/Scripts/python.exe scripts/audit_event_increment.py
    ./.venv/Scripts/python.exe scripts/audit_event_increment.py --model hist_gbdt \
        --out-dir artifacts/audit/event_increment/hist_gbdt
    ./.venv/Scripts/python.exe scripts/audit_event_increment.py --model hist_gbdt \
        --exclude-year 2020 --out-dir artifacts/audit/event_increment/hist_gbdt_no2020

Writes ``event_increment.md`` and ``event_increment.json`` under the output dir.
The three commands above form the acceptance chain: a linear model, the tree
family, and the tree family with the dominant regime year removed. All three
reported zero paired increment on the 2026-11-29 panel (docs/13 section 5).
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from shingan.data.schema import (  # noqa: E402
    FILING_EVENT_COLUMNS,
    RATIO_COLUMNS,
    TECHNICAL_COLUMNS,
    TEXT_COUNT_COLUMNS,
)
from shingan.eval.lora import paired_differences  # noqa: E402
from shingan.pipeline import label_split_frames  # noqa: E402

DEFAULT_PANEL = ROOT / "data" / "processed" / "panel.parquet"
DEFAULT_OUT = ROOT / "artifacts" / "audit" / "event_increment"
DEFAULT_LABEL = "tail_risk"

BASE_COLUMNS: tuple[str, ...] = (*RATIO_COLUMNS, *TECHNICAL_COLUMNS, *TEXT_COUNT_COLUMNS)
SENTIMENT_COLUMNS: tuple[str, ...] = (
    "sent_mean_30d",
    "sent_std_30d",
    "sent_neg_share_30d",
)
CORE_COLUMNS: tuple[str, ...] = tuple(c for c in BASE_COLUMNS if c not in SENTIMENT_COLUMNS)

VARIANTS: dict[str, tuple[str, ...]] = {
    "core": CORE_COLUMNS,
    "core_sent": BASE_COLUMNS,
    "core_sent_events": (*BASE_COLUMNS, *FILING_EVENT_COLUMNS),
}


def all_nan_columns(frame: pd.DataFrame, columns: tuple[str, ...]) -> list[str]:
    """Columns NaN on every row of ``frame``.

    ``SimpleImputer(strategy='median')`` silently *drops* such columns, shrinking
    the feature matrix without a trace. Every drop is therefore detected here and
    recorded in the artifact; a control that quietly lost a column is not a
    control. This is the same guard ``measure_text_upper_bound.py`` carries.
    """
    dropped: list[str] = []
    for column in columns:
        block = pd.to_numeric(frame[column], errors="coerce")
        if block.isna().all():
            dropped.append(column)
    return dropped


def numeric_matrix(frame: pd.DataFrame, columns: tuple[str, ...]) -> np.ndarray:
    """Raw numeric feature block, NaNs preserved for train-median imputation."""
    return frame.loc[:, list(columns)].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)


def fit_variant(
    train_frame: pd.DataFrame,
    y_train: np.ndarray,
    columns: tuple[str, ...],
    *,
    seed: int,
    kind: str = "logistic",
) -> dict[str, Any]:
    """Fit one arm; ``logistic`` imputes/scales, ``hist_gbdt`` consumes NaN natively.

    Two model families on the same rows: a linear LogReg that was the text-upper-
    bound control, and the project's own tree family (hist_gbdt). A zero increment
    under one could be "the wrong model"; under both it is evidence about the
    information, not the classifier.
    """
    from sklearn.ensemble import HistGradientBoostingClassifier

    dropped = all_nan_columns(train_frame, columns)
    used = [c for c in columns if c not in dropped]
    x_train = numeric_matrix(train_frame, tuple(used))
    if kind == "logistic":
        imputer = SimpleImputer(strategy="median").fit(x_train)
        scaler = StandardScaler().fit(imputer.transform(x_train))
        classifier = LogisticRegression(
            C=1.0, max_iter=2000, class_weight="balanced", solver="lbfgs", random_state=seed
        )
        classifier.fit(scaler.transform(imputer.transform(x_train)), y_train)
        return {
            "kind": kind,
            "columns": used,
            "dropped_all_nan": dropped,
            "imputer": imputer,
            "scaler": scaler,
            "classifier": classifier,
        }
    if kind == "hist_gbdt":
        model = HistGradientBoostingClassifier(
            max_iter=200,
            learning_rate=0.06,
            max_leaf_nodes=31,
            l2_regularization=1.0,
            class_weight="balanced",
            random_state=seed,
        )
        model.fit(x_train, y_train)
        return {
            "kind": kind,
            "columns": used,
            "dropped_all_nan": dropped,
            "classifier": model,
        }
    raise ValueError(f"unknown model kind {kind!r}")


def predict_scores(fitted: dict[str, Any], frame: pd.DataFrame) -> np.ndarray:
    """Score ``frame`` with a fitted arm; column order is part of the contract."""
    matrix = numeric_matrix(frame, tuple(fitted["columns"]))
    if fitted["kind"] == "logistic":
        transformed = fitted["scaler"].transform(fitted["imputer"].transform(matrix))
        return fitted["classifier"].predict_proba(transformed)[:, 1]
    return fitted["classifier"].predict_proba(matrix)[:, 1]


def permutation_delta(
    fitted: dict[str, Any], frame: pd.DataFrame, y: np.ndarray, column: str, *, seed: int
) -> float | None:
    """Drop in AUC when one column is shuffled on the test block.

    Returns None when the column was dropped from the fit (all-NaN on train) or
    the block cannot produce an AUC — unmeasured, not zero.
    """
    if column not in fitted["columns"]:
        return None
    base = roc_auc_score(y, predict_scores(fitted, frame))
    rng = np.random.default_rng(seed)
    shuffled = frame.copy()
    values = shuffled[column].to_numpy(copy=True)
    rng.shuffle(values)
    shuffled[column] = values
    perturbed = roc_auc_score(y, predict_scores(fitted, shuffled))
    return float(base - perturbed)


def fold_metrics(y: np.ndarray, scores: np.ndarray) -> dict[str, Any]:
    base = float(y.mean()) if len(y) else float("nan")
    return {
        "auc": round(float(roc_auc_score(y, scores)), 4),
        "pr_auc": round(float(average_precision_score(y, scores)), 4),
        "pr_lift": round(float(average_precision_score(y, scores) / base), 4) if base > 0 else None,
        "n_rows": int(len(y)),
        "n_positives": int(y.sum()),
    }


def per_year_table(
    panel: pd.DataFrame, label: str, scores: np.ndarray, index: pd.Index
) -> list[dict[str, Any]]:
    """Year-by-year AUC of the full variant and of filing_gap_days alone."""
    frame = panel.loc[index, ["as_of"]].copy()
    frame["y"] = panel.loc[index, f"label_{label}"].astype(int).to_numpy()
    frame["score"] = scores
    frame["gap"] = pd.to_numeric(panel.loc[index, "filing_gap_days"], errors="coerce").to_numpy()
    frame["year"] = pd.to_datetime(frame["as_of"]).dt.year
    rows: list[dict[str, Any]] = []
    for year, group in frame.groupby("year", sort=True):
        if group["y"].nunique() < 2:
            rows.append({"year": int(year), "n_rows": int(len(group)),
                         "n_positives": int(group["y"].sum()), "model_auc": None, "gap_auc": None})
            continue
        gap = group["gap"].dropna()
        gap_auc = None
        if len(gap) >= 10:
            gap_frame = group.loc[gap.index]
            if gap_frame["y"].nunique() == 2:
                gap_auc = round(float(roc_auc_score(gap_frame["y"], gap_frame["gap"])), 4)
        rows.append(
            {
                "year": int(year),
                "n_rows": int(len(group)),
                "n_positives": int(group["y"].sum()),
                "model_auc": round(float(roc_auc_score(group["y"], group["score"])), 4),
                "gap_auc": gap_auc,
            }
        )
    return rows


def paired_verdict(differences: list[dict[str, Any]], candidate: str, baseline: str) -> bool | None:
    """Three-valued: True only when the paired AUC CI excludes zero and is positive."""
    for record in differences:
        if record.get("a") == candidate and record.get("b") == baseline and record.get("metric") == "auc":
            estimate = record.get("estimate")
            crosses = record.get("crosses_zero")
            if estimate is None or crosses is None:
                return None
            return bool(crosses is False and float(estimate) > 0)
    return None


def sentiment_split_coverage(
    frames: dict[str, pd.DataFrame], label: str
) -> list[dict[str, Any]]:
    """Non-null rate of ``sent_mean_30d`` in each split, overall and in positives.

    A column can be non-NaN often enough to survive ``all_nan_columns`` yet be
    almost absent from the *training positives*. Reporting only the verdict
    would then let "no increment" be misread as "the feature is useless", when
    the truth may be "the train fold never saw it". This table makes that
    train/test asymmetry visible in the artifact itself.
    """
    out: list[dict[str, Any]] = []
    for split in ("train", "valid", "test"):
        frame = frames[split]
        mask = frame[f"label_mask_{label}"].astype(bool).to_numpy()
        positives = mask & (
            frame[f"label_{label}"].astype(float).fillna(0).to_numpy() > 0
        )
        non_null = frame["sent_mean_30d"].notna().to_numpy()
        out.append(
            {
                "split": split,
                "rows": int(len(frame)),
                "non_null_rows": int(non_null.sum()),
                "non_null_share": round(float(non_null.mean()), 4),
                "positives": int(positives.sum()),
                "positives_non_null": int((positives & non_null).sum()),
                "positives_non_null_share": (
                    round(float(non_null[positives].mean()), 4)
                    if positives.any()
                    else None
                ),
            }
        )
    return out


def render_markdown(payload: dict[str, Any]) -> str:
    verdict = payload["verdict"]
    lines = [
        "# Route-1 information increment — structured paired audit",
        "",
        f"*Generated {payload['date']} from `{payload['panel']}`. CPU-only, no weights "
        f"loaded. Label `{payload['label']}`, model `{payload['model']}`, excluded "
        f"test years `{payload['excluded_years'] or 'none'}`. All arms fitted on the "
        "same observable train rows and scored on the same observable test rows.*",
        "",
        f"Test positives are concentrated: **{payload['top_positive_year']}** holds "
        f"**{payload['top_positive_year_share_of_test_positives']}** of them.",
        "",
        "## Verdict (paired bootstrap, AUC)",
        "",
        f"* sentiment adds over core: **{verdict['sentiment_adds_auc']}** "
        "(`core_sent - core`)",
        f"* filing events add over core+sentiment: **{verdict['events_adds_auc']}** "
        "(`core_sent_events - core_sent`)",
        f"* both sources add over core: **{verdict['combined_adds_auc']}** "
        "(`core_sent_events - core`)",
        "",
        "`None` means not measurable — never read it as `False`. A `True` here is a "
        "paired within-script result, not a comparison with the published "
        "`structured` / `fused` rows (different feature matrix and fitting path).",
        "",
        "## Arms",
        "",
        "| arm | n_features | dropped_all_nan (train) | train AUC (in-sample) | test AUC | test PR-AUC | test PR lift |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name, arm in payload["arms"].items():
        lines.append(
            f"| {name} | {arm['n_features']} | {', '.join(arm['dropped_all_nan']) or 'none'} | "
            f"{arm['train_auc']} | {arm['test']['auc']} | {arm['test']['pr_auc']} | {arm['test']['pr_lift']} |"
        )
    lines += [
        "",
        "## Paired differences (candidate - baseline)",
        "",
        "| a | b | metric | estimate | CI low | CI high | crosses_zero |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for record in payload["paired_differences"]:
        lines.append(
            f"| {record['a']} | {record['b']} | {record['metric']} | {record['estimate']} | "
            f"{record['ci_low']} | {record['ci_high']} | {record['crosses_zero']} |"
        )
    lines += [
        "",
        "## Sentiment coverage by split (sent_mean_30d)",
        "",
        "The three sentiment aggregates are computed from the same 30-day news "
        "window, so one representative column is enough. A large train/test gap "
        "here means a null increment is about *exposure*, not about the signal.",
        "",
        "| split | rows | non-null rows | non-null share | positives | positives non-null | positives share |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in payload.get("sentiment_coverage", []):
        share = "n/a" if row["positives_non_null_share"] is None else row["positives_non_null_share"]
        lines.append(
            f"| {row['split']} | {row['rows']:,} | {row['non_null_rows']:,} | "
            f"{row['non_null_share']} | {row['positives']} | "
            f"{row['positives_non_null']} | {share} |"
        )
    lines += [
        "",
        "## Per-year AUC (full variant vs filing_gap_days alone)",
        "",
        "| year | n_rows | positives | model AUC | filing_gap_days AUC |",
        "| --- | --- | --- | --- | --- |",
    ]
    for row in payload["per_year"]:
        lines.append(
            f"| {row['year']} | {row['n_rows']} | {row['n_positives']} | "
            f"{row['model_auc']} | {row['gap_auc']} |"
        )
    lines += [
        "",
        "## Test-block permutation deltas for the event columns",
        "",
        "| column | AUC drop when shuffled |",
        "| --- | --- |",
    ]
    for column, value in payload["permutation_auc_drop"].items():
        lines.append(f"| {column} | {value} |")
    lines += [
        "",
        "## Notes",
        "",
        *[f"* {note}" for note in payload["notes"]],
        "",
    ]
    return "\n".join(lines)


def run(args: argparse.Namespace) -> dict[str, Any]:
    from shingan.cli import _load_stack

    project, _paths = _load_stack(
        config=None,
        data_config=args.data_config,
        eval_config=None,
        train_config=None,
        root=None,
    )
    block_days = project.labels.calendar_horizon_days(args.label)
    seed = int(project.project.seed)
    n_boot = int(project.eval.rolling.bootstrap_samples)

    panel = pd.read_parquet(args.panel)
    missing = [
        c
        for c in (*BASE_COLUMNS, *FILING_EVENT_COLUMNS, f"label_{args.label}",
                  f"label_mask_{args.label}", "split", "as_of")
        if c not in panel.columns
    ]
    if missing:
        raise SystemExit(f"panel {args.panel} is missing required columns: {missing}")
    frames = label_split_frames(panel, args.label)
    train_frame, valid_frame, test_frame = frames["train"], frames["valid"], frames["test"]
    excluded_rows = 0
    excluded_positives = 0
    if args.exclude_year:
        years = pd.to_datetime(test_frame["as_of"]).dt.year
        keep = ~years.isin(args.exclude_year)
        excluded_rows = int((~keep).sum())
        excluded_positives = int(
            test_frame.loc[~keep, f"label_{args.label}"].astype(int).sum()
        )
        test_frame = test_frame.loc[keep]
        print(
            f"excluded years {args.exclude_year}: {excluded_rows} test rows "
            f"({excluded_positives} positives) removed",
            flush=True,
        )
    y_train = train_frame[f"label_{args.label}"].astype(int).to_numpy()
    y_valid = valid_frame[f"label_{args.label}"].astype(int).to_numpy()
    y_test = test_frame[f"label_{args.label}"].astype(int).to_numpy()
    if min(len(np.unique(y_train)), len(np.unique(y_test))) < 2:
        raise SystemExit("train and test folds must each contain both classes")
    print(
        f"split: train={len(train_frame)}/{int(y_train.sum())} "
        f"valid={len(valid_frame)}/{int(y_valid.sum())} "
        f"test={len(test_frame)}/{int(y_test.sum())}",
        flush=True,
    )

    fitted: dict[str, dict[str, Any]] = {}
    scores: dict[str, np.ndarray] = {}
    arms: dict[str, Any] = {}
    for name, columns in VARIANTS.items():
        print(f"fitting {name} ({len(columns)} columns, {args.model})...", flush=True)
        model = fit_variant(train_frame, y_train, columns, seed=seed, kind=args.model)
        fitted[name] = model
        test_scores = predict_scores(model, test_frame)
        scores[name] = test_scores
        arms[name] = {
            "n_features": len(model["columns"]),
            "dropped_all_nan": model["dropped_all_nan"],
            "train_auc": round(float(roc_auc_score(y_train, predict_scores(model, train_frame))), 4),
            "test": fold_metrics(y_test, test_scores),
        }

    frame = pd.DataFrame(
        {
            "as_of": test_frame["as_of"].to_numpy(),
            "y_true": y_test,
            **scores,
        }
    )
    differences: list[dict[str, Any]] = []
    for candidate, baselines in (
        ("core_sent", ("core",)),
        ("core_sent_events", ("core_sent", "core")),
    ):
        differences.extend(
            paired_differences(
                frame,
                candidate=candidate,
                baselines=baselines,
                n_boot=n_boot,
                block_days=block_days,
                alpha=0.05,
                seed=seed,
            )
        )

    per_year = per_year_table(
        panel, args.label, scores["core_sent_events"], test_frame.index
    )
    permutation = {
        column: (
            None if (value := permutation_delta(
                fitted["core_sent_events"], test_frame, y_test, column, seed=seed
            )) is None else round(value, 4)
        )
        for column in FILING_EVENT_COLUMNS
    }
    # A test block whose positives live in one year cannot support a general
    # "the feature works" claim: the per-year table already shows whether the
    # univariate strength is concentrated. Record the concentration numerically
    # instead of leaving the reader to sum a column.
    year_frame = test_frame.assign(
        _year=pd.to_datetime(test_frame["as_of"]).dt.year
    )
    by_year = year_frame.groupby("_year")[f"label_{args.label}"].sum()
    top_year = int(by_year.idxmax()) if len(by_year) else None
    top_share = round(float(by_year.max() / max(int(y_test.sum()), 1)), 4) if len(by_year) else None
    verdict = {
        "sentiment_adds_auc": paired_verdict(differences, "core_sent", "core"),
        "events_adds_auc": paired_verdict(differences, "core_sent_events", "core_sent"),
        "combined_adds_auc": paired_verdict(differences, "core_sent_events", "core"),
    }
    payload = {
        "date": date.today().isoformat(),
        "panel": str(args.panel),
        "data_config": str(args.data_config),
        "label": args.label,
        "model": args.model,
        "excluded_years": list(args.exclude_year),
        "excluded_test_rows": excluded_rows,
        "excluded_test_positives": excluded_positives,
        "top_positive_year": top_year,
        "top_positive_year_share_of_test_positives": top_share,
        "split_counts": {name: len(frame_) for name, frame_ in frames.items()},
        "sentiment_coverage": sentiment_split_coverage(frames, args.label),
        "arms": arms,
        "paired_differences": differences,
        "per_year": per_year,
        "permutation_auc_drop": permutation,
        "verdict": verdict,
        "notes": [
            "within-script paired controls only; not replicas of the published "
            "structured/fused rows, which use a different feature matrix and fitting path",
            "the test block is 2020-2024; per-year AUC is descriptive and must not be "
            "used to select a variant (valid has too few positives to select on either)",
            "sentiment coverage is limited to the 30-day news-flow rows; absence of a "
            "sentiment increment is not evidence about a denser news feed; the "
            "by-split coverage table above quantifies how much of each fold ever "
            "saw a sentiment value",
            "a negative permutation delta means shuffling the column *improved* test "
            "AUC: the fitted direction for that column is harmful on the test block, "
            "which is a regime warning rather than a missing signal",
            "train in-sample AUC near 1.0 with test AUC near 0.55 is overfitting, kept "
            "visible on purpose: the arms are paired controls, not a claim that this "
            "classifier is the project's production model",
        ],
    }
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--panel", type=Path, default=DEFAULT_PANEL)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--label", default=DEFAULT_LABEL)
    parser.add_argument("--data-config", default="configs/data/stage2_wide.yaml")
    parser.add_argument("--model", choices=["logistic", "hist_gbdt"], default="logistic")
    parser.add_argument(
        "--exclude-year", type=int, action="append", default=[],
        help="drop a calendar year from the test block (repeatable); used to check "
        "whether a finding is one regime rather than a general one",
    )
    args = parser.parse_args(argv)

    payload = run(args)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    md_path = args.out_dir / "event_increment.md"
    md_path.write_text(render_markdown(payload), encoding="utf-8", newline="\n")
    json_path = args.out_dir / "event_increment.json"
    json_path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    print(f"wrote {md_path} and {json_path}")
    print(f"verdict: {payload['verdict']}")
    for name, arm in payload["arms"].items():
        print(f"  {name}: test AUC {arm['test']['auc']} (train in-sample {arm['train_auc']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
