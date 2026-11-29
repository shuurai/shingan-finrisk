"""Measure the extractable-signal upper bound of the filing text the LoRA sees.

Answers docs/09 section 27.16 question 3 with CPU-only models: does the *text* carry
more ranking signal than the published TF-IDF baseline (AUC 0.5670 on the wide-pool
test block) can extract? A grid of TF-IDF configurations is fitted on the same train
fold, calibrated on the same valid fold and scored on the same test block the
`eval lora` artifacts use, so every number is directly comparable with the published
table. A variant is *selected* on valid AUC; the grid table on test is exploratory
and labelled as such in the report.

Design discipline (docs/09 §21 onward):

* same input, same split, same metrics as the published artifact — no new scoring
  surface;
* selection on valid, report on test once, grid shown with both columns so a reader
  can see the selection was not done on test;
* a combined variant (text + the twelve raw prompt signal columns) is fitted next to
  a twelve-column-only control, so "does text add over structured signals?" has a
  paired answer rather than a cross-artifact one;
* every guard here is mutation-tested (see tests/test_measure_text_upper_bound.py).
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

#: Variants are selected by valid AUC; ties resolve to the earlier spec, so the
#: order of this table is part of the result definition.
DEFAULT_VARIANTS: tuple[dict[str, Any], ...] = (
    # The published baseline configuration, refitted on this exact split: the anchor
    # every delta is measured against. Its test AUC must reproduce 0.5670.
    {"name": "replica_baseline", "analyzer": "word", "ngram": (1, 2), "max_features": 50_000,
     "min_df": 2, "C": 1.0, "max_chars": 40_000},
    {"name": "word_11_40k", "analyzer": "word", "ngram": (1, 1), "max_features": 50_000,
     "min_df": 2, "C": 1.0, "max_chars": 40_000},
    {"name": "word_13_40k", "analyzer": "word", "ngram": (1, 3), "max_features": 50_000,
     "min_df": 2, "C": 1.0, "max_chars": 40_000},
    {"name": "word_12_c05_40k", "analyzer": "word", "ngram": (1, 2), "max_features": 50_000,
     "min_df": 2, "C": 0.5, "max_chars": 40_000},
    {"name": "word_12_c4_40k", "analyzer": "word", "ngram": (1, 2), "max_features": 50_000,
     "min_df": 2, "C": 4.0, "max_chars": 40_000},
    {"name": "word_12_200k_40k", "analyzer": "word", "ngram": (1, 2), "max_features": 200_000,
     "min_df": 2, "C": 1.0, "max_chars": 40_000},
    # The prompt budget the LoRA actually saw: does the extra 34k characters of
    # filing text beyond 5,982 hold signal the model never got?
    {"name": "word_12_5982", "analyzer": "word", "ngram": (1, 2), "max_features": 50_000,
     "min_df": 2, "C": 1.0, "max_chars": 5_982},
    {"name": "word_12_full", "analyzer": "word", "ngram": (1, 2), "max_features": 50_000,
     "min_df": 2, "C": 1.0, "max_chars": 0},
    {"name": "char_24_40k", "analyzer": "char_wb", "ngram": (2, 4), "max_features": 100_000,
     "min_df": 5, "C": 1.0, "max_chars": 40_000},
    {"name": "char_35_5982", "analyzer": "char_wb", "ngram": (3, 5), "max_features": 100_000,
     "min_df": 5, "C": 1.0, "max_chars": 5_982},
    {"name": "char_35_full", "analyzer": "char_wb", "ngram": (3, 5), "max_features": 100_000,
     "min_df": 5, "C": 1.0, "max_chars": 0},
)


class EmptyTrainingTextError(ValueError):
    """The training fold holds no text; an upper bound cannot be measured on it."""


def truncate_docs(texts: Sequence[str], max_chars: int) -> list[str]:
    """Cut documents at ``max_chars``; ``0`` means the document is used whole."""
    if max_chars < 0:
        raise ValueError(f"max_chars must be >= 0, got {max_chars}")
    return [
        ("" if text is None else str(text))[: max_chars] if max_chars else ("" if text is None else str(text))
        for text in texts
    ]


def fit_variant(
    spec: dict[str, Any],
    train_docs: Sequence[str],
    y_train: np.ndarray,
    valid_docs: Sequence[str],
    y_valid: np.ndarray,
) -> dict[str, Any]:
    """Fit one TF-IDF + balanced LogReg variant; returns scores for both folds.

    Mirrors ``TextBaselineModel`` (sublinear tf, ``class_weight='balanced'``,
    liblinear) with the analyzer freed from the word-only config, and Platt scaling
    on the valid fold. A single-class valid fold leaves the raw scores in place
    rather than fitting a one-class calibrator.
    """
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    train_docs = list(truncate_docs(train_docs, int(spec["max_chars"])))
    valid_docs = list(truncate_docs(valid_docs, int(spec["max_chars"])))
    y_train = np.asarray(y_train, dtype=int).ravel()
    y_valid = np.asarray(y_valid, dtype=int).ravel()
    if not any(doc.strip() for doc in train_docs):
        raise EmptyTrainingTextError(
            "the training fold holds no text; the text upper bound is unmeasurable, "
            "not zero — refuse to emit a number for it"
        )
    vectorizer = TfidfVectorizer(
        analyzer=str(spec["analyzer"]),
        ngram_range=tuple(int(v) for v in spec["ngram"]),
        max_features=int(spec["max_features"]),
        min_df=int(spec["min_df"]),
        sublinear_tf=True,
    )
    matrix_train = vectorizer.fit_transform(train_docs)
    matrix_valid = vectorizer.transform(valid_docs)
    if len(np.unique(y_train)) < 2:
        raise EmptyTrainingTextError(
            f"the training fold holds {int(y_train.sum())} positive(s); no ranking "
            "model can be fitted on a single class"
        )
    classifier = LogisticRegression(
        C=float(spec["C"]), max_iter=2000, class_weight="balanced", solver="liblinear"
    )
    classifier.fit(matrix_train, y_train)
    raw_valid = classifier.predict_proba(matrix_valid)[:, 1]
    calibrator = _platt(raw_valid, y_valid)
    return {
        "spec": dict(spec),
        "vectorizer": vectorizer,
        "classifier": classifier,
        "calibrator": calibrator,
        "vocabulary_size": int(len(vectorizer.vocabulary_)),
    }


def _platt(raw_valid: np.ndarray, y_valid: np.ndarray) -> Any | None:
    """Platt scaling on the valid fold; ``None`` when valid is single-class."""
    from sklearn.linear_model import LogisticRegression

    if len(np.unique(y_valid)) < 2:
        return None
    eps = 1e-6
    clipped = np.clip(raw_valid, eps, 1 - eps)
    logits = np.log(clipped / (1 - clipped)).reshape(-1, 1)
    calibrator = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
    calibrator.fit(logits, y_valid)
    return calibrator


def predict_scores(fitted: dict[str, Any], docs: Sequence[str]) -> np.ndarray:
    """Score documents with a fitted variant, applying the valid-fold calibrator."""
    docs = list(truncate_docs(docs, int(fitted["spec"]["max_chars"])))
    matrix = fitted["vectorizer"].transform(docs)
    raw = fitted["classifier"].predict_proba(matrix)[:, 1]
    calibrator = fitted["calibrator"]
    if calibrator is None:
        return np.asarray(raw, dtype=float)
    eps = 1e-6
    clipped = np.clip(raw, eps, 1 - eps)
    logits = np.log(clipped / (1 - clipped)).reshape(-1, 1)
    return np.asarray(calibrator.predict_proba(logits)[:, 1], dtype=float)


def fold_metrics(y_true: np.ndarray, scores: np.ndarray) -> dict[str, Any]:
    """The published metric set, on one fold."""
    from shingan.eval.metrics import (
        average_precision,
        average_precision_lift,
        capture_at_fraction,
        ks_direction,
        ks_statistic,
        roc_auc,
    )

    y_true = np.asarray(y_true, dtype=int).ravel()
    base_rate = float(y_true.mean())
    pr = float(average_precision(y_true, scores))
    return {
        "n_rows": int(len(y_true)),
        "n_positives": int(y_true.sum()),
        "base_rate": base_rate,
        "auc": float(roc_auc(y_true, scores)),
        "pr_auc": pr,
        "pr_lift": float(pr / base_rate) if base_rate > 0 else None,
        "ks": float(ks_statistic(y_true, scores)),
        "ks_direction": str(ks_direction(y_true, scores)),
        "capture_at_5pct": float(capture_at_fraction(y_true, scores, 0.05)),
    }


def select_on_valid(grid: list[dict[str, Any]]) -> dict[str, Any]:
    """Pick the valid-AUC argmax; ties resolve to the earlier spec in the table."""
    if not grid:
        raise ValueError("the grid is empty; there is nothing to select from")
    best = grid[0]
    for row in grid[1:]:
        if row["valid"]["auc"] > best["valid"]["auc"]:
            best = row
    return best


def signal_matrix(panel: pd.DataFrame, columns: Sequence[str], index: pd.Index) -> np.ndarray:
    """Raw numeric signal columns for ``index``; NaNs are preserved, not imputed.

    Imputation happens downstream in :func:`fit_combined`, whose medians come from
    the train fold only. Keeping NaNs here means a scored fold's missing values can
    never silently leak a scored-fold statistic back into the fit.
    """
    block = panel.loc[index, list(columns)].apply(pd.to_numeric, errors="coerce")
    return block.to_numpy(dtype=float)


def all_nan_signals(panel: pd.DataFrame, columns: Sequence[str], index: pd.Index) -> list[str]:
    """Signal columns that are NaN on *every* row of the given (train) index.

    ``SimpleImputer(strategy='median')`` drops all-NaN columns silently, which would
    shrink the control's feature set without a trace. Detecting them up front means
    the drop is a recorded decision, not a silent degradation.
    """
    dropped: list[str] = []
    for column in columns:
        block = pd.to_numeric(panel.loc[index, column], errors="coerce")
        if block.isna().all():
            dropped.append(column)
    return dropped


def fit_combined(
    text_train: np.ndarray,
    signals_train: np.ndarray,
    y_train: np.ndarray,
    text_valid: np.ndarray,
    signals_valid: np.ndarray,
    y_valid: np.ndarray,
) -> dict[str, Any]:
    """Stack calibrated text scores with the twelve raw signal columns in one LogReg.

    The text contribution enters as a *score* (one column), not as its vocabulary —
    this asks "do the two information sources combine?" rather than re-running the
    bag of words at higher dimension. Signal columns are standardized with train
    statistics; NaNs are imputed with train medians.
    """
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    y_train = np.asarray(y_train, dtype=int).ravel()
    y_valid = np.asarray(y_valid, dtype=int).ravel()
    imputer = SimpleImputer(strategy="median")
    imputer.fit(signals_train)
    scaler = StandardScaler()
    scaler.fit(imputer.transform(signals_train))

    def _signals(block: np.ndarray) -> np.ndarray:
        return scaler.transform(imputer.transform(block))

    def _stack(text: np.ndarray, signals: np.ndarray) -> np.ndarray:
        return np.column_stack([text.reshape(-1, 1), signals])

    if len(np.unique(y_train)) < 2:
        raise EmptyTrainingTextError(
            "the combined fit needs two classes in the training fold"
        )
    classifier = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced", solver="lbfgs")
    classifier.fit(_stack(text_train, _signals(signals_train)), y_train)
    raw_valid = classifier.predict_proba(_stack(text_valid, _signals(signals_valid)))[:, 1]
    return {
        "classifier": classifier,
        "imputer": imputer,
        "scaler": scaler,
        "calibrator": _platt(raw_valid, y_valid),
    }


def predict_combined(fitted: dict[str, Any], text: np.ndarray, signals: np.ndarray) -> np.ndarray:
    """Score a fold with a fitted combined model."""
    signals = fitted["scaler"].transform(fitted["imputer"].transform(signals))
    stacked = np.column_stack([np.asarray(text).reshape(-1, 1), signals])
    raw = fitted["classifier"].predict_proba(stacked)[:, 1]
    calibrator = fitted["calibrator"]
    if calibrator is None:
        return np.asarray(raw, dtype=float)
    eps = 1e-6
    clipped = np.clip(raw, eps, 1 - eps)
    logits = np.log(clipped / (1 - clipped)).reshape(-1, 1)
    return np.asarray(calibrator.predict_proba(logits)[:, 1], dtype=float)


def predict_signals_only(fitted: dict[str, Any], signals: np.ndarray) -> np.ndarray:
    """Score a fold with the signals-only control — no text column is stacked.

    The control is fitted on signal columns alone; routing its prediction through
    :func:`predict_combined` would stack a text column the fit never saw and crash
    on feature count (or worse, silently misalign).
    """
    signals = fitted["scaler"].transform(fitted["imputer"].transform(signals))
    raw = fitted["classifier"].predict_proba(signals)[:, 1]
    calibrator = fitted["calibrator"]
    if calibrator is None:
        return np.asarray(raw, dtype=float)
    eps = 1e-6
    clipped = np.clip(raw, eps, 1 - eps)
    logits = np.log(clipped / (1 - clipped)).reshape(-1, 1)
    return np.asarray(calibrator.predict_proba(logits)[:, 1], dtype=float)


# -- orchestration ---------------------------------------------------------


def run(args: argparse.Namespace) -> dict[str, Any]:
    from shingan.cli import _load_stack
    from shingan.data.builder import build_panel
    from shingan.eval.lora import paired_differences
    from shingan.pipeline import label_split_frames, text_inputs

    project, _paths = _load_stack(
        config=None,
        data_config=args.data_config,
        eval_config=None,
        train_config=args.train_config,
        root=None,
    )
    print("building panel (minutes; wide pool ~30 min)...", flush=True)
    build = build_panel(project, write=False)
    panel = build.panel
    frames = label_split_frames(panel, args.label)
    texts = text_inputs(panel, build, project, args.label)

    train_frame, valid_frame, test_frame = frames["train"], frames["valid"], frames["test"]
    y = {
        "train": train_frame[f"label_{args.label}"].astype(int).to_numpy(),
        "valid": valid_frame[f"label_{args.label}"].astype(int).to_numpy(),
        "test": test_frame[f"label_{args.label}"].astype(int).to_numpy(),
    }
    docs = {
        "train": texts.loc[train_frame.index].tolist(),
        "valid": texts.loc[valid_frame.index].tolist(),
        "test": texts.loc[test_frame.index].tolist(),
    }
    print(
        f"split: train={len(train_frame)}/pos={int(y['train'].sum())} "
        f"valid={len(valid_frame)}/pos={int(y['valid'].sum())} "
        f"test={len(test_frame)}/pos={int(y['test'].sum())}",
        flush=True,
    )

    grid: list[dict[str, Any]] = []
    fitted_by_name: dict[str, dict[str, Any]] = {}
    scores_by_name: dict[str, np.ndarray] = {}
    for spec in DEFAULT_VARIANTS:
        name = spec["name"]
        print(f"fitting {name}...", flush=True)
        fitted = fit_variant(spec, docs["train"], y["train"], docs["valid"], y["valid"])
        valid_scores = predict_scores(fitted, docs["valid"])
        test_scores = predict_scores(fitted, docs["test"])
        grid.append(
            {
                "name": name,
                "spec": dict(spec),
                "vocabulary_size": fitted["vocabulary_size"],
                "valid": fold_metrics(y["valid"], valid_scores),
                "test": fold_metrics(y["test"], test_scores),
            }
        )
        fitted_by_name[name] = fitted
        scores_by_name[name] = test_scores

    selected = select_on_valid(grid)
    selected_name = selected["name"]
    print(f"selected on valid: {selected_name} (valid AUC {selected['valid']['auc']:.4f})", flush=True)

    # Combined: selected text variant + the raw signal columns, against a
    # signals-only control on the same rows. Text enters as one score column.
    # All-NaN train columns are dropped explicitly (recorded), because
    # SimpleImputer would otherwise silently shrink the feature set — sent_mean_30d
    # is NaN on every train row with this panel (news.sentiment is None corpus-wide).
    from shingan.data.builder import PROMPT_SIGNAL_COLUMNS as ALL_SIGNAL_COLUMNS

    dropped = all_nan_signals(panel, ALL_SIGNAL_COLUMNS, train_frame.index)
    signal_columns = [c for c in ALL_SIGNAL_COLUMNS if c not in dropped]
    print(
        f"signal columns: {len(signal_columns)} used, {len(dropped)} dropped "
        f"(all-NaN on train): {dropped}",
        flush=True,
    )
    signals_by_fold = {
        "train": signal_matrix(panel, signal_columns, train_frame.index),
        "valid": signal_matrix(panel, signal_columns, valid_frame.index),
        "test": signal_matrix(panel, signal_columns, test_frame.index),
    }
    text_valid_scores = predict_scores(fitted_by_name[selected_name], docs["valid"])
    combined = fit_combined(
        predict_scores(fitted_by_name[selected_name], docs["train"]),
        signals_by_fold["train"],
        y["train"],
        text_valid_scores,
        signals_by_fold["valid"],
        y["valid"],
    )
    # The text score the combined model sees at fit time is the *valid* fold's
    # calibrated score used for its own calibration — so the text column is in-sample
    # on train and calibration folds by construction. This is stated in the report:
    # the combined row is an optimistic bound on "text + signals", not an unbiased one.
    #
    # The control is the same machinery minus the text column: twelve raw signal
    # columns only, imputed with train medians, standardized with train statistics.
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    imputer = SimpleImputer(strategy="median")
    imputer.fit(signals_by_fold["train"])
    scaler = StandardScaler()
    scaler.fit(imputer.transform(signals_by_fold["train"]))
    signals_only = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced", solver="lbfgs")
    signals_only.fit(scaler.transform(imputer.transform(signals_by_fold["train"])), y["train"])
    raw_valid = signals_only.predict_proba(scaler.transform(imputer.transform(signals_by_fold["valid"])))[:, 1]
    control_fitted = {
        "classifier": signals_only,
        "imputer": imputer,
        "scaler": scaler,
        "calibrator": _platt(raw_valid, y["valid"]),
    }
    combined_test = predict_combined(
        combined,
        scores_by_name[selected_name],
        signals_by_fold["test"],
    )
    control_test = predict_signals_only(control_fitted, signals_by_fold["test"])

    block_days = project.labels.calendar_horizon_days(args.label)
    seed = project.project.seed
    n_boot = project.eval.rolling.bootstrap_samples
    frame = pd.DataFrame(
        {
            "as_of": test_frame["as_of"],
            "y_true": y["test"],
            "selected_text": scores_by_name[selected_name],
            "replica_baseline": scores_by_name["replica_baseline"],
            "combined_text_signals": combined_test,
            "signals12_only": control_test,
        }
    )
    differences: list[dict[str, Any]] = []
    for candidate, baselines in (
        ("selected_text", ("replica_baseline",)),
        ("combined_text_signals", ("signals12_only", "replica_baseline")),
    ):
        for baseline in baselines:
            differences.extend(
                paired_differences(
                    frame,
                    candidate=candidate,
                    baselines=(baseline,),
                    n_boot=n_boot,
                    block_days=block_days,
                    alpha=0.05,
                    seed=seed,
                )
            )

    combined_rows = {
        "combined_text_signals": fold_metrics(y["test"], combined_test),
        "signals12_only": fold_metrics(y["test"], control_test),
    }
    verdict = {
        "selected_variant": selected_name,
        "selection_fold": "valid",
        # paired_differences keys its records as a=candidate / b=baseline
        "beats_replica_baseline_paired": any(
            d["a"] == "selected_text"
            and d["b"] == "replica_baseline"
            and d["metric"] == "auc"
            and d["crosses_zero"] is False
            and float(d["estimate"]) > 0
            for d in differences
        ),
        "text_adds_over_signals_paired": any(
            d["a"] == "combined_text_signals"
            and d["b"] == "signals12_only"
            and d["metric"] == "auc"
            and d["crosses_zero"] is False
            and float(d["estimate"]) > 0
            for d in differences
        ),
    }
    payload = {
        "label": args.label,
        "data_config": str(args.data_config),
        "split_counts": {name: len(f) for name, f in frames.items()},
        "signal_columns_dropped_all_nan": dropped,
        "signal_columns_used": len(signal_columns),
        "grid": grid,
        "selected": selected,
        "combined": combined_rows,
        "paired_differences": differences,
        "verdict": verdict,
        "notes": [
            "the combined row is an optimistic bound: its text column is the selected "
            "variant's own valid-calibrated score, in-sample on the calibration fold",
            "signals12_only uses the raw prompt signal columns (all-NaN train columns "
            f"dropped and recorded: {dropped}), not the pipeline's engineered "
            "structured features; it is a paired control for the combined row, not a "
            "replica of the published `structured` row",
            "the grid table on test is exploratory; selection was done on valid",
        ],
    }
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-config", type=Path, default=Path("configs/data/stage2_wide.yaml"))
    parser.add_argument("--train-config", type=Path, default=Path("configs/train/qlora_qwen3_14b_seq4096.yaml"))
    parser.add_argument("--label", default="tail_risk")
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/audit/text_upper_bound"))
    args = parser.parse_args(argv)

    payload = run(args)
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "text_upper_bound.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )
    (out_dir / "text_upper_bound.md").write_text(render_markdown(payload), encoding="utf-8")
    print(f"wrote {out_dir / 'text_upper_bound.md'}", flush=True)
    return 0


def _fmt(value: Any) -> str:
    """Four decimals, or the honest ``n/a`` when a bootstrap produced nothing."""
    return f"{float(value):.4f}" if value is not None else "n/a"


def render_markdown(payload: dict[str, Any]) -> str:
    """The report: verdict first, grid table, combined control, paired differences."""
    lines: list[str] = []
    verdict = payload["verdict"]
    selected = payload["selected"]
    lines.append("# Text upper bound measurement")
    lines.append("")
    lines.append(f"label: `{payload['label']}` — data config `{payload['data_config']}`")
    lines.append("")
    lines.append("## Verdict")
    lines.append("")
    lines.append(f"* selected on **valid**: `{verdict['selected_variant']}` "
                 f"(test AUC {selected['test']['auc']:.4f}, PR lift {selected['test']['pr_lift']:.3f})")
    lines.append(f"* beats published baseline (paired, AUC CI): **{verdict['beats_replica_baseline_paired']}**")
    lines.append(f"* text adds over 12 signals (paired, AUC CI): **{verdict['text_adds_over_signals_paired']}**")
    lines.append("")
    lines.append("## Grid (selection on valid; test column is exploratory)")
    lines.append("")
    lines.append("| variant | vocab | valid AUC | test AUC | test PR-AUC | test lift | KS | KS dir | capture@5% |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for row in payload["grid"]:
        t, v = row["test"], row["valid"]
        lines.append(
            f"| {row['name']} | {row['vocabulary_size']:,} | {v['auc']:.4f} | {t['auc']:.4f} "
            f"| {t['pr_auc']:.4f} | {t['pr_lift']:.3f} | {t['ks']:.4f} | {t['ks_direction']} "
            f"| {t['capture_at_5pct']:.3f} |"
        )
    lines.append("")
    lines.append("## Combined control (same test rows)")
    lines.append("")
    lines.append("| arm | AUC | PR-AUC | lift | KS | KS dir |")
    lines.append("| --- | --- | --- | --- | --- | --- |")
    for name, m in payload["combined"].items():
        lines.append(
            f"| {name} | {m['auc']:.4f} | {m['pr_auc']:.4f} | {m['pr_lift']:.3f} "
            f"| {m['ks']:.4f} | {m['ks_direction']} |"
        )
    lines.append("")
    lines.append("## Paired differences (bootstrap, block = block_days)")
    lines.append("")
    lines.append("| candidate | baseline | metric | estimate | CI | crosses zero |")
    lines.append("| --- | --- | --- | --- | --- | --- |")
    for d in payload["paired_differences"]:
        lines.append(
            f"| {d['a']} | {d['b']} | {d['metric']} | {_fmt(d['estimate'])} "
            f"| [{_fmt(d['ci_low'])}, {_fmt(d['ci_high'])}] | {d['crosses_zero']} |"
        )
    lines.append("")
    lines.append("## Notes")
    lines.append("")
    for note in payload["notes"]:
        lines.append(f"* {note}")
    lines.append("")
    return "\n".join(lines)


__all__ = [
    "DEFAULT_VARIANTS",
    "EmptyTrainingTextError",
    "all_nan_signals",
    "fit_combined",
    "fit_variant",
    "fold_metrics",
    "predict_combined",
    "predict_scores",
    "predict_signals_only",
    "select_on_valid",
    "signal_matrix",
    "truncate_docs",
]

if __name__ == "__main__":
    raise SystemExit(main())
