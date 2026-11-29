"""Mutation tests for the text upper-bound measurement script.

Each guard in the script exists so a specific misreading cannot happen: a number
emitted for an unmeasurable corpus, a selection made on the test fold, a median
imputed from the scored fold back into the fit. Every test here breaks one of those
guards and asserts the script notices.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scripts.measure_text_upper_bound import (
    DEFAULT_VARIANTS,
    EmptyTrainingTextError,
    all_nan_signals,
    fit_combined,
    fit_variant,
    fold_metrics,
    predict_combined,
    predict_scores,
    predict_signals_only,
    select_on_valid,
    signal_matrix,
    truncate_docs,
)

NAMES = [spec["name"] for spec in DEFAULT_VARIANTS]


def test_variant_table_names_unique() -> None:
    # A duplicate name would silently overwrite a fitted variant in the orchestration.
    assert len(NAMES) == len(set(NAMES))
    assert "replica_baseline" in NAMES


def test_replica_spec_matches_published_baseline() -> None:
    # The anchor spec must be the published TextBaselineConfig: word (1,2), 50k,
    # min_df 2, C 1, platt, 40k chars. Any drift here breaks comparability.
    spec = dict(DEFAULT_VARIANTS[0])
    assert spec["analyzer"] == "word"
    assert spec["ngram"] == (1, 2)
    assert spec["max_features"] == 50_000
    assert spec["min_df"] == 2
    assert spec["C"] == 1.0
    assert spec["max_chars"] == 40_000


def test_truncate_docs_zero_keeps_whole_document() -> None:
    doc = "x" * 500
    assert truncate_docs([doc], 0) == [doc]


def test_truncate_docs_positive_truncates() -> None:
    doc = "x" * 500
    assert truncate_docs([doc], 100) == ["x" * 100]


def test_truncate_docs_rejects_negative() -> None:
    with pytest.raises(ValueError):
        truncate_docs(["abc"], -1)


def test_informative_text_ranks_above_chance() -> None:
    # Ten documents; "risk" marks positives. A fitted variant must recover the signal.
    rng = np.random.default_rng(11)
    filler = [f"word{rng.integers(0, 50)}" for _ in range(30)]
    docs = [
        " ".join(filler) + (" adverse risk event" if i % 2 else "steady growth")
        for i in range(40)
    ]
    y = np.array([i % 2 for i in range(40)])
    spec = {"analyzer": "word", "ngram": (1, 1), "max_features": 1000, "min_df": 1,
            "C": 1.0, "max_chars": 0}
    fitted = fit_variant(spec, docs[:30], y[:30], docs[30:], y[30:])
    valid_scores = predict_scores(fitted, docs[30:])
    metrics = fold_metrics(y[30:], valid_scores)
    assert metrics["auc"] > 0.9
    assert metrics["ks_direction"] == "positives_higher"


def test_empty_training_text_refuses_to_emit_numbers() -> None:
    # The guard: whitespace-only training text must raise, not collapse to a flat
    # score that would read as "measured, chance-level".
    y = np.array([0, 1] * 5)
    with pytest.raises(EmptyTrainingTextError):
        fit_variant(
            {"analyzer": "word", "ngram": (1, 1), "max_features": 100, "min_df": 1,
             "C": 1.0, "max_chars": 0},
            ["", " ", ""] * 5,
            y,
            ["a", "b"] * 5,
            y,
        )


def test_single_class_training_refuses() -> None:
    docs = ["alpha beta"] * 10
    with pytest.raises(EmptyTrainingTextError):
        fit_variant(
            {"analyzer": "word", "ngram": (1, 1), "max_features": 100, "min_df": 1,
             "C": 1.0, "max_chars": 0},
            docs,
            np.zeros(10, dtype=int),
            docs,
            np.zeros(10, dtype=int),
        )


def test_single_class_valid_leaves_raw_scores() -> None:
    # Platt cannot fit on one class; the variant must still score (raw), not crash.
    rng = np.random.default_rng(3)
    filler = [f"w{rng.integers(0, 20)}" for _ in range(20)]
    train_docs = ["risk heavy" if i % 2 else "calm seas" for i in range(20)]
    train_docs = [d + " " + " ".join(filler) for d in train_docs]
    y_train = np.array([i % 2 for i in range(20)])
    y_valid = np.zeros(20, dtype=int)  # single-class calibration fold
    spec = {"analyzer": "word", "ngram": (1, 1), "max_features": 100, "min_df": 1,
            "C": 1.0, "max_chars": 0}
    fitted = fit_variant(spec, train_docs, y_train, train_docs, y_valid)
    assert fitted["calibrator"] is None
    scores = predict_scores(fitted, train_docs)
    assert np.all(np.isfinite(scores))


def test_select_on_valid_uses_valid_not_test() -> None:
    # Variant A wins on valid; variant B wins on test. Selection must pick A —
    # the mutation is a test-fold selection, which would pick B.
    grid = [
        {"name": "a", "valid": {"auc": 0.60}, "test": {"auc": 0.50}},
        {"name": "b", "valid": {"auc": 0.55}, "test": {"auc": 0.70}},
    ]
    assert select_on_valid(grid)["name"] == "a"


def test_select_on_valid_tie_resolves_to_earlier_spec() -> None:
    grid = [
        {"name": "first", "valid": {"auc": 0.60}, "test": {"auc": 0.50}},
        {"name": "second", "valid": {"auc": 0.60}, "test": {"auc": 0.50}},
    ]
    assert select_on_valid(grid)["name"] == "first"


def test_select_on_valid_empty_grid_raises() -> None:
    with pytest.raises(ValueError):
        select_on_valid([])


@pytest.fixture()
def signal_panel() -> pd.DataFrame:
    rows = 40
    frame = pd.DataFrame(
        {
            "signal_a": np.where(np.arange(rows) % 2 == 0, 1.0, 2.0),
            "signal_b": np.arange(rows, dtype=float),
        },
        index=pd.RangeIndex(rows),
    )
    # punch holes in: the imputer must handle NaN, not crash on it
    frame.iloc[3, 0] = np.nan
    frame.iloc[7, 1] = np.nan
    return frame


def test_signal_matrix_imputes_and_keeps_shape(signal_panel: pd.DataFrame) -> None:
    matrix = signal_matrix(signal_panel, ["signal_a", "signal_b"], signal_panel.index)
    assert matrix.shape == (40, 2)
    # NaNs are preserved here on purpose: imputation with train-fold medians happens
    # in fit_combined. The contract is "holes survive the extraction untouched".
    assert np.isnan(matrix[3, 0]) and np.isnan(matrix[7, 1])
    finite = matrix[~np.isnan(matrix).any(axis=1)]
    assert np.isfinite(finite).all()


def test_signal_matrix_missing_column_raises(signal_panel: pd.DataFrame) -> None:
    # A signal name that is not in the panel must fail loudly: a silently dropped
    # column would change the information content of the control without a trace.
    with pytest.raises(KeyError):
        signal_matrix(signal_panel, ["signal_a", "not_a_column"], signal_panel.index)


def test_all_nan_signals_detects_only_full_columns() -> None:
    # The mutation this guards: SimpleImputer drops all-NaN columns silently, so the
    # detection must fire for a fully-missing column and stay quiet for one that has
    # a single finite value anywhere.
    frame = pd.DataFrame(
        {"empty": [np.nan] * 10, "sparse": [np.nan] * 9 + [1.0], "fine": range(10)},
        index=pd.RangeIndex(10),
    )
    assert all_nan_signals(frame, ["empty", "sparse", "fine"], frame.index) == ["empty"]


def test_predict_signals_only_matches_control_feature_count() -> None:
    # The mutation this guards: routing the control through the combined predictor
    # stacks a text column the fit never saw (the 12-vs-11 crash in the first run).
    rng = np.random.default_rng(7)
    n = 50
    y = (rng.random(n) < 0.5).astype(int)
    signals = np.column_stack([y * 1.0 + rng.normal(0, 1.0, n), rng.normal(0, 1.0, n)])
    text = np.clip(y * 0.6 + rng.normal(0, 0.2, n), 0, 1)
    combined = fit_combined(text, signals, y, text, signals, y)
    # a signals-only fit: reuse fit_combined's pieces via a zero-text degenerate is
    # not allowed; fit the classifier directly on standardized signals.
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    imputer = SimpleImputer(strategy="median")
    imputer.fit(signals)
    scaler = StandardScaler()
    scaler.fit(imputer.transform(signals))
    clf = LogisticRegression(max_iter=1000, class_weight="balanced", solver="lbfgs")
    clf.fit(scaler.transform(imputer.transform(signals)), y)
    fitted = {"classifier": clf, "imputer": imputer, "scaler": scaler, "calibrator": None}
    scores = predict_signals_only(fitted, signals)
    assert np.all(np.isfinite(scores))
    # a signals-only score must rank the same way as its own fit, not crash on a
    # stacked text column
    assert fold_metrics(y, scores)["auc"] > 0.8


def _combined_fixture() -> tuple[np.ndarray, ...]:
    rng = np.random.default_rng(5)
    n = 60
    y = (rng.random(n) < 0.5).astype(int)
    # text scores carry signal; signals carry independent signal; some NaNs
    text = np.clip(y * 0.6 + rng.normal(0, 0.2, n), 0, 1)
    signals = np.column_stack(
        [
            y * 1.0 + rng.normal(0, 1.0, n),
            rng.normal(0, 1.0, n),
        ]
    )
    signals[2, 0] = np.nan
    return text, signals, y


def test_combined_uses_both_information_sources() -> None:
    text, signals, y = _combined_fixture()
    fitted = fit_combined(text, signals, y, text, signals, y)
    scores = predict_combined(fitted, text, signals)
    metrics = fold_metrics(y, scores)
    assert metrics["auc"] > 0.9


def test_combined_handles_nan_signals() -> None:
    text, signals, y = _combined_fixture()
    signals = signals.copy()
    signals[:, 0] = np.nan  # an entirely missing column must impute, not crash
    fitted = fit_combined(text, signals, y, text, signals, y)
    scores = predict_combined(fitted, text, signals)
    assert np.all(np.isfinite(scores))


def test_fold_metrics_perfect_and_inverted_ranker() -> None:
    y = np.array([0, 0, 0, 1, 1, 1])
    perfect = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    metrics = fold_metrics(y, perfect)
    assert metrics["auc"] == 1.0
    assert metrics["ks_direction"] == "positives_higher"
    inverted = 1 - perfect
    assert fold_metrics(y, inverted)["auc"] == pytest.approx(0.0)
    assert fold_metrics(y, inverted)["ks_direction"] == "negatives_higher"


def test_fold_metrics_base_rate_and_counts() -> None:
    y = np.array([0, 0, 1])
    scores = np.array([0.2, 0.4, 0.6])
    metrics = fold_metrics(y, scores)
    assert metrics["n_rows"] == 3
    assert metrics["n_positives"] == 1
    assert metrics["base_rate"] == pytest.approx(1 / 3)
    assert metrics["pr_lift"] == pytest.approx(metrics["pr_auc"] / (1 / 3))
