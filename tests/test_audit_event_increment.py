"""Mutation tests for scripts/audit_event_increment.py.

The guarantees pinned here are the ones the verdict rests on: an all-NaN column
is recorded rather than silently dropped, the arms differ only in their declared
columns, a constant event column cannot create an "increment", verdicts stay
three-valued, and --exclude-year really removes rows.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "audit_event_increment.py"
spec = importlib.util.spec_from_file_location("audit_event_increment", SCRIPT)
mod = importlib.util.module_from_spec(spec)
sys.modules.setdefault("audit_event_increment", mod)
spec.loader.exec_module(mod)

SEED = 7


def make_panel(path: Path, *, n_train: int = 300, n_test: int = 200, n_valid: int = 80) -> Path:
    rng = np.random.default_rng(SEED)
    columns = list(mod.BASE_COLUMNS) + list(mod.FILING_EVENT_COLUMNS)
    total = n_train + n_valid + n_test
    frame = pd.DataFrame(rng.normal(size=(total, len(columns))), columns=columns)
    # One informative column so all arms have something to fit; the rest is noise.
    labels = np.zeros(total, dtype=int)
    for offset, size, n_pos in ((0, n_train, 30), (n_train, n_valid, 8), (n_train + n_valid, n_test, 20)):
        labels[offset : offset + n_pos] = 1
        frame.loc[offset : offset + n_pos, "ret_20d"] += 3.0
    frame["label_tail_risk"] = labels
    frame["label_mask_tail_risk"] = True
    frame["split"] = ["train"] * n_train + ["valid"] * n_valid + ["test"] * n_test
    dates = pd.to_datetime("2019-01-01") + pd.to_timedelta(
        np.arange(total) * 3 % 900, unit="D"
    )
    frame["as_of"] = dates
    # One structurally empty column, to exercise the explicit-drop guard.
    frame["credit_spread_chg_20d"] = np.nan
    frame.to_parquet(path, index=False)
    return path


def test_all_nan_column_is_recorded() -> None:
    frame = pd.DataFrame({"a": [1.0, 2.0], "b": [np.nan, np.nan]})
    assert mod.all_nan_columns(frame, ("a", "b")) == ["b"]


def test_mutation_filling_the_all_nan_column_removes_it() -> None:
    frame = pd.DataFrame({"a": [1.0, 2.0], "b": [np.nan, 1.0]})
    assert mod.all_nan_columns(frame, ("a", "b")) == []


@pytest.mark.parametrize("kind", ["logistic", "hist_gbdt"])
def test_fit_and_score_returns_finite_scores(kind: str) -> None:
    panel = pd.DataFrame({c: np.random.default_rng(SEED).normal(size=120) for c in mod.CORE_COLUMNS})
    y = np.array([0] * 100 + [1] * 20)
    panel["ret_20d"] += y * 4
    fitted = mod.fit_variant(panel, y, mod.CORE_COLUMNS[:8] + ("ret_20d",), seed=SEED, kind=kind)
    scores = mod.predict_scores(fitted, panel)
    assert len(scores) == 120
    assert np.isfinite(scores).all()


@pytest.mark.parametrize("kind", ["logistic", "hist_gbdt"])
def test_constant_event_columns_cannot_create_an_increment(kind: str) -> None:
    """Mutation: if the event columns carry no information, both arms score alike."""
    rng = np.random.default_rng(SEED)
    columns = list(mod.CORE_COLUMNS[:10]) + list(mod.FILING_EVENT_COLUMNS)
    panel = pd.DataFrame(rng.normal(size=(200, len(columns))), columns=columns)
    y = np.array([0] * 170 + [1] * 30)
    panel.iloc[:30, 0] += 4  # one informative feature
    for column in mod.FILING_EVENT_COLUMNS:
        panel[column] = 0.0
    base_cols = tuple(mod.CORE_COLUMNS[:10])
    events_cols = (*base_cols, *mod.FILING_EVENT_COLUMNS)
    base = mod.fit_variant(panel, y, base_cols, seed=SEED, kind=kind)
    events = mod.fit_variant(panel, y, events_cols, seed=SEED, kind=kind)
    np.testing.assert_allclose(mod.predict_scores(base, panel), mod.predict_scores(events, panel), atol=1e-8)


def test_paired_verdict_is_three_valued() -> None:
    records = [
        {"a": "c", "b": "b", "metric": "auc", "estimate": 0.02, "crosses_zero": False},
        {"a": "x", "b": "b", "metric": "auc", "estimate": -0.01, "crosses_zero": False},
        {"a": "z", "b": "b", "metric": "auc", "estimate": None, "crosses_zero": None},
    ]
    assert mod.paired_verdict(records, "c", "b") is True
    assert mod.paired_verdict(records, "x", "b") is False
    assert mod.paired_verdict(records, "z", "b") is None
    assert mod.paired_verdict(records, "missing", "b") is None


def test_cli_end_to_end_writes_both_artifacts(tmp_path: Path) -> None:
    panel_path = make_panel(tmp_path / "panel.parquet")
    out = tmp_path / "out"
    assert mod.main(["--panel", str(panel_path), "--out-dir", str(out)]) == 0
    assert (out / "event_increment.md").is_file()
    payload = json.loads((out / "event_increment.json").read_text(encoding="utf-8"))
    assert set(payload["verdict"]) == {"sentiment_adds_auc", "events_adds_auc", "combined_adds_auc"}
    assert payload["top_positive_year"] is not None
    assert 0.0 <= payload["top_positive_year_share_of_test_positives"] <= 1.0
    assert "credit_spread_chg_20d" in payload["arms"]["core"]["dropped_all_nan"]
    assert set(payload["arms"]) == set(mod.VARIANTS)


def test_cli_exclude_year_removes_test_rows(tmp_path: Path) -> None:
    panel_path = make_panel(tmp_path / "panel.parquet")
    full = tmp_path / "full"
    trimmed = tmp_path / "trimmed"
    mod.main(["--panel", str(panel_path), "--out-dir", str(full)])
    mod.main(["--panel", str(panel_path), "--out-dir", str(trimmed), "--exclude-year", "2020"])
    a = json.loads((full / "event_increment.json").read_text(encoding="utf-8"))
    b = json.loads((trimmed / "event_increment.json").read_text(encoding="utf-8"))
    assert b["excluded_years"] == [2020]
    assert b["excluded_test_rows"] > 0
    assert b["arms"]["core"]["test"]["n_rows"] < a["arms"]["core"]["test"]["n_rows"]


def test_permutation_returns_none_for_a_dropped_column(tmp_path: Path) -> None:
    rng = np.random.default_rng(SEED)
    columns = list(mod.CORE_COLUMNS[:6])
    panel = pd.DataFrame(rng.normal(size=(80, len(columns))), columns=columns)
    y = np.array([0] * 64 + [1] * 16)
    fitted = mod.fit_variant(panel, y, tuple(columns), seed=SEED)
    assert mod.permutation_delta(fitted, panel, y, "not_a_fitted_column", seed=SEED) is None


def test_sentiment_split_coverage_surfaces_train_test_asymmetry() -> None:
    """A null increment with train 0% / test 100% exposure is about exposure.

    The report must carry the asymmetry, and the three-valued share must stay
    None (not 0.0) when a fold has no positives at all.
    """
    train = pd.DataFrame(
        {
            "label_mask_tail_risk": [True, True, True, True],
            "label_tail_risk": [1, 0, 1, 0],
            "sent_mean_30d": [np.nan, np.nan, np.nan, np.nan],
        }
    )
    test = pd.DataFrame(
        {
            "label_mask_tail_risk": [True, True, True, True],
            "label_tail_risk": [1, 0, 1, 0],
            "sent_mean_30d": [0.1, -0.2, 0.3, 0.0],
        }
    )
    valid = pd.DataFrame(
        {
            "label_mask_tail_risk": [False, False],
            "label_tail_risk": [0, 0],
            "sent_mean_30d": [np.nan, np.nan],
        }
    )
    rows = mod.sentiment_split_coverage(
        {"train": train, "valid": valid, "test": test}, "tail_risk"
    )
    by_split = {row["split"]: row for row in rows}
    assert by_split["train"]["non_null_share"] == 0.0
    assert by_split["train"]["positives_non_null"] == 0
    assert by_split["test"]["non_null_share"] == 1.0
    assert by_split["test"]["positives_non_null"] == 2
    assert by_split["valid"]["positives_non_null_share"] is None


def test_sentiment_coverage_appears_in_rendered_report() -> None:
    payload = {
        "date": "2026-11-29", "panel": "p.parquet", "label": "tail_risk",
        "model": "logistic", "excluded_years": [], "top_positive_year": 2020,
        "top_positive_year_share_of_test_positives": 0.68,
        "sentiment_coverage": [
            {"split": "train", "rows": 10, "non_null_rows": 1,
             "non_null_share": 0.1, "positives": 2,
             "positives_non_null": 0, "positives_non_null_share": 0.0},
        ],
        "verdict": {"sentiment_adds_auc": None, "events_adds_auc": None,
                     "combined_adds_auc": None},
        "arms": {}, "paired_differences": [], "per_year": [],
        "permutation_auc_drop": {}, "notes": [],
    }
    text = mod.render_markdown(payload)
    assert "Sentiment coverage by split" in text
    assert "| train | 10 | 1 | 0.1 | 2 | 0 | 0.0 |" in text
