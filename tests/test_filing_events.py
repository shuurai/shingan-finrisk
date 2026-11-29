"""Tests for the filing-event feature block (``filing_events``)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from shingan.data.schema import FILING_EVENT_COLUMNS
from shingan.features.filing_events import compute_filing_event_features


def _frame(rows: list[dict[str, object]]) -> pd.DataFrame:
    return pd.DataFrame(rows)


BASIC_ROWS: list[dict[str, object]] = [
    {
        "ticker": "AAA",
        "filed": pd.Timestamp("2020-01-15"),
        "doc_type": "10-K",
        "section": "Item 7",
        "text": "The company reported growth and steady liquidity through the period.",
    },
    {
        "ticker": "AAA",
        "filed": pd.Timestamp("2020-04-15"),
        "doc_type": "10-Q",
        "section": "Item 4",
        "text": "The audit identified a material weakness in internal control. "
        "Substantial doubt exists about the ability to continue.",
    },
    {
        "ticker": "BBB",
        "filed": pd.Timestamp("2020-02-01"),
        "doc_type": "10-K",
        "section": "Item 7",
        "text": "Steady operations, nothing notable.",
    },
]


def test_columns_match_schema() -> None:
    out = compute_filing_event_features(_frame(BASIC_ROWS))
    assert list(out.columns) == ["ticker", "as_of", *FILING_EVENT_COLUMNS]


def test_material_weakness_flag_and_new() -> None:
    out = compute_filing_event_features(_frame(BASIC_ROWS)).set_index(["ticker", "as_of"])
    first = out.loc[("AAA", pd.Timestamp("2020-01-15"))]
    second = out.loc[("AAA", pd.Timestamp("2020-04-15"))]
    assert first["material_weakness_flag"] == 0.0
    # No prior filing: "new" is undefined, not true.
    assert np.isnan(first["material_weakness_new"])
    assert second["material_weakness_flag"] == 1.0
    assert second["material_weakness_new"] == 1.0


def test_mutation_removing_the_phrase_flips_the_flag() -> None:
    """Mutation check: the flag must actually depend on the phrase's presence."""
    mutated = [dict(row) for row in BASIC_ROWS]
    mutated[1]["text"] = "The audit identified a strength in internal control."
    out = compute_filing_event_features(_frame(mutated)).set_index(["ticker", "as_of"])
    second = out.loc[("AAA", pd.Timestamp("2020-04-15"))]
    assert second["material_weakness_flag"] == 0.0
    assert second["material_weakness_new"] == 0.0


def test_going_concern_delta_is_backward_looking() -> None:
    out = compute_filing_event_features(_frame(BASIC_ROWS)).set_index(["ticker", "as_of"])
    first = out.loc[("AAA", pd.Timestamp("2020-01-15"))]
    second = out.loc[("AAA", pd.Timestamp("2020-04-15"))]
    assert np.isnan(first["going_concern_delta"])
    assert second["going_concern_delta"] > 0.0


def test_filing_gap_days() -> None:
    out = compute_filing_event_features(_frame(BASIC_ROWS)).set_index(["ticker", "as_of"])
    first = out.loc[("AAA", pd.Timestamp("2020-01-15"))]
    second = out.loc[("AAA", pd.Timestamp("2020-04-15"))]
    assert np.isnan(first["filing_gap_days"])
    assert second["filing_gap_days"] == 91.0


def test_later_filing_does_not_change_earlier_rows() -> None:
    """Point-in-time: appending a future filing must leave prior rows byte-identical."""
    full = compute_filing_event_features(_frame(BASIC_ROWS)).set_index(["ticker", "as_of"])
    truncated = compute_filing_event_features(_frame(BASIC_ROWS[:2])).set_index(
        ["ticker", "as_of"]
    )
    columns = list(FILING_EVENT_COLUMNS)
    pd.testing.assert_frame_equal(
        full.loc[[("AAA", pd.Timestamp("2020-01-15")), ("AAA", pd.Timestamp("2020-04-15"))],
                 columns],
        truncated.loc[[("AAA", pd.Timestamp("2020-01-15")), ("AAA", pd.Timestamp("2020-04-15"))],
                      columns],
    )


def test_unsupported_doc_types_produce_no_row() -> None:
    rows = [
        {"ticker": "AAA", "filed": pd.Timestamp("2020-01-15"), "doc_type": "8-K",
         "section": "full", "text": "material weakness everywhere"},
    ]
    out = compute_filing_event_features(_frame(rows))
    assert out.empty


def test_empty_text_yields_nan_flag_not_zero() -> None:
    rows = [
        {"ticker": "AAA", "filed": pd.Timestamp("2020-01-15"), "doc_type": "10-K",
         "section": "Item 7", "text": "   "},
    ]
    out = compute_filing_event_features(_frame(rows))
    assert np.isnan(out["material_weakness_flag"].iloc[0])


def test_weakness_persisting_is_not_new() -> None:
    rows = [dict(row) for row in BASIC_ROWS]
    rows[0]["text"] = "A material weakness was disclosed previously and persists."
    out = compute_filing_event_features(_frame(rows)).set_index(["ticker", "as_of"])
    second = out.loc[("AAA", pd.Timestamp("2020-04-15"))]
    assert second["material_weakness_flag"] == 1.0
    assert second["material_weakness_new"] == 0.0


def test_litigious_density_change_is_finite_when_text_exists() -> None:
    out = compute_filing_event_features(_frame(BASIC_ROWS)).set_index(["ticker", "as_of"])
    second = out.loc[("AAA", pd.Timestamp("2020-04-15"))]
    assert np.isfinite(second["litigious_density_chg"])


def test_empty_input_frame() -> None:
    out = compute_filing_event_features(pd.DataFrame(columns=["ticker", "filed", "doc_type", "section", "text"]))
    assert out.empty
    assert list(out.columns) == ["ticker", "as_of", *FILING_EVENT_COLUMNS]


def test_cross_ticker_isolation() -> None:
    """BBB's single filing must not inherit AAA's history."""
    out = compute_filing_event_features(_frame(BASIC_ROWS)).set_index(["ticker", "as_of"])
    bbb = out.loc[("BBB", pd.Timestamp("2020-02-01"))]
    assert np.isnan(bbb["going_concern_delta"])
    assert np.isnan(bbb["filing_gap_days"])


@pytest.mark.parametrize("column", FILING_EVENT_COLUMNS)
def test_every_column_present_and_float(column: str) -> None:
    out = compute_filing_event_features(_frame(BASIC_ROWS))
    assert column in out.columns
    assert pd.api.types.is_float_dtype(out[column])
