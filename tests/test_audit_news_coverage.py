"""Tests for the read-only FNSPID coverage audit.

The point of these tests is that a coverage number is easy to get wrong in
three specific ways: counting a 31-day-old article, counting a future one, or
silently dropping a ticker. Each gets a mutation-style assertion.
"""

from __future__ import annotations

import importlib.util
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SPEC = importlib.util.spec_from_file_location(
    "audit_news_coverage",
    Path(__file__).resolve().parents[1] / "scripts" / "audit_news_coverage.py",
)
assert SPEC and SPEC.loader
mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mod)

EPOCH = np.datetime64("1970-01-01")


def day(value: str) -> int:
    return int((np.datetime64(value) - EPOCH).astype("timedelta64[D]").astype(int))


def panel_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "ticker": ["AAA", "AAA", "BBB", "CCC"],
            "as_of": pd.to_datetime(["2020-01-10", "2020-03-01", "2020-01-10", "2020-01-10"]),
            "split": ["train", "test", "train", "test"],
            "label_mask_tail_risk": [True, True, True, True],
            "label_tail_risk": [1, 0, 1, 0],
        }
    )


def test_window_counts_article_on_as_of_and_rejects_day_31():
    days = {"AAA": {day("2020-01-10"), day("2019-12-10")}}
    result = mod.coverage_counts(panel_frame(), days)
    # AAA 2020-01-10 sees the same-day article; the 31-day-old one does not count.
    assert result["covered"] == 1
    assert result["positives_covered"] == 1
    assert result["by_split"]["train"]["covered"] == 1


def test_future_article_is_not_coverage():
    days = {"AAA": {day("2020-01-11")}}
    result = mod.coverage_counts(panel_frame(), days)
    assert result["covered"] == 0
    assert result["positives_covered"] == 0


def test_missing_ticker_is_never_covered():
    days = {"ZZZ": {day("2020-01-10")}}
    result = mod.coverage_counts(panel_frame(), days)
    assert result["covered"] == 0
    assert result["by_split"]["train"]["covered"] == 0


def test_mutation_widening_window_changes_the_answer():
    """A 30-day window and a 400-day window must not agree on this fixture.

    If someone silently changes the window constant, this test fails rather
    than letting a coverage number drift with an unstated definition.
    """
    days = {"AAA": {day("2019-01-01")}}
    frame = panel_frame()
    before = mod.coverage_counts(frame, days)
    widened = mod.coverage_counts(frame, {})  # no news at all
    assert before["covered"] == widened["covered"] == 0

    # Put the article 40 days back: outside 30d, so still zero.
    days = {"AAA": {day("2019-12-01")}}
    assert mod.coverage_counts(frame, days)["covered"] == 0
    # 10 days back: inside, so AAA 2020-01-10 is covered.
    days = {"AAA": {day("2019-12-31")}}
    assert mod.coverage_counts(frame, days)["covered"] == 1


def test_news_days_from_parquet_normalises_to_utc_date(tmp_path):
    path = tmp_path / "news.parquet"
    pd.DataFrame(
        {
            "ticker": ["AAA", "AAA", "BBB"],
            "published": pd.to_datetime(
                ["2020-01-10 08:00:00", "2020-01-10 23:30:00", "2020-02-01 12:00:00"]
            ),
        }
    ).to_parquet(path, index=False)
    days = mod.news_days_from_parquet(path)
    assert days["AAA"] == {day("2020-01-10")}
    assert days["BBB"] == {day("2020-02-01")}


def test_stream_coverage_filters_universe_window_and_counts_years(tmp_path):
    src = tmp_path / "Stock_news"
    src.mkdir()
    pd.DataFrame(
        {
            "Date": [
                "2008-09-15 10:00:00 UTC",  # in universe + window
                "2008-09-16 10:00:00 UTC",  # in universe + window
                "2008-09-17 10:00:00 UTC",  # outside universe
                "1999-01-01 10:00:00 UTC",  # before window
                "not a date",              # unparseable
            ],
            "Article_title": ["a", "b", "c", "d", "e"],
            "Stock_symbol": ["AAA", "aaa", "ZZZ", "AAA", "AAA"],
            "Publisher": ["x", "x", "x", "x", "x"],
            "Article": ["", "", "", "", ""],
        }
    ).to_csv(src / "sample.csv", index=False)
    stats, days = mod.stream_coverage(
        src, frozenset({"AAA"}), date(2003, 7, 5), date(2024, 12, 31), chunksize=2
    )
    assert stats["rows_read"] == 5
    assert stats["rows_hit"] == 2
    assert stats["rows_by_year"] == {"2008": 2}
    assert stats["tickers_with_news"] == 1
    assert stats["tickers_without_news"] == []
    assert days["AAA"] == {day("2008-09-15"), day("2008-09-16")}


def test_stream_coverage_missing_csv_is_a_loud_error(tmp_path):
    with pytest.raises(SystemExit, match="no CSV files"):
        mod.stream_coverage(tmp_path, frozenset({"AAA"}), date(2004, 1, 1), date(2024, 1, 1))


def test_render_quotes_before_and_after_and_the_2008_number():
    stats = {
        "rows_read": 1000,
        "rows_hit": 200,
        "tickers_with_news": 3,
        "universe_size": 4,
        "tickers_without_news": ["DDD"],
        "rows_by_year": {"2008": 42, "2020": 158},
        "rows_by_ticker_top20": {},
        "files": {"a.csv": {"rows_read": 1000, "rows_hit": 200}},
        "window": ["2003-07-05", "2024-12-31"],
    }
    before = {
        "rows": 10, "covered": 1, "observable": 10, "observable_covered": 1,
        "positives": 2, "positives_covered": 0,
        "by_split": {"test": {"rows": 10, "covered": 1, "observable": 10,
                              "observable_covered": 1, "positives": 2,
                              "positives_covered": 0}},
    }
    after = dict(before, covered=7, observable_covered=7, positives_covered=2,
                 by_split={"test": {"rows": 10, "covered": 7, "observable": 10,
                                   "observable_covered": 7, "positives": 2,
                                   "positives_covered": 2}})
    text = mod.render(stats, before, after, panel_path=Path("p.parquet"),
                      overlay=Path("o.yaml"))
    assert "1/10" in text and "7/10" in text
    assert "0/2 -> 2/2" in text
    assert "2008 alone: **42**" in text
    assert "DDD" in text
