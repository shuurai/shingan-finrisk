"""Tests for the news expansion (sentiment reuse + explicit promote).

The two failures this guards against are both silent: losing an already-quoted
FinBERT score by re-scoring it, and overwriting the live news table without a
recoverable backup. Both get mutation-style assertions.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SPEC = importlib.util.spec_from_file_location(
    "expand_news",
    Path(__file__).resolve().parents[1] / "scripts" / "expand_news.py",
)
assert SPEC and SPEC.loader
mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mod)


def wide_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "ticker": ["AAA", "AAA", "BBB"],
            "published": pd.to_datetime(
                ["2020-01-10 08:00:00", "2020-02-01 12:00:00", "2020-01-11 09:00:00"]
            ),
            "title": ["old headline", "brand new", "third"],
            "source": ["reuters", "reuters", "bloomberg"],
            "body": ["b1", "b2", "b3"],
        }
    )


def existing_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "ticker": ["AAA", "CCC"],
            "published": pd.to_datetime(["2020-01-10 08:00:00", "2019-01-01 00:00:00"]),
            "title": ["old headline", "unrelated"],
            "source": ["reuters", "reuters"],
            "sentiment": [-0.75, 0.40],
        }
    )


def test_normalise_key_uppercases_and_fills_missing():
    frame = pd.DataFrame(
        {
            "ticker": [" aaa ", "BBB"],
            "published": ["2020-01-10 08:00:00", "not a date"],
            "title": [None, "t"],
            "source": [None, "s"],
        }
    )
    key = mod.normalise_key(frame)
    assert key["ticker"].tolist() == ["AAA", "BBB"]
    assert pd.isna(key["published"].iloc[1])
    assert key["title"].tolist() == ["", "t"]
    assert key["source"].tolist() == ["", "s"]


def test_reuse_sentiment_keeps_old_score_and_leaves_new_rows_nan():
    result, stats = mod.reuse_sentiment(wide_frame(), existing_frame())
    assert result.loc[0, "sentiment"] == pytest.approx(-0.75)
    assert np.isnan(result.loc[1, "sentiment"])
    assert np.isnan(result.loc[2, "sentiment"])
    assert stats["sentiment_reused"] == 1
    assert stats["sentiment_to_score"] == 2
    assert stats["wide_rows"] == 3


def test_reuse_sentiment_ignores_unscored_existing_rows():
    existing = existing_frame()
    existing.loc[0, "sentiment"] = np.nan
    result, stats = mod.reuse_sentiment(wide_frame(), existing)
    assert stats["existing_scored"] == 1
    assert stats["sentiment_reused"] == 0
    assert result["sentiment"].isna().all()


def test_reuse_sentiment_reports_duplicate_key_collapse():
    existing = pd.concat([existing_frame(), existing_frame().iloc[[0]]], ignore_index=True)
    existing.loc[2, "sentiment"] = 0.99  # same key, different score: first wins
    result, stats = mod.reuse_sentiment(wide_frame(), existing)
    assert stats["duplicate_keys_collapsed"] == 1
    assert result.loc[0, "sentiment"] == pytest.approx(-0.75)


def test_reuse_sentiment_never_changes_row_count():
    wide = wide_frame()
    result, _ = mod.reuse_sentiment(wide, existing_frame())
    assert len(result) == len(wide)
    assert list(result.columns) == list(wide.columns) + ["sentiment"]


def test_score_missing_only_touches_nan_rows_with_stub(monkeypatch):
    class FakeScorer:
        @staticmethod
        def build_scoring_text(frame):
            return [None if title == "brand new" else "text" for title in frame["title"]]

        @staticmethod
        def score_texts(texts, **kwargs):
            return np.array([0.5 if text else np.nan for text in texts], dtype=float)

    monkeypatch.setattr(mod, "load_module", lambda name, path: FakeScorer)
    frame = wide_frame()
    frame["sentiment"] = [0.25, np.nan, np.nan]
    out, stats = mod.score_missing(frame, model_name="stub", batch_size=2,
                                   max_length=8, device="cpu")
    assert out.loc[0, "sentiment"] == pytest.approx(0.25)  # untouched
    assert out.loc[1, "sentiment"] != out.loc[1, "sentiment"]  # no text -> NaN
    assert out.loc[2, "sentiment"] == pytest.approx(0.5)
    assert stats["rows_scored"] == 2
    assert stats["unscored_no_text"] == 1
    assert stats["newly_filled"] == 1


def test_promote_swaps_and_keeps_distinct_backup(tmp_path):
    live = tmp_path / "news.parquet"
    scored = tmp_path / "news_wide_scored.parquet"
    pd.DataFrame({"a": [1]}).to_parquet(live, index=False)
    pd.DataFrame({"a": [2, 3]}).to_parquet(scored, index=False)
    backup = mod.promote(scored, live)
    assert backup.name == "news_pre_wide.parquet"
    assert len(pd.read_parquet(backup)) == 1
    assert len(pd.read_parquet(live)) == 2


def test_promote_refuses_to_run_twice(tmp_path):
    live = tmp_path / "news.parquet"
    scored = tmp_path / "news_wide_scored.parquet"
    pd.DataFrame({"a": [1]}).to_parquet(live, index=False)
    pd.DataFrame({"a": [2]}).to_parquet(scored, index=False)
    mod.promote(scored, live)
    with pytest.raises(SystemExit, match="already exists"):
        mod.promote(scored, live)
    # the live table was not touched the second time
    assert len(pd.read_parquet(live)) == 1


def test_cli_score_only_end_to_end_with_stubbed_scoring(tmp_path, monkeypatch):
    staging = tmp_path / "news_wide.parquet"
    current = tmp_path / "news.parquet"
    scored_out = tmp_path / "news_wide_scored.parquet"
    wide_frame().to_parquet(staging, index=False)
    existing_frame().to_parquet(current, index=False)

    monkeypatch.setattr(
        mod, "score_missing",
        lambda frame, **kwargs: (
            frame.assign(sentiment=frame["sentiment"].fillna(0.1)),
            {"rows_scored": 2, "unscored_no_text": 0, "newly_filled": 2},
        ),
    )
    code = mod.main(
        [
            "--score-only", "--promote",
            "--out", str(staging),
            "--current-news", str(current),
            "--scored-out", str(scored_out),
            "--overlay", str(Path("configs/data/stage2_wide.yaml")),
        ]
    )
    assert code == 0
    assert len(pd.read_parquet(scored_out)) == 3
    assert len(pd.read_parquet(current)) == 3  # promoted
    assert (tmp_path / "news_pre_wide.parquet").is_file()
    manifest = json.loads((tmp_path / "news_wide_scored_manifest.json").read_text())
    assert manifest["join"]["sentiment_reused"] == 1
    assert manifest["promoted"] is True


def test_cli_smoke_run_never_promotes(tmp_path):
    with pytest.raises(SystemExit, match="must never promote"):
        mod.main(["--limit-chunks", "2", "--promote", "--out", str(tmp_path / "x.parquet")])
