"""Tests for scripts/compute_news_sentiment.py.

Everything that does not need the model itself is tested here: the text-building
contract, the promote swap, the already-scored guard, and the end-to-end CLI path
with the scorer stubbed out. The model-side label-order assertion lives in
``score_texts`` and is exercised only on a real load.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "compute_news_sentiment.py"
spec = importlib.util.spec_from_file_location("compute_news_sentiment", SCRIPT)
mod = importlib.util.module_from_spec(spec)
sys.modules.setdefault("compute_news_sentiment", mod)
spec.loader.exec_module(mod)


def test_scoring_text_concatenates_title_and_body() -> None:
    frame = pd.DataFrame(
        {"title": ["Stock soars", "Empty body"], "body": ["great earnings beat", None]}
    )
    assert mod.build_scoring_text(frame) == ["Stock soars great earnings beat", "Empty body"]


def test_scoring_text_returns_none_for_blank_rows() -> None:
    frame = pd.DataFrame(
        {"title": [None, "", "  "], "body": [None, None, ""]}
    )
    assert mod.build_scoring_text(frame) == [None, None, None]


def test_score_frame_fills_sentiment_and_keeps_nan() -> None:
    frame = pd.DataFrame({"title": ["a", "b", None], "body": ["x", None, None]})
    calls: dict[str, object] = {}

    def fake_score_texts(texts, **kwargs):
        calls["texts"] = texts
        return np.array([0.5, -0.5, np.nan])

    original = mod.score_texts
    mod.score_texts = fake_score_texts  # type: ignore[assignment]
    try:
        out = mod.score_frame(frame)
    finally:
        mod.score_texts = original  # type: ignore[assignment]
    assert out["sentiment"].tolist()[:2] == [0.5, -0.5]
    assert bool(pd.isna(out["sentiment"].iloc[2]))
    assert calls["texts"] == ["a x", "b", None]


def test_promote_swaps_and_backs_up(tmp_path: Path) -> None:
    input_path = tmp_path / "news.parquet"
    scored_path = tmp_path / "news_scored.parquet"
    input_path.write_bytes(b"unscored")
    scored_path.write_bytes(b"scored")
    mod.promote(scored_path, input_path)
    assert input_path.read_bytes() == b"scored"
    assert (tmp_path / "news_unscored.parquet").read_bytes() == b"unscored"
    assert not scored_path.exists()


def test_promote_refuses_to_overwrite_backup(tmp_path: Path) -> None:
    input_path = tmp_path / "news.parquet"
    scored_path = tmp_path / "news_scored.parquet"
    input_path.write_bytes(b"second")
    (tmp_path / "news_unscored.parquet").write_bytes(b"first")
    with pytest.raises(SystemExit, match="already exists"):
        mod.promote(scored_path, input_path)
    assert input_path.read_bytes() == b"second"


def test_cli_refuses_an_already_scored_table(tmp_path: Path) -> None:
    input_path = tmp_path / "news.parquet"
    pd.DataFrame({"title": ["a"], "body": ["b"], "sentiment": [0.1]}).to_parquet(input_path)
    with pytest.raises(SystemExit, match="already carries non-null sentiment"):
        mod.main(["--input", str(input_path)])


def test_cli_end_to_end_with_stubbed_scorer(tmp_path: Path) -> None:
    input_path = tmp_path / "news.parquet"
    pd.DataFrame({"title": ["a", None], "body": ["b", None]}).to_parquet(input_path)

    def fake_score_texts(texts, **kwargs):
        assert kwargs.get("batch_size") == 7
        return np.array([0.25, np.nan])

    original = mod.score_texts
    mod.score_texts = fake_score_texts  # type: ignore[assignment]
    try:
        code = mod.main(
            [
                "--input", str(input_path),
                "--batch-size", "7",
                "--limit", "2",
                "--promote",
            ]
        )
    finally:
        mod.score_texts = original  # type: ignore[assignment]
    assert code == 0
    # --limit + --promote: the smoke run never promotes; the input stays untouched.
    assert len(pd.read_parquet(input_path)) == 2
    assert not (tmp_path / "news_unscored.parquet").exists()
    scored_path = tmp_path / "news_scored.parquet"
    scored = pd.read_parquet(scored_path)
    assert scored["sentiment"].iloc[0] == 0.25
    assert bool(pd.isna(scored["sentiment"].iloc[1]))
    manifest = json.loads((tmp_path / "news_scored_manifest.json").read_text(encoding="utf-8"))
    assert manifest["rows"] == 2
    assert manifest["scored"] == 1
    assert manifest["unscored_no_text"] == 1
    assert manifest["model"] == mod.DEFAULT_MODEL


def test_manifest_reports_negative_share(tmp_path: Path) -> None:
    frame = pd.DataFrame({"sentiment": [-0.5, -0.2, 0.3, np.nan]})
    path = tmp_path / "m.json"
    mod.write_manifest(path, frame=frame, model_name="m", elapsed_s=1.0)
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["rows"] == 4
    assert payload["scored"] == 3
    assert payload["share_negative_le_-0.2"] == pytest.approx(2 / 3)
