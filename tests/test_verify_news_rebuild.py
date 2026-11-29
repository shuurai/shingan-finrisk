"""Tests for the post-rebuild panel verifier.

The guarantees: a news change must not alter the row set, an all-NaN sentiment
column must be reported as structurally empty, count/score disagreement must
be counted, and CLI must produce both artifacts.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SPEC = importlib.util.spec_from_file_location(
    "verify_news_rebuild",
    Path(__file__).resolve().parents[1] / "scripts" / "verify_news_rebuild.py",
)
assert SPEC and SPEC.loader
mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mod)


def make_panel(*, scored_rows: tuple[int, ...] = (0, 1, 2, 3), extra: bool = False) -> pd.DataFrame:
    rows = [
        {"ticker": "AAA", "as_of": pd.Timestamp(f"2020-01-{d:02d}"),
         "split": "train" if d < 3 else "test", "label_mask_tail_risk": True,
         "label_tail_risk": 1 if d in (1, 4) else 0,
         "n_news_30d": 0.0, "sent_mean_30d": np.nan}
        for d in range(1, 6)
    ]
    for i in scored_rows:
        rows[i]["n_news_30d"] = 2.0
        rows[i]["sent_mean_30d"] = -0.3
    if extra:
        rows.append(
            {"ticker": "BBB", "as_of": pd.Timestamp("2020-02-01"),
             "split": "test", "label_mask_tail_risk": True,
             "label_tail_risk": 1, "n_news_30d": 1.0, "sent_mean_30d": 0.1}
        )
    return pd.DataFrame(rows)


def test_row_set_identity_detects_added_or_removed_rows():
    old = make_panel()
    same = make_panel()
    assert mod.compare_keys(same, old)["keys_identical"] is True
    changed = make_panel(extra=True)
    check = mod.compare_keys(changed, old)
    assert check["keys_identical"] is False
    assert check["keys_only_in_new"] == 1
    assert check["new_positives"] == old["label_tail_risk"].sum() + 1


def test_structurally_empty_sentiment_is_reported():
    old = make_panel(scored_rows=())
    payload = mod.audit(old, old)
    assert payload["verdict"]["sentiment_structurally_empty"] is True
    assert payload["totals"]["sentiment_non_null_rows"] == 0


def test_measured_coverage_is_not_the_raw_ceiling():
    old = make_panel(scored_rows=())
    new = make_panel(scored_rows=(0, 1, 2, 3))
    payload = mod.audit(new, old)
    assert payload["totals"]["sentiment_non_null_rows"] == 4
    assert payload["totals"]["sentiment_non_null_positives"] == 2
    assert payload["verdict"]["row_set_preserved"] is True
    assert payload["verdict"]["positives_preserved"] is True


def test_count_score_disagreement_is_counted():
    panel = make_panel(scored_rows=(0, 1, 2, 3))
    # a counted article with no sentiment -> disagreement
    panel.loc[4, "n_news_30d"] = 3.0
    payload = mod.audit(panel, panel)
    assert payload["verdict"]["count_vs_score_agrees"] is False
    test_row = next(r for r in payload["splits"] if r["split"] == "test")
    assert test_row["count_vs_score_disagreement"] == 1


def test_missing_column_fails_loudly():
    panel = make_panel().drop(columns=["sent_mean_30d"])
    with pytest.raises(SystemExit, match="missing required columns"):
        mod.audit(panel, panel)


def test_cli_writes_both_artifacts(tmp_path):
    panel = make_panel(scored_rows=(0, 2))
    p = tmp_path / "panel.parquet"
    a = tmp_path / "archive.parquet"
    panel.to_parquet(p, index=False)
    panel.to_parquet(a, index=False)
    out = tmp_path / "out"
    assert mod.main(["--panel", str(p), "--archive", str(a), "--out-dir", str(out)]) == 0
    data = json.loads((out / "news_rebuild.json").read_text(encoding="utf-8"))
    assert data["totals"]["sentiment_non_null_rows"] == 2
    text = (out / "news_rebuild.md").read_text(encoding="utf-8")
    assert "News rebuild verification" in text
    assert "By split" in text
