"""Mutation tests for the zero-GPU data fundamentals audit.

Every verdict in ``assess`` needs a counterpart that fails when the underlying
measurement is broken or silently missing. Missing inputs must stay
``not_measured`` rather than collapsing into a pass or a failure.
"""

from __future__ import annotations

import json

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import scripts.audit_data_fundamentals as adf


def _sft(**overrides):
    base = {
        "status": "measured",
        "n_rows": 7307,
        "n_positive": 154,
        "dominant_score_share": 0.9789,
        "empty_signal_block_share": 0.4783,
        "positive_empty_signal_block_share": 0.5974,
        "positive_median_signals": 0,
        "empty_news_share": 0.9990,
        "positive_top2_year_share": 0.7857,
        "positive_years": {"2008": 88, "2009": 33},
        "years": {"2004": 500},
    }
    base.update(overrides)
    return base


def _panel(signal_all_nan=None, market_all_nan=None):
    signal = ["sent_mean_30d"] if signal_all_nan is None else signal_all_nan
    market = ["beta_252d", "vix_level", "vix_chg_5d"] if market_all_nan is None else market_all_nan
    return {
        "status": "measured",
        "n_rows": 14669,
        "columns": {},
        "all_nan_columns": signal + market,
        "all_nan_signal_columns": signal,
        "all_nan_market_columns": market,
    }


def _news(share=0.1096):
    return {
        "status": "measured",
        "n_news_rows": 168541,
        "n_news_tickers": 34,
        "n_panel_tickers": 179,
        "ticker_overlap": 31,
        "news_date_min": "2009-07-27",
        "news_date_max": "2023-12-16",
        "n_panel_rows": 14669,
        "n_coverable_rows": 1608,
        "coverage_share": share,
    }


def _market():
    return {"status": "measured", "symbols": {"^GSPC": {"n_rows": 5284}}}


def _ceiling(auc=0.5965, includes=True, n_columns=12):
    return {
        "status": "measured",
        "n_baseline_arms": 4,
        "best_baseline_auc": auc,
        "best_baseline_pr_auc": 0.1057,
        "base_rate": 0.0574,
        "includes_structured_signals": includes,
        "declared_signal_columns": n_columns,
        "chars_budget": 5982,
    }


def _assess(**overrides):
    parts = {
        "sft": _sft(),
        "panel": _panel(),
        "news": _news(),
        "market": _market(),
        "ceiling": _ceiling(),
    }
    parts.update(overrides)
    return adf.assess(**parts)


def test_majority_class_at_threshold_blocks():
    assert (
        _assess(sft=_sft(dominant_score_share=0.95))["checks"]["label_imbalance"]["verdict"]
        == "block"
    )
    assert (
        _assess(sft=_sft(dominant_score_share=0.9499))["checks"]["label_imbalance"]["verdict"]
        == "ok"
    )


def test_positive_floor_is_a_measured_check_not_a_hidden_one():
    blocked = _assess(sft=_sft(n_positive=19))
    assert blocked["checks"]["n_train_positives"]["verdict"] == "block"
    assert blocked["checks"]["n_train_positives"]["value"] == 19
    assert _assess(sft=_sft(n_positive=20))["checks"]["n_train_positives"]["verdict"] == "ok"


def test_missing_sft_file_is_not_measured_and_cannot_pass():
    result = _assess(sft={"status": "not_measured", "reason": "missing train.jsonl"})
    for key in (
        "label_imbalance",
        "n_train_positives",
        "prompt_signal_coverage",
        "positive_year_concentration",
        "news_block_coverage",
    ):
        assert result["checks"][key]["verdict"] == "not_measured"
    assert result["n_not_measured"] >= 5
    assert result["overall"] != "OK"


def test_all_nan_signal_column_blocks_but_market_only_warns():
    result = _assess()
    assert result["checks"]["all_nan_signal_columns"]["verdict"] == "block"
    assert result["checks"]["all_nan_market_columns"]["verdict"] == "warn"
    assert (
        _assess(panel=_panel(signal_all_nan=[], market_all_nan=[]))["checks"][
            "all_nan_signal_columns"
        ]["verdict"]
        == "ok"
    )


def test_news_coverage_and_baseline_ceiling_are_warns_at_measured_values():
    result = _assess()
    assert result["checks"]["news_coverage"]["verdict"] == "warn"
    assert result["checks"]["baseline_ceiling"]["verdict"] == "warn"
    assert _assess(news=_news(share=0.60))["checks"]["news_coverage"]["verdict"] == "ok"
    assert _assess(ceiling=_ceiling(auc=0.70))["checks"]["baseline_ceiling"]["verdict"] == "ok"


def test_train_scoring_mismatch_needs_both_sides_measured():
    assert _assess()["checks"]["train_scoring_input_mismatch"]["verdict"] == "block"
    assert (
        _assess(sft=_sft(empty_signal_block_share=0.10))["checks"]["train_scoring_input_mismatch"][
            "verdict"
        ]
        == "ok"
    )
    missing = _assess(ceiling=_ceiling(includes=False))
    assert missing["checks"]["train_scoring_input_mismatch"]["verdict"] == "not_measured"


def test_not_measured_never_collapses_into_ok():
    result = _assess(
        sft=_sft(
            dominant_score_share=0.50,
            positive_empty_signal_block_share=0.10,
            empty_signal_block_share=0.10,
        ),
        panel=_panel(signal_all_nan=[], market_all_nan=[]),
        news=_news(share=0.90),
        ceiling={"status": "not_measured", "reason": "missing eval report"},
    )
    assert result["overall"] == "NOT_MEASURED"
    assert result["n_not_measured"] == 2
    assert result["n_block"] == 0


def test_block_takes_priority_but_missing_checks_are_still_counted():
    result = _assess(ceiling={"status": "not_measured", "reason": "missing eval report"})
    assert result["overall"] == "BLOCK"
    assert result["n_not_measured"] >= 2


def test_markdown_displays_the_recorded_value_not_a_second_source():
    result = _assess()
    text = adf.render_markdown(result)
    recorded = result["checks"]["label_imbalance"]["value"]
    assert adf._fmt(recorded) in text
    assert "0.9789" in text
    assert "阈值含义" in text
    assert result["checks"]["label_imbalance"]["verdict"] == "block"
    assert "block" in text


def test_sft_stats_counts_every_row_and_both_blocks(tmp_path):
    rows = []
    for index in range(10):
        label = 1 if index == 0 else 0
        signals = "" if index < 6 else "vol_60d: 0.4"
        news = "" if index < 9 else "headline: something happened"
        rows.append(
            {
                "messages": [
                    {"role": "system", "content": "s"},
                    {
                        "role": "user",
                        "content": (
                            f"<AS_OF>2008-01-0{index + 1}</AS_OF>\n"
                            f"<STRUCTURED_SIGNALS>\n{signals}\n</STRUCTURED_SIGNALS>\n"
                            f"<FILING_EXCERPTS>\ntext\n</FILING_EXCERPTS>\n"
                            f"<NEWS>\n{news}\n</NEWS>"
                        ),
                    },
                    {"role": "assistant", "content": "{}"},
                ],
                "meta": {
                    "as_of": f"2008-01-0{index + 1}",
                    "label_binary": label,
                    "n_news": 0,
                },
            }
        )
    (tmp_path / "train.jsonl").write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8"
    )
    stats = adf.sft_stats(tmp_path)
    assert stats["status"] == "measured"
    assert stats["n_rows"] == 10
    assert stats["n_positive"] == 1
    assert stats["dominant_score_share"] == 0.9
    assert stats["empty_signal_block_share"] == 0.6
    assert stats["positive_empty_signal_block_share"] == 1.0
    assert stats["empty_news_share"] == 0.9


def test_sft_stats_missing_file_is_not_measured(tmp_path):
    assert adf.sft_stats(tmp_path / "absent")["status"] == "not_measured"


def test_panel_coverage_detects_a_column_with_zero_observations(tmp_path):
    path = tmp_path / "panel.parquet"
    frame = pd.DataFrame(
        {
            name: [None, None, 1.0] if name == "sent_mean_30d" else [1.0, 2.0, 3.0]
            for name in adf.SIGNAL_COLUMNS
        }
    )
    for name in adf.MARKET_COLUMNS:
        frame[name] = [None, None, None]
    pq.write_table(pa.Table.from_pandas(frame), path)
    result = adf.panel_coverage(path)
    assert result["n_rows"] == 3
    assert "sent_mean_30d" not in result["all_nan_signal_columns"]
    assert result["all_nan_market_columns"] == sorted(adf.MARKET_COLUMNS)


def test_news_coverage_respects_both_ticker_and_date_window(tmp_path):
    news_path = tmp_path / "news.parquet"
    panel_path = tmp_path / "panel.parquet"
    pq.write_table(
        pa.Table.from_pandas(
            pd.DataFrame(
                {
                    "ticker": ["AAA", "AAA", "BBB"],
                    "published": pd.to_datetime(["2010-01-01", "2020-01-01", "2020-01-01"]),
                }
            )
        ),
        news_path,
    )
    pq.write_table(
        pa.Table.from_pandas(
            pd.DataFrame(
                {
                    "ticker": ["AAA", "AAA", "BBB", "CCC"],
                    "as_of": ["2008-01-01", "2015-01-01", "2025-01-01", "2015-01-01"],
                }
            )
        ),
        panel_path,
    )
    result = adf.news_coverage(news_path, panel_path)
    assert result["n_coverable_rows"] == 1
    assert result["coverage_share"] == 0.25
    assert result["ticker_overlap"] == 2


def test_strict_exit_code_distinguishes_block_from_not_measured(tmp_path, monkeypatch):
    monkeypatch.setattr(adf, "sft_stats", lambda _p: _sft())
    monkeypatch.setattr(adf, "panel_coverage", lambda _p: _panel())
    monkeypatch.setattr(adf, "news_coverage", lambda _a, _b: _news())
    monkeypatch.setattr(adf, "market_coverage", lambda _a, _b: _market())
    monkeypatch.setattr(adf, "eval_ceiling", lambda _p: _ceiling())
    out = tmp_path / "out"
    assert adf.main(["--out-dir", str(out)]) == 0
    assert adf.main(["--out-dir", str(out), "--strict"]) == 1
    assert (out / "data_fundamentals.json").is_file()
    assert (out / "data_fundamentals.md").is_file()
    monkeypatch.setattr(
        adf, "eval_ceiling", lambda _p: {"status": "not_measured", "reason": "gone"}
    )
    assert adf.main(["--out-dir", str(out), "--strict"]) == 1  # BLOCK still wins


def test_render_markdown_never_invents_a_number_for_missing_inputs():
    result = _assess(
        sft={"status": "not_measured", "reason": "missing train.jsonl"},
        panel={"status": "not_measured", "reason": "missing panel.parquet"},
        news={"status": "not_measured", "reason": "missing news.parquet"},
        market={"status": "not_measured", "reason": "missing prices.parquet"},
        ceiling={"status": "not_measured", "reason": "missing lora_eval.json"},
    )
    text = adf.render_markdown(result)
    assert "not measured" in text
    assert result["n_not_measured"] == len(result["checks"])
    assert "0.0000" not in text
