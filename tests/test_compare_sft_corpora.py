"""Mutation tests for the post-rebuild SFT corpus comparison."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import scripts.compare_sft_corpora as csc


def _write_corpus(
    directory: Path,
    *,
    n_rows: int = 10,
    n_positive: int = 1,
    empty_signal_rows: int = 6,
    empty_news_rows: int = 9,
    tag: str = "a",
    filing_repeats: int = 1,
) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    rows = []
    for index in range(n_rows):
        label = 1 if index < n_positive else 0
        signals = "" if index < empty_signal_rows else "vol_60d: 0.4"
        news = "" if index < empty_news_rows else "headline: something happened"
        rows.append(
            {
                "messages": [
                    {"role": "system", "content": "s"},
                    {
                        "role": "user",
                        "content": (
                            f"<AS_OF>2008-01-0{(index % 9) + 1}</AS_OF>\n"
                            f"<STRUCTURED_SIGNALS>\n{signals}\n</STRUCTURED_SIGNALS>\n"
                            f"<FILING_EXCERPTS>\n{tag * filing_repeats} text\n"
                            "</FILING_EXCERPTS>\n"
                            f"<NEWS>\n{news}\n</NEWS>"
                        ),
                    },
                    {"role": "assistant", "content": "{}"},
                ],
                "meta": {
                    "as_of": f"2008-01-0{(index % 9) + 1}",
                    "label_binary": label,
                    "n_news": 0,
                    "truncated": index >= n_rows // 2,
                },
            }
        )
    (directory / "train.jsonl").write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8"
    )
    (directory / "valid.jsonl").write_text(json.dumps(rows[0]) + "\n", encoding="utf-8")
    (directory / "manifest.json").write_text(
        json.dumps(
            {
                "character_budget": 5982,
                "max_seq_length": 4096,
                "include_news": True,
                "prompts_truncated": 5,
                "train_config": "configs/train/x.yaml",
                "data": {
                    "sources": ["prices_yfinance", "edgar"],
                },
                "per_label": {"tail_risk": {"train": n_rows}},
            }
        ),
        encoding="utf-8",
    )


def test_identical_corpora_are_unchanged_and_hashes_match(tmp_path):
    left, right = tmp_path / "left", tmp_path / "right"
    _write_corpus(left)
    _write_corpus(right)
    result = csc.compare(csc.inspect(left), csc.inspect(right))
    assert all(row["verdict"] == "unchanged" for row in result)
    assert all(csc.sha256(left / name) == csc.sha256(right / name) for name in csc.FILES)


def test_signal_coverage_change_is_detected(tmp_path):
    left, right = tmp_path / "left", tmp_path / "right"
    _write_corpus(left, empty_signal_rows=6)
    _write_corpus(right, empty_signal_rows=1)
    rows = {row["key"]: row for row in csc.compare(csc.inspect(left), csc.inspect(right))}
    assert rows["empty_signal_block_share"]["verdict"] == "changed"
    assert rows["empty_signal_block_share"]["delta"] == pytest.approx(-0.5)
    assert rows["n_rows"]["verdict"] == "unchanged"


def test_news_coverage_change_is_detected(tmp_path):
    left, right = tmp_path / "left", tmp_path / "right"
    _write_corpus(left, empty_news_rows=9)
    _write_corpus(right, empty_news_rows=2)
    rows = {row["key"]: row for row in csc.compare(csc.inspect(left), csc.inspect(right))}
    assert rows["empty_news_share"]["verdict"] == "changed"
    assert rows["empty_news_share"]["right"] == pytest.approx(0.2)


def test_missing_train_file_stays_not_measured(tmp_path):
    left, right = tmp_path / "left", tmp_path / "right"
    _write_corpus(left)
    _write_corpus(right)
    (right / "train.jsonl").unlink()
    result = csc.compare(csc.inspect(left), csc.inspect(right))
    assert all(row["verdict"] == "not_measured" for row in result)
    assert csc.sha256(right / "train.jsonl") is None


def test_delta_is_right_minus_left_not_absolute(tmp_path):
    left, right = tmp_path / "left", tmp_path / "right"
    _write_corpus(left, n_positive=1)
    _write_corpus(right, n_positive=4)
    rows = {row["key"]: row for row in csc.compare(csc.inspect(left), csc.inspect(right))}
    assert rows["n_positive"]["delta"] == 3
    assert rows["dominant_score_share"]["delta"] == pytest.approx(-0.3)


def test_markdown_displays_recorded_values(tmp_path):
    left, right = tmp_path / "left", tmp_path / "right"
    _write_corpus(left)
    _write_corpus(right, tag="b")
    result = {
        "left": csc.inspect(left),
        "right": csc.inspect(right),
        "comparison": csc.compare(csc.inspect(left), csc.inspect(right)),
    }
    text = csc.render_markdown(left, right, result)
    assert "0.6000" in text
    assert "| no |" in text  # the train.jsonl hash changed
    assert "not measured" not in text.split("## 1.")[1].split("## 2.")[0]


def test_manifest_prompt_contract_is_recorded_and_displayed(tmp_path):
    left, right = tmp_path / "left", tmp_path / "right"
    _write_corpus(left)
    _write_corpus(right)
    contract = {
        "pin_structured_signals": True,
        "declared_signal_columns": ["a"],
        "character_budget": 5982,
    }
    payload = json.loads((right / "manifest.json").read_text(encoding="utf-8"))
    payload["prompt_contract"] = contract
    (right / "manifest.json").write_bytes(json.dumps(payload).encode("utf-8"))
    assert csc.inspect(left)["manifest"]["prompt_contract"] is None
    assert csc.inspect(right)["manifest"]["prompt_contract"] == contract
    result = {
        "left": csc.inspect(left),
        "right": csc.inspect(right),
        "comparison": csc.compare(csc.inspect(left), csc.inspect(right)),
    }
    text = csc.render_markdown(left, right, result)
    assert "| prompt_contract |" in text
    assert "pin_structured_signals" in text
    assert "not measured" in text  # the archived corpus has no recorded contract


def test_main_writes_json_and_markdown(tmp_path):
    left, right, out = tmp_path / "left", tmp_path / "right", tmp_path / "out"
    _write_corpus(left)
    _write_corpus(right)
    assert csc.main(["--left", str(left), "--right", str(right), "--out-dir", str(out)]) == 0
    payload = json.loads((out / "corpus_rebuild.json").read_text(encoding="utf-8"))
    assert payload["inputs"]["left"] == str(left)
    assert len(payload["comparison"]) == len(csc._MEASURES)
    assert (out / "corpus_rebuild.md").is_file()


def test_inspect_reads_train_config_from_top_level(tmp_path):
    d = tmp_path / "top"
    _write_corpus(d)
    (d / "manifest.json").write_bytes(
        json.dumps({"train_config": "configs/train/top.yaml", "data": {"sources": []}}).encode(
            "utf-8"
        )
    )
    assert csc.inspect(d)["manifest"]["train_config"] == "configs/train/top.yaml"


def test_inspect_falls_back_to_data_train_config(tmp_path):
    d = tmp_path / "nested"
    _write_corpus(d)
    (d / "manifest.json").write_bytes(
        json.dumps({"data": {"train_config": "configs/train/nested.yaml"}}).encode("utf-8")
    )
    assert csc.inspect(d)["manifest"]["train_config"] == "configs/train/nested.yaml"


def test_prompt_lengths_uses_manifest_budget_and_flags_over_budget_rows(tmp_path):
    d = tmp_path / "over"
    _write_corpus(d)
    rows = [
        json.loads(line) for line in (d / "train.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    rows[0]["messages"][1]["content"] += "x" * 7000
    (d / "train.jsonl").write_bytes(
        ("\n".join(json.dumps(row) for row in rows) + "\n").encode("utf-8")
    )
    result = csc.prompt_lengths(d)
    assert result["status"] == "measured"
    assert result["budget"] == 5982
    assert result["user_chars_max"] > 7000
    assert result["context_chars_gt_budget_share"] == pytest.approx(0.1)
    assert result["user_chars_p95"] >= result["user_chars_median"]
    assert result["scaffolding_chars"] is not None
    assert result["context_chars_max"] < result["user_chars_max"]


def test_prompt_lengths_without_a_budget_leaves_the_share_unmeasured(tmp_path):
    d = tmp_path / "nobudget"
    _write_corpus(d)
    payload = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    payload.pop("character_budget")
    (d / "manifest.json").write_bytes(json.dumps(payload).encode("utf-8"))
    result = csc.prompt_lengths(d)
    assert result["user_chars_median"] is not None  # lengths are still measured
    assert result["context_chars_gt_budget_share"] is None  # but the threshold is not


def test_prompt_lengths_counts_missing_user_turns_instead_of_dropping_them(tmp_path):
    d = tmp_path / "missinguser"
    _write_corpus(d, n_rows=10)
    rows = [
        json.loads(line) for line in (d / "train.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    rows[0]["messages"] = [{"role": "system", "content": "s"}]
    (d / "train.jsonl").write_bytes(
        ("\n".join(json.dumps(row) for row in rows) + "\n").encode("utf-8")
    )
    result = csc.prompt_lengths(d)
    assert result["n_rows"] == 9
    assert result["n_missing_user"] == 1


def test_filing_tradeoff_is_measured_on_truncated_rows_only(tmp_path):
    d = tmp_path / "filing"
    _write_corpus(d, n_rows=10, filing_repeats=1)
    short = csc.prompt_lengths(d)
    _write_corpus(d, n_rows=10, filing_repeats=40)
    long = csc.prompt_lengths(d)
    assert short["n_truncated_with_filing"] == 5
    assert long["truncated_filing_chars_median"] > short["truncated_filing_chars_median"]
    # A row that is not truncated must not enter the filing-tradeoff statistic.
    assert short["n_truncated_with_filing"] == long["n_truncated_with_filing"]


def test_length_measures_go_not_measured_without_killing_the_stat_measures(tmp_path):
    left, right = tmp_path / "left", tmp_path / "right"
    _write_corpus(left)
    _write_corpus(right)
    inspected_left, inspected_right = csc.inspect(left), csc.inspect(right)
    inspected_right["lengths"] = {"status": "not_measured", "reason": "forced"}
    rows = {row["key"]: row for row in csc.compare(inspected_left, inspected_right)}
    assert rows["n_rows"]["verdict"] == "unchanged"
    assert rows["user_chars_median"]["verdict"] == "not_measured"
    assert rows["context_chars_gt_budget_share"]["verdict"] == "not_measured"
    assert rows["user_chars_median"]["delta"] is None


def test_quantile_is_three_valued_on_empty_rows():
    assert csc._quantile([], 0.5) is None
    assert csc._quantile([10, 20, 30, 40], 0.5) == 25


def test_cli_runs_as_a_direct_script_without_package_import(tmp_path):
    import subprocess
    import sys

    left, right, out = tmp_path / "left", tmp_path / "right", tmp_path / "out"
    _write_corpus(left)
    _write_corpus(right, tag="b")
    script_path = Path(csc.__file__).resolve()
    root = script_path.parents[1]
    proc = subprocess.run(
        [
            sys.executable,
            str(script_path),
            "--left",
            str(left),
            "--right",
            str(right),
            "--out-dir",
            str(out),
        ],
        cwd=root,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert (out / "corpus_rebuild.json").is_file()
    assert "| train_config |" in (out / "corpus_rebuild.md").read_text(encoding="utf-8")
