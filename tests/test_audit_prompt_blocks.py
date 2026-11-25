"""Mutation tests for the training-prompt block audit.

Every judgement below has a counterpart that must fail when the input is broken:
truncation attribution (True/False/missing are three distinct outcomes), a
missing block must not be silently dropped, a constant column must not be
reported as varying, and an unmeasured declaration must not become False.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import scripts.audit_prompt_blocks as apb

DECLARED = ("debt_to_equity", "vol_60d", "sent_mean_30d")


def _row(
    *,
    signals: str | None = "",
    label: int | None = 0,
    truncated: bool | None = False,
    n_news: int = 0,
    news: str = "",
    filings: str = "filing text",
    with_user: bool = True,
) -> dict:
    signal_block = (
        "<MISSING_SIGNAL_TAG/>"
        if signals is None
        else f"<STRUCTURED_SIGNALS>\n{signals}\n</STRUCTURED_SIGNALS>"
    )
    user = (
        "<AS_OF>2008-01-01</AS_OF>\n"
        f"{signal_block}\n"
        f"<FILING_EXCERPTS>\n{filings}\n</FILING_EXCERPTS>\n"
        f"<NEWS>\n{news}\n</NEWS>"
    )
    messages = [{"role": "system", "content": "s"}]
    if with_user:
        messages.append({"role": "user", "content": user})
    meta: dict = {"n_news": n_news}
    if label is not None:
        meta["label_binary"] = label
    if truncated is not None:
        meta["truncated"] = truncated
    return {"messages": messages, "meta": meta}


def _write(directory: Path, rows: list[dict], split: str = "train") -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{split}.jsonl").write_bytes(
        ("\n".join(json.dumps(row) for row in rows) + "\n").encode("utf-8")
    )


def test_empty_signal_attribution_keeps_three_outcomes(tmp_path):
    _write(
        tmp_path,
        [
            _row(signals="", truncated=True),
            _row(signals="", truncated=False),
            _row(signals="", truncated=None),
        ],
    )
    result = apb.audit(tmp_path, "train", DECLARED)
    empty = result["empty_signal_block"]
    assert empty["n"] == 3
    assert empty["caused_by_truncation"] == 1
    assert empty["not_caused_by_truncation"] == 1
    assert empty["truncation_unknown"] == 1
    assert result["n_missing_truncated"] == 1


def test_missing_signal_block_is_not_silently_dropped(tmp_path):
    _write(tmp_path, [_row(signals=None)])
    result = apb.audit(tmp_path, "train", DECLARED)
    assert result["n_rows"] == 1
    assert result["n_missing_user"] == 0
    assert result["empty_signal_block"]["n"] == 1
    assert result["empty_signal_block"]["truncation_unknown"] == 1


def test_constant_and_absent_columns_are_distinguished(tmp_path):
    _write(
        tmp_path,
        [_row(signals="debt_to_equity: 1.0"), _row(signals="debt_to_equity: 1.0")],
    )
    result = apb.audit(tmp_path, "train", DECLARED)
    assert result["columns"]["constant"] == ["debt_to_equity"]
    assert result["columns"]["absent"] == ["vol_60d", "sent_mean_30d"]
    assert result["columns"]["varying"] == []
    assert result["verdict"]["prompt_has_discriminative_signals"] is False


def test_a_varying_column_prevents_the_negative_verdict(tmp_path):
    _write(
        tmp_path,
        [
            _row(signals="debt_to_equity: 1.0"),
            _row(signals="debt_to_equity: 2.0"),
            _row(signals="", truncated=True),
        ],
    )
    result = apb.audit(tmp_path, "train", DECLARED)
    assert result["columns"]["varying"] == ["debt_to_equity"]
    assert result["verdict"]["prompt_has_discriminative_signals"] is None


def test_unmeasured_declaration_stays_none_not_false(tmp_path):
    _write(tmp_path, [_row(signals="debt_to_equity: 1.0")])
    result = apb.audit(tmp_path, "train", None)
    assert result["declared_columns"] is None
    assert result["verdict"]["prompt_has_discriminative_signals"] is None
    assert "not measured" in result["verdict"]["reason"]
    assert result["unexpected_signal_keys"] == {"debt_to_equity": 1}


def test_missing_label_keeps_positive_group_not_measured(tmp_path):
    _write(tmp_path, [_row(signals="", label=None, truncated=True)])
    result = apb.audit(tmp_path, "train", DECLARED)
    assert result["n_missing_label"] == 1
    assert result["positive"]["n"] is None
    assert result["positive"]["n_empty_signal"] is None


def test_news_meta_without_block_and_nonempty_block_are_separate(tmp_path):
    _write(
        tmp_path,
        [
            _row(n_news=3, news=""),
            _row(n_news=3, news="headline: something happened"),
        ],
    )
    result = apb.audit(tmp_path, "train", DECLARED)
    assert result["news"]["n_meta_positive_but_block_empty"] == 1
    assert result["news"]["n_nonempty_block"] == 1
    assert result["news"]["share"] == 0.5


def test_missing_user_turn_is_counted_not_skipped(tmp_path):
    _write(tmp_path, [_row(with_user=False)])
    result = apb.audit(tmp_path, "train", DECLARED)
    assert result["n_rows"] == 1
    assert result["n_missing_user"] == 1
    assert result["lengths"]["user_chars_median"] is None


def test_markdown_displays_the_recorded_values(tmp_path):
    _write(
        tmp_path,
        [_row(signals="", truncated=True), _row(signals="vol_60d: 0.4")],
    )
    result = apb.audit(tmp_path, "train", DECLARED)
    text = apb.render_markdown(result)
    assert "| empty signal blocks | 1 / 2 (0.5000) |" in text
    assert "| sent_mean_30d | 0 | 0 |" in text
    assert "not measured" in text  # the None verdict


def test_main_writes_reports_and_cli_runs_as_a_direct_script(tmp_path):
    sft_dir, out = tmp_path / "sft", tmp_path / "out"
    _write(sft_dir, [_row(signals="vol_60d: 0.4")])
    assert apb.main(["--sft-dir", str(sft_dir), "--out-dir", str(out)]) == 0
    assert (out / "prompt_blocks_train.json").is_file()
    assert (out / "prompt_blocks_train.md").is_file()

    script = Path(apb.__file__).resolve()
    root = script.parents[1]
    proc = subprocess.run(
        [
            sys.executable,
            str(script),
            "--sft-dir",
            str(sft_dir),
            "--out-dir",
            str(out),
            "--declared-columns",
            ",".join(DECLARED),
        ],
        cwd=root,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert "status=measured" in proc.stdout
