"""Mutation tests for the explicit prompt contract (pin_structured_signals).

The default must stay byte-identical to the historical prompt, the pinned path
must keep every declared signal line, and an unmeasured corpus contract must not
collapse into True or False.
"""

from __future__ import annotations

import json
from datetime import date
from types import SimpleNamespace

import pandas as pd
import pytest
from typer.testing import CliRunner

from shingan.cli import app
from shingan.eval.lora import corpus_scope
from shingan.pipeline import sft_examples
from shingan.prompts import (
    FilingExcerpt,
    NewsItem,
    PromptContext,
    build_user_prompt,
    truncate_context,
)

SIGNALS = {f"signal_{index}": round(index * 0.07, 2) for index in range(12)}


def _context(*, filing_chars: int = 2000) -> PromptContext:
    return PromptContext(
        as_of=date(2019, 3, 1),
        label="tail_risk",
        horizon_days=30,
        structured_signals=dict(SIGNALS),
        filings=[
            FilingExcerpt(
                doc_type="10-K",
                filed=date(2019, 2, 26),
                section="Item 1A",
                text="x" * filing_chars,
                accession="a",
            )
        ],
        news=[
            NewsItem(
                published=date(2019, 2, 20),
                source="reuters",
                title="headline",
                body="y" * 500,
            )
        ],
    )


def test_default_truncate_is_byte_identical_to_explicit_false():
    context = _context()
    default = truncate_context(context, budget_chars=400)
    explicit = truncate_context(context, budget_chars=400, pin_signals=False)
    assert build_user_prompt(default) == build_user_prompt(explicit)
    assert default.drop_log == explicit.drop_log


def test_default_deletes_signals_but_pinned_keeps_all():
    context = _context()
    default = truncate_context(context, budget_chars=400)
    pinned = truncate_context(context, budget_chars=400, pin_signals=True)
    assert any("dropped signal" in entry for entry in default.drop_log)
    assert set(default.structured_signals) != set(SIGNALS)
    assert set(pinned.structured_signals) == set(SIGNALS)
    assert not any("dropped signal" in entry for entry in pinned.drop_log)


def test_pinned_shrinks_filing_text_instead_of_signals():
    context = _context()
    default = truncate_context(context, budget_chars=400)
    pinned = truncate_context(context, budget_chars=400, pin_signals=True)
    assert len(pinned.filings[0].text) < len(default.filings[0].text)
    assert len(pinned.filings[0].text) >= 200


def test_pinned_guard_terminates_when_budget_is_smaller_than_the_signals():
    context = _context(filing_chars=250)
    pinned = truncate_context(context, budget_chars=1, pin_signals=True)
    assert set(pinned.structured_signals) == set(SIGNALS)
    assert pinned.truncated is True


def _scope(tmp_path, payload):
    (tmp_path / "manifest.json").write_bytes(json.dumps(payload).encode("utf-8"))
    return corpus_scope(tmp_path, run_budget=5982, run_seq_length=4096)


def test_corpus_scope_reads_a_pinned_contract(tmp_path):
    scope = _scope(
        tmp_path,
        {
            "character_budget": 5982,
            "max_seq_length": 4096,
            "prompt_contract": {
                "pin_structured_signals": True,
                "declared_signal_columns": list(SIGNALS),
                "character_budget": 5982,
            },
        },
    )
    assert scope.pin_signals is True
    assert scope.pin_signals_active is True
    assert "pinned" in scope.describe()
    assert "corpus scope:" in scope.describe()
    assert scope.as_dict()["pin_signals"] is True


def test_corpus_scope_reads_a_deletable_contract(tmp_path):
    scope = _scope(
        tmp_path,
        {
            "character_budget": 5982,
            "prompt_contract": {"pin_structured_signals": False},
        },
    )
    assert scope.pin_signals is False
    assert scope.pin_signals_active is False
    assert "deletable" in scope.describe()


@pytest.mark.parametrize(
    "payload",
    [
        {"character_budget": 5982},
        {"character_budget": 5982, "prompt_contract": {"pin_structured_signals": "true"}},
        {"character_budget": 5982, "prompt_contract": None},
    ],
)
def test_missing_or_invalid_contract_stays_not_measured(tmp_path, payload):
    scope = _scope(tmp_path, payload)
    assert scope.pin_signals is None
    assert scope.pin_signals_active is False
    assert "not measured" in scope.describe()
    assert scope.as_dict()["pin_signals"] is None


def test_absent_manifest_is_not_measured(tmp_path):
    scope = corpus_scope(tmp_path, run_budget=5982, run_seq_length=4096)
    assert scope.manifest_present is False
    assert scope.agrees is None
    assert scope.pin_signals_active is False


def _fake_config() -> SimpleNamespace:
    return SimpleNamespace(
        labels=SimpleNamespace(targets=["tail_risk"], horizon_days=lambda label: 30),
        lora=SimpleNamespace(max_seq_length=4096),
        data=SimpleNamespace(sources=["prices_yfinance", "edgar"]),
    )


def _empty_panel() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "ticker": ["TEST"],
            "as_of": [pd.Timestamp("2020-01-01")],
            "split": ["train"],
            "label_mask_tail_risk": [False],
            "label_tail_risk": [0],
            "event_date_tail_risk": [None],
            "source_of_record_tail_risk": ["price"],
        }
    )


@pytest.mark.parametrize("pin", [False, True])
def test_sft_examples_records_the_contract_in_the_manifest(monkeypatch, pin):
    import shingan.pipeline as pipeline_module

    seen: dict[str, object] = {}

    def fake_contexts(panel, build, config, label, budget, **kwargs):
        seen["pin_signals"] = kwargs.get("pin_signals")
        return {}

    monkeypatch.setattr(pipeline_module, "build_prompt_contexts", fake_contexts)
    records, manifest = sft_examples(
        _empty_panel(),
        SimpleNamespace(text_context=[]),
        _fake_config(),
        labels=["tail_risk"],
        provenance={},
        pin_signals=pin,
    )
    assert seen["pin_signals"] is pin
    contract = manifest["prompt_contract"]
    assert contract["pin_structured_signals"] is pin
    assert len(contract["declared_signal_columns"]) == 12
    assert contract["character_budget"] == 5982
    assert records == {"train": [], "valid": []}


@pytest.mark.parametrize(
    ("flag", "expected"),
    [("--pin-signals", True), ("--no-pin-signals", False), (None, False)],
)
def test_cli_forwards_pin_signals_to_sft_examples(tmp_path, monkeypatch, flag, expected):
    import shingan.data.builder as builder_module
    import shingan.pipeline as pipeline_module

    seen: dict[str, object] = {}

    def fake_build_panel(config, write: bool = False):
        return SimpleNamespace(
            panel=pd.DataFrame({"ticker": ["T"], "as_of": [pd.Timestamp("2020-01-01")]})
        )

    def fake_sft_examples(panel, build, config, **kwargs):
        seen["pin_signals"] = kwargs.get("pin_signals")
        return {"train": [], "valid": []}, {
            "per_label": {},
            "prompts_truncated": 0,
            "character_budget": 5982,
            "max_seq_length": 4096,
            "target_rule": "score = label_binary",
            "score_is_binary": True,
            "severity_carries_information": False,
            "train_config": None,
            "data": {},
        }

    monkeypatch.setattr(builder_module, "build_panel", fake_build_panel)
    monkeypatch.setattr(pipeline_module, "sft_examples", fake_sft_examples)
    args = ["data", "sft", "--out", str(tmp_path / "out")]
    if flag:
        args.append(flag)
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    assert seen["pin_signals"] is expected


def _historical_truncate(context: PromptContext, *, budget_chars: int) -> PromptContext:
    """Frozen copy of the pre-contract algorithm, used as an independent oracle.

    Deliberately duplicated rather than imported: if the default path ever changes
    what the model sees, this comparison fails instead of agreeing with itself.
    """
    from dataclasses import replace

    from shingan.prompts import _context_chars

    signals = dict(context.structured_signals)
    filings = list(context.filings)
    news = list(context.news)
    drop_log: list[str] = []
    while _context_chars(signals, filings, news) > budget_chars:
        if news:
            news.pop(0)
            drop_log.append("dropped news")
            continue
        if len(filings) > 1:
            victim = max(filings, key=lambda item: (item.priority, len(item.text)), default=None)
            if victim is not None:
                filings.remove(victim)
                drop_log.append("dropped filing section")
                continue
        if signals:
            del signals[list(signals)[-1]]
            drop_log.append("dropped signal")
            continue
        if filings:
            excessive = _context_chars(signals, filings, news) - budget_chars
            only = filings[0]
            keep = max(200, len(only.text) - excessive - 32)
            if keep >= len(only.text):
                break  # a budget smaller than the minimum kept section cannot shrink further
            filings[0] = replace(only, text=only.text[:keep])
            drop_log.append("hard-truncated section")
            continue
        break
    return PromptContext(
        as_of=context.as_of,
        label=context.label,
        horizon_days=context.horizon_days,
        structured_signals=signals,
        filings=filings,
        news=news,
        truncated=bool(drop_log),
        drop_log=drop_log,
    )


@pytest.mark.parametrize("budget", [400, 1000, 5982])
def test_default_path_matches_the_frozen_historical_algorithm(budget):
    context = _context()
    current = truncate_context(context, budget_chars=budget)
    frozen = _historical_truncate(context, budget_chars=budget)
    assert build_user_prompt(current) == build_user_prompt(frozen)
