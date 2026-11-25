"""Tests for scripts/audit_text_signal.py, including mutation tests on every gate.

The audit exists to decide whether another ~10 GPU hours is justified. Its dangerous
failure modes are all about a number being easy to misread, not about a crash:

* a constant score that is actually a parser default rather than the model's answer;
* "not measured" quietly becoming False (or a plausible estimate);
* the ablation retrain (which changes *both* label and input) being ruled out by
  measurements taken on the old label/input;
* a row set that got shorter without the report saying so.

Each gate therefore has a mutation test: break the input in the way the gate is meant
to catch, and assert the verdict changes.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "audit_text_signal_under_test", ROOT / "scripts" / "audit_text_signal.py"
)
ats = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = ats
SPEC.loader.exec_module(ats)


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------


def _lora_row(
    index: int,
    *,
    score: float = 0.0,
    y_true: int = 0,
    parsed: bool = True,
    raw_score: float | None = None,
) -> dict:
    raw_value = score if raw_score is None else raw_score
    raw = json.dumps({"score": raw_value, "severity": "low", "label": "tail_risk"})
    return {
        "ticker": f"T{index}",
        "as_of": f"2020-01-0{index + 1}",
        "y_true": y_true,
        "score": score,
        "parsed": parsed,
        "raw": raw,
        "citations": {"n_resolved": 0, "n_unresolved": 1},
    }


def _zero_shot_row(
    index: int, *, score: float = 0.45, y_true: int = 0, parsed: bool = True
) -> dict:
    return {
        "ticker": f"Z{index}",
        "as_of": f"2020-01-0{index + 1}",
        "y_true": y_true,
        "score": score,
        "parsed": parsed,
        "raw": json.dumps({"score": score, "severity": "medium"}),
        "citations": {"n_resolved": 1, "n_unresolved": 0},
    }


def _row(
    path: str,
    auc: float,
    pr_auc: float,
    lift: float,
    n_rows: int,
    ks_direction: str = "positives_higher",
) -> dict:
    return {
        "path": path,
        "label": "tail_risk",
        "split": "test",
        "n_rows": n_rows,
        "n_positives": 1,
        "n_negatives": n_rows - 1,
        "base_rate": 0.0574,
        "auc": auc,
        "ks": 0.1,
        "ks_direction": ks_direction,
        "pr_auc": pr_auc,
        "pr_auc_lift": lift,
    }


def make_report(
    *,
    lora_scores: list[float] | None = None,
    raw_override: float | None = None,
    n_attempted: int | None = None,
    dropped_positive: bool = False,
    missing_keys: tuple[str, ...] = (),
) -> dict:
    """A small but complete eval report. Mutations are applied through its arguments."""
    scores = lora_scores if lora_scores is not None else [0.0, 0.0, 0.0]
    lora_rows = [
        _lora_row(i, score=score, y_true=1 if i == 0 else 0, raw_score=raw_override)
        for i, score in enumerate(scores[:3])
    ]
    lora_rows.append(_lora_row(3, y_true=1 if dropped_positive else 0, parsed=False))
    zero_rows = [
        _zero_shot_row(0, score=0.45, y_true=1),
        _zero_shot_row(1, score=0.75, y_true=0),
        _zero_shot_row(2, y_true=1, parsed=False),
        _zero_shot_row(3, y_true=0, parsed=False),
    ]
    payload = {
        "metadata": {"label": "tail_risk", "split": "test"},
        "data": {"split_counts": {"train": 7307, "valid": 1833, "test": 3521}},
        "split_definition": {"counts": {"test": 3523}},
        "prompt": {
            "chars_budget": 5982,
            "corpus": {"agrees": True},
            "integrity": {"ok": True},
        },
        "rows": [
            _row("structured", 0.5756, 0.1048, 1.8261, 4),
            _row("structured_matched", 0.5408, 0.0864, 1.5063, 4),
            _row("text_baseline", 0.5670, 0.0693, 1.2076, 4),
            _row("fused", 0.5965, 0.1057, 1.8422, 4),
            _row("text_only_zero_shot", 0.4108, 0.0436, 0.8686, 2, ks_direction="negatives_higher"),
            _row("text_only_lora", 0.5, 0.0582, 1.0, 3, ks_direction="tied"),
        ],
        "predictions": {"text_only_lora": lora_rows, "text_only_zero_shot": zero_rows},
        "parse": {
            "text_only_lora": {
                "n_attempted": n_attempted or len(lora_rows),
                "n_dropped_positives": 1 if dropped_positive else 0,
            },
            "text_only_zero_shot": {"n_attempted": len(zero_rows), "n_dropped_positives": 1},
        },
        "citations": {
            "text_only_lora": {"n_resolved": 0, "n_unresolved": 3, "n_citations": 3},
            "text_only_zero_shot": {"n_resolved": 2, "n_unresolved": 0, "n_citations": 2},
        },
        "differences": [
            {
                "comparison": "text_only_lora - structured_matched",
                "metric": "pr_auc",
                "estimate": -0.0292,
                "crosses_zero": True,
            },
        ],
    }
    for key in missing_keys:
        payload.pop(key, None)
    return payload


def make_sft(
    directory: Path,
    *,
    split: str = "train",
    n: int = 10,
    n_positive: int = 1,
    news_empty: bool = True,
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{split}.jsonl"
    lines = []
    for index in range(n):
        positive = index < n_positive
        user = (
            "<AS_OF>2020-01-01</AS_OF>\n<TASK>label=tail_risk horizon_days=30</TASK>\n\n"
            "<STRUCTURED_SIGNALS>\nvol_60d: 0.2\n</STRUCTURED_SIGNALS>\n\n"
            "<FILING_EXCERPTS>\n[doc=10-K] some filing text here\n</FILING_EXCERPTS>\n\n"
            "<NEWS>\n" + ("" if news_empty else "[published=2020-01-01] headline\n") + "\n</NEWS>\n"
        )
        assistant = json.dumps(
            {
                "score": 1.0 if positive else 0.0,
                "severity": "critical" if positive else "low",
                "label": "tail_risk",
            }
        )
        lines.append(
            json.dumps(
                {
                    "messages": [
                        {"role": "system", "content": "instruction"},
                        {"role": "user", "content": user},
                        {"role": "assistant", "content": assistant},
                    ],
                    "meta": {
                        "label_binary": int(positive),
                        "truncated": True,
                        "sample_id": f"X-{index}",
                        "split": split,
                    },
                }
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _target(
    *, dominant: float = 0.9789, single_class: bool = True, empty_share: float = 0.0
) -> dict:
    """Verdict inputs are assembled directly; target_audit is tested separately."""
    return {
        "splits": {
            "train": {
                "status": "measured",
                "n_rows": 7307,
                "n_positive": 154,
                "dominant_score_share": dominant,
                "single_class_target": single_class,
                "empty_text_share": empty_share,
                "empty_news_share": 0.999,
                "truncated_share": 0.98,
                "text_region_chars": {"median": 5373.0},
            }
        }
    }


# ---------------------------------------------------------------------------
# prompt region parsing
# ---------------------------------------------------------------------------


def test_prompt_region_stats_counts_only_the_three_blocks():
    result = ats.prompt_region_stats(
        "<STRUCTURED_SIGNALS>\na: 1\n</STRUCTURED_SIGNALS>\n"
        "<FILING_EXCERPTS>\nhello\n</FILING_EXCERPTS>\n<NEWS>\n</NEWS>"
    )
    assert result["blocks_present"] is True
    assert result["signal_chars"] == 4
    assert result["filing_chars"] == 5
    assert result["news_chars"] == 0
    assert result["text_chars"] == 5


def test_prompt_region_stats_missing_block_is_none_not_zero():
    """A missing tag means a different renderer; it must not silently read as empty."""
    result = ats.prompt_region_stats("<FILING_EXCERPTS>\nhello\n</FILING_EXCERPTS>")
    assert result["blocks_present"] is False
    assert result["news_chars"] is None
    assert result["text_chars"] is None


# ---------------------------------------------------------------------------
# attribution and its mutations
# ---------------------------------------------------------------------------


def test_attribution_detects_a_constant_written_by_the_model():
    result = ats.attribution(make_report(), "text_only_lora")
    assert result["constant_output"] is True
    assert result["distinct_scores"] == 1
    assert result["raw_verification"]["raw_score_equals_parsed"] is True
    assert result["raw_verification"]["n_mismatch"] == 0
    assert result["citations"]["n_resolved"] == 0


def test_mutation_one_non_constant_score_must_flip_the_verdict():
    """Break the constancy; the gate must stop calling it a constant output."""
    broken = ats.attribution(make_report(lora_scores=[0.0, 0.7, 0.0]), "text_only_lora")
    assert broken["constant_output"] is False
    assert broken["distinct_scores"] == 2


def test_mutation_raw_score_mismatch_must_flip_the_parser_default_guard():
    """If the score in the model's own JSON differs, it is not the model's constant."""
    broken = ats.attribution(make_report(raw_override=0.9), "text_only_lora")
    assert broken["raw_verification"]["raw_score_equals_parsed"] is False
    assert broken["raw_verification"]["n_mismatch"] == 3


def test_attribution_missing_predictions_is_not_measured_not_failure():
    payload = make_report()
    payload["predictions"]["text_only_lora"] = []
    result = ats.attribution(payload, "text_only_lora")
    assert result["status"] == "not_measured"
    assert result["constant_output"] is None


def test_rowset_mismatch_is_reported_instead_of_silently_shrinking():
    result = ats.attribution(make_report(n_attempted=99), "text_only_lora")
    assert result["rowset"]["consistent"] is False
    assert "not silently dropped" in result["rowset"]["note"]


def test_zero_shot_dropped_positive_rate_is_measured_not_assumed():
    result = ats.attribution(make_report(), "text_only_zero_shot")
    dropped = result["dropped_rows"]
    assert dropped["n_dropped_positive"] == 1
    assert dropped["dropped_positive_rate"] == 0.5
    assert dropped["overall_failure_rate"] == 0.5
    assert dropped["positives_dropped_more_often"] is False


def test_validate_report_payload_refuses_missing_sections():
    with pytest.raises(ValueError, match="missing required sections"):
        ats.validate_report_payload(make_report(missing_keys=("parse",)))


# ---------------------------------------------------------------------------
# target audit and its mutations
# ---------------------------------------------------------------------------


def test_target_audit_measures_single_class_and_empty_news(tmp_path):
    make_sft(tmp_path, n=30, n_positive=1)
    result = ats.target_audit(tmp_path)["splits"]["train"]
    assert result["status"] == "measured"
    assert result["n_rows"] == 30
    assert result["score_counts"] == {"0.0": 29, "1.0": 1}
    assert result["single_class_target"] is True
    assert result["n_empty_news_block"] == 30
    assert result["empty_news_share"] == 1.0
    assert result["n_empty_text_region"] == 0
    assert result["n_examples_with_missing_blocks"] == 0


def test_mutation_balanced_target_is_not_single_class(tmp_path):
    make_sft(tmp_path, n=10, n_positive=5)
    result = ats.target_audit(tmp_path)["splits"]["train"]
    assert result["dominant_score_share"] == 0.5
    assert result["single_class_target"] is False


def test_target_audit_missing_split_is_not_measured(tmp_path):
    result = ats.target_audit(tmp_path)["splits"]["train"]
    assert result["status"] == "not_measured"
    assert "decision" not in result


# ---------------------------------------------------------------------------
# baseline review and its mutations
# ---------------------------------------------------------------------------


def test_baseline_review_keeps_pr_auc_and_auc_directions_separate():
    result = ats.baseline_review(make_report())
    matched = result["increments"]["text_baseline_minus_structured_matched"]
    assert round(matched["pr_auc"], 4) == -0.0171
    assert round(matched["auc"], 4) == 0.0262
    fused = result["increments"]["fused_minus_structured"]
    assert round(fused["pr_auc"], 4) == 0.0009
    assert result["differences_total"] == 1
    assert len(result["lora_paired_differences"]) == 1


def test_mutation_swapping_two_pr_auc_rows_flips_the_increment():
    payload = make_report()
    for row in payload["rows"]:
        if row["path"] == "text_baseline":
            row["pr_auc"] = 0.20
    result = ats.baseline_review(payload)
    assert result["increments"]["text_baseline_minus_structured_matched"]["pr_auc"] > 0


def test_baseline_review_missing_row_is_not_measured():
    payload = make_report()
    payload["rows"] = [row for row in payload["rows"] if row["path"] != "fused"]
    result = ats.baseline_review(payload)
    assert result["increments"]["fused_minus_structured"]["pr_auc"] is None


# ---------------------------------------------------------------------------
# verdict: the two questions must stay separate
# ---------------------------------------------------------------------------


def _all_negative_inputs():
    attrib = {
        "text_only_lora": {
            "constant_output": True,
            "raw_verification": {"raw_score_equals_parsed": True},
            "reported_metrics": {
                "pr_auc": 0.0582,
                "base_rate": 0.0582,
                "pr_auc_lift": 1.0,
                "ks_direction": "tied",
            },
        },
        "text_only_zero_shot": {
            "dropped_rows": {
                "positives_dropped_more_often": True,
                "dropped_positive_rate": 0.396,
                "overall_failure_rate": 0.31,
            },
        },
    }
    baselines = {
        "increments": {
            "text_baseline_minus_structured_matched": {"pr_auc": -0.0171, "auc": 0.0262},
            "fused_minus_structured": {"pr_auc": 0.0009, "auc": 0.0209},
        }
    }
    return attrib, _target(), baselines


def test_verdict_rules_out_only_the_same_target_retrain():
    attrib, target, baselines = _all_negative_inputs()
    result = ats.verdict(attrib, target, baselines)
    assert result["same_target_retrain"]["decision"] is False
    assert result["same_target_retrain"]["status"] == "not_supported"
    assert result["ablation_retrain"]["decision"] is None
    assert result["ablation_retrain"]["status"] == "not_measured"
    assert len(result["negative_priors"]) >= 4


def test_mutation_ablation_must_never_be_ruled_out_by_these_checks():
    """The ablation changes label AND input; a False here would be a false conclusion."""
    attrib, target, baselines = _all_negative_inputs()
    attrib["text_only_lora"]["reported_metrics"]["pr_auc"] = 0.9
    result = ats.verdict(attrib, target, baselines)
    assert result["ablation_retrain"]["decision"] is None


def test_mutation_a_non_constant_lora_makes_same_target_undetermined():
    attrib, target, baselines = _all_negative_inputs()
    attrib["text_only_lora"]["constant_output"] = False
    result = ats.verdict(attrib, target, baselines)
    assert result["same_target_retrain"]["decision"] is None
    assert result["same_target_retrain"]["status"] == "undetermined"


def test_mutation_missing_check_stays_none_not_false():
    """not measured must never collapse into a negative answer."""
    attrib, target, baselines = _all_negative_inputs()
    target["splits"]["train"]["empty_text_share"] = None
    result = ats.verdict(attrib, target, baselines)
    assert result["checks"]["text_input_mostly_empty"] is None
    assert result["same_target_retrain"]["decision"] is None


def test_mutation_balanced_target_makes_same_target_undetermined():
    attrib, target, baselines = _all_negative_inputs()
    target["splits"]["train"]["single_class_target"] = False
    result = ats.verdict(attrib, target, baselines)
    assert result["same_target_retrain"]["decision"] is None


# ---------------------------------------------------------------------------
# end to end: files on disk, display and record must agree
# ---------------------------------------------------------------------------


def test_main_writes_both_outputs_and_the_display_matches_the_record(tmp_path):
    report_path = tmp_path / "lora_eval.json"
    report_path.write_text(json.dumps(make_report()), encoding="utf-8")
    sft_dir = tmp_path / "sft"
    make_sft(sft_dir, n=30, n_positive=1)
    make_sft(sft_dir, split="valid", n=5, n_positive=1)
    out_dir = tmp_path / "out"
    code = ats.main(
        [
            "--eval-json",
            str(report_path),
            "--sft-dir",
            str(sft_dir),
            "--out-dir",
            str(out_dir),
        ]
    )
    assert code == 0
    payload = json.loads((out_dir / "text_signal_audit.json").read_text(encoding="utf-8"))
    markdown = (out_dir / "text_signal_audit.md").read_text(encoding="utf-8")
    assert payload["status"] == "measured"
    assert payload["attribution"]["text_only_lora"]["constant_output"] is True
    assert payload["target"]["splits"]["train"]["single_class_target"] is True
    assert payload["verdict"]["ablation_retrain"]["decision"] is None
    # Displayed numbers come from the same dict, not a second source.
    dominant = payload["target"]["splits"]["train"]["dominant_score_share"]
    assert ats._fmt(dominant) in markdown
    assert "not measured" in markdown  # the ablation verdict
    assert "受控消融重训" in markdown


def test_main_returns_two_when_the_input_is_unreadable(tmp_path):
    code = ats.main(
        [
            "--eval-json",
            str(tmp_path / "absent.json"),
            "--sft-dir",
            str(tmp_path / "absent_sft"),
            "--out-dir",
            str(tmp_path / "out"),
        ]
    )
    assert code == 2
