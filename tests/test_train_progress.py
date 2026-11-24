"""Tests for scripts/train_progress.py, including mutation tests on the verdict.

The health check exists because a live log is not evidence of healthy training:
the 2026-10-01 run printed tqdm updates for 6.5 days while thrashing at ~140 W.
These tests pin down that the checker notices intermittent stalls and does not
misread tqdm's smoothed ``s/it`` as the real per-step wall clock.
"""
from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("train_progress_under_test", ROOT / "scripts" / "train_progress.py")
tp = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = tp  # dataclass needs the module registered while it is built
SPEC.loader.exec_module(tp)


def make_log(durations: list[float], total: int = 20) -> str:
    """Build a tqdm-like stream from real per-step durations.

    The printed ``s/it`` is deliberately kept at the healthy 24.5 s/it so that
    any test relying on it (instead of the elapsed delta) would be wrong.
    """
    chunks = []
    elapsed = 0
    for step, delta in enumerate(durations, start=1):
        elapsed += int(delta)
        h, rem = divmod(elapsed, 3600)
        m, s = divmod(rem, 60)
        stamp = f"{h:d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"
        chunks.append(f" {step}/{total} [{stamp}<00:10, 24.50s/it]")
    return "".join(chunks)


LOSS_ROW = (
    "{'loss': '0.7327', 'grad_norm': '0.104', 'learning_rate': '4.171e-05', "
    "'entropy': '0.6364', 'num_tokens': '6754000', 'mean_token_accuracy': '0.83', "
    "'epoch': '0.5693'}"
)


def test_parse_elapsed_accepts_both_tqdm_formats():
    assert tp.parse_elapsed("04:09") == 249
    assert tp.parse_elapsed("5:06:43") == 18403


def test_parse_progress_keeps_last_print_of_each_step():
    text = make_log([25] * 10)
    duplicated = text + " 10/20 [04:10<00:10, 24.50s/it]"
    records = tp.parse_progress(duplicated)
    assert len(records) == 10
    assert records[-1].step == 10
    assert records[-1].elapsed_s == 250


def test_parse_losses_infers_step_from_epoch_fraction():
    rows = tp.parse_losses(LOSS_ROW, total_steps=457)
    assert len(rows) == 1
    assert rows[0]["step"] == 260
    assert rows[0]["step_inferred"] is True
    assert rows[0]["loss"] == "0.7327"


def test_parse_losses_keeps_explicit_step_untouched():
    row = LOSS_ROW[:-1] + ", 'step': 7}"
    rows = tp.parse_losses(row, total_steps=457)
    assert rows[0]["step"] == 7
    assert "step_inferred" not in rows[0]


def test_step_durations_uses_elapsed_delta_not_smoothed_rate():
    # tqdm prints 24.50s/it for every step; the real step 3 took 169 s.
    records = tp.parse_progress(make_log([25, 25, 169]))
    durations = tp.step_durations(records)
    assert durations == [(2, 25.0), (3, 169.0)]


def test_smooth_run_is_healthy():
    records = tp.parse_progress(make_log([25] * 30, total=30))
    out = tp.summarize(
        records, [], expected_steps=30, baseline=24.5, stall_threshold=60,
        stale_after_s=300, log_mtime=time.time(),
    )
    assert out["verdict"] == "COMPLETE"  # finished runs are complete, not healthy
    out2 = tp.summarize(
        records, [], expected_steps=100, baseline=24.5, stall_threshold=60,
        stale_after_s=300, log_mtime=time.time(),
    )
    assert out2["verdict"] == "HEALTHY"
    assert out2["avg_recent20"] == pytest.approx(25.0)


def test_mutation_intermittent_stalls_flip_verdict_to_degraded():
    """Mutation test: break a healthy run with 169 s stalls; the check must fail loud.

    A second mutation raises the degrade factor until the broken run looks fine --
    the threshold is part of the signal, so it is pinned here too.
    """
    healthy = tp.parse_progress(make_log([25] * 30))
    broken = tp.parse_progress(make_log([25, 25, 25, 169, 25, 25, 25, 205] * 4))
    healthy_out = tp.summarize(
        healthy, [], expected_steps=100, baseline=24.5, stall_threshold=60,
        stale_after_s=300, log_mtime=time.time(),
    )
    broken_out = tp.summarize(
        broken, [], expected_steps=100, baseline=24.5, stall_threshold=60,
        stale_after_s=300, log_mtime=time.time(),
    )
    assert healthy_out["verdict"] == "HEALTHY"
    assert broken_out["verdict"] == "DEGRADED (paging-like stalls)"
    assert broken_out["first_stall"] == (4, 169.0)
    assert broken_out["worst_stall"][1] == 205.0
    assert broken_out["avg_recent20"] > 24.5 * 1.5

    blinded = tp.summarize(
        broken, [], expected_steps=100, baseline=24.5, stall_threshold=60,
        stale_after_s=300, log_mtime=time.time(), degrade_factor=100.0,
        max_stall_fraction=1.0,
    )
    assert blinded["verdict"] == "HEALTHY"


def test_stale_log_is_stalled_even_with_progress():
    records = tp.parse_progress(make_log([25] * 30))
    out = tp.summarize(
        records, [], expected_steps=100, baseline=24.5, stall_threshold=60,
        stale_after_s=300, log_mtime=time.time() - 3600,
    )
    assert out["verdict"] == "STALLED (log not updated)"


def test_checkpoints_read_trainer_state(tmp_path: Path):
    ckpt = tmp_path / "checkpoint-250"
    ckpt.mkdir()
    for name in tp.REQUIRED_CHECKPOINT_FILES:
        (ckpt / name).write_text("x", encoding="utf-8")
    (ckpt / "trainer_state.json").write_text(json.dumps({"global_step": 250}), encoding="utf-8")
    (tmp_path / "checkpoint-300").mkdir()  # valid name, half-written save
    (tmp_path / "checkpoint-300" / "README.md").write_text("card", encoding="utf-8")
    (tmp_path / "checkpoint-bad").mkdir()  # invalid name, must be ignored
    found = tp.checkpoints(tmp_path)
    assert len(found) == 2
    assert found[0]["name"] == "checkpoint-250"
    assert found[0]["global_step"] == 250
    assert found[0]["complete"] is True
    assert found[1]["name"] == "checkpoint-300"
    assert found[1]["global_step"] is None
    assert found[1]["complete"] is False
    assert "adapter_model.safetensors" in found[1]["missing"]


def test_cli_missing_log_exits_2(tmp_path: Path, capsys):
    rc = tp.main(["--log", str(tmp_path / "nope.log")])
    assert rc == 2
    assert "log not found" in capsys.readouterr().err


def test_json_report_names_only_complete_checkpoints(tmp_path: Path, capsys):
    """A later but half-written checkpoint must not be chosen as the resume point."""
    out = tmp_path / "artifacts"
    out.mkdir()
    complete = out / "checkpoint-250"
    complete.mkdir()
    for name in tp.REQUIRED_CHECKPOINT_FILES:
        (complete / name).write_text("x", encoding="utf-8")
    (complete / "trainer_state.json").write_text(
        json.dumps({"global_step": 250}), encoding="utf-8"
    )
    (out / "checkpoint-300").mkdir()  # half-written, later step, must NOT win
    log = tmp_path / "train.log"
    log.write_text(make_log([24.5] * 3, total=457), encoding="utf-8")

    rc = tp.main(["--log", str(log), "--out-dir", str(out), "--json"])
    payload = json.loads(capsys.readouterr().out)

    assert rc == 0
    assert payload["resume_from"] == "checkpoint-250"


def test_progress_required_files_match_the_package_constant():
    """The script and the training gate must agree on what a checkpoint needs."""
    from shingan.models.lora import CHECKPOINT_REQUIRED_FILES

    assert tuple(tp.REQUIRED_CHECKPOINT_FILES) == CHECKPOINT_REQUIRED_FILES


def test_resume_log_ignores_other_bars_and_accepts_it_per_s():
    """The real 2026-11-24 resume log: a 443-total tqdm bar and it/s training rows.

    Before the total filter this read as "2/443, 1.0 s/step, HEALTHY, ETA 7m" --
    a report that is worse than no report because it looks confident.
    """
    text = (
        "Tokenizing eval dataset: 100%|x| 1833/1833 [00:02<00:00, 632.52 examples/s]\n"
        "  1/443 [00:01<08:53,  1.21s/it]\n"
        "  2/443 [00:02<09:17,  1.26s/it]\n"
        "  0/457 [00:00<?, ?it/s]\n"
        " 55%|x| 251/457 [00:30<00:25,  8.13it/s]\n"
        " 55%|x| 252/457 [01:13<01:14,  2.74it/s]\n"
        " 55%|x| 253/457 [01:39<01:55,  1.76it/s]\n"
        " 56%|x| 254/457 [02:02<02:46,  1.22it/s]\n"
    )

    records = tp.parse_progress(text)

    assert [r.step for r in records] == [251, 252, 253, 254]
    assert all(r.total == 457 for r in records)
    assert tp.step_durations(records) == [(252, 43.0), (253, 26.0), (254, 23.0)]


def test_expected_total_selects_the_training_bar():
    """Mutation pin: the total filter is what keeps the 443 bar out."""
    text = (
        "  1/443 [00:01<08:53,  1.21s/it]\n"
        " 55%|x| 251/457 [00:30<00:25,  8.13it/s]\n"
    )

    assert [r.step for r in tp.parse_progress(text, expected_total=457)] == [251]
    assert [r.step for r in tp.parse_progress(text, expected_total=443)] == [1]


def test_a_resumed_run_is_marked_as_such():
    records = tp.parse_progress(
        " 55%|x| 251/457 [00:30<00:25,  8.13it/s]\n"
        " 55%|x| 252/457 [01:13<01:14,  2.74it/s]\n"
    )

    out = tp.summarize(
        records, [], expected_steps=457, baseline=24.5, stall_threshold=60,
        stale_after_s=300, log_mtime=time.time(),
    )

    assert out["is_resumed"] is True
    assert out["last_step"] == 252
    assert out["total_steps"] == 457
    assert out["pct"] > 50


def test_default_total_is_the_last_bar_not_the_most_frequent():
    """Mutation pin: "Loading weights" prints 124 times, training prints once."""
    text = (
        "Loading weights:  1/443 [00:01<08:53,  1.21s/it]\n" * 20
        + " 55%|x| 251/457 [00:30<00:25,  8.13it/s]\n"
        + " 55%|x| 252/457 [01:13<01:14,  2.74it/s]\n"
    )

    records = tp.parse_progress(text)

    assert [r.step for r in records] == [251, 252]
    assert all(r.total == 457 for r in records)
