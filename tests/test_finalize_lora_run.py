"""Tests for scripts/finalize_lora_run.py, including mutation tests on the gates.

The run these tests describe finished at 457/457 with a complete checkpoint but died
before ``trainer.save_model`` wrote the adapter directory and ``run.json``. Finalizing
is a copy-only promotion of already-trained weights, so the gates matter: promoting an
intermediate checkpoint, a crashed log, or a mismatched base model would silently turn a
half-run into something that looks shippable.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "finalize_lora_run_under_test", ROOT / "scripts" / "finalize_lora_run.py"
)
fz = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = fz
SPEC.loader.exec_module(fz)

STEPS = 457
BASE_MODEL = "Qwen/Qwen3-14B"


def make_checkpoint(directory: Path, *, step: int = STEPS, max_steps: int = STEPS,
                    epoch: float = 1.0, log_rows: int = 3) -> Path:
    """A complete checkpoint with the five resume files and the four inference files."""
    directory.mkdir(parents=True, exist_ok=True)
    state = {
        "global_step": step,
        "max_steps": max_steps,
        "epoch": epoch,
        "log_history": [
            {"step": 10 * (i + 1), "loss": 1.0 - 0.1 * i, "learning_rate": 1e-5}
            for i in range(log_rows)
        ],
    }
    (directory / "trainer_state.json").write_text(json.dumps(state), encoding="utf-8")
    for name in ("adapter_model.safetensors", "optimizer.pt", "scheduler.pt", "rng_state.pth"):
        (directory / name).write_bytes(b"weights-" + name.encode())
    (directory / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": BASE_MODEL, "r": 32, "peft_type": "LORA"}),
        encoding="utf-8",
    )
    for name in ("tokenizer_config.json", "tokenizer.json", "chat_template.jinja"):
        (directory / name).write_text("{}", encoding="utf-8")
    return directory


def make_sft(path: Path, n: int = 3) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        for i in range(n):
            handle.write(json.dumps({"messages": [], "meta": {"split": "train", "sample_id": str(i)}}) + "\n")
    return path


def make_log(path: Path, *, final: str = "457/457", traceback: bool = False,
             guard: bool = True) -> Path:
    text = (
        "  1%|          | 1/443 [00:01<08:53, 1.21s/it]\n"
        " 50%|█████     | 250/457 [1:45:00<1:45:00, 25.00s/it]\n"
        f"100%|██████████| {final} [3:25:46<00:00, 27.02s/it]"
    )
    if guard:
        text += "[safe-delete][SAFE_DELETE_BULK_CONFIRM_REQUIRED] {\"count\":55}\n"
    if traceback:
        text += "Traceback (most recent call last):\nRuntimeError: boom\n"
    path.write_text(text, encoding="utf-8")
    return path


# -- checkpoint gates --------------------------------------------------------


def test_final_checkpoint_is_accepted(tmp_path: Path) -> None:
    ck = make_checkpoint(tmp_path / "checkpoint-457")
    state = fz.read_state(ck)
    verdict = fz.verify_checkpoint_is_final(ck, state, None)
    assert verdict["ok"] is True
    assert verdict["step"] == STEPS
    assert verdict["last_log"]["step"] == 30


def test_mutation_intermediate_step_is_refused(tmp_path: Path) -> None:
    ck = make_checkpoint(tmp_path / "checkpoint-250", step=250)
    state = fz.read_state(ck)
    verdict = fz.verify_checkpoint_is_final(ck, state, None)
    assert verdict["ok"] is False
    assert any("did not finish" in p for p in verdict["problems"])


def test_mutation_unfinished_epoch_is_refused(tmp_path: Path) -> None:
    ck = make_checkpoint(tmp_path / "checkpoint-457", epoch=0.66)
    state = fz.read_state(ck)
    verdict = fz.verify_checkpoint_is_final(ck, state, None)
    assert verdict["ok"] is False
    assert any("epoch" in p for p in verdict["problems"])


def test_mutation_empty_log_history_is_refused(tmp_path: Path) -> None:
    ck = make_checkpoint(tmp_path / "checkpoint-457", log_rows=0)
    state = fz.read_state(ck)
    verdict = fz.verify_checkpoint_is_final(ck, state, None)
    assert verdict["ok"] is False
    assert any("log_history" in p for p in verdict["problems"])


def test_mutation_expected_steps_mismatch_is_refused(tmp_path: Path) -> None:
    ck = make_checkpoint(tmp_path / "checkpoint-457")
    state = fz.read_state(ck)
    verdict = fz.verify_checkpoint_is_final(ck, state, 999)
    assert verdict["ok"] is False
    assert any("--expected-steps" in p for p in verdict["problems"])


def test_half_written_checkpoint_is_refused(tmp_path: Path) -> None:
    ck = make_checkpoint(tmp_path / "checkpoint-457")
    (ck / "optimizer.pt").unlink()
    with pytest.raises(fz.IncompleteCheckpoint):
        fz.assert_checkpoint_is_complete(ck)
    assert fz.list_checkpoints(tmp_path) == []


def test_list_checkpoints_ignores_incomplete_and_sorts_desc(tmp_path: Path) -> None:
    make_checkpoint(tmp_path / "checkpoint-250", step=250, max_steps=250)
    make_checkpoint(tmp_path / "checkpoint-457")
    (tmp_path / "incomplete-checkpoint-300").mkdir()
    assert [step for step, _ in fz.list_checkpoints(tmp_path)] == [457, 250]


# -- log gates ---------------------------------------------------------------


def test_log_final_bar_is_accepted(tmp_path: Path) -> None:
    log = make_log(tmp_path / "train.log")
    verdict = fz.verify_log(log, STEPS)
    assert verdict["ok"] is True
    assert verdict["final_bar"] == "457/457"
    assert verdict["safe_delete_guard"] is True
    assert verdict["traceback"] is False


def test_log_loading_weights_bar_does_not_win(tmp_path: Path) -> None:
    """The 1/443 loading bar must not be mistaken for the last refreshed bar."""
    log = make_log(tmp_path / "train.log")
    verdict = fz.verify_log(log, STEPS)
    assert verdict["final_bar"] == "457/457"


def test_mutation_incomplete_log_bar_is_refused(tmp_path: Path) -> None:
    log = make_log(tmp_path / "train.log", final="300/457")
    verdict = fz.verify_log(log, STEPS)
    assert verdict["ok"] is False
    assert any("not 457/457" in p for p in verdict["problems"])


def test_mutation_traceback_is_refused(tmp_path: Path) -> None:
    log = make_log(tmp_path / "train.log", traceback=True)
    verdict = fz.verify_log(log, STEPS)
    assert verdict["ok"] is False
    assert any("Traceback" in p for p in verdict["problems"])


def test_no_log_is_not_measured_not_failed() -> None:
    verdict = fz.verify_log(None, STEPS)
    assert verdict["ok"] is True
    assert verdict["checked"] is False
    assert verdict["final_bar"] is None
    assert "not measured" in verdict["note"]


# -- adapter source gates ----------------------------------------------------


def test_adapter_source_is_accepted(tmp_path: Path) -> None:
    ck = make_checkpoint(tmp_path / "checkpoint-457")
    verdict = fz.verify_adapter_source(ck, BASE_MODEL)
    assert verdict["ok"] is True
    assert verdict["base_model"] == BASE_MODEL
    assert set(fz.adapter_file_plan(ck)) == {
        "adapter_config.json", "adapter_model.safetensors", "tokenizer_config.json",
        "tokenizer.json", "chat_template.jinja",
    }


def test_mutation_wrong_base_model_is_refused(tmp_path: Path) -> None:
    ck = make_checkpoint(tmp_path / "checkpoint-457")
    (ck / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": "someone/else"}), encoding="utf-8"
    )
    verdict = fz.verify_adapter_source(ck, BASE_MODEL)
    assert verdict["ok"] is False
    assert any("base model" in p for p in verdict["problems"])


def test_mutation_missing_inference_file_is_refused(tmp_path: Path) -> None:
    ck = make_checkpoint(tmp_path / "checkpoint-457")
    (ck / "tokenizer.json").unlink()
    verdict = fz.verify_adapter_source(ck, BASE_MODEL)
    assert verdict["ok"] is False
    assert any("tokenizer.json" in p for p in verdict["problems"])


def test_readme_is_not_promoted(tmp_path: Path) -> None:
    ck = make_checkpoint(tmp_path / "checkpoint-457")
    (ck / "README.md").write_text("stale checkpoint card", encoding="utf-8")
    assert "README.md" not in fz.adapter_file_plan(ck)


# -- copy-only semantics -----------------------------------------------------


def test_copy_only_never_deletes_and_verifies_hashes(tmp_path: Path) -> None:
    ck = make_checkpoint(tmp_path / "checkpoint-457")
    adapter = tmp_path / "adapter"
    files = fz.adapter_file_plan(ck)
    decisions = fz.check_targets(adapter, ck, files)
    assert all(d == "copy" for d in decisions.values())
    facts = fz.copy_adapter_files(adapter, ck, decisions)
    sentinel = adapter / "do-not-delete.txt"
    sentinel.write_text("keep me", encoding="utf-8")
    assert sentinel.is_file()
    for name in files:
        assert facts[name]["sha256"] == fz.sha256_file(ck / name)
    assert (ck / "optimizer.pt").is_file()  # source untouched


def test_identical_existing_file_is_not_overwritten(tmp_path: Path) -> None:
    ck = make_checkpoint(tmp_path / "checkpoint-457")
    adapter = tmp_path / "adapter"
    files = fz.adapter_file_plan(ck)
    fz.copy_adapter_files(adapter, ck, fz.check_targets(adapter, ck, files))
    decisions = fz.check_targets(adapter, ck, files)
    assert all(d == "identical" for d in decisions.values())


def test_mutation_differing_existing_file_is_refused(tmp_path: Path) -> None:
    ck = make_checkpoint(tmp_path / "checkpoint-457")
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text("tampered", encoding="utf-8")
    with pytest.raises(fz.ArtifactConflict):
        fz.check_targets(adapter, ck, fz.adapter_file_plan(ck))


# -- run.json honesty --------------------------------------------------------


def make_facts(tmp_path: Path) -> dict:
    ck = make_checkpoint(tmp_path / "checkpoint-457")
    state = fz.read_state(ck)
    ckv = fz.verify_checkpoint_is_final(ck, state, None)
    lg = fz.verify_log(make_log(tmp_path / "train.log"), STEPS)
    files = fz.adapter_file_plan(ck)
    return {
        "checkpoint_path": str(ck),
        "checkpoint": ckv,
        "checkpoint_files": {n: fz.file_facts(ck / n) for n in files},
        "adapter_files": {n: fz.file_facts(ck / n) for n in files},
        "log": lg,
        "base_model": BASE_MODEL,
        "state": state,
    }


def build_payload(tmp_path: Path) -> dict:
    return fz.build_run_payload(
        facts=make_facts(tmp_path),
        config_payload={"base_model": BASE_MODEL, "max_seq_length": 4096},
        trainer_arguments={"max_length": 4096, "save_steps": 50},
        seed=13,
        n_train_examples=7307,
        n_eval_examples=1833,
        split_counts={"train": 7307},
        train_file=make_sft(tmp_path / "sft" / "train.jsonl"),
        eval_file=make_sft(tmp_path / "sft" / "valid.jsonl"),
        resume_from="artifacts/lora-wide-seq4096/checkpoint-250",
        resume_at_step=250,
        process_exit_code=1,
        finalized_at="2026-11-25T01:30:00+00:00",
    )


def test_reconstructed_run_json_marks_not_measured_fields(tmp_path: Path) -> None:
    payload = build_payload(tmp_path)
    assert payload["warnings"] is None  # not measured, not []
    assert payload["environment"] is None  # not a fresh GPU reading
    assert set(payload["finalization"]["not_measured"]) == {"warnings", "environment"}
    assert payload["finalization"]["not_a_retrain"] is True
    assert payload["finalization"]["written_by"] == "scripts/finalize_lora_run.py"
    assert payload["finalization"]["source_checkpoint_step"] == STEPS
    assert payload["finalization"]["training_process_exit_code"] == 1


def test_eval_metrics_come_from_the_last_training_log_row(tmp_path: Path) -> None:
    payload = build_payload(tmp_path)
    assert payload["eval_metrics"]["loss"] == pytest.approx(0.8)
    assert "log_history[-1]" in payload["finalization"]["field_sources"]["eval_metrics"]


def test_data_block_embeds_manifest_or_says_why_not(tmp_path: Path) -> None:
    payload = build_payload(tmp_path)
    data = payload["data"]
    assert data["train_file"]["sha256"]
    assert data["sft_manifest"] is None
    assert "no manifest.json" in data["sft_manifest_note"]


def test_finalization_is_idempotent(tmp_path: Path) -> None:
    payload = build_payload(tmp_path)
    run_json = tmp_path / "run.json"
    run_json.write_bytes(json.dumps(payload).encode("utf-8"))
    assert fz.already_finalized(run_json, payload) is True


def test_mutation_different_finalization_is_not_idempotent(tmp_path: Path) -> None:
    payload = build_payload(tmp_path)
    run_json = tmp_path / "run.json"
    other = json.loads(json.dumps(payload))
    other["finalization"]["adapter_files"] = {"tampered": {"sha256": "x"}}
    run_json.write_bytes(json.dumps(other).encode("utf-8"))
    assert fz.already_finalized(run_json, payload) is False


# -- end to end --------------------------------------------------------------


def test_dry_run_writes_nothing(tmp_path: Path) -> None:
    ck = make_checkpoint(tmp_path / "out" / "checkpoint-457")
    rc = fz.main([
        "--out-dir", str(tmp_path / "out"),
        "--checkpoint", str(ck),
        "--train-config", str(ROOT / "configs/train/qlora_qwen3_14b_seq4096.yaml"),
        "--train-file", str(make_sft(tmp_path / "sft" / "train.jsonl")),
        "--eval-file", str(make_sft(tmp_path / "sft" / "valid.jsonl")),
        "--log", str(make_log(tmp_path / "train.log")),
        "--dry-run",
    ])
    assert rc == 0
    assert not (tmp_path / "out" / "adapter").exists()
    assert not (tmp_path / "out" / "run.json").exists()


def test_end_to_end_finalize_then_rerun_is_a_noop(tmp_path: Path) -> None:
    ck = make_checkpoint(tmp_path / "out" / "checkpoint-457")
    argv = [
        "--out-dir", str(tmp_path / "out"),
        "--checkpoint", str(ck),
        "--train-config", str(ROOT / "configs/train/qlora_qwen3_14b_seq4096.yaml"),
        "--train-file", str(make_sft(tmp_path / "sft" / "train.jsonl", n=7307)),
        "--eval-file", str(make_sft(tmp_path / "sft" / "valid.jsonl", n=1833)),
        "--log", str(make_log(tmp_path / "train.log")),
        "--process-exit-code", "1",
    ]
    assert fz.main(argv) == 0
    adapter = tmp_path / "out" / "adapter"
    run_json = tmp_path / "out" / "run.json"
    assert (adapter / "adapter_model.safetensors").is_file()
    assert not (adapter / "optimizer.pt").exists()
    payload = json.loads(run_json.read_text(encoding="utf-8"))
    assert payload["n_train_examples"] == 7307
    assert payload["n_eval_examples"] == 1833
    assert payload["warnings"] is None
    assert payload["finalization"]["not_a_retrain"] is True
    first = run_json.read_bytes()
    assert fz.main(argv) == 0
    assert run_json.read_bytes() == first  # idempotent, no rewrite


def test_mutation_unfinished_checkpoint_refuses_end_to_end(tmp_path: Path) -> None:
    ck = make_checkpoint(tmp_path / "out" / "checkpoint-300", step=300)
    rc = fz.main([
        "--out-dir", str(tmp_path / "out"),
        "--checkpoint", str(ck),
        "--train-config", str(ROOT / "configs/train/qlora_qwen3_14b_seq4096.yaml"),
        "--train-file", str(make_sft(tmp_path / "sft" / "train.jsonl")),
        "--eval-file", str(make_sft(tmp_path / "sft" / "valid.jsonl")),
        "--log", str(make_log(tmp_path / "train.log")),
    ])
    assert rc == 1
    assert not (tmp_path / "out" / "adapter").exists()
    assert not (tmp_path / "out" / "run.json").exists()
