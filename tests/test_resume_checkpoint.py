"""An existing checkpoint directory is not necessarily a checkpoint to resume from.

On 2026-11-24 the 1-epoch wide-pool retrain was stopped at 300/457 while the trainer
was writing ``checkpoint-300``. That directory held only ``README.md``. Everything
else -- weights, optimiser, scheduler, RNG, ``trainer_state.json`` -- was missing, so
resuming from it would have failed after loading 28 GB of weights, or silently
restarted the run from zero. The complete checkpoint one interval earlier,
``checkpoint-250``, was the real resume point.

Pinned here, without a GPU:

* A directory is only a resume point when every file the trainer loads back is
  present **and non-empty**, and ``trainer_state.json`` names a positive step.
* Every required file is a real gate: removing or emptying any one must be refused
  with that file named (mutation tests, not just one happy path).
* A fresh run passes no resume keyword at all; a resumed run passes exactly one.
"""

from __future__ import annotations

import inspect
import json
from pathlib import Path

import pytest

from shingan.models.lora import (
    CHECKPOINT_REQUIRED_FILES,
    IncompleteCheckpoint,
    assert_checkpoint_is_complete,
    resume_train_kwargs,
)


def make_complete(tmp_path: Path, name: str = "checkpoint-250", step: int = 250) -> Path:
    """Build a checkpoint directory with every file a resume needs."""
    directory = tmp_path / name
    directory.mkdir()
    for filename in CHECKPOINT_REQUIRED_FILES:
        (directory / filename).write_text("placeholder", encoding="utf-8")
    (directory / "trainer_state.json").write_text(
        json.dumps({"global_step": step}), encoding="utf-8"
    )
    (directory / "README.md").write_text("model card", encoding="utf-8")
    return directory


def test_a_complete_checkpoint_reports_its_step(tmp_path: Path) -> None:
    assert assert_checkpoint_is_complete(make_complete(tmp_path)) == 250


def test_a_readme_only_checkpoint_is_refused(tmp_path: Path) -> None:
    """The exact shape checkpoint-300 had when the run was stopped."""
    directory = tmp_path / "checkpoint-300"
    directory.mkdir()
    (directory / "README.md").write_text("model card", encoding="utf-8")

    with pytest.raises(IncompleteCheckpoint) as excinfo:
        assert_checkpoint_is_complete(directory)

    message = str(excinfo.value)
    assert "half-written" in message
    assert "checkpoint-300" in message
    assert "adapter_model.safetensors" in message, "name the missing files, do not generalise"


@pytest.mark.parametrize("filename", CHECKPOINT_REQUIRED_FILES)
def test_deleting_any_required_file_is_refused(tmp_path: Path, filename: str) -> None:
    """Mutation: each listed file has to matter."""
    directory = make_complete(tmp_path)
    (directory / filename).unlink()

    with pytest.raises(IncompleteCheckpoint) as excinfo:
        assert_checkpoint_is_complete(directory)

    assert filename in str(excinfo.value)


@pytest.mark.parametrize("filename", CHECKPOINT_REQUIRED_FILES)
def test_an_empty_required_file_is_refused(tmp_path: Path, filename: str) -> None:
    """A zero-byte file is what an interrupted write leaves behind."""
    directory = make_complete(tmp_path)
    (directory / filename).write_bytes(b"")

    with pytest.raises(IncompleteCheckpoint) as excinfo:
        assert_checkpoint_is_complete(directory)

    assert filename in str(excinfo.value)


def test_a_missing_directory_is_refused(tmp_path: Path) -> None:
    with pytest.raises(IncompleteCheckpoint) as excinfo:
        assert_checkpoint_is_complete(tmp_path / "checkpoint-nope")

    assert "not a directory" in str(excinfo.value)


def test_corrupt_trainer_state_is_refused(tmp_path: Path) -> None:
    directory = make_complete(tmp_path)
    (directory / "trainer_state.json").write_text("{not json", encoding="utf-8")

    with pytest.raises(IncompleteCheckpoint) as excinfo:
        assert_checkpoint_is_complete(directory)

    assert "unreadable trainer_state.json" in str(excinfo.value)


@pytest.mark.parametrize("step", [0, -1, "250", None, True, 1.5])
def test_a_step_that_cannot_be_resumed_from_is_refused(tmp_path: Path, step: object) -> None:
    directory = make_complete(tmp_path)
    (directory / "trainer_state.json").write_text(
        json.dumps({"global_step": step}), encoding="utf-8"
    )

    with pytest.raises(IncompleteCheckpoint) as excinfo:
        assert_checkpoint_is_complete(directory)

    assert "global_step" in str(excinfo.value)


def test_a_fresh_run_passes_no_keyword_at_all() -> None:
    """trainer.train() with no keyword is not the same call as one with None."""
    assert resume_train_kwargs(None) == {}


def test_a_resumed_run_passes_exactly_one_keyword(tmp_path: Path) -> None:
    checkpoint = make_complete(tmp_path)

    assert resume_train_kwargs(checkpoint) == {"resume_from_checkpoint": str(checkpoint)}


def test_the_cli_command_exposes_the_resume_option() -> None:
    """A flag that exists only inside train_lora is unreachable from the command line."""
    from shingan.cli import train_lora_command

    assert "resume_from_checkpoint" in inspect.signature(train_lora_command).parameters


def test_the_wide_run_really_has_a_complete_checkpoint_to_resume_from() -> None:
    """Pin the actual recovery point; skipped on a clean checkout without artifacts."""
    path = Path("artifacts/lora-wide-seq4096/checkpoint-250")
    if not path.is_dir():
        pytest.skip("checkpoints are gitignored and absent on a clean checkout")

    assert assert_checkpoint_is_complete(path) == 250
