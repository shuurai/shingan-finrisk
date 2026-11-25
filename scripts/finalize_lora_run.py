#!/usr/bin/env python
"""Finalize a LoRA run whose trainer reached 100% but died before writing its outputs.

Why this exists
---------------
The 1-epoch wide-pool 4096 run (2026-11-24/25) ended at ``457/457`` with a complete
``checkpoint-457``, but the process exited 1 while the trainer rotated old checkpoints:
this host's bulk-delete guard refused the deletion and the process never reached
``trainer.save_model(output_dir / "adapter")``, ``tokenizer.save_pretrained`` or
``_write_run_json``. The output directory therefore had a model card and four complete
checkpoints, but no ``adapter/`` directory and no ``run.json`` -- the two things the
scoring path and the provenance chain actually read.

Re-training to fix that would cost another 3.5 hours and would hit the same guard, so
this script promotes the finished checkpoint into the expected layout. It is deliberately
**copy-only**: it never deletes, moves or overwrites a differing file. A second host-level
delete guard would otherwise interrupt finalization the same way it interrupted training.

Honesty rules (docs/09, project conventions):

* A reconstructed ``run.json`` is not the trainer's own record. A ``finalization`` block
  states who wrote it, from which checkpoint, why, and which fields were measured,
  derived, or **not measured**.
* Fields that only existed in the dead process's memory -- ``warnings`` and the
  training-time ``environment`` -- are recorded as ``None`` with an explicit reason,
  never as an empty list or a fresh GPU reading that would be silently wrong.
* Everything that can be measured from disk (hashes, split counts, row counts, config,
  trainer arguments, last training log row) is measured from disk and its source named.

Exit status
-----------
``0``  the run is finalized (or was already finalized idempotently),
``1``  a verification failed; nothing is written,
``2``  an existing artifact conflicts with the checkpoint; nothing is written.

    python scripts/finalize_lora_run.py --dry-run
    python scripts/finalize_lora_run.py \
        --out-dir artifacts/lora-wide-seq4096 \
        --train-config configs/train/qlora_qwen3_14b_seq4096.yaml \
        --log lora_train_wide_seq4096_resume.log \
        --process-exit-code 1 --resume-from artifacts/lora-wide-seq4096/checkpoint-250 \
        --resume-at-step 250

A mutation test lives in tests/test_finalize_lora_run.py: break a checkpoint, an epoch,
a log tail, a base-model contract or a file hash and the verdict must change.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from shingan.config import load_config
from shingan.data.provenance import training_data_block
from shingan.models.lora import (
    IncompleteCheckpoint,
    assert_checkpoint_is_complete,
    assert_no_test_rows,
    build_sft_config_kwargs,
)

#: Files the inference path needs. ``describe_adapter`` requires a config and weights,
#: and uses ``tokenizer_config.json`` / ``tokenizer.json`` to decide which tokenizer
#: rendered the prompts. The chat template matters for Qwen3's ``--no-thinking`` prefill.
REQUIRED_ADAPTER_FILES: tuple[str, ...] = (
    "adapter_config.json",
    "adapter_model.safetensors",
    "tokenizer_config.json",
    "tokenizer.json",
)
OPTIONAL_ADAPTER_FILES: tuple[str, ...] = ("chat_template.jinja", "special_tokens_map.json", "added_tokens.json")

#: ``README.md`` is deliberately NOT copied: the checkpoint's model card describes the
#: checkpoint, not the promoted adapter. Writing it would make a stale card look current.

FINAL_BAR_RE = re.compile(r"(\d+)/(\d+)\s*\[[^\]]*\]")


class FinalizationRefused(Exception):
    """A pre-write check failed. Nothing is written when this is raised."""


class ArtifactConflict(Exception):
    """An existing file disagrees with the checkpoint. Overwriting it is refused."""


def sha256_file(path: Path) -> str:
    """SHA-256 of a file, streamed so a 160 MB adapter does not sit in memory."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_facts(path: Path) -> dict[str, Any]:
    return {"sha256": sha256_file(path), "bytes": path.stat().st_size}


def list_checkpoints(out_dir: Path) -> list[tuple[int, Path]]:
    """Complete checkpoint directories, newest first, with their global_step."""
    found: list[tuple[int, Path]] = []
    if not out_dir.is_dir():
        return found
    for child in out_dir.iterdir():
        match = re.fullmatch(r"checkpoint-(\d+)", child.name)
        if not match or not child.is_dir():
            continue
        try:
            step = assert_checkpoint_is_complete(child)
        except IncompleteCheckpoint:
            continue
        found.append((step, child))
    return sorted(found, key=lambda pair: pair[0], reverse=True)


def read_state(checkpoint: Path) -> dict[str, Any]:
    """Parse the checkpoint's trainer_state.json, refusing an unreadable one."""
    path = checkpoint / "trainer_state.json"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise FinalizationRefused(f"cannot read {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise FinalizationRefused(f"{path} is not a JSON object")
    return payload


def verify_checkpoint_is_final(
    checkpoint: Path, state: dict[str, Any], expected_steps: int | None
) -> dict[str, Any]:
    """Prove the checkpoint is the END of the planned run, not an intermediate save."""
    step = assert_checkpoint_is_complete(checkpoint)
    max_steps = state.get("max_steps")
    epoch = state.get("epoch")
    history = state.get("log_history") or []
    problems: list[str] = []

    if expected_steps is not None and step != expected_steps:
        problems.append(f"global_step {step} != --expected-steps {expected_steps}")
    if not isinstance(max_steps, int) or isinstance(max_steps, bool):
        problems.append(f"max_steps is not an integer ({max_steps!r})")
    elif max_steps != step:
        problems.append(f"global_step {step} != max_steps {max_steps}: run did not finish")
    if not isinstance(epoch, (int, float)) or isinstance(epoch, bool) or epoch < 1.0 - 1e-9:
        problems.append(f"epoch {epoch!r} < 1.0: the single planned epoch did not complete")
    if not isinstance(history, list) or not history:
        problems.append("trainer_state.log_history is empty; no training measurements exist")

    last_log = history[-1] if isinstance(history, list) and history else None
    return {
        "ok": not problems,
        "problems": problems,
        "step": step,
        "max_steps": max_steps,
        "epoch": epoch,
        "n_log_rows": len(history) if isinstance(history, list) else 0,
        "last_log": last_log,
    }


def verify_log(log_path: Path | None, expected_steps: int) -> dict[str, Any]:
    """The last refreshed tqdm bar must be N/N, and the log must have no traceback."""
    if log_path is None:
        return {
            "ok": True,
            "problems": [],
            "checked": False,
            "note": "no --log supplied; log evidence not measured",
            "final_bar": None,
            "traceback": None,
            "safe_delete_guard": None,
        }
    if not log_path.is_file():
        raise FinalizationRefused(f"log not found: {log_path}")
    text = log_path.read_text(encoding="utf-8", errors="replace")
    bars = [(int(a), int(b)) for a, b in FINAL_BAR_RE.findall(text)]
    final_bar = bars[-1] if bars else None
    has_traceback = "Traceback" in text
    safe_delete = "SAFE_DELETE_BULK_CONFIRM_REQUIRED" in text
    problems: list[str] = []
    if final_bar is None:
        problems.append("no tqdm progress bar found in the log")
    elif final_bar[0] != final_bar[1] or final_bar[1] != expected_steps:
        problems.append(
            f"last bar {final_bar[0]}/{final_bar[1]} is not {expected_steps}/{expected_steps}"
        )
    if has_traceback:
        problems.append("log contains a Traceback; this was a crash, not a clean finish")
    return {
        "ok": not problems,
        "problems": problems,
        "checked": True,
        "final_bar": f"{final_bar[0]}/{final_bar[1]}" if final_bar else None,
        "traceback": has_traceback,
        "safe_delete_guard": safe_delete,
        "note": None,
    }


def verify_adapter_source(checkpoint: Path, expected_base_model: str) -> dict[str, Any]:
    """The checkpoint must carry every inference file and name the same base model."""
    problems: list[str] = []
    for name in REQUIRED_ADAPTER_FILES:
        path = checkpoint / name
        if not path.is_file() or path.stat().st_size == 0:
            problems.append(f"missing or empty inference file: {name}")
    config_path = checkpoint / "adapter_config.json"
    base_model: str | None = None
    if config_path.is_file() and config_path.stat().st_size > 0:
        try:
            base_model = str(
                json.loads(config_path.read_text(encoding="utf-8")).get("base_model_name_or_path") or ""
            )
        except (OSError, json.JSONDecodeError) as exc:
            problems.append(f"adapter_config.json unreadable: {exc}")
        if base_model is not None and expected_base_model and base_model != expected_base_model:
            problems.append(
                f"adapter base model {base_model!r} != train-config {expected_base_model!r}"
            )
    return {"ok": not problems, "problems": problems, "base_model": base_model}


def adapter_file_plan(checkpoint: Path) -> list[str]:
    return [name for name in (*REQUIRED_ADAPTER_FILES, *OPTIONAL_ADAPTER_FILES)
            if (checkpoint / name).is_file()]


def check_targets(adapter_dir: Path, checkpoint: Path, files: list[str]) -> dict[str, str]:
    """Copy-only conflict check. An identical file is fine; a differing one is refused."""
    decisions: dict[str, str] = {}
    for name in files:
        src, dst = checkpoint / name, adapter_dir / name
        if not dst.is_file():
            decisions[name] = "copy"
            continue
        if sha256_file(dst) == sha256_file(src):
            decisions[name] = "identical"
        else:
            raise ArtifactConflict(
                f"{dst} exists and differs from {src}; refusing to overwrite. "
                "Inspect it by hand, or point --out-dir at a fresh directory."
            )
    return decisions


def copy_adapter_files(
    adapter_dir: Path, checkpoint: Path, decisions: dict[str, str]
) -> dict[str, dict[str, Any]]:
    """Copy and re-hash. No delete, no move, no overwrite of a differing file."""
    adapter_dir.mkdir(parents=True, exist_ok=True)
    facts: dict[str, dict[str, Any]] = {}
    for name, decision in decisions.items():
        src, dst = checkpoint / name, adapter_dir / name
        if decision == "copy":
            shutil.copyfile(src, dst)
        if sha256_file(dst) != sha256_file(src):
            raise ArtifactConflict(f"copy verification failed for {name}: hash mismatch")
        facts[name] = file_facts(dst)
    return facts


def build_run_payload(
    *,
    facts: dict[str, Any],
    config_payload: dict[str, Any],
    trainer_arguments: dict[str, Any],
    seed: int,
    n_train_examples: int,
    n_eval_examples: int,
    split_counts: dict[str, int],
    train_file: Path,
    eval_file: Path,
    resume_from: str | None,
    resume_at_step: int | None,
    process_exit_code: int | None,
    finalized_at: str,
) -> dict[str, Any]:
    """Assemble a run.json that never pretends to be the trainer's own record."""
    last_log = facts["checkpoint"]["last_log"] or {}
    eval_metrics = {
        key: float(value)
        for key, value in last_log.items()
        if isinstance(value, (int, float)) and not isinstance(value, bool)
    }

    not_measured = {
        "warnings": (
            "the trainer collected warnings in process memory (check_device_compatibility "
            "and validation-file handling); it died before writing run.json, so the list "
            "is unavailable. None means not measured, not 'no warnings'."
        ),
        "environment": (
            "training-time GPU/VRAM and process state are gone. A fresh reading would be "
            "this machine at finalization time, not the machine that trained; recording "
            "it would silently misattribute a number. Stack versions are discoverable "
            "from the config and the checkpoint instead."
        ),
    }
    field_sources = {
        "base_model": "measured: checkpoint-457/adapter_config.json",
        "seed": "derived: project.seed from configs/default.yaml",
        "n_train_examples": "measured: row count of train.jsonl",
        "n_eval_examples": "measured: row count of valid.jsonl",
        "split_counts": "measured: assert_no_test_rows(train.jsonl)",
        "eval_metrics": (
            "measured: trainer_state.json log_history[-1] (the same row _write_run_json "
            "would have read); this is the last training log row, not a held-out metric"
        ),
        "config": "derived: load_config(default.yaml + --train-config).lora",
        "trainer_arguments": "derived: build_sft_config_kwargs (pure function of config and run size)",
        "data": "measured: training_data_block, including SHA-256 and the embedded SFT manifest",
        "resume": (
            "derived: launch command of the resumed process; the trainer never wrote "
            "its own resume record" if resume_from else "not measured: no --resume-from supplied"
        ),
        "packing": "derived: config.lora.packing (assert_packing_disabled also enforces it)",
    }

    finalization: dict[str, Any] = {
        "status": "finalized_from_completed_checkpoint",
        "written_by": "scripts/finalize_lora_run.py",
        "not_a_retrain": True,
        "reason": (
            "the training process reached its final step and wrote a complete checkpoint, "
            "but exited before trainer.save_model(), tokenizer.save_pretrained() and "
            "_write_run_json() ran. This host's bulk-delete guard refused the trainer's "
            "checkpoint rotation; see the log's SAFE_DELETE_BULK_CONFIRM_REQUIRED line."
        ),
        "source_checkpoint": facts["checkpoint_path"],
        "source_checkpoint_step": facts["checkpoint"]["step"],
        "source_checkpoint_files": facts["checkpoint_files"],
        "finalized_at": finalized_at,
        "training_process_exit_code": process_exit_code,
        "training_process_exit_evidence": (
            "background task notification; the log itself has no Traceback"
            if process_exit_code is not None else "not measured"
        ),
        "log_evidence": facts["log"],
        "adapter_files": facts["adapter_files"],
        "field_sources": field_sources,
        "not_measured": not_measured,
        "copy_only": (
            "no file was deleted, moved, or overwritten; identical existing files were "
            "left untouched"
        ),
    }

    return {
        "base_model": facts["base_model"],
        "seed": seed,
        "n_train_examples": n_train_examples,
        "n_eval_examples": n_eval_examples,
        "split_counts": split_counts,
        "eval_metrics": eval_metrics,
        "warnings": None,
        "environment": None,
        "config": config_payload,
        "trainer_arguments": trainer_arguments,
        "resume": {
            "from_checkpoint": resume_from,
            "at_step": resume_at_step,
        },
        "packing": False,
        "data": training_data_block(train_file, eval_file),
        "note": (
            "the reported epoch metrics are selection metrics evaluated on the same fold "
            "the epoch was chosen on; quote the held-out test block from `shingan eval "
            "run` instead. This run.json was reconstructed after the trainer process "
            "died (see finalization) -- it is not the trainer's own record."
        ),
        "finalization": finalization,
    }


def already_finalized(run_json: Path, payload: dict[str, Any]) -> bool:
    """Idempotency: a prior identical finalization is a no-op, not a conflict."""
    if not run_json.is_file():
        return False
    try:
        existing = json.loads(run_json.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    old = existing.get("finalization") or {}
    new = payload.get("finalization") or {}
    return (
        old.get("status") == new.get("status")
        and old.get("source_checkpoint") == new.get("source_checkpoint")
        and old.get("adapter_files") == new.get("adapter_files")
        and old.get("source_checkpoint_files") == new.get("source_checkpoint_files")
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--out-dir", type=Path, default=Path("artifacts/lora-wide-seq4096"))
    p.add_argument("--checkpoint", type=Path, default=None,
                   help="Final checkpoint; defaults to the newest complete one in --out-dir")
    p.add_argument("--train-config", type=Path,
                   default=Path("configs/train/qlora_qwen3_14b_seq4096.yaml"))
    p.add_argument("--train-file", type=Path,
                   default=Path("data/processed/sft_stage2_wide_seq4096/train.jsonl"))
    p.add_argument("--eval-file", type=Path,
                   default=Path("data/processed/sft_stage2_wide_seq4096/valid.jsonl"))
    p.add_argument("--log", type=Path, default=None, help="Training log for finish evidence")
    p.add_argument("--expected-steps", type=int, default=None)
    p.add_argument("--resume-from", type=str, default=None)
    p.add_argument("--resume-at-step", type=int, default=None)
    p.add_argument("--process-exit-code", type=int, default=None)
    p.add_argument("--dry-run", action="store_true", help="Verify and print the plan; write nothing")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out_dir = args.out_dir
    print(f"=== FINALIZE LORA RUN: {out_dir} ===")

    try:
        if args.checkpoint is not None:
            checkpoint = args.checkpoint
            assert_checkpoint_is_complete(checkpoint)
        else:
            checkpoints = list_checkpoints(out_dir)
            if not checkpoints:
                raise FinalizationRefused(
                    f"no complete checkpoint-* directory under {out_dir}; nothing to finalize"
                )
            checkpoint = checkpoints[0][1]
        print(f"checkpoint       : {checkpoint}")

        state = read_state(checkpoint)
        ck = verify_checkpoint_is_final(checkpoint, state, args.expected_steps)
        print(f"state            : step {ck['step']}/{ck['max_steps']}  epoch {ck['epoch']}  "
              f"log rows {ck['n_log_rows']}")

        for path in (args.train_config, args.train_file, args.eval_file):
            if not path.is_file():
                raise FinalizationRefused(f"required input not found: {path}")
        project = load_config(overlays=[args.train_config])
        project_lora = project.lora
        base_model = str(project_lora.base_model)
        seed = int(project.project.seed)

        ad = verify_adapter_source(checkpoint, base_model)
        print(f"adapter source   : base {ad['base_model']!r}  files "
              f"{len(adapter_file_plan(checkpoint))} planned")

        lg = verify_log(args.log, ck["max_steps"] if isinstance(ck["max_steps"], int) else ck["step"])
        problems = [*ck["problems"], *ad["problems"], *lg["problems"]]
        if problems:
            for problem in problems:
                print(f"  REFUSE: {problem}")
            print("VERDICT          : REFUSED (nothing written)")
            return 1

        files = adapter_file_plan(checkpoint)
        adapter_dir = out_dir / "adapter"
        decisions = check_targets(adapter_dir, checkpoint, files)
        run_json = out_dir / "run.json"
        print(f"log evidence     : final bar {lg['final_bar']}  traceback={lg['traceback']}  "
              f"safe-delete-guard={lg['safe_delete_guard']}")

        if args.dry_run:
            print(f"plan             : {sum(d == 'copy' for d in decisions.values())} copy / "
                  f"{sum(d == 'identical' for d in decisions.values())} identical -> {adapter_dir}")
            print(f"plan             : write {run_json}")
            print("VERDICT          : DRY-RUN OK (nothing written)")
            return 0

        adapter_facts = copy_adapter_files(adapter_dir, checkpoint, decisions)
        ckpt_facts = {name: file_facts(checkpoint / name) for name in files}

        n_train = sum(1 for _ in args.train_file.open("r", encoding="utf-8"))
        n_eval = sum(1 for _ in args.eval_file.open("r", encoding="utf-8"))
        split_counts = assert_no_test_rows(args.train_file)
        trainer_args = build_sft_config_kwargs(
            project_lora,
            output_dir=out_dir,
            n_train_examples=n_train,
            eval_enabled=True,
            seed=seed,
        )

        facts: dict[str, Any] = {
            "checkpoint_path": str(checkpoint),
            "checkpoint": ck,
            "checkpoint_files": ckpt_facts,
            "adapter_files": adapter_facts,
            "log": lg,
            "base_model": ad["base_model"],
            "state": state,
        }
        payload = build_run_payload(
            facts=facts,
            config_payload=project_lora.model_dump(mode="json"),
            trainer_arguments=trainer_args,
            seed=seed,
            n_train_examples=n_train,
            n_eval_examples=n_eval,
            split_counts=split_counts,
            train_file=args.train_file,
            eval_file=args.eval_file,
            resume_from=args.resume_from,
            resume_at_step=args.resume_at_step,
            process_exit_code=args.process_exit_code,
            finalized_at=datetime.now(UTC).isoformat(timespec="seconds"),
        )

        if run_json.is_file() and not already_finalized(run_json, payload):
            raise ArtifactConflict(
                f"{run_json} exists and is not an identical prior finalization; "
                "refusing to overwrite it"
            )
        if not already_finalized(run_json, payload):
            run_json.write_bytes(
                (json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n").encode("utf-8")
            )
            run_action = "written"
        else:
            run_action = "already finalized (unchanged)"

        print(f"adapter          : {adapter_dir}  ({len(adapter_facts)} files, SHA-256 verified)")
        print(f"run.json         : {run_action}")
        print(f"not measured     : {', '.join(payload['finalization']['not_measured'])}")
        print("VERDICT          : FINALIZED (trained weights untouched; copy-only)")
        return 0

    except (FinalizationRefused, ArtifactConflict) as exc:
        print(f"VERDICT          : REFUSED — {exc}")
        return 2 if isinstance(exc, ArtifactConflict) else 1


if __name__ == "__main__":
    sys.exit(main())
