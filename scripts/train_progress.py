#!/usr/bin/env python3
"""Summarize a running (or finished) LoRA training run.

Reads the tqdm progress stream, loss dictionaries, checkpoint ``trainer_state.json``
and optionally ``nvidia-smi``.  Emits a compact status report with an explicit
health verdict so that a slow-but-alive run is not mistaken for a healthy one.

Usage:
    ./.venv/Scripts/python.exe scripts/train_progress.py \
        --log lora_train_wide_seq4096.log \
        --out-dir artifacts/lora-wide-seq4096 \
        --baseline-s-per-step 24.5 --tail 8 --gpu

Why this exists: the wide-pool 8192 run looked "alive" for 6.5 days while
thrashing at ~140 W / 32 GiB.  Progress alone is not a health signal; wall-clock
per step and GPU power are.
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import subprocess
import sys
import time
from contextlib import suppress
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

# tqdm prints s/it for slow training steps and it/s while a resumed run is
# skipping already-trained batches. Both are training bars; accept either.
PROGRESS_RE = re.compile(
    r"(\d+)/(\d+)\s*\[([^<]+)<([^,\]]+),\s*([\d.]+)(s/it|it/s)\]"
)
LOSS_RE = re.compile(r"\{'loss':\s*'[^']*'[^}]*\}")


def parse_elapsed(text: str) -> int:
    """Convert tqdm elapsed ``mm:ss`` or ``h:mm:ss`` to seconds."""
    parts = [int(p) for p in text.strip().split(":")]
    if len(parts) == 2:
        return parts[0] * 60 + parts[1]
    if len(parts) == 3:
        return parts[0] * 3600 + parts[1] * 60 + parts[2]
    raise ValueError(f"unrecognized tqdm elapsed: {text!r}")


@dataclass(frozen=True)
class StepRecord:
    step: int
    total: int
    elapsed_s: int
    rate: float


def parse_progress(text: str, expected_total: int | None = None) -> list[StepRecord]:
    """Return one record per training step, keeping the last print of each step.

    A resume log also holds other tqdm bars (tokenizing, truncating, and a short
    internal bar with a different total). Those are not training steps. The
    training bar is the one whose total matches ``expected_total``; when the
    caller does not know it, use the total shared by most records. Without this
    filter a 2026-11-24 resume log read as "2/443, 1.0 s/step, HEALTHY" instead
    of "254/457, 23-43 s/step".
    """
    parsed: list[StepRecord] = []
    for match in PROGRESS_RE.finditer(text):
        rate = float(match.group(5))
        seconds_per_step = rate if match.group(6) == "s/it" else (1.0 / rate if rate else 0.0)
        parsed.append(
            StepRecord(
                step=int(match.group(1)),
                total=int(match.group(2)),
                elapsed_s=parse_elapsed(match.group(3)),
                rate=seconds_per_step,
            )
        )
    if not parsed:
        return []
    if expected_total is None:
        # The training bar is the one still being refreshed at the end of the log.
        # "Loading weights" (443 shards) prints 124 times before training starts;
        # a vote by count picks 443 and reports "443/443 COMPLETE". Prefer the
        # last bar -- and let --expected-steps pin it when the caller knows it.
        expected_total = parsed[-1].total
    by_step: dict[int, StepRecord] = {}
    for rec in parsed:
        if rec.total == expected_total:
            by_step[rec.step] = rec
    return [by_step[k] for k in sorted(by_step)]


def parse_losses(text: str, total_steps: int = 0) -> list[dict]:
    """Parse ``{'loss': ...}`` rows; infer their step from the epoch fraction.

    The console logger omits ``step`` from the dict, while ``trainer_state.json``
    includes it.  ``epoch * total_steps`` reproduces the logged step exactly
    (e.g. 0.5474 * 457 = 250) and is flagged as inferred.
    """
    out = []
    for match in LOSS_RE.finditer(text):
        try:
            row = ast.literal_eval(match.group(0))
        except (ValueError, SyntaxError):
            continue
        if "step" not in row and total_steps:
            try:
                row["step"] = round(float(row["epoch"]) * total_steps)
                row["step_inferred"] = True
            except (KeyError, TypeError, ValueError):
                pass
        out.append(row)
    return out


def step_durations(records: list[StepRecord]) -> list[tuple[int, float]]:
    """Per-step wall clock, derived from cumulative elapsed deltas (not tqdm rate)."""
    durations = []
    for prev, cur in pairwise(records):
        if cur.step == prev.step + 1:
            durations.append((cur.step, float(cur.elapsed_s - prev.elapsed_s)))
    return durations


def fmt_duration(seconds: float) -> str:
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:d}h{m:02d}m{s:02d}s" if h else f"{m:d}m{s:02d}s"


def summarize(
    records: list[StepRecord],
    losses: list[dict],
    *,
    expected_steps: int | None,
    baseline: float,
    stall_threshold: float,
    stale_after_s: float,
    log_mtime: float,
    degrade_factor: float = 1.5,
    max_stall_fraction: float = 0.2,
) -> dict:
    total = expected_steps or (records[-1].total if records else 0)
    last = records[-1].step if records else 0
    durations = step_durations(records)
    recent = [d for _, d in durations[-20:]]
    recent10 = [d for _, d in durations[-10:]]
    stalls = [(step, d) for step, d in durations if d > stall_threshold]
    stall_fraction = len(stalls) / len(durations) if durations else 0.0
    avg_recent = sum(recent) / len(recent) if recent else None
    remaining = max(total - last, 0)
    eta_recent = remaining * avg_recent if avg_recent is not None else None
    eta_baseline = remaining * baseline
    log_age = time.time() - log_mtime

    if last >= total and total:
        verdict = "COMPLETE"
    elif log_age > stale_after_s:
        verdict = "STALLED (log not updated)"
    elif (avg_recent and avg_recent > baseline * degrade_factor) or stall_fraction > max_stall_fraction:
        verdict = "DEGRADED (paging-like stalls)"
    else:
        verdict = "HEALTHY"

    return {
        "verdict": verdict,
        "is_resumed": bool(records) and records[0].step > 1,
        "last_step": last,
        "total_steps": total,
        "pct": 100.0 * last / total if total else None,
        "elapsed_log": records[-1].elapsed_s if records else None,
        "durations_n": len(durations),
        "last_step_duration": durations[-1][1] if durations else None,
        "avg_recent20": avg_recent,
        "avg_recent10": sum(recent10) / len(recent10) if recent10 else None,
        "baseline": baseline,
        "stall_threshold": stall_threshold,
        "stall_count": len(stalls),
        "stall_fraction": stall_fraction,
        "first_stall": stalls[0] if stalls else None,
        "worst_stall": max(stalls, key=lambda x: x[1]) if stalls else None,
        "eta_recent_s": eta_recent,
        "eta_baseline_s": eta_baseline,
        "log_age_s": log_age,
        "loss_first": losses[0] if losses else None,
        "loss_last": losses[-1] if losses else None,
        "loss_n": len(losses),
    }


# Keep in sync with shingan.models.lora.CHECKPOINT_REQUIRED_FILES; the equality
# is pinned by a test so a drift is caught instead of silently mislabelling a
# half-written save as resumable.
REQUIRED_CHECKPOINT_FILES = (
    "adapter_model.safetensors",
    "optimizer.pt",
    "scheduler.pt",
    "rng_state.pth",
    "trainer_state.json",
)


def checkpoints(out_dir: Path) -> list[dict]:
    if not out_dir.is_dir():
        return []
    found = []
    for child in sorted(out_dir.iterdir()):
        if not child.is_dir() or not re.fullmatch(r"checkpoint-\d+", child.name):
            continue
        state_path = child / "trainer_state.json"
        global_step = None
        if state_path.is_file():
            with suppress(json.JSONDecodeError, OSError):
                global_step = json.loads(state_path.read_text(encoding="utf-8")).get("global_step")
        missing = [
            name
            for name in REQUIRED_CHECKPOINT_FILES
            if not (child / name).is_file() or (child / name).stat().st_size == 0
        ]
        found.append(
            {
                "name": child.name,
                "global_step": global_step,
                "mtime": time.strftime("%H:%M:%S", time.localtime(child.stat().st_mtime)),
                "complete": not missing and isinstance(global_step, int) and global_step > 0,
                "missing": missing,
            }
        )
    return found


def gpu_snapshot() -> str:
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used,memory.total,power.draw",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=20,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return f"nvidia-smi unavailable: {exc}"
    return out.stdout.strip() or out.stderr.strip()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--log", type=Path, default=Path("lora_train_wide_seq4096.log"))
    p.add_argument("--out-dir", type=Path, default=Path("artifacts/lora-wide-seq4096"))
    p.add_argument("--expected-steps", type=int, default=None, help="default: tqdm total in log")
    p.add_argument("--baseline-s-per-step", type=float, default=24.5, help="measured healthy rate")
    p.add_argument("--stall-threshold", type=float, default=60.0, help="s/step above which a step counts as stalled")
    p.add_argument("--stale-after", type=float, default=300.0, help="log age in seconds before declaring STALLED")
    p.add_argument("--degrade-factor", type=float, default=1.5,
                   help="recent avg / baseline above this ratio is DEGRADED")
    p.add_argument("--max-stall-fraction", type=float, default=0.2,
                   help="stalled-step fraction above which the run is DEGRADED")
    p.add_argument("--tail", type=int, default=8, help="number of recent loss rows to print")
    p.add_argument("--gpu", action="store_true", help="include an nvidia-smi snapshot")
    p.add_argument("--json", action="store_true", help="emit the summary as JSON")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.log.is_file():
        print(f"ERROR: log not found: {args.log}", file=sys.stderr)
        return 2
    text = args.log.read_text(encoding="utf-8", errors="replace")
    records = parse_progress(text, args.expected_steps)
    total = args.expected_steps or (records[-1].total if records else 0)
    losses = parse_losses(text, total)
    summary = summarize(
        records,
        losses,
        expected_steps=args.expected_steps,
        degrade_factor=args.degrade_factor,
        max_stall_fraction=args.max_stall_fraction,
        baseline=args.baseline_s_per_step,
        stall_threshold=args.stall_threshold,
        stale_after_s=args.stale_after,
        log_mtime=args.log.stat().st_mtime,
    )
    cpts = checkpoints(args.out_dir)
    gpu = gpu_snapshot() if args.gpu else None
    resume_from = next((c["name"] for c in reversed(cpts) if c["complete"]), None)
    payload = {"summary": summary, "checkpoints": cpts, "resume_from": resume_from, "gpu": gpu}

    if args.json:
        print(json.dumps(payload, indent=2, default=str))
        return 0

    print(f"=== TRAIN PROGRESS: {args.log} ===")
    print(f"log mtime        : {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(args.log.stat().st_mtime))}"
          f"  ({summary['log_age_s']:.0f}s ago, {args.log.stat().st_size:,} bytes)")
    resumed = " [resumed run: elapsed is this process only]" if summary["is_resumed"] else ""
    print(f"progress         : {summary['last_step']}/{summary['total_steps']}"
          f"  ({summary['pct']:.1f}%)  tqdm elapsed {fmt_duration(summary['elapsed_log'] or 0)}{resumed}")
    bar_totals = sorted({int(m) for m in re.findall(r"/(\d+)\s*\[", text)})
    print(f"VERDICT          : {summary['verdict']}")
    if len(bar_totals) > 1 and args.expected_steps is None:
        print(f"bars seen        : {', '.join(str(t) for t in bar_totals)}"
              f" -> training bar inferred as {summary['total_steps']} (last refreshed);"
              " pass --expected-steps to pin it")
    print(f"step timing      : last {summary['last_step_duration']:.1f}s"
          f" | avg(last 10) {summary['avg_recent10']:.1f}s"
          f" | avg(last 20) {summary['avg_recent20']:.1f}s"
          f" | healthy baseline {summary['baseline']:.1f}s")
    print(f"stalls           : {summary['stall_count']}/{summary['durations_n']}"
          f" ({100 * summary['stall_fraction']:.1f}%) > {summary['stall_threshold']:.0f}s/step"
          f" | first {summary['first_stall']} | worst {summary['worst_stall']}")
    print(f"ETA remaining    : {fmt_duration(summary['eta_recent_s'])} at recent rate"
          f" | {fmt_duration(summary['eta_baseline_s'])} at baseline (both +-14% run-to-run jitter)")
    if losses:
        first, last = summary["loss_first"], summary["loss_last"]
        print(f"loss             : {len(losses)} logged rows | first {first.get('loss')} (step {first.get('step')})"
              f" | last {last.get('loss')} (step {last.get('step')})"
              f" | token acc {last.get('mean_token_accuracy')}")
        print("recent loss rows (step inferred from epoch fraction):")
        for row in losses[-args.tail:]:
            step = str(row.get("step") or "?")
            print(f"   step {step:>4}  loss {row.get('loss'):>6}  grad_norm {row.get('grad_norm'):>8}"
                  f"  lr {row.get('learning_rate')}  epoch {row.get('epoch')}")
    def describe(c: dict) -> str:
        tag = "OK" if c["complete"] else "INCOMPLETE:" + (",".join(c["missing"]) or "no global_step")
        return f"{c['name']}@{c['mtime']} [{tag}]"

    complete = [c for c in cpts if c["complete"]]
    print(f"checkpoints      : {', '.join(describe(c) for c in cpts) or 'NONE'}")
    print(f"resume from      : {complete[-1]['name'] if complete else 'NONE (no complete checkpoint)'}"
          "  <- only complete checkpoints are resume points")
    if gpu:
        print(f"GPU              : {gpu}")
    print("NOTE: a live log is not evidence of healthy training. Cross-check power draw:"
          " normal ~500 W / 26 GiB; paging ~140 W / 32 GiB at 100% util.")
    if summary["is_resumed"]:
        print("NOTE: a resumed run restarts tqdm's clock; step numbers are global but"
              " elapsed counts only this process.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
