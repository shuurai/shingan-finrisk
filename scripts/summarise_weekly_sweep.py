#!/usr/bin/env python
"""Consolidate the weekly short-entry main run and all sweep runs into one table.

The sweep itself is just the same CLI with different knobs (see
``scripts/README.md``). This script reads the ``report.json`` files those runs
wrote and renders ``sensitivity.md`` so no conclusion rests on a single run.

Usage::

    ./.venv/Scripts/python.exe scripts/summarise_weekly_sweep.py
    ./.venv/Scripts/python.exe scripts/summarise_weekly_sweep.py \
        --main artifacts/audit/weekly_short_entry/report.json \
        --sweep artifacts/audit/weekly_short_entry_sweep --out artifacts/audit/weekly_short_entry/sensitivity.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def fmt(x: float | None, spec: str = "+.5f") -> str:
    return "n/a" if x is None else format(x, spec)


def ci(d: dict) -> str:
    if not d.get("measured"):
        return "NOT_MEASURED"
    lo, hi = d.get("ci_low"), d.get("ci_high")
    if lo is None or hi is None:
        return "NOT_MEASURED"
    span = f"[{fmt(lo)}, {fmt(hi)}]"
    if lo > 0:
        return span + " (all +)"
    if hi < 0:
        return span + " (all -)"
    return span + " (crosses 0)"


def collect(main: Path, sweep: Path) -> list[tuple[str, Path]]:
    runs: list[tuple[str, Path]] = []
    if main.is_file():
        runs.append(("main", main))
    if sweep.is_dir():
        runs += [(p.parent.name, p) for p in sorted(sweep.glob("*/report.json"))]
    return runs


def render(runs: list[tuple[str, Path]]) -> str:
    loaded = [(name, json.loads(p.read_bytes().decode("utf-8"))) for name, p in runs]
    lines = [
        "# Sensitivity: weekly short-entry event study",
        "",
        "All runs use the same larger equity pool, same-year same-ticker random control,",
        "and the same paired year-block bootstrap gate. Only the listed knob changes.",
        "",
        "| Run | hold w | SMA | cost/borrow bps | barrier | news win d | n early |",
        "|---|---:|---|---|---|---|---:|",
    ]
    for name, d in loaded:
        p = d["params"]
        lines.append(
            f"| {name} | {p['hold_weeks']} | {p['fast']}/{p['slow']} | "
            f"{p['cost_bps']:.0f}/{p['borrow_bps']:.0f} | {p['barrier_mult']:.1f} | "
            f"{p['news_window_days']} | {d['counts']['n_early']:,} |"
        )

    lines += [
        "",
        "## Q1 front-running lift (P(full cross | early) minus same-year random)",
        "",
        "| Run | P(full early) | P(full random) | lift | 95% CI |",
        "|---|---:|---:|---:|---|",
    ]
    for name, d in loaded:
        q1, lift = d["q1_front_running"], d["q1_front_running"]["lift"]
        lines.append(
            f"| {name} | {fmt(q1['hit_rate_after_early'], '.1%')} | "
            f"{fmt(q1['hit_rate_after_random'], '.1%')} | {fmt(lift.get('point'), '+.4f')} | "
            f"{ci(lift)} |"
        )

    lines += [
        "",
        "## Q2 short edge (paired excess over random timing) and verdict",
        "",
        "| Run | paired excess | 95% CI | verdict |",
        "|---|---:|---|---|",
    ]
    for name, d in loaded:
        q2 = d["q2_edge"]
        lines.append(
            f"| {name} | {fmt(q2['paired'].get('point'))} | {ci(q2['paired'])} | "
            f"**{q2['verdict']['decision']}** |"
        )

    lines += [
        "",
        "## Financial-event layer (same-year paired increments)",
        "",
        "| Run | filing | news all years | news 2009-2023 |",
        "|---|---|---|---|",
    ]
    for name, d in loaded:
        parts = []
        for key in ("filing", "news_all_years", "news_covered_years"):
            x = d["event_layer"][key]
            parts.append(
                "NOT_MEASURED" if not x.get("measured")
                else f"{fmt(x.get('point'))} {ci(x)}"
            )
        lines.append(f"| {name} | {parts[0]} | {parts[1]} | {parts[2]} |")

    lines += [
        "",
        "## Reading rules",
        "",
        "- Q1 lift is window-dependent by construction: a 20/50-week death cross needs",
        "  time to form, so a 10-week horizon cannot show the front-running effect.",
        "- Q2 is the tradeable question. Every run is NO_GO; the fixed-hold run is",
        "  significantly negative (the short loses more than random timing).",
        "- A layer CI that does not cross zero is not automatically a finding: the",
        "  news 2009-2023 row flips to crossing zero under news90, sma10_30 and hold10,",
        "  contradicts the all-years row, and points in the wrong direction for a short.",
        "  It is an interval/parameter selection artefact, not a usable signal.",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--main", type=Path,
                   default=ROOT / "artifacts" / "audit" / "weekly_short_entry" / "report.json")
    p.add_argument("--sweep", type=Path,
                   default=ROOT / "artifacts" / "audit" / "weekly_short_entry_sweep")
    p.add_argument("--out", type=Path,
                   default=ROOT / "artifacts" / "audit" / "weekly_short_entry" / "sensitivity.md")
    a = p.parse_args()
    runs = collect(a.main, a.sweep)
    if not runs:
        print("no report.json found")
        return 1
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_bytes(render(runs).encode("utf-8"))
    print(f"consolidated {len(runs)} runs -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
