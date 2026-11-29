#!/usr/bin/env python3
"""Read-only audit: how much FNSPID news exists for the wide universe / 2004+ window.

Why this exists. The shipped ``news.parquet`` (168,541 rows, 34 tickers, from
2009-07) was ingested with ``configs/data/stage2_real.yaml`` as the overlay --
34 names, 2010-01-01 start, plus a 180-day lead-in. The panel itself is built
from ``configs/data/stage2_wide.yaml`` -- 180 names from 2004-01-01. Route 1's
"fill the news" therefore means re-ingesting the *local* ~29 GB FNSPID snapshot
with the wide overlay, not downloading anything.

Before writing any data this script streams both raw CSVs once and measures the
ceiling of that operation:

* how many raw rows survive the wide universe + window filter, by year;
* whether 2004-2009 (especially 2008, which holds 88 GFC positives) has any
  news at all in the snapshot -- if not, the expansion cannot help the very
  rows that motivated it;
* the panel's 30-day news-flow coverage before and after, by split and by
  observable positives. Coverage here means "at least one article in the
  30-day window"; it is an upper bound, not a post-dedup count.

Writes only under ``artifacts/audit/news_coverage/``. Never touches ``data/``.

Usage::

    ./.venv/Scripts/python.exe scripts/audit_news_coverage.py
    ./.venv/Scripts/python.exe scripts/audit_news_coverage.py --limit-chunks 5
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

#: Only these five columns are read; the raw files carry several summary columns
#: that are irrelevant to coverage and expensive to materialise.
SOURCE_COLUMNS = ("Date", "Article_title", "Stock_symbol", "Publisher", "Article")

#: Days since epoch, so a (ticker, day) stays a compact integer in a set.
EPOCH = np.datetime64("1970-01-01")


def load_universe_and_window(overlay: Path) -> tuple[frozenset[str], date, date, int]:
    """Universe and decision window from an overlay, plus the 180-day lead-in."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "ingest_fnspid", ROOT / "scripts" / "ingest_fnspid.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules["ingest_fnspid"] = module
    spec.loader.exec_module(module)
    universe, start, end = module.load_universe_and_window(overlay)
    return universe, start, end, module.LEAD_IN_DAYS


def stream_coverage(
    src: Path,
    universe: frozenset[str],
    window_start: date,
    window_end: date,
    *,
    chunksize: int = 200_000,
    limit_chunks: int | None = None,
) -> tuple[dict[str, object], dict[str, set[int]]]:
    """Stream every CSV under ``src`` and collect ``ticker -> {day}`` hits.

    The day is normalised to UTC date. Rows outside the universe or window are
    dropped on the fly; only the deduplicated set of days is retained, which is
    all the panel-coverage calculation needs.
    """
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "ingest_fnspid", ROOT / "scripts" / "ingest_fnspid.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    if "ingest_fnspid" in sys.modules:
        module = sys.modules["ingest_fnspid"]
    else:
        sys.modules["ingest_fnspid"] = module
        spec.loader.exec_module(module)

    csvs = sorted(src.glob("*.csv"))
    if not csvs:
        raise SystemExit(f"no CSV files under {src}; the FNSPID snapshot is missing")

    per_file: dict[str, dict[str, int]] = {}
    per_year: dict[str, int] = defaultdict(int)
    per_ticker: dict[str, int] = defaultdict(int)
    #: Year taken from the raw ``Date`` string *before* parsing or window filtering.
    #: This is the control for "did my parser drop the early years?", because a
    #: different date format in 2004-2008 would be coerced to NaT silently.
    raw_year_prefixes: dict[str, int] = defaultdict(int)
    days: dict[str, set[int]] = defaultdict(set)
    total_read = 0
    total_hits = 0

    for source in csvs:
        header = pd.read_csv(source, nrows=0).columns.tolist()
        usecols = [name for name in SOURCE_COLUMNS if name in header]
        file_read = file_hits = 0
        for index, chunk in enumerate(
            pd.read_csv(source, usecols=usecols, chunksize=chunksize, dtype="string")
        ):
            if limit_chunks is not None and index >= limit_chunks:
                break
            file_read += len(chunk)
            symbols = chunk["Stock_symbol"].astype("string").str.upper().str.strip()
            mask = symbols.isin(universe)
            if not mask.any():
                continue
            sub = chunk.loc[mask]
            symbols = sub["Stock_symbol"].astype("string").str.upper().str.strip()
            raw_dates = sub["Date"].astype("string")
            prefixes = raw_dates.str.extract(r"^(\d{4})", expand=False).dropna()
            for year, count in prefixes.value_counts().items():
                raw_year_prefixes[str(year)] += int(count)
            parsed = module.parse_fnspid_date(sub["Date"])
            good = parsed.notna()
            if not good.any():
                continue
            parsed = parsed.loc[good]
            symbols = symbols.loc[good]
            day_values = pd.to_datetime(parsed).dt.normalize().to_numpy(dtype="datetime64[D]")
            for symbol, day in zip(symbols.to_numpy(), day_values, strict=True):
                if day < np.datetime64(window_start) or day > np.datetime64(window_end):
                    continue
                days[str(symbol)].add(int((day - EPOCH).astype("timedelta64[D]").astype(int)))
                per_year[str(day)[:4]] += 1
                per_ticker[str(symbol)] += 1
                file_hits += 1
        per_file[source.name] = {"rows_read": file_read, "rows_hit": file_hits}
        total_read += file_read
        total_hits += file_hits
        print(
            f"{source.name}: {file_hits:,} hits of {file_read:,} rows read",
            flush=True,
        )

    stats: dict[str, object] = {
        "files": per_file,
        "rows_read": total_read,
        "rows_hit": total_hits,
        "tickers_with_news": len(days),
        "universe_size": len(universe),
        "tickers_without_news": sorted(set(universe) - set(days)),
        "rows_by_year": dict(sorted(per_year.items())),
        "raw_rows_by_year_prefix": dict(sorted(raw_year_prefixes.items())),
        "rows_by_ticker_top20": dict(
            sorted(per_ticker.items(), key=lambda item: -item[1])[:20]
        ),
        "window": [str(window_start), str(window_end)],
    }
    return stats, days


def news_days_from_parquet(path: Path) -> dict[str, set[int]]:
    """The same ``ticker -> {day}`` structure from an already-ingested table."""
    frame = pd.read_parquet(path, columns=["ticker", "published"])
    published = pd.to_datetime(frame["published"]).dt.normalize().to_numpy(dtype="datetime64[D]")
    days: dict[str, set[int]] = defaultdict(set)
    for symbol, day in zip(frame["ticker"].astype(str).to_numpy(), published, strict=True):
        days[symbol].add(int((day - EPOCH).astype("timedelta64[D]").astype(int)))
    return days


def coverage_counts(panel: pd.DataFrame, days: dict[str, set[int]]) -> dict[str, object]:
    """Panel rows with >=1 article in the 30 days ending at ``as_of``.

    ``as_of`` is exclusive of the future: the window is ``(as_of-30d, as_of]``,
    matching ``aggregate_news_features``. Coverage is reported for all rows and
    for the observable tail_risk positives, by split.
    """
    arrays = {
        ticker: np.array(sorted(values), dtype=np.int64)
        for ticker, values in days.items()
    }
    as_of = pd.to_datetime(panel["as_of"]).dt.normalize()
    as_of_days = as_of.to_numpy(dtype="datetime64[D]")
    epochs = (as_of_days - EPOCH).astype("timedelta64[D]").astype(np.int64)
    tickers = panel["ticker"].astype(str).to_numpy()
    covered = np.zeros(len(panel), dtype=bool)
    for ticker, group in pd.Series(np.arange(len(panel))).groupby(tickers):
        arr = arrays.get(str(ticker))
        if arr is None or len(arr) == 0:
            continue
        idx = group.to_numpy()
        lo = np.searchsorted(arr, epochs[idx] - 30, side="right")
        hi = np.searchsorted(arr, epochs[idx], side="right")
        covered[idx] = hi > lo

    mask = panel["label_mask_tail_risk"].astype(bool).to_numpy()
    positives = panel["label_tail_risk"].astype(float).fillna(0).to_numpy() > 0
    splits = panel["split"].astype(str).to_numpy()
    by_split: dict[str, dict[str, int]] = {}
    for split in sorted(set(splits)):
        s = splits == split
        by_split[split] = {
            "rows": int(s.sum()),
            "covered": int(covered[s].sum()),
            "observable": int((s & mask).sum()),
            "observable_covered": int((s & mask & covered).sum()),
            "positives": int((s & mask & positives).sum()),
            "positives_covered": int((s & mask & positives & covered).sum()),
        }
    return {
        "rows": int(len(panel)),
        "covered": int(covered.sum()),
        "observable": int(mask.sum()),
        "observable_covered": int((mask & covered).sum()),
        "positives": int((mask & positives).sum()),
        "positives_covered": int((mask & positives & covered).sum()),
        "by_split": by_split,
    }


def render(stats: dict[str, object], before: dict[str, object], after: dict[str, object],
           *, panel_path: Path, overlay: Path) -> str:
    years = stats["rows_by_year"]  # type: ignore[index]
    raw_years = stats.get("raw_rows_by_year_prefix", {})  # type: ignore[union-attr]
    early = {year: count for year, count in years.items() if year <= "2009"}  # type: ignore[union-attr]
    lines = [
        "# FNSPID coverage ceiling for the wide universe",
        "",
        f"*Read-only audit. Overlay `{overlay}`, panel `{panel_path}`. "
        "Coverage means >=1 article in the 30 days ending at `as_of`; it is an "
        "upper bound before de-duplication.*",
        "",
        f"- Raw rows read: **{stats['rows_read']:,}**; rows inside the wide universe "
        f"and window: **{stats['rows_hit']:,}**.",
        f"- Tickers with any news: **{stats['tickers_with_news']} / {stats['universe_size']}**; "
        f"window {stats['window'][0]} .. {stats['window'][1]}.",
        f"- Files: " + ", ".join(
            f"`{name}` {info['rows_hit']:,}/{info['rows_read']:,}"
            for name, info in stats["files"].items()  # type: ignore[union-attr]
        ),
        "",
        "## Rows by year (the 2004-2009 question)",
        "",
        "| year | rows |",
        "| --- | ---: |",
    ]
    for year, count in sorted(years.items()):  # type: ignore[union-attr]
        lines.append(f"| {year} | {count:,} |")
    lines += [
        "",
        f"2004-2009 subtotal: **{sum(early.values()):,}** rows "
        f"(2008 alone: **{years.get('2008', 0):,}**).",
        "",
        "### Parser control: raw ``Date`` year prefix (no parsing, no window)",
        "",
        "The table above counts only rows whose timestamp parsed *and* fell inside "
        "the window. This table reads the first four characters of the raw string "
        "for every universe row, so a different early-years date format would show "
        "up here even if the parser discarded it. If 2008 is absent in both, the "
        "local snapshot genuinely has no 2008 news.",
        "",
        "| raw year prefix | rows in universe |",
        "| --- | ---: |",
    ]
    for year, count in sorted(raw_years.items()):  # type: ignore[union-attr]
        lines.append(f"| {year} | {count:,} |")
    lines += [
        "",
        "## Panel 30-day news-flow coverage",
        "",
        "| metric | before (34 names / 2009+) | after (wide / 2004+) |",
        "| --- | ---: | ---: |",
        f"| all rows covered | {before['covered']:,}/{before['rows']:,} | {after['covered']:,}/{after['rows']:,} |",
        f"| observable rows covered | {before['observable_covered']:,}/{before['observable']:,} | "
        f"{after['observable_covered']:,}/{after['observable']:,} |",
        f"| observable positives covered | {before['positives_covered']:,}/{before['positives']:,} | "
        f"{after['positives_covered']:,}/{after['positives']:,} |",
        "",
        "| split | rows | covered before/after | positives covered before/after |",
        "| --- | ---: | ---: | ---: |",
    ]
    for split, b in before["by_split"].items():  # type: ignore[union-attr]
        a = after["by_split"][split]  # type: ignore[index]
        lines.append(
            f"| {split} | {b['rows']:,} | {b['covered']:,}/{a['covered']:,} | "
            f"{b['positives_covered']:,}/{b['positives']:,} -> {a['positives_covered']:,}/{a['positives']:,} |"
        )
    lines += [
        "",
        "## Honest limits",
        "",
        "- This counts raw rows, not de-duplicated articles; syndicated copies "
        "inflate it. It is a ceiling, not a feature count.",
        "- **Timestamp granularity:** the audit normalises ``published`` to a UTC "
        "date, but ``build_panel`` filters ``published <= as_of`` where ``as_of`` "
        "is midnight. An article published during the decision day is therefore "
        "counted here and excluded by the real feature. The authoritative coverage "
        "is the rebuilt panel's ``n_news_30d`` column, not this ceiling; FNSPID "
        "timestamps are also UTC while filing dates are US calendar dates, and "
        "``align_news_to_trading_day`` is not applied by the ingest path.",
        "- FNSPID ends 2023-12-16 in the local snapshot; test rows in 2024 cannot "
        "gain coverage from this source.",
        "- A covered row gains `n_news_30d` / `sent_mean_30d` values; whether that "
        "changes any model metric is a separate paired-increment measurement.",
        "",
    ]
    if stats["tickers_without_news"]:  # type: ignore[index]
        lines += [
            f"- Universe names with **no** news in the snapshot: "
            f"{', '.join(stats['tickers_without_news'])}.",  # type: ignore[arg-type]
            "",
        ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--src", type=Path, default=ROOT / "data" / "raw" / "fnspid" / "Stock_news")
    parser.add_argument("--overlay", type=Path, default=ROOT / "configs" / "data" / "stage2_wide.yaml")
    parser.add_argument("--panel", type=Path, default=ROOT / "data" / "processed" / "panel.parquet")
    parser.add_argument("--current-news", type=Path, default=ROOT / "data" / "raw" / "real" / "news.parquet")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "artifacts" / "audit" / "news_coverage")
    parser.add_argument("--chunksize", type=int, default=200_000)
    parser.add_argument("--limit-chunks", type=int, default=None,
                        help="read at most N chunks per file (smoke run)")
    args = parser.parse_args(argv)

    universe, start, end, lead_in = load_universe_and_window(args.overlay)
    print(
        f"universe={len(universe)} window={start}..{end} (lead-in {lead_in}d)",
        flush=True,
    )
    stats, days = stream_coverage(
        args.src, universe, start, end,
        chunksize=args.chunksize, limit_chunks=args.limit_chunks,
    )

    panel = pd.read_parquet(
        args.panel,
        columns=["ticker", "as_of", "split", "label_mask_tail_risk", "label_tail_risk"],
    )
    before = coverage_counts(panel, news_days_from_parquet(args.current_news))
    after = coverage_counts(panel, days)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "date": date.today().isoformat(),
        "overlay": str(args.overlay),
        "panel": str(args.panel),
        "current_news": str(args.current_news),
        "limit_chunks": args.limit_chunks,
        "raw": stats,
        "coverage_before": before,
        "coverage_after": after,
    }
    (args.out_dir / "news_coverage.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    report = render(stats, before, after, panel_path=args.panel, overlay=args.overlay)
    (args.out_dir / "news_coverage.md").write_text(report, encoding="utf-8")
    print(f"\nwrote {args.out_dir / 'news_coverage.md'}")
    print(
        f"coverage: rows {before['covered']:,} -> {after['covered']:,}; "
        f"positives {before['positives_covered']:,}/{before['positives']:,} -> "
        f"{after['positives_covered']:,}/{after['positives']:,}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
