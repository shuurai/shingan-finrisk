#!/usr/bin/env python3
"""Expand the news table from 34 names / 2009+ to the wide universe / 2004+.

Why this exists
---------------
``data/raw/real/news.parquet`` was ingested with ``configs/data/stage2_real.yaml``
(34 tickers, 2010-01-01 start, +180-day lead-in = 2009-07). The panel is built
from ``configs/data/stage2_wide.yaml`` (180 tickers from 2004-01-01). Route 1's
"fill the news" closes exactly that gap. The ~29 GB FNSPID snapshot is already
local at ``data/raw/fnspid/Stock_news/`` -- nothing is downloaded.

Three deliberate choices
------------------------
1. **Do not lose the existing FinBERT scores.** The current table carries
   168,541 scored rows. This script reuses those scores verbatim by matching on
   ``(ticker, published, title, source)`` and scores *only* the newly ingested
   rows. Re-scoring the old rows would silently change a number that docs/13
   and docs/09 already quote.
2. **Stage, do not overwrite.** The wide table is written to
   ``news_wide.parquet`` (unscored) then ``news_wide_scored.parquet``. The live
   ``news.parquet`` is touched only by an explicit ``--promote``, which keeps a
   backup under a *distinct* name (``news_pre_wide.parquet``) because the
   earlier promote already used ``news_unscored.parquet``.
3. **Idempotent and recoverable.** An existing staging table is reused unless
   ``--force-ingest`` is given, so an interrupted score can resume without
   re-streaming 29 GB. A promote refuses to run twice.

``compute_news_sentiment.py --promote`` cannot be reused here: it hard-codes the
backup name and refuses because that backup already exists. This script owns the
whole expansion instead of overloading that frozen path.

Usage::

    # 1. Full expansion (CPU stream + GPU scoring), no live table touched
    ./.venv/Scripts/python.exe scripts/expand_news.py

    # 2. Inspect the manifests and coverage, then promote explicitly
    ./.venv/Scripts/python.exe scripts/expand_news.py --score-only --promote

    # Long tasks in your own PowerShell (survives WorkBuddy logout):
    #   .venv\\Scripts\\python.exe -u scripts\\expand_news.py --skip-score
    #   .venv\\Scripts\\python.exe -u scripts\\expand_news.py --score-only
    #   .venv\\Scripts\\python.exe -u scripts\\expand_news.py --score-only --promote
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_VERSION = "1.0.0"

#: The join key for reusing existing sentiment. ``published`` keeps its time of
#: day; de-duplication guarantees a normalised title is unique per ticker/day,
#: so this tuple is stable enough to be conservative (unmatched rows are simply
#: scored afresh, never silently mislabelled).
SENTIMENT_KEY = ("ticker", "published", "title", "source")


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def normalise_key(frame: pd.DataFrame) -> pd.DataFrame:
    """A copy with the four key columns in comparable dtypes."""
    out = frame[list(SENTIMENT_KEY)].copy()
    out["ticker"] = out["ticker"].astype("string").str.upper().str.strip()
    out["published"] = pd.to_datetime(out["published"], errors="coerce")
    out["title"] = out["title"].astype("string").fillna("")
    out["source"] = out["source"].astype("string").fillna("")
    return out


def reuse_sentiment(wide: pd.DataFrame, existing: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Copy existing sentiment onto matching wide rows; leave the rest NaN.

    Returns the frame with a float ``sentiment`` column and the join statistics.
    A duplicate key in ``existing`` is collapsed by taking the first score, and
    that collapse is reported rather than hidden.
    """
    result = wide.copy()
    # Keep any score the staging table already carries: a resumed --score-only
    # run must not throw away work just because the live table lacks that key.
    if "sentiment" in result.columns:
        result["sentiment"] = pd.to_numeric(result["sentiment"], errors="coerce")
    else:
        result["sentiment"] = pd.Series(np.nan, index=result.index, dtype="float64")
    already_scored = int(result["sentiment"].notna().sum())

    left = normalise_key(result)
    right = normalise_key(existing)
    right["sentiment"] = pd.to_numeric(existing["sentiment"], errors="coerce").to_numpy()
    valid = right["published"].notna() & right["sentiment"].notna()
    right = right.loc[valid]
    duplicates = int(right.duplicated(subset=list(SENTIMENT_KEY)).sum())
    right = right.drop_duplicates(subset=list(SENTIMENT_KEY), keep="first")

    merged = left.merge(right, on=list(SENTIMENT_KEY), how="left", sort=False)
    if len(merged) != len(result):
        raise AssertionError(
            f"sentiment join changed the row count: {len(result)} -> {len(merged)}; "
            "the key is not unique on the left"
        )
    matched = result["sentiment"].isna().to_numpy() & merged["sentiment"].notna().to_numpy()
    result.loc[matched, "sentiment"] = merged.loc[matched, "sentiment"].to_numpy()
    stats = {
        "existing_rows": int(len(existing)),
        "existing_scored": int(valid.sum()),
        "duplicate_keys_collapsed": duplicates,
        "wide_rows": int(len(result)),
        "sentiment_already_in_staging": already_scored,
        "sentiment_reused": int(matched.sum()),
        "sentiment_to_score": int(result["sentiment"].isna().sum()),
    }
    return result, stats


def score_missing(
    frame: pd.DataFrame,
    *,
    model_name: str,
    batch_size: int,
    max_length: int,
    device: str | None,
) -> tuple[pd.DataFrame, dict]:
    """FinBERT-score only rows whose sentiment is still NaN."""
    cns = load_module("compute_news_sentiment", ROOT / "scripts" / "compute_news_sentiment.py")
    missing = frame["sentiment"].isna().to_numpy()
    subset = frame.loc[missing]
    texts = cns.build_scoring_text(subset)
    no_text = sum(text is None for text in texts)
    scores = cns.score_texts(
        texts, model_name=model_name, batch_size=batch_size,
        max_length=max_length, device=device,
    )
    out = frame.copy()
    out.loc[missing, "sentiment"] = scores
    stats = {
        "rows_scored": int(len(subset)),
        "unscored_no_text": int(no_text),
        "newly_filled": int(np.isfinite(scores).sum()),
    }
    return out, stats


def write_manifest(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"manifest written to {path}", flush=True)


def promote(scored_path: Path, live_path: Path) -> Path:
    """Swap the scored wide table into ``live_path`` with a distinct backup."""
    backup = live_path.with_name("news_pre_wide.parquet")
    if backup.exists():
        raise SystemExit(
            f"{backup} already exists; refusing to overwrite the pre-expansion "
            "backup. Rename it deliberately before promoting again."
        )
    if not live_path.is_file():
        raise SystemExit(f"live table {live_path} not found; nothing to back up")
    shutil.copy2(live_path, backup)
    shutil.copy2(scored_path, live_path)
    print(
        f"promoted {scored_path.name} -> {live_path.name}; "
        f"pre-expansion table kept as {backup.name}",
        flush=True,
    )
    return backup


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--src", type=Path, default=ROOT / "data" / "raw" / "fnspid" / "Stock_news")
    parser.add_argument("--overlay", type=Path, default=ROOT / "configs" / "data" / "stage2_wide.yaml")
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "raw" / "real" / "news_wide.parquet",
                        help="unscored wide staging table")
    parser.add_argument("--scored-out", type=Path,
                        default=ROOT / "data" / "raw" / "real" / "news_wide_scored.parquet")
    parser.add_argument("--current-news", type=Path, default=ROOT / "data" / "raw" / "real" / "news.parquet",
                        help="source of existing sentiment scores and promote target")
    parser.add_argument("--chunksize", type=int, default=200_000)
    parser.add_argument("--limit-chunks", type=int, default=None, help="smoke run: N chunks per CSV")
    parser.add_argument("--force-ingest", action="store_true",
                        help="re-stream the raw CSVs even if the staging table exists")
    parser.add_argument("--skip-score", action="store_true", help="ingest only; no GPU work")
    parser.add_argument("--score-only", action="store_true",
                        help="reuse the existing staging table; only score/promote")
    parser.add_argument("--promote-only", action="store_true",
                        help="skip ingest and scoring; promote an existing --scored-out")
    parser.add_argument("--promote", action="store_true",
                        help="after scoring, swap the result into --current-news with a backup")
    parser.add_argument("--model", default="ProsusAI/finbert")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--device", default=None, choices=[None, "cuda", "cpu"], type=str)
    args = parser.parse_args(argv)

    if args.skip_score and args.promote:
        raise SystemExit("--skip-score and --promote together would promote an unscored table")
    if args.limit_chunks is not None and args.promote:
        raise SystemExit("smoke runs (--limit-chunks) must never promote")

    ingest = load_module("ingest_fnspid", ROOT / "scripts" / "ingest_fnspid.py")
    universe, start, end = ingest.load_universe_and_window(args.overlay)

    # ---- Stage 3 shortcut: promote an already-scored table ----------------
    if args.promote_only:
        if not args.scored_out.is_file():
            raise SystemExit(f"--promote-only needs {args.scored_out}")
        promote(args.scored_out, args.current_news)
        return 0

    # ---- Stage 1: ingest -------------------------------------------------
    if args.score_only:
        if not args.out.is_file():
            raise SystemExit(f"--score-only needs the staging table {args.out}")
        wide = pd.read_parquet(args.out)
        print(f"reusing staging table {args.out} ({len(wide):,} rows)", flush=True)
    elif args.out.is_file() and not args.force_ingest:
        wide = pd.read_parquet(args.out)
        print(f"reusing existing staging table {args.out} ({len(wide):,} rows); "
              "pass --force-ingest to re-stream", flush=True)
    else:
        print(f"ingesting wide universe: {len(universe)} tickers, {start} .. {end}", flush=True)
        wide = ingest.ingest(
            args.src, args.out, universe, start, end,
            chunksize=args.chunksize, limit_chunks=args.limit_chunks,
        )
        ingest_manifest = {
            "version": MANIFEST_VERSION,
            "date": date.today().isoformat(),
            "stage": "ingest",
            "overlay": str(args.overlay),
            "src": str(args.src),
            "universe_size": len(universe),
            "window": [str(start), str(end)],
            "limit_chunks": args.limit_chunks,
            "rows": int(len(wide)),
            "tickers": int(wide["ticker"].nunique()),
            "published_min": str(wide["published"].min()),
            "published_max": str(wide["published"].max()),
        }
        write_manifest(args.out.with_name(f"{args.out.stem}_manifest.json"), ingest_manifest)

    if "sentiment" not in wide.columns:
        # An external staging table need not carry the contract column yet.
        wide = wide.assign(sentiment=np.nan)
    if wide["sentiment"].notna().any():
        print("note: staging table already carries sentiment; only NaN rows are scored",
              flush=True)

    if args.skip_score:
        print("--skip-score: staging table ready, no live table touched", flush=True)
        return 0

    # ---- Stage 2: reuse + score -----------------------------------------
    existing = pd.read_parquet(args.current_news, columns=["ticker", "published", "title",
                                                           "source", "sentiment"])
    reused, join_stats = reuse_sentiment(wide, existing)
    print(
        f"sentiment reuse: {join_stats['sentiment_reused']:,} matched / "
        f"{join_stats['sentiment_to_score']:,} to score",
        flush=True,
    )
    scored, score_stats = score_missing(
        reused, model_name=args.model, batch_size=args.batch_size,
        max_length=args.max_length, device=args.device,
    )
    scored.to_parquet(args.scored_out, index=False)
    print(f"wrote {args.scored_out} ({len(scored):,} rows)", flush=True)

    scores = scored["sentiment"]
    payload = {
        "version": MANIFEST_VERSION,
        "date": date.today().isoformat(),
        "stage": "scored",
        "overlay": str(args.overlay),
        "universe_size": len(universe),
        "window": [str(start), str(end)],
        "rows": int(len(scored)),
        "tickers": int(scored["ticker"].nunique()),
        "published_min": str(scored["published"].min()),
        "published_max": str(scored["published"].max()),
        "sentiment_model": args.model,
        "score_definition": "P(positive) - P(negative), in [-1, 1]",
        "join": join_stats,
        "scoring": score_stats,
        "sentiment_scored_rows": int(scores.notna().sum()),
        "sentiment_mean": float(scores.mean()),
        "sentiment_share_negative_le_-0.2": float((scores.dropna() <= -0.2).mean()),
        "promoted": bool(args.promote),
    }
    write_manifest(args.scored_out.with_name(f"{args.scored_out.stem}_manifest.json"), payload)

    # ---- Stage 3: explicit promote --------------------------------------
    if args.promote:
        backup = promote(args.scored_out, args.current_news)
        payload["promoted_backup"] = str(backup)
        write_manifest(args.scored_out.with_name(f"{args.scored_out.stem}_manifest.json"), payload)
    else:
        print("staged only: pass --score-only --promote to activate the wide table",
              flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
