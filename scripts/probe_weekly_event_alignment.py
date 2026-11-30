#!/usr/bin/env python
"""Read-only feasibility probe: weekly SMA20/50 crosses vs point-in-time event signals.

This is NOT a backtest and NOT a performance verdict. It answers the three
questions that decide whether an event-signal layer can be built on top of a
*weekly* 20/50 crossover at all:

1. How many weekly crosses exist in the local daily-price panel, by year/direction?
2. What fraction can be joined to strictly backward-looking news sentiment and
   filing-event state, with staleness made explicit rather than averaged away?
3. Where are the structural coverage gaps? ``news.parquet`` starts 2009-05-27
   and ends 2024-01-09 while prices run 2004-01-02..2024-12-30.

Two different news alignments are measured on purpose:

* ``recomputed`` -- aggregate the raw news stream in a lookback window ending at
  the cross week's **actual last trading day**. This is the time-correct one.
* ``panel_column`` -- take ``sent_mean_30d`` from the most recent filing row
  (``as_of <= cross_date``). This is what a naive panel join would give; its
  window is anchored to the *filing* date, not the cross date.

The gap between them is the whole reason a dedicated alignment layer is needed.
No forward column from the panel (``fwd_ret_21d``, ``fwd_max_drawdown_30d``,
``label_tail_risk``) is ever read. The prior zero-increment verdict
(``audit_event_increment.py``) targeted ``label_tail_risk`` on a quarterly
filing grid and does not transfer to a weekly directional target.

Usage::

    ./.venv/Scripts/python.exe scripts/probe_weekly_event_alignment.py --self-check
    ./.venv/Scripts/python.exe scripts/probe_weekly_event_alignment.py
    ./.venv/Scripts/python.exe scripts/probe_weekly_event_alignment.py \
        --news-window 90 --out-dir artifacts/audit/weekly_event_probe_w90
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from shingan.data.schema import FILING_EVENT_COLUMNS  # noqa: E402

DEFAULT_PRICES = ROOT / "data" / "raw" / "real" / "prices.parquet"
DEFAULT_NEWS = ROOT / "data" / "raw" / "real" / "news.parquet"
DEFAULT_PANEL = ROOT / "data" / "processed" / "panel.parquet"
DEFAULT_OUT = ROOT / "artifacts" / "audit" / "weekly_event_probe"

MARKET_SYMBOLS = frozenset({"^GSPC", "^VIX"})
PANEL_EVENT_COLUMNS: tuple[str, ...] = (
    "sent_mean_30d",
    "sent_neg_share_30d",
    "n_news_30d",
    *FILING_EVENT_COLUMNS,
)


# --------------------------------------------------------------------------- #
# Weekly bars and crosses
# --------------------------------------------------------------------------- #
def weekly_bars(prices: pd.DataFrame) -> pd.DataFrame:
    """Aggregate daily bars to W-FRI weekly bars.

    ``asof_date`` is the week's *actual last trading day*, not the calendar
    Friday label. Using the label as the decision timestamp would let news
    published on a non-trading Friday/Saturday leak into the signal.
    """
    frame = prices.copy()
    frame["date"] = pd.to_datetime(frame["date"])
    frame = frame[~frame["ticker"].isin(MARKET_SYMBOLS)]
    frame["week"] = frame["date"].dt.to_period("W-FRI")
    return (
        frame.sort_values(["ticker", "date"])
        .groupby(["ticker", "week"], sort=True, observed=True)
        .agg(
            open=("open", "first"),
            high=("high", "max"),
            low=("low", "min"),
            close=("close", "last"),
            asof_date=("date", "last"),
        )
        .reset_index()
        .sort_values(["ticker", "week"])
        .reset_index(drop=True)
    )


def cross_events(bars: pd.DataFrame, fast: int = 20, slow: int = 50) -> pd.DataFrame:
    """Golden (fast crosses above slow) and death crosses on weekly closes."""
    out = bars.copy()
    grouped = out.groupby("ticker", sort=False)["close"]
    out[f"sma{fast}"] = grouped.transform(lambda s: s.rolling(fast, min_periods=fast).mean())
    out[f"sma{slow}"] = grouped.transform(lambda s: s.rolling(slow, min_periods=slow).mean())
    g = out.groupby("ticker", sort=False)
    prev_fast = g[f"sma{fast}"].shift(1)
    prev_slow = g[f"sma{slow}"].shift(1)
    valid = prev_fast.notna() & prev_slow.notna()
    golden = valid & (prev_fast <= prev_slow) & (out[f"sma{fast}"] > out[f"sma{slow}"])
    death = valid & (prev_fast >= prev_slow) & (out[f"sma{fast}"] < out[f"sma{slow}"])
    events = out.loc[golden | death].copy()
    events["direction"] = np.where(golden.loc[events.index], "golden", "death")
    events["year"] = events["asof_date"].dt.year
    return events[
        ["ticker", "week", "asof_date", "year", "direction", "close", f"sma{fast}", f"sma{slow}"]
    ].reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Event-signal indexes (all strictly backward-looking)
# --------------------------------------------------------------------------- #
def build_news_index(news: pd.DataFrame) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Per ticker: sorted publication timestamps and FinBERT polarity scores."""
    frame = news.copy()
    frame["published"] = pd.to_datetime(frame["published"])
    frame["sentiment"] = pd.to_numeric(frame["sentiment"], errors="coerce")
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for ticker, group in frame.sort_values(["ticker", "published"]).groupby("ticker", sort=True):
        pubs = group["published"].to_numpy(dtype="datetime64[ns]")
        sents = group["sentiment"].to_numpy(dtype=float)
        out[str(ticker)] = (pubs, sents)
    return out


def news_window(
    index: dict[str, tuple[np.ndarray, np.ndarray]],
    ticker: str,
    asof: Any,
    days: int,
) -> dict[str, Any]:
    """Aggregate news with ``published <= asof`` and ``> asof - days``.

    Returns ``n=0`` for a ticker with no news in the window, and ``None`` for a
    ticker absent from the news universe entirely. Those are different facts and
    must not be collapsed into one missing value.
    """
    if ticker not in index:
        return {"in_universe": False, "n": 0, "n_scored": 0, "mean": None, "neg_share": None}
    pubs, sents = index[ticker]
    cutoff = np.datetime64(pd.Timestamp(asof).to_datetime64(), "ns")
    lower = cutoff - np.timedelta64(days, "D")
    right = int(np.searchsorted(pubs, cutoff, side="right"))
    left = int(np.searchsorted(pubs, lower, side="right"))
    window = sents[left:right]
    finite = window[np.isfinite(window)]
    return {
        "in_universe": True,
        "n": int(window.size),
        "n_scored": int(finite.size),
        "mean": float(finite.mean()) if finite.size else None,
        "neg_share": float((finite < 0).mean()) if finite.size else None,
    }


def build_panel_index(panel: pd.DataFrame) -> dict[str, tuple[np.ndarray, dict[str, np.ndarray]]]:
    """Per ticker: sorted ``as_of`` grid plus the event/sentiment column values."""
    frame = panel.copy()
    frame["as_of"] = pd.to_datetime(frame["as_of"])
    out: dict[str, tuple[np.ndarray, dict[str, np.ndarray]]] = {}
    for ticker, group in frame.sort_values(["ticker", "as_of"]).groupby("ticker", sort=True):
        dates = group["as_of"].to_numpy(dtype="datetime64[ns]")
        cols = {
            c: pd.to_numeric(group[c], errors="coerce").to_numpy(dtype=float)
            for c in PANEL_EVENT_COLUMNS
        }
        out[str(ticker)] = (dates, cols)
    return out


def panel_asof(
    index: dict[str, tuple[np.ndarray, dict[str, np.ndarray]]],
    ticker: str,
    asof: Any,
) -> dict[str, Any]:
    """Most recent filing row at or before ``asof`` + explicit staleness in days."""
    if ticker not in index:
        return {"available": False}
    dates, cols = index[ticker]
    cutoff = np.datetime64(pd.Timestamp(asof).to_datetime64(), "ns")
    pos = int(np.searchsorted(dates, cutoff, side="right")) - 1
    if pos < 0:
        return {"available": False}
    staleness = float((cutoff - dates[pos]) / np.timedelta64(1, "D"))
    sent = cols["sent_mean_30d"][pos]
    return {
        "available": True,
        "staleness_days": staleness,
        "sent_mean_30d": float(sent) if np.isfinite(sent) else None,
        "n_news_30d": float(cols["n_news_30d"][pos]),
        "filing_state_present": bool(
            np.isfinite(cols["material_weakness_flag"][pos])
            or np.isfinite(cols["going_concern_delta"][pos])
        ),
    }


# --------------------------------------------------------------------------- #
# Coverage measurement
# --------------------------------------------------------------------------- #
def measure(
    events: pd.DataFrame,
    news_index: dict[str, tuple[np.ndarray, np.ndarray]],
    panel_index: dict[str, tuple[np.ndarray, dict[str, np.ndarray]]],
    days: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for ev in events.itertuples(index=False):
        nw = news_window(news_index, str(ev.ticker), ev.asof_date, days)
        pa = panel_asof(panel_index, str(ev.ticker), ev.asof_date)
        rows.append(
            {
                "ticker": str(ev.ticker),
                "asof_date": str(pd.Timestamp(ev.asof_date).date()),
                "year": int(ev.year),
                "direction": str(ev.direction),
                "news_in_universe": bool(nw["in_universe"]),
                "news_n": int(nw["n"]),
                "news_mean": nw["mean"],
                "news_neg_share": nw["neg_share"],
                "panel_available": bool(pa["available"]),
                "filing_staleness_days": pa.get("staleness_days"),
                "panel_sent_mean_30d": pa.get("sent_mean_30d"),
                "panel_n_news_30d": pa.get("n_news_30d"),
                "filing_state_present": pa.get("filing_state_present", False),
            }
        )
    return rows


def summarise(rows: list[dict[str, Any]], days: int, meta: dict[str, Any]) -> dict[str, Any]:
    frame = pd.DataFrame(rows)
    total = len(frame)
    recomputed = frame["news_n"] > 0
    panel_sent = frame["panel_sent_mean_30d"].notna()
    both = recomputed & panel_sent
    staleness = pd.to_numeric(frame["filing_staleness_days"], errors="coerce").dropna()

    by_year = []
    for year, group in frame.groupby("year", sort=True):
        by_year.append(
            {
                "year": int(year),
                "n_crosses": len(group),
                "news_coverage": float((group["news_n"] > 0).mean()),
                "panel_sent_coverage": float(group["panel_sent_mean_30d"].notna().mean()),
                "filing_state_coverage": float(group["filing_state_present"].mean()),
            }
        )

    def band(lo: int, hi: int) -> dict[str, Any]:
        sub = frame[(frame["year"] >= lo) & (frame["year"] <= hi)]
        return {
            "years": f"{lo}-{hi}",
            "n_crosses": len(sub),
            "news_coverage": float((sub["news_n"] > 0).mean()) if len(sub) else None,
        }

    return {
        "meta": meta,
        "news_window_days": days,
        "n_crosses_total": total,
        "n_golden": int((frame["direction"] == "golden").sum()),
        "n_death": int((frame["direction"] == "death").sum()),
        "news_recomputed_coverage": float(recomputed.mean()) if total else None,
        "panel_column_coverage": float(panel_sent.mean()) if total else None,
        "both_coverage": float(both.mean()) if total else None,
        "filing_staleness_days_median": float(staleness.median()) if len(staleness) else None,
        "filing_staleness_days_p90": float(staleness.quantile(0.9)) if len(staleness) else None,
        "by_year": by_year,
        "bands": [band(2004, 2008), band(2009, 2019), band(2020, 2023), band(2024, 2024)],
        "note": (
            "Feasibility/coverage only. No returns, no labels, no verdict on whether "
            "the event layer adds edge. Prior zero-increment results targeted "
            "label_tail_risk on a quarterly filing grid and do not transfer."
        ),
    }


def render_markdown(payload: dict[str, Any]) -> str:
    s = payload
    m = s["meta"]
    lines = [
        "# Weekly SMA20/50 x financial-event signals: feasibility probe",
        "",
        "> Read-only coverage measurement. **Not** a backtest, **not** a performance",
        "> verdict. It decides whether a point-in-time event layer can be built at all.",
        "",
        "## Data universe (measured, not assumed)",
        "",
        f"- Daily prices: {m['prices_rows']:,} rows, {m['prices_tickers']} tickers, "
        f"{m['prices_min']} .. {m['prices_max']}; market symbols `^GSPC`/`^VIX` excluded.",
        f"- News: {m['news_rows']:,} rows, {m['news_tickers']} tickers, "
        f"{m['news_min']} .. {m['news_max']}.",
        f"- Panel: {m['panel_rows']:,} quarterly filing rows, {m['panel_tickers']} tickers.",
        f"- Panel tickers with news: {m['panel_news_intersection']}; "
        f"tradable tickers with no news: {m['tradable_without_news']}.",
        "",
        "## Weekly crosses",
        "",
        f"- SMA window: fast {m['fast']} weeks / slow {m['slow']} weeks, W-FRI bars.",
        "- PIT timestamp = the week's **actual last trading day** (`asof_date`),",
        "  never the calendar Friday label (that would leak non-trading-day news).",
        f"- Total crosses: **{s['n_crosses_total']:,}** "
        f"(golden {s['n_golden']:,} / death {s['n_death']:,}).",
        "",
        "## Event-signal coverage (the decisive numbers)",
        "",
        f"- News window: {s['news_window_days']} days ending at the cross date.",
        f"- Recomputed news coverage: **{s['news_recomputed_coverage']:.1%}** of crosses.",
        f"- Naive panel-column `sent_mean_30d` coverage: "
        f"**{s['panel_column_coverage']:.1%}** of crosses.",
        f"- Both available: **{s['both_coverage']:.1%}**.",
        f"- Filing-state staleness (cross date minus last filing): "
        f"median **{s['filing_staleness_days_median']:.0f} d**, "
        f"p90 **{s['filing_staleness_days_p90']:.0f} d**.",
        "",
        "> The panel column is anchored to the *filing* date (quarterly), so a cross",
        "> can inherit a sentiment aggregate up to ~90 days old while the recomputed",
        "> window is anchored to the cross itself. The gap is why a dedicated",
        "> alignment layer is required; reusing the panel column would silently",
        "> change the meaning of the signal.",
        "",
        "## Structural gaps",
        "",
        "| Years | n crosses | news coverage |",
        "|---|---:|---:|",
    ]
    for b in s["bands"]:
        cov = "n/a" if b["news_coverage"] is None else f"{b['news_coverage']:.1%}"
        lines.append(f"| {b['years']} | {b['n_crosses']:,} | {cov} |")
    lines += [
        "",
        "- News starts 2009-05-27 and ends 2024-01-09; prices run to 2024-12-30.",
        "  Early crosses have **no news by construction**, and 2024 crosses are",
        "  effectively un-covered. Averaging them into one number would repeat the",
        "  single-regime error that closed the tail-risk POC.",
        "",
        "## By year",
        "",
        "| Year | n crosses | news cov | panel sent cov | filing state cov |",
        "|---:|---:|---:|---:|---:|",
    ]
    for r in s["by_year"]:
        lines.append(
            f"| {r['year']} | {r['n_crosses']:,} | {r['news_coverage']:.1%} | "
            f"{r['panel_sent_coverage']:.1%} | {r['filing_state_coverage']:.1%} |"
        )
    lines += [
        "",
        "## What this does NOT say",
        "",
        "- It does **not** say the event layer has or lacks edge. That requires the",
        "  paired-increment gate on cross outcomes, not a coverage count.",
        "- It does **not** reuse any forward column (`fwd_ret_21d`, labels).",
        "- It does **not** rebuild SFT, retrain, change the 12-column prompt",
        "  contract, or open a new project.",
        "",
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Self-check (includes a look-ahead mutation)
# --------------------------------------------------------------------------- #
def self_check() -> None:
    # 1. Weekly aggregation keeps the real last trading day, not the Friday label.
    days = pd.to_datetime(["2020-01-06", "2020-01-07", "2020-01-08", "2020-01-09"])
    toy = pd.DataFrame(
        {
            "ticker": ["AAA"] * 4,
            "date": days,
            "open": [10.0] * 4,
            "high": [10.0] * 4,
            "low": [10.0] * 4,
            "close": [10.0, 11.0, 12.0, 13.0],
        }
    )
    bars = weekly_bars(toy)
    assert len(bars) == 1, "four sessions in one W-FRI week must collapse to one bar"
    assert pd.Timestamp(bars["asof_date"].iloc[0]).date() == date(2020, 1, 9), (
        "PIT timestamp must be the actual last session (Thu), not the Fri label"
    )
    assert float(bars["close"].iloc[0]) == 13.0, "weekly close is last session close"

    # 2. Cross detection: monotone up then down produces one golden and one death.
    # 800 business days ~ 160 weekly bars, enough for a 50-week SMA to exist on
    # both sides of the V. A 200-day series collapses to ~40 weeks and would
    # silently produce zero crosses, which is not a valid cross detector test.
    n = 800
    up = np.concatenate([np.linspace(100.0, 60.0, 400), np.linspace(60.0, 140.0, 400)])
    dates = pd.bdate_range("2015-01-02", periods=n)
    single = pd.DataFrame(
        {
            "ticker": ["BBB"] * n,
            "date": dates,
            "open": up,
            "high": up,
            "low": up,
            "close": up,
        }
    )
    ev = cross_events(weekly_bars(single))
    assert len(ev) >= 1, "a V-shaped weekly series must produce at least one cross"
    assert set(ev["direction"]).issubset({"golden", "death"}), "direction values"
    assert (ev["asof_date"].dt.year >= 2015).all(), "cross dates stay in range"

    # 3. PIT news window: a future article must never be counted.
    pubs = pd.to_datetime(["2020-06-01", "2020-06-10", "2020-06-20"])
    idx = build_news_index(
        pd.DataFrame(
            {
                "ticker": ["CCC"] * 3,
                "published": pubs,
                "sentiment": [0.5, -0.8, 0.9],
            }
        )
    )
    at = pd.Timestamp("2020-06-15")
    got = news_window(idx, "CCC", at, 30)
    assert got["n"] == 2, "only articles published <= asof and inside the window"
    assert abs(got["mean"] - (-0.15)) < 1e-9, "future article leaked into the mean"
    assert news_window(idx, "MISSING", at, 30)["in_universe"] is False, (
        "absent ticker must be distinguishable from a silent zero"
    )

    # Mutation: shifting the cutoff forward must change the answer. If it does
    # not, the boundary assertion above is vacuous.
    leaked = news_window(idx, "CCC", at + pd.Timedelta(days=10), 30)
    assert leaked["n"] != got["n"] or leaked["mean"] != got["mean"], (
        "look-ahead mutation must be detectable"
    )

    # 4. Panel as-of join never reaches forward.
    pidx = build_panel_index(
        pd.DataFrame(
            {
                "ticker": ["DDD", "DDD"],
                "as_of": pd.to_datetime(["2020-01-01", "2020-04-01"]),
                **{c: [1.0, 2.0] for c in PANEL_EVENT_COLUMNS},
            }
        )
    )
    early = panel_asof(pidx, "DDD", pd.Timestamp("2019-12-01"))
    assert early["available"] is False, "no filing before the date"
    late = panel_asof(pidx, "DDD", pd.Timestamp("2020-03-15"))
    assert late["available"] and late["sent_mean_30d"] == 1.0, (
        "must pick the Jan filing, not the future Apr filing"
    )
    assert 70 <= late["staleness_days"] <= 80, "staleness is explicit"

    print("SELF_CHECK OK (4 assertion groups, incl. look-ahead mutation)")


# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prices", type=Path, default=DEFAULT_PRICES)
    p.add_argument("--news", type=Path, default=DEFAULT_NEWS)
    p.add_argument("--panel", type=Path, default=DEFAULT_PANEL)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    p.add_argument("--news-window", type=int, default=30)
    p.add_argument("--fast", type=int, default=20)
    p.add_argument("--slow", type=int, default=50)
    p.add_argument("--self-check", action="store_true", help="Run mutation assertions and exit.")
    a = p.parse_args(argv)
    if a.self_check:
        self_check()
        return 0
    if a.news_window <= 0 or a.fast <= 0 or a.slow <= a.fast:
        p.error("require --news-window > 0 and 0 < --fast < --slow")

    prices = pd.read_parquet(a.prices)
    news = pd.read_parquet(a.news)
    panel = pd.read_parquet(a.panel, columns=["ticker", "as_of", *PANEL_EVENT_COLUMNS])

    bars = weekly_bars(prices)
    events = cross_events(bars, a.fast, a.slow)
    news_index = build_news_index(news)
    panel_index = build_panel_index(panel)
    rows = measure(events, news_index, panel_index, a.news_window)

    news_pub = pd.to_datetime(news["published"])
    price_dates = pd.to_datetime(prices["date"])
    tradable = set(prices["ticker"].unique()) - MARKET_SYMBOLS
    meta = {
        "prices_rows": len(prices),
        "prices_tickers": int(prices["ticker"].nunique()),
        "prices_min": str(price_dates.min().date()),
        "prices_max": str(price_dates.max().date()),
        "news_rows": len(news),
        "news_tickers": int(news["ticker"].nunique()),
        "news_min": str(news_pub.min().date()),
        "news_max": str(news_pub.max().date()),
        "panel_rows": len(panel),
        "panel_tickers": int(panel["ticker"].nunique()),
        "panel_news_intersection": len(set(panel["ticker"]) & set(news["ticker"])),
        "tradable_without_news": len(tradable - set(news["ticker"])),
        "fast": a.fast,
        "slow": a.slow,
    }
    payload = summarise(rows, a.news_window, meta)

    a.out_dir.mkdir(parents=True, exist_ok=True)
    (a.out_dir / "cross_event_coverage.json").write_bytes(
        (json.dumps(payload, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    )
    (a.out_dir / "report.md").write_bytes(render_markdown(payload).encode("utf-8"))
    pd.DataFrame(rows).to_csv(a.out_dir / "cross_events.csv", index=False)

    print(f"weekly crosses: {payload['n_crosses_total']:,} "
          f"(golden {payload['n_golden']:,} / death {payload['n_death']:,})")
    print(f"news recomputed coverage: {payload['news_recomputed_coverage']:.1%}")
    print(f"panel-column coverage:    {payload['panel_column_coverage']:.1%}")
    print(f"filing staleness median:  {payload['filing_staleness_days_median']:.0f} d")
    for b in payload["bands"]:
        cov = "n/a" if b["news_coverage"] is None else f"{b['news_coverage']:.1%}"
        print(f"  {b['years']:>9}: n={b['n_crosses']:>5,}  news_cov={cov}")
    print(f"wrote {a.out_dir / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
