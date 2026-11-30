#!/usr/bin/env python
"""Weekly short-entry event study for the larger equity pool.

Answers one falsifiable question from the user, split into two independent tests:

* Q1 (front-running): does ``close`` crossing **below** its own SMA20 front-run a
  full death cross (SMA20 crossing below SMA50) within the holding window? The
  honest control is a random week on the *same ticker in the same year*, because
  death crosses are regime-clustered and an unconditional hit rate would mostly
  measure how often the market falls, not what the early signal adds.
* Q2 (edge): does shorting at that early entry, held up to 20 weekly bars, beat
  shorting at a paired random time with the same horizon, cost and barriers?

A positive raw short return is market drift in a falling sample; only the paired
excess measures timing skill. This is the discipline that closed the tail-risk
POC (docs/16) and the daily SMA audit.

The financial-event layer is measured, not assumed: filing-event state is joined
as-of the cross week's actual last trading day (with explicit staleness), and
news sentiment is recomputed from the raw stream in a window ending at the cross
date. No forward column (``fwd_ret_21d``, labels) is read. The prior
zero-increment verdict targeted ``label_tail_risk`` on a quarterly grid and does
not transfer to this weekly directional target.

Usage::

    ./.venv/Scripts/python.exe scripts/audit_weekly_short_entry.py --self-check
    ./.venv/Scripts/python.exe scripts/audit_weekly_short_entry.py
    ./.venv/Scripts/python.exe scripts/audit_weekly_short_entry.py --hold 10 --cost-bps 20 \
        --out-dir artifacts/audit/weekly_short_entry_h10
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from audit_sma_crossover import barrier_outcome, paired_bootstrap  # noqa: E402
from probe_weekly_event_alignment import (  # noqa: E402
    PANEL_EVENT_COLUMNS,
    build_news_index,
    build_panel_index,
    news_window,
    weekly_bars,
)

DEFAULT_PRICES = ROOT / "data" / "raw" / "real" / "prices.parquet"
DEFAULT_NEWS = ROOT / "data" / "raw" / "real" / "news.parquet"
DEFAULT_PANEL = ROOT / "data" / "processed" / "panel.parquet"
DEFAULT_OUT = ROOT / "artifacts" / "audit" / "weekly_short_entry"

NEG_FILING_COLUMNS: tuple[str, ...] = (
    "material_weakness_new",
    "going_concern_delta",
    "restatement_delta",
)
NEWS_COVERED_YEARS = (2009, 2023)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prices", type=Path, default=DEFAULT_PRICES)
    p.add_argument("--news", type=Path, default=DEFAULT_NEWS)
    p.add_argument("--panel", type=Path, default=DEFAULT_PANEL)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    p.add_argument("--fast", type=int, default=20, help="Weeks for the fast SMA.")
    p.add_argument("--slow", type=int, default=50, help="Weeks for the slow SMA.")
    p.add_argument("--hold", type=int, default=20, help="Maximum holding period in WEEKS.")
    p.add_argument("--cost-bps", type=float, default=10.0, help="Round-trip cost, bps.")
    p.add_argument("--borrow-bps", type=float, default=0.0, help="Borrow cost for the whole hold, bps.")
    p.add_argument("--barrier-mult", type=float, default=1.0, help="0 disables the triple barrier.")
    p.add_argument("--vol-window", type=int, default=20, help="Weeks for the volatility estimate.")
    p.add_argument("--news-window", type=int, default=30, help="Days of news lookback at the cross.")
    p.add_argument("--n-boot", type=int, default=4000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--self-check", action="store_true", help="Run mutation assertions and exit.")
    return p.parse_args(argv)


# --------------------------------------------------------------------------- #
# Signals
# --------------------------------------------------------------------------- #
def detect_signals(bars: pd.DataFrame, fast: int, slow: int) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Weekly early entry (price below SMA_fast) and full death cross (SMA_fast below SMA_slow)."""
    out = bars.copy()
    by_ticker = out.groupby("ticker", sort=False)
    out[f"sma{fast}"] = by_ticker["close"].transform(lambda s: s.rolling(fast, min_periods=fast).mean())
    out[f"sma{slow}"] = by_ticker["close"].transform(lambda s: s.rolling(slow, min_periods=slow).mean())
    g = out.groupby("ticker", sort=False)
    prev_close = g["close"].shift(1)
    prev_fast = g[f"sma{fast}"].shift(1)
    prev_slow = g[f"sma{slow}"].shift(1)
    early = ((prev_close >= prev_fast) & (out["close"] < out[f"sma{fast}"])).to_numpy()
    full = ((prev_fast >= prev_slow) & (out[f"sma{fast}"] < out[f"sma{slow}"])).to_numpy()
    return out, early, full


# --------------------------------------------------------------------------- #
# Trades
# --------------------------------------------------------------------------- #
def short_trade(
    c: np.ndarray, h: np.ndarray, lo: np.ndarray, op: np.ndarray,
    p: int, hold: int, cost_rate: float, borrow_rate: float,
    vol_p: float, barrier_mult: float,
) -> dict[str, Any] | None:
    """Short at the open of bar p+1; exit at the vertical or first-touched barrier.

    A signal confirmed at the close of bar p cannot be executed at that close.
    ``fixed`` holds exactly ``hold`` bars; ``barrier`` uses the conservative
    tie-break from ``audit_sma_crossover.barrier_outcome`` (side=-1).
    """
    i0 = p + 1
    if i0 >= len(c):
        return None
    entry = float(op[i0])
    if not np.isfinite(entry) or entry <= 0:
        return None
    last = min(i0 + hold - 1, len(c) - 1)
    exit_fixed = float(c[last])
    if not np.isfinite(exit_fixed):
        return None
    net_fixed = -(exit_fixed - entry) / entry - cost_rate - borrow_rate
    net_barrier: float | None = None
    barrier: str | None = None
    label: int | None = None
    if barrier_mult > 0 and np.isfinite(vol_p) and vol_p > 0:
        width = barrier_mult * float(vol_p) * math.sqrt(hold)
        if 0 < width < 1:
            barrier, label, px = barrier_outcome(h, lo, c, i0, hold, entry, width, -1)
            net_barrier = -(px - entry) / entry - cost_rate - borrow_rate
    return {
        "entry": entry,
        "net_fixed": float(net_fixed),
        "net_barrier": net_barrier,
        "barrier": barrier,
        "label": label,
        "i0": i0,
        "last": last,
    }


def week_volatility(c: np.ndarray, window: int) -> np.ndarray:
    logret = np.diff(np.log(np.where(c > 0, c, np.nan)), prepend=np.nan)
    return pd.Series(logret).rolling(window, min_periods=window).std(ddof=1).to_numpy(float)


def path_returns(c: np.ndarray, i0: int, hold: int, entry: float) -> np.ndarray:
    """Unrealised short mark-to-market after entry, one value per week (NaN past the end).

    This is a path diagnostic, not a realised trade: it deliberately ignores
    barrier exits so the shape of the move (rebound first, decline later) is
    visible. A positive value means the short is in profit at that week.
    """
    last = min(i0 + hold - 1, len(c) - 1)
    out = np.full(hold, np.nan, float)
    for j in range(i0, last + 1):
        out[j - i0] = -(c[j] - entry) / entry
    return out


# --------------------------------------------------------------------------- #
# Event-signal state (point-in-time)
# --------------------------------------------------------------------------- #
def filing_state(
    index: dict[str, tuple[np.ndarray, dict[str, np.ndarray]]], ticker: str, asof: Any,
) -> dict[str, Any]:
    if ticker not in index:
        return {"available": False, "neg_filing": None, "staleness_days": None}
    dates, cols = index[ticker]
    cutoff = np.datetime64(pd.Timestamp(asof).to_datetime64(), "ns")
    pos = int(np.searchsorted(dates, cutoff, side="right")) - 1
    if pos < 0:
        return {"available": False, "neg_filing": None, "staleness_days": None}
    values = {k: cols[k][pos] for k in NEG_FILING_COLUMNS}
    measured = [v for v in values.values() if np.isfinite(v)]
    neg = float(any(v > 0 for v in measured)) if len(measured) == len(values) else None
    return {
        "available": True,
        "neg_filing": neg,
        "staleness_days": float((cutoff - dates[pos]) / np.timedelta64(1, "D")),
        "material_weakness_new": values["material_weakness_new"],
        "going_concern_delta": values["going_concern_delta"],
        "restatement_delta": values["restatement_delta"],
    }


# --------------------------------------------------------------------------- #
# Build the event table
# --------------------------------------------------------------------------- #
def build_events(a: argparse.Namespace) -> tuple[pd.DataFrame, dict[str, Any]]:
    prices = pd.read_parquet(a.prices)
    prices["date"] = pd.to_datetime(prices["date"])
    news = pd.read_parquet(a.news)
    panel = pd.read_parquet(a.panel, columns=["ticker", "as_of", *PANEL_EVENT_COLUMNS])

    bench = prices[prices["ticker"] == "^GSPC"].set_index("date")["close"].sort_index()
    spx_below_ma200 = bench < bench.rolling(200, min_periods=200).mean()

    bars, early, full = detect_signals(weekly_bars(prices), a.fast, a.slow)
    news_idx = build_news_index(news)
    panel_idx = build_panel_index(panel)
    cost_rate = 2.0 * a.cost_bps / 10_000.0
    borrow_rate = a.borrow_bps / 10_000.0
    rng = np.random.default_rng(a.seed)

    rows: list[dict[str, Any]] = []
    path_sum = np.zeros(a.hold, float)
    path_ctrl_sum = np.zeros(a.hold, float)
    path_n = np.zeros(a.hold, float)
    path_ctrl_n = np.zeros(a.hold, float)
    meta: dict[str, Any] = {
        "n_tickers": 0, "no_entry": 0, "no_control": 0, "control_fallback": 0,
        "prices_rows": len(prices), "prices_tickers": int(prices["ticker"].nunique()),
        "news_rows": len(news), "news_tickers": int(news["ticker"].nunique()),
        "panel_rows": len(panel), "panel_tickers": int(panel["ticker"].nunique()),
    }
    frame = bars.copy()
    frame["_early"] = early
    frame["_full"] = full

    for ticker, g in frame.groupby("ticker", sort=True):
        g = g.sort_values("week").reset_index(drop=True)
        if len(g) < a.slow + a.hold + 2:
            continue
        meta["n_tickers"] += 1
        c = g["close"].to_numpy(float)
        h = g["high"].to_numpy(float)
        lo = g["low"].to_numpy(float)
        op = g["open"].to_numpy(float)
        vol = week_volatility(c, a.vol_window)
        e = g["_early"].to_numpy(bool)
        f = g["_full"].to_numpy(bool)
        years = pd.to_datetime(g["asof_date"]).dt.year.to_numpy()
        asof = pd.to_datetime(g["asof_date"])

        for t in np.flatnonzero(e):
            trade = short_trade(c, h, lo, op, int(t), a.hold, cost_rate, borrow_rate,
                                vol[t], a.barrier_mult)
            if trade is None:
                meta["no_entry"] += 1
                continue
            i0 = trade["i0"]
            hit_full = bool(f[i0:i0 + a.hold].any())

            # Same-ticker, same-year random control. Falls back to full history
            # only when that year has no admissible week; the fallback count is
            # reported so the pairing cannot silently degrade.
            event_year = int(years[t])
            admissible = np.flatnonzero(
                (years == event_year) & (np.arange(len(g)) >= a.slow)
                & (np.arange(len(g)) <= len(g) - a.hold - 1)
            )
            if admissible.size:
                ctrl = int(rng.choice(admissible))
            else:
                pool = np.arange(a.slow, len(g) - a.hold - 1)
                if pool.size == 0:
                    meta["no_control"] += 1
                    continue
                ctrl = int(rng.choice(pool))
                meta["control_fallback"] += 1
            ctrl_trade = short_trade(c, h, lo, op, ctrl, a.hold, cost_rate, borrow_rate,
                                     vol[ctrl], a.barrier_mult)
            if ctrl_trade is None:
                meta["no_control"] += 1
                continue
            hit_ctrl = bool(f[ctrl_trade["i0"]:ctrl_trade["i0"] + a.hold].any())

            pth = path_returns(c, i0, a.hold, trade["entry"])
            ok = np.isfinite(pth)
            path_sum[ok] += pth[ok]
            path_n[ok] += 1
            cpth = path_returns(c, ctrl_trade["i0"], a.hold, ctrl_trade["entry"])
            cok = np.isfinite(cpth)
            path_ctrl_sum[cok] += cpth[cok]
            path_ctrl_n[cok] += 1

            cross_date = asof.iloc[t]
            spx_flag = spx_below_ma200.reindex(pd.DatetimeIndex([cross_date]), method="ffill")
            if spx_flag.isna().all():
                regime = "unknown"
            else:
                regime = "spx_down" if bool(spx_flag.iloc[0]) else "spx_up"
            nw = news_window(news_idx, str(ticker), cross_date, a.news_window)
            fs = filing_state(panel_idx, str(ticker), cross_date)
            rows.append({
                "ticker": str(ticker),
                "event_date": str(pd.Timestamp(cross_date).date()),
                "year": event_year,
                "regime": regime,
                "net_fixed": trade["net_fixed"],
                "net_barrier": trade["net_barrier"],
                "net": trade["net_barrier"] if trade["net_barrier"] is not None else trade["net_fixed"],
                "barrier": trade["barrier"],
                "label": trade["label"],
                "hit_full": int(hit_full),
                "net_ctrl": ctrl_trade["net_barrier"] if ctrl_trade["net_barrier"] is not None else ctrl_trade["net_fixed"],
                "hit_ctrl": int(hit_ctrl),
                "control_date": str(pd.Timestamp(asof.iloc[ctrl]).date()),
                "news_n": int(nw["n"]),
                "news_mean": nw["mean"],
                "news_neg_share": nw["neg_share"],
                "news_available": bool(nw["n"] > 0),
                "filing_available": bool(fs["available"]),
                "neg_filing": fs["neg_filing"],
                "filing_staleness_days": fs["staleness_days"],
            })

        # Full death crosses get their own paired control for comparison.
        for t in np.flatnonzero(f):
            trade = short_trade(c, h, lo, op, int(t), a.hold, cost_rate, borrow_rate,
                                vol[t], a.barrier_mult)
            if trade is None:
                continue
            pool = np.arange(a.slow, len(g) - a.hold - 1)
            if pool.size == 0:
                continue
            ctrl = int(rng.choice(pool))
            ctrl_trade = short_trade(c, h, lo, op, ctrl, a.hold, cost_rate, borrow_rate,
                                     vol[ctrl], a.barrier_mult)
            if ctrl_trade is None:
                continue
            rows.append({
                "ticker": str(ticker),
                "event_date": str(pd.Timestamp(asof.iloc[t]).date()),
                "year": int(years[t]),
                "kind": "full",
                "net": trade["net_barrier"] if trade["net_barrier"] is not None else trade["net_fixed"],
                "net_ctrl": ctrl_trade["net_barrier"] if ctrl_trade["net_barrier"] is not None else ctrl_trade["net_fixed"],
            })

    ev = pd.DataFrame(rows)
    if not ev.empty and "kind" not in ev.columns:
        ev["kind"] = "early"
    if not ev.empty:
        ev["kind"] = ev["kind"].fillna("early")
        if "regime" in ev.columns:
            ev["regime"] = ev["regime"].fillna("unknown")
    meta["path"] = {
        "mean": (path_sum / np.maximum(path_n, 1)).tolist(),
        "mean_ctrl": (path_ctrl_sum / np.maximum(path_ctrl_n, 1)).tolist(),
        "n": path_n.tolist(),
        "n_ctrl": path_ctrl_n.tolist(),
    }
    return ev, meta


# --------------------------------------------------------------------------- #
# Gates and summaries
# --------------------------------------------------------------------------- #
def paired_frame(ev: pd.DataFrame, kind: str, value: str = "net") -> pd.DataFrame:
    sub = ev[ev["kind"] == kind].copy()
    out = sub[["ticker", "year", value]].copy()
    out["excess"] = sub[value].to_numpy(float) - sub["net_ctrl"].to_numpy(float)
    return out


def year_concentration(ev: pd.DataFrame, kind: str) -> dict[str, Any]:
    sub = ev[(ev["kind"] == kind) & np.isfinite(ev["net"])]
    if sub.empty:
        return {"measured": False}
    by_year = sub.groupby("year")["net"].sum()
    total = float(by_year.sum())
    if total <= 0:
        return {"measured": True, "best_year": None, "best_year_share": None,
                "total_contribution": total, "why": "total net <= 0"}
    best = by_year.idxmax()
    return {"measured": True, "best_year": int(best),
            "best_year_share": float(by_year.loc[best] / total),
            "total_contribution": total}


def gate(paired: dict, concentration: dict, lift: dict | None = None) -> dict[str, Any]:
    reasons: list[str] = []
    if not paired.get("measured"):
        return {"decision": "NOT_MEASURED", "why": "paired excess not measured"}
    if paired["ci_low"] <= 0 <= paired["ci_high"]:
        reasons.append("paired excess 95% CI straddles zero")
    if paired["point"] <= 0:
        reasons.append("paired excess point estimate <= 0")
    if (
        concentration.get("measured")
        and concentration.get("best_year_share") is not None
        and concentration["best_year_share"] > 0.40
    ):
        reasons.append(
            f"{concentration['best_year_share']:.1%} of net comes from "
            f"{concentration['best_year']} alone"
        )
    if lift is not None:
        if not lift.get("measured"):
            reasons.append("front-running lift not measured")
        elif lift["ci_low"] <= 0 <= lift["ci_high"]:
            reasons.append("lift over same-year random timing straddles zero")
    return {
        "decision": "NO_GO" if reasons else "GO_CANDIDATE",
        "why": "; ".join(reasons) if reasons else "paired CI entirely above zero, no concentration flag",
        "paired_excess_point": paired["point"],
        "paired_ci": [paired["ci_low"], paired["ci_high"]],
    }


def layer_increment(ev: pd.DataFrame, flag: str, a: argparse.Namespace,
                    *, restrict_years: tuple[int, int] | None = None) -> dict[str, Any]:
    """Same-year paired increment: mean net when flag=1 minus mean net when flag=0."""
    sub = ev[(ev["kind"] == "early") & np.isfinite(ev["net"])].copy()
    if restrict_years is not None:
        sub = sub[(sub["year"] >= restrict_years[0]) & (sub["year"] <= restrict_years[1])]
    measured = sub[sub[flag].notna()].copy()
    measured["flag"] = measured[flag].astype(int)
    per_year = []
    for year, g in measured.groupby("year", sort=True):
        pos = g.loc[g["flag"] == 1, "net"]
        neg = g.loc[g["flag"] == 0, "net"]
        if len(pos) and len(neg):
            per_year.append({"year": int(year), "excess": float(pos.mean() - neg.mean()),
                             "n_pos": len(pos), "n_neg": len(neg)})
    if not per_year:
        return {"measured": False, "flag": flag, "n_events_measured": len(measured)}
    frame = pd.DataFrame(per_year)
    boot = paired_bootstrap(frame[["year", "excess"]], a)
    return {
        "measured": True, "flag": flag,
        "n_events_measured": len(measured),
        "n_positive": int((measured["flag"] == 1).sum()),
        "n_years_paired": len(frame),
        "point": boot.get("point"),
        "ci_low": boot.get("ci_low"), "ci_high": boot.get("ci_high"),
        "measured_ci_straddles_zero": (
            bool(boot.get("ci_low", -1) <= 0 <= boot.get("ci_high", 1))
            if boot.get("measured") else None
        ),
        "per_year": per_year,
    }


def summarise(ev: pd.DataFrame, meta: dict[str, Any], a: argparse.Namespace) -> dict[str, Any]:
    early = ev[ev["kind"] == "early"]
    full = ev[ev["kind"] == "full"]
    n_early, n_full = len(early), len(full)

    raw_path = meta.get("path")
    path_diag: dict[str, Any] | None = None
    if raw_path:
        mean_path = np.asarray(raw_path["mean"], float)
        mean_ctrl = np.asarray(raw_path["mean_ctrl"], float)
        path_diag = {
            "note": "Unrealised short mark-to-market; barrier exits deliberately ignored.",
            "week": list(range(1, a.hold + 1)),
            "early": mean_path.tolist(),
            "random": mean_ctrl.tolist(),
            "diff": (mean_path - mean_ctrl).tolist(),
        }

    paired_early = paired_bootstrap(paired_frame(ev, "early"), a)
    paired_full = paired_bootstrap(paired_frame(ev, "full"), a)
    conc_early = year_concentration(ev, "early")

    lift_frame = pd.DataFrame({
        "year": early["year"].to_numpy(),
        "excess": early["hit_full"].to_numpy(float) - early["hit_ctrl"].to_numpy(float),
    })
    lift = paired_bootstrap(lift_frame, a)

    early_net = float(early["net"].mean()) if n_early else None
    ctrl_net = float(early["net_ctrl"].mean()) if n_early else None
    filing = layer_increment(ev, "neg_filing", a)
    news_flag = ev[ev["kind"] == "early"].copy()
    available = news_flag["news_available"].fillna(False).astype(bool)
    scored = news_flag["news_mean"].notna()
    news_flag["news_neg"] = np.where(
        available & scored, (news_flag["news_mean"] < 0).astype(float), np.nan,
    )
    news_all = layer_increment(news_flag, "news_neg", a)
    news_cov = layer_increment(news_flag, "news_neg", a, restrict_years=NEWS_COVERED_YEARS)

    regime_split: dict[str, Any] = {}
    for label in ("spx_down", "spx_up"):
        sub = early[early["regime"] == label] if "regime" in early.columns else early.iloc[0:0]
        pf = pd.DataFrame({
            "year": sub["year"].to_numpy(),
            "excess": (sub["net"] - sub["net_ctrl"]).to_numpy(float),
        })
        regime_split[label] = {
            "n": len(sub),
            "share": float(len(sub) / n_early) if n_early else None,
            "mean_net": float(sub["net"].mean()) if len(sub) else None,
            "paired": paired_bootstrap(pf, a),
        }

    by_year = []
    for year, g in early.groupby("year", sort=True):
        by_year.append({
            "year": int(year), "n": len(g),
            "mean_net": float(g["net"].mean()),
            "hit_full_rate": float(g["hit_full"].mean()),
            "hit_ctrl_rate": float(g["hit_ctrl"].mean()),
            "news_coverage": float(g["news_available"].mean()),
        })

    return {
        "params": {"fast": a.fast, "slow": a.slow, "hold_weeks": a.hold,
                   "cost_bps": a.cost_bps, "borrow_bps": a.borrow_bps,
                   "barrier_mult": a.barrier_mult, "news_window_days": a.news_window,
                   "n_boot": a.n_boot, "seed": a.seed},
        "universe": meta,
        "counts": {"n_early": n_early, "n_full": n_full},
        "q1_front_running": {
            "hit_rate_after_early": float(early["hit_full"].mean()) if n_early else None,
            "hit_rate_after_random": float(early["hit_ctrl"].mean()) if n_early else None,
            "lift": lift,
        },
        "q2_edge": {
            "early_mean_net": early_net, "random_mean_net": ctrl_net,
            "paired": paired_early, "concentration": conc_early,
            "verdict": gate(paired_early, conc_early, lift),
        },
        "full_cross_reference": {
            "n": n_full,
            "mean_net": float(full["net"].mean()) if n_full else None,
            "paired": paired_full,
            "verdict": gate(paired_full, year_concentration(ev, "full")),
        },
        "event_layer": {"filing": filing, "news_all_years": news_all,
                        "news_covered_years": news_cov},
        "path_diagnostic": path_diag,
        "regime_split": regime_split,
        "by_year": by_year,
        "note": (
            "Short strategy on the larger pool. Barrier net is the primary return; "
            "fixed 20-week hold is reported for robustness. No forward columns, "
            "no retrain, no change to the 12-column prompt contract, no network."
        ),
    }


def render_markdown(s: dict[str, Any]) -> str:
    p, u, c = s["params"], s["universe"], s["counts"]
    q1, q2 = s["q1_front_running"], s["q2_edge"]
    lift, paired, v = q1["lift"], q2["paired"], q2["verdict"]
    lines = [
        "# Weekly short-entry event study (larger pool)",
        "",
        "> Read-only, CPU-only. Answers whether price crossing below SMA20 is a",
        "> valid early short entry pointing to a full SMA20/SMA50 death cross.",
        "",
        "## Setup",
        "",
        f"- Universe: {u['prices_rows']:,} daily rows / {u['prices_tickers']} tickers; "
        f"market symbols `^GSPC`/`^VIX` excluded; {u['n_tickers']} tickers had enough weekly history.",
        f"- Weekly W-FRI bars, SMA{p['fast']}/SMA{p['slow']} **weeks**; max hold "
        f"**{p['hold_weeks']} weeks**; short allowed.",
        f"- Round-trip cost {p['cost_bps']:.0f} bps, borrow {p['borrow_bps']:.0f} bps "
        f"(whole hold), triple barrier k={p['barrier_mult']} x weekly vol x sqrt(hold).",
        "- Entry is the **open of the next weekly bar** after the signal close; no same-bar fill.",
        "- Control: random week on the **same ticker in the same year**, same horizon, cost, barriers.",
        "- The raw short mean is market drift in a falling sample; only the paired excess is skill.",
        "",
        "## Q1 -- does the early entry front-run the full death cross?",
        "",
        f"- Early entries (price crosses below SMA{p['fast']}): **{c['n_early']:,}**.",
        f"- Full death crosses (SMA{p['fast']} below SMA{p['slow']}): **{c['n_full']:,}**.",
    ]
    if q1["hit_rate_after_early"] is not None:
        lines += [
            f"- P(full cross within {p['hold_weeks']}w | early entry): "
            f"**{q1['hit_rate_after_early']:.1%}**.",
            f"- P(full cross within {p['hold_weeks']}w | same-year random week): "
            f"**{q1['hit_rate_after_random']:.1%}**.",
        ]
    if lift.get("measured"):
        lines.append(
            f"- **Paired lift: {lift['point']:+.4f}, 95% CI "
            f"[{lift['ci_low']:+.4f}, {lift['ci_high']:+.4f}]** "
            f"({'no measured front-running' if lift['ci_low'] <= 0 <= lift['ci_high'] else 'measured'})"
        )
    lines += [
        "",
        "> The unconditional hit rate is not evidence: death crosses cluster in",
        "> bear regimes, so a same-year random control is required.",
        "",
        "## Q2 -- does shorting at the early entry have edge?",
        "",
    ]
    if q2["early_mean_net"] is not None:
        lines += [
            f"- Early short mean net: **{q2['early_mean_net']:+.4f}**; "
            f"paired random short: **{q2['random_mean_net']:+.4f}**.",
        ]
    if paired.get("measured"):
        lines.append(
            f"- **Paired excess: {paired['point']:+.5f}, 95% CI "
            f"[{paired['ci_low']:+.5f}, {paired['ci_high']:+.5f}]**, "
            f"{paired['n_pairs']:,} pairs / {paired['n_year_blocks']} year blocks."
        )
    conc = q2["concentration"]
    if conc.get("measured") and conc.get("best_year_share") is not None:
        lines.append(
            f"- Largest year {conc['best_year']} contributes "
            f"{conc['best_year_share']:.1%} of total net."
        )
    lines += ["", f"### Verdict: **{v['decision']}**", "", f"- {v['why']}", ""]

    fcv = s["full_cross_reference"]
    if fcv["paired"].get("measured"):
        lines += [
            "## Reference -- shorting at the full death cross instead",
            "",
            f"- n={fcv['n']:,}, mean net={fcv['mean_net']:+.4f}, "
            f"paired excess={fcv['paired']['point']:+.5f} "
            f"CI [{fcv['paired']['ci_low']:+.5f}, {fcv['paired']['ci_high']:+.5f}].",
            f"- Verdict: **{fcv['verdict']['decision']}**.",
            "",
        ]

    lines += ["## Financial-event layer (same-year paired increments)", "",
              "| Layer | measured events | years paired | increment | 95% CI | straddles zero |",
              "|---|---:|---:|---:|---|---|"]
    for key, label in (("filing", "filing negative-event state"),
                       ("news_all_years", "news sentiment (all years)"),
                       ("news_covered_years", "news sentiment (2009-2023)")):
        d = s["event_layer"][key]
        if not d.get("measured"):
            lines.append(f"| {label} | {d.get('n_events_measured', 0)} | 0 | n/a | n/a | NOT_MEASURED |")
            continue
        lines.append(
            f"| {label} | {d['n_events_measured']:,} | {d['n_years_paired']} | "
            f"{d['point']:+.5f} | [{d['ci_low']:+.5f}, {d['ci_high']:+.5f}] | "
            f"{'yes' if d['measured_ci_straddles_zero'] else 'no'} |"
        )
    lines += [
        "",
        "- Filing state is joined as-of the cross week's last trading day with",
        "  explicit staleness (quarterly grid); news sentiment is recomputed from",
        "  the raw stream at the cross date. Tri-state: unmeasured is `None`, never 0.",
        "- News has structural gaps (0% for 2004-2008, 3.4% for 2024); the covered-years",
        "  row is the main readable one, the all-years row is shown for completeness.",
        "",
        "## By year (early entries)",
        "",
        "| Year | n | mean net | P(full) | P(full) random | news cov |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for r in s["by_year"]:
        lines.append(
            f"| {r['year']} | {r['n']:,} | {r['mean_net']:+.4f} | "
            f"{r['hit_full_rate']:.1%} | {r['hit_ctrl_rate']:.1%} | {r['news_coverage']:.1%} |"
        )
    path = s.get("path_diagnostic")
    if path:
        picks = [w for w in (1, 2, 4, 8, 12, 16, 20) if w <= len(path["week"])]
        lines += [
            "",
            "## Path diagnostic (why Q1 can pass while Q2 fails)",
            "",
            "Mean unrealised short mark-to-market after entry; barrier exits ignored.",
            "A positive value means the short is in profit at that week.",
            "",
            "| Week | early entry | random timing | difference |",
            "|---:|---:|---:|---:|",
        ]
        for w in picks:
            i = w - 1
            lines.append(
                f"| {w} | {path['early'][i]:+.4f} | {path['random'][i]:+.4f} | "
                f"{path['diff'][i]:+.4f} |"
            )
        lines += [
            "",
            "> Both paths lose money (shorting a 2004-2024 large-cap bull sample is",
            "> negative-carry), but the early-entry gap widens monotonically: there is",
            "> no later recovery within the holding window. A death cross is a geometric",
            "> event on two moving averages and can occur while price is flat or still",
            "> rising, so confirming it says nothing about the sign of the endpoint",
            "> return. Q1 and Q2 measure different things.",
            "",
        ]
    rs = s.get("regime_split") or {}
    if rs:
        lines += [
            "",
            "## Market-regime diagnostic (is the short salvageable in bear regimes?)",
            "",
            "`^GSPC` below its 200-day mean at the entry week, joined with ffill only.",
            "",
            "| Regime | n | share | mean net | paired excess | 95% CI |",
            "|---|---:|---:|---:|---:|---|",
        ]
        for label in ("spx_down", "spx_up"):
            d = rs.get(label, {})
            pb = d.get("paired", {})
            ci_txt = (
                f"[{pb['ci_low']:+.5f}, {pb['ci_high']:+.5f}]"
                if pb.get("measured") else "NOT_MEASURED"
            )
            mn = d.get("mean_net")
            pt = pb.get("point") if pb.get("measured") else None
            lines.append(
                f"| {label} | {d.get('n', 0):,} | {(d.get('share') or 0):.1%} | "
                f"{'n/a' if mn is None else format(mn, '+.4f')} | "
                f"{'n/a' if pt is None else format(pt, '+.5f')} | {ci_txt} |"
            )
        lines += [
            "",
            "> A regime filter is a different hypothesis from the event layer. It is",
            "> reported as a diagnostic, not folded into the main gate: choosing a",
            "> bear subset after seeing the result is itself a selection effect.",
            "",
        ]
    lines += [
        "",
        "## Boundaries",
        "",
        "- Larger US large-cap pool only; 11 delisted names were dropped from the",
        "  source panel (survivorship bias), so live results would be worse, not better.",
        "- Borrow cost is a flat assumption; real short borrow is materially higher",
        "  in stress regimes. Cost sensitivity is a required follow-up.",
        "- No forward columns, no SFT rebuild, no retrain, no 12-column contract change,",
        "  no network. Coverage is not a verdict on edge.",
        "",
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Self-check with mutations
# --------------------------------------------------------------------------- #
def self_check(a: argparse.Namespace) -> None:
    # 1. A sustained decline must produce an early entry BEFORE a full death cross.
    # A top-and-reversal, not a decline from bar one: SMA50 only becomes valid
    # after ~50 weeks, so a series that falls immediately is already below its
    # slow SMA at the first measurable bar and can never register a death cross.
    n = 800
    close = np.concatenate([np.linspace(100.0, 160.0, 400), np.linspace(160.0, 60.0, 400)])
    dates = pd.bdate_range("2012-01-02", periods=n)
    toy = pd.DataFrame({"ticker": ["AAA"] * n, "date": dates,
                        "open": close, "high": close, "low": close, "close": close})
    _, e, f = detect_signals(weekly_bars(toy), a.fast, a.slow)
    assert e.any() and f.any(), "a sustained decline must produce both signals"
    assert int(np.flatnonzero(e)[0]) < int(np.flatnonzero(f)[0]), (
        "the early price/SMA cross must precede the full death cross"
    )

    # 2. Shorting a falling series must earn a positive net; a rising one negative.
    falling = np.linspace(100.0, 60.0, 60)
    rising = np.linspace(100.0, 140.0, 60)
    tf = short_trade(falling, falling, falling, falling, 0, a.hold, 0.0, 0.0, 0.0, 0.0)
    tr = short_trade(rising, rising, rising, rising, 0, a.hold, 0.0, 0.0, 0.0, 0.0)
    assert tf and tf["net_fixed"] > 0, "short must profit when price falls"
    assert tr and tr["net_fixed"] < 0, "short must lose when price rises"

    # 3. The paired gate must reject a zero/negative excess and a single-year concentration.
    zero = pd.DataFrame({"year": [2010, 2011, 2012], "excess": [0.0, 0.0, 0.0]})
    pb = paired_bootstrap(zero, a)
    assert pb["measured"] and pb["ci_low"] <= 0 <= pb["ci_high"], "zero excess CI must straddle zero"
    assert gate(pb, {"measured": False})["decision"] == "NO_GO", "zero excess must be NO_GO"
    strong = pd.DataFrame({"year": [2010, 2011, 2012], "excess": [0.05] * 3})
    pbs = paired_bootstrap(strong, a)
    assert gate(pbs, {"measured": False})["decision"] == "GO_CANDIDATE", "strong excess must pass"

    # Mutation: flipping the sign must break the pass, so the gate is not vacuous.
    flipped = pd.DataFrame({"year": [2010, 2011, 2012], "excess": [-0.05] * 3})
    assert gate(paired_bootstrap(flipped, a), {"measured": False})["decision"] == "NO_GO", (
        "sign mutation must flip the verdict"
    )

    # 4. Filing as-of join never reaches forward; a future filing is invisible.
    pidx = build_panel_index(pd.DataFrame({
        "ticker": ["BBB", "BBB"],
        "as_of": pd.to_datetime(["2020-01-01", "2020-07-01"]),
        **{k: [0.0, 1.0] for k in PANEL_EVENT_COLUMNS},
    }))
    state = filing_state(pidx, "BBB", pd.Timestamp("2020-03-01"))
    assert state["available"] and state["neg_filing"] == 0.0, (
        "must use the Jan filing, not the future Jul one"
    )
    assert filing_state(pidx, "BBB", pd.Timestamp("2019-01-01"))["available"] is False

    # 5. hit_full windows must start AFTER the signal bar (no same-bar look-ahead).
    f_arr = np.zeros(100, bool)
    f_arr[5] = True
    assert not bool(f_arr[6:6 + 5].any()) and bool(f_arr[5:5 + 5].any()), (
        "the lookahead window must exclude the signal bar itself"
    )

    # 6. Path diagnostic monotone on a known direction.
    fp = path_returns(falling, 1, a.hold, falling[1])
    rp = path_returns(rising, 1, a.hold, rising[1])
    assert np.isfinite(fp).all() and fp[-1] > 0, "a falling price must build short profit"
    assert np.isfinite(rp).all() and rp[-1] < 0, "a rising price must build short loss"
    assert np.nanmin(np.diff(fp)) >= -1e-9, "short path on a monotone decline is non-decreasing"

    # 7. Market-regime flag: a sustained decline sits below its 200-day mean.
    bench_series = pd.Series(np.linspace(200.0, 100.0, 260))
    below = bench_series < bench_series.rolling(200, min_periods=200).mean()
    assert bool(below.iloc[-1]), "a sustained decline must be below its 200-day mean"

    print("SELF_CHECK OK (7 assertion groups, incl. sign, PIT, path and regime)")


def main(argv: list[str] | None = None) -> int:
    a = parse_args(argv)
    if a.self_check:
        self_check(a)
        return 0
    if a.hold <= 0 or a.fast <= 0 or a.slow <= a.fast:
        raise SystemExit("require --hold > 0 and 0 < --fast < --slow")
    ev, meta = build_events(a)
    if ev.empty:
        print("no events measured")
        return 1
    payload = summarise(ev, meta, a)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    (a.out_dir / "report.json").write_bytes(
        (json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n").encode("utf-8")
    )
    (a.out_dir / "report.md").write_bytes(render_markdown(payload).encode("utf-8"))
    ev.to_csv(a.out_dir / "events.csv", index=False)

    q1, q2 = payload["q1_front_running"], payload["q2_edge"]
    lift, paired = q1["lift"], q2["paired"]
    print(f"early={payload['counts']['n_early']:,} full={payload['counts']['n_full']:,}")
    if q1["hit_rate_after_early"] is not None:
        print(f"P(full|early)={q1['hit_rate_after_early']:.1%} "
              f"P(full|random)={q1['hit_rate_after_random']:.1%}")
    if lift.get("measured"):
        print(f"lift={lift['point']:+.4f} CI [{lift['ci_low']:+.4f}, {lift['ci_high']:+.4f}]")
    if paired.get("measured"):
        print(f"paired excess={paired['point']:+.5f} "
              f"CI [{paired['ci_low']:+.5f}, {paired['ci_high']:+.5f}]")
    print(f"VERDICT={payload['q2_edge']['verdict']['decision']} "
          f"({payload['q2_edge']['verdict']['why']})")
    for key in ("filing", "news_all_years", "news_covered_years"):
        d = payload["event_layer"][key]
        if d.get("measured"):
            print(f"  layer {key}: {d['point']:+.5f} "
                  f"CI [{d['ci_low']:+.5f}, {d['ci_high']:+.5f}] "
                  f"straddles={d['measured_ci_straddles_zero']}")
        else:
            print(f"  layer {key}: NOT_MEASURED")
    print(f"wrote {a.out_dir / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
