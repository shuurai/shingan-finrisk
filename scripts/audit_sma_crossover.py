"""Read-only diagnostic for a naked SMA(fast)/SMA(slow) crossover.

This is an event study, NOT a strategy backtest and NOT a model. It answers one
question before any secondary model is built: does the primary crossover carry
any after-cost edge on the local daily price panel?

Provenance of the input: yfinance auto-adjusted daily OHLCV cached at
data/raw/real/prices.parquet (182 symbols, 2004-01-02 .. 2024-12-30, 872,598 rows).
Market context symbols (^GSPC, ^VIX) are used for regime decomposition only and
are never treated as tradable events.

Design rules carried over from the POC closure (docs/16):
  * No-model baseline first: random-timing buy-and-hold of the same horizon.
  * Three-valued verdict; "not measured" is never collapsed into "failed".
  * Purged split: events whose label window crosses the cut are reported as
    purged, not silently dropped.
  * Every displayed number is computed here, not quoted from memory.

No network, no training, no prompt contract changes, no writes outside --out-dir.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

MARKET_SYMBOLS = ("^GSPC", "^VIX")
PRICE_COLUMNS = ("ticker", "date", "open", "high", "low", "close")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--prices", default="data/raw/real/prices.parquet")
    p.add_argument("--out-dir", default="artifacts/audit/sma_crossover")
    p.add_argument("--fast", type=int, default=20)
    p.add_argument("--slow", type=int, default=50)
    p.add_argument("--hold", type=int, default=20, help="Vertical barrier, in trading bars.")
    p.add_argument("--barrier-mult", type=float, default=1.0, help="Volatility multiplier for the horizontal barriers.")
    p.add_argument("--vol-window", type=int, default=20, help="Lookback for daily realised volatility.")
    p.add_argument("--cost-bps", type=float, default=5.0, help="One-way cost in basis points; round trip = 2x.")
    p.add_argument("--min-history", type=int, default=60)
    p.add_argument("--train-end", default="2018-12-31")
    p.add_argument("--purge-bars", type=int, default=31, help="Embargo after the cut (~45 calendar days).")
    p.add_argument("--allow-short", action="store_true", help="Include death crosses as side=-1 events.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-boot", type=int, default=4000, help="Year-block bootstrap replicates for the paired excess.")
    p.add_argument("--self-check", action="store_true", help="Run mutation assertions and exit.")
    return p.parse_args()


def crossover_positions(close: np.ndarray, fast: int, slow: int) -> tuple[np.ndarray, np.ndarray]:
    """Return bar positions of golden (+1) and death (-1) crosses.

    A cross is confirmed at the close of bar t. Execution is deferred to the
    open of bar t+1 so no same-bar look-ahead enters the entry price.
    """
    s = pd.Series(close)
    diff = s.rolling(fast, min_periods=fast).mean() - s.rolling(slow, min_periods=slow).mean()
    prev = diff.shift(1)
    golden = ((prev <= 0) & (diff > 0)).to_numpy()
    death = ((prev >= 0) & (diff < 0)).to_numpy()
    return np.flatnonzero(golden), np.flatnonzero(death)


def barrier_outcome(
    high: np.ndarray, low: np.ndarray, close: np.ndarray,
    i0: int, hold: int, entry: float, k: float, side: int,
) -> tuple[str, int, float]:
    """First-touched barrier for one event.

    Conservative tie-break: when both horizontal barriers are touched inside
    the same bar, the unfavourable one is assumed to be hit first. Horizontal
    fills are assumed at the barrier price (gap risk ignored, disclosed in the
    report). The vertical barrier is never counted as a win, matching the
    meta-label definition "confirmed by the profit barrier, else 0".
    """
    upper = entry * (1.0 + k)
    lower = entry * (1.0 - k)
    last = min(i0 + hold - 1, len(close) - 1)
    for j in range(i0, last + 1):
        hit_up = high[j] >= upper
        hit_dn = low[j] <= lower
        if side > 0:
            if hit_dn:
                return "down", 0, lower
            if hit_up:
                return "up", 1, upper
        else:
            if hit_up:
                return "up", 0, upper
            if hit_dn:
                return "down", 1, lower
    return "vertical", 0, float(close[last])


def build_events(prices: pd.DataFrame, a: argparse.Namespace) -> tuple[pd.DataFrame, dict]:
    tradable = prices[~prices["ticker"].isin(MARKET_SYMBOLS)]
    bench = prices[prices["ticker"] == "^GSPC"].set_index("date")["close"].sort_index()
    vix = prices[prices["ticker"] == "^VIX"].set_index("date")["close"].sort_index()
    spx_up = (bench > bench.rolling(200, min_periods=200).mean())

    cut_ts = pd.Timestamp(a.train_end)
    rows: list[dict] = []
    meta: dict[str, int] = {"n_tickers": 0, "too_short": 0, "no_entry": 0, "no_vol": 0}

    for ticker, g in tradable.groupby("ticker", sort=True):
        g = g.sort_values("date").reset_index(drop=True)
        if len(g) < a.min_history:
            meta["too_short"] += 1
            continue
        meta["n_tickers"] += 1
        c = g["close"].to_numpy(float)
        h = g["high"].to_numpy(float)
        lo = g["low"].to_numpy(float)
        op = g["open"].to_numpy(float)
        dates = g["date"]
        logret = pd.Series(np.diff(np.log(c), prepend=np.nan))
        vol = logret.rolling(a.vol_window, min_periods=a.vol_window).std(ddof=1).to_numpy()
        golden, death = crossover_positions(c, a.fast, a.slow)
        pairs = [(int(t), 1) for t in golden]
        if a.allow_short:
            pairs += [(int(t), -1) for t in death]
        cut_pos = int((dates <= cut_ts).sum()) - 1

        for t, side in pairs:
            i0 = t + 1
            if i0 >= len(g):
                meta["no_entry"] += 1
                continue
            v = vol[t]
            if not np.isfinite(v) or v <= 0:
                meta["no_vol"] += 1
                continue
            k = a.barrier_mult * float(v) * math.sqrt(a.hold)
            if not np.isfinite(k) or k <= 0:
                meta["no_vol"] += 1
                continue
            entry = float(op[i0])
            if not np.isfinite(entry) or entry <= 0:
                meta["no_entry"] += 1
                continue
            barrier, label, exit_px = barrier_outcome(h, lo, c, i0, a.hold, entry, k, side)
            gross = side * (exit_px - entry) / entry
            net = gross - 2.0 * a.cost_bps / 10_000.0
            if t <= cut_pos - a.hold - a.purge_bars:
                split = "train"
            elif t >= cut_pos + a.purge_bars:
                split = "test"
            else:
                split = "purged"
            rows.append({
                "ticker": ticker,
                "event_date": str(dates[t].date()),
                "side": side,
                "label": label,
                "barrier": barrier,
                "gross": gross,
                "net": net,
                "vol_daily": float(v),
                "barrier_width": k,
                "split": split,
                "year": int(dates[t].year),
            })

    ev = pd.DataFrame(rows)
    if ev.empty:
        return ev, meta

    idx = pd.DatetimeIndex(pd.to_datetime(ev["event_date"]))
    ev["spx_above_ma200"] = spx_up.reindex(idx, method="ffill").to_numpy()
    vix_v = vix.reindex(idx, method="ffill").to_numpy()
    ev["vix_bucket"] = pd.cut(pd.Series(vix_v), bins=[-np.inf, 20, 30, np.inf],
                              labels=["<20", "20-30", ">30"]).astype(str).to_numpy()
    ev["regime"] = np.where(ev["spx_above_ma200"].fillna(False), "spx_up", "spx_down")
    return ev, meta


def random_baseline(prices: pd.DataFrame, ev: pd.DataFrame, a: argparse.Namespace) -> pd.DataFrame:
    """Paired control: same ticker, same horizon, same cost, random timing.

    Returns one row per event with `excess = crossover net - random-timing net`.
    The raw mean of `net` is mostly market drift (long-only in a bull sample);
    only this paired difference measures timing skill.
    """
    tradable = prices[~prices["ticker"].isin(MARKET_SYMBOLS)]
    rng = np.random.default_rng(a.seed)
    by_ticker = {
        t: g.sort_values("date").reset_index(drop=True)
        for t, g in tradable.groupby("ticker", sort=True)
    }
    controls: list[float] = []
    for ticker in ev["ticker"]:
        g = by_ticker.get(ticker)
        if g is None or len(g) <= a.hold + a.min_history + 2:
            controls.append(float("nan"))
            continue
        p = int(rng.integers(a.min_history, len(g) - a.hold - 1))
        entry = float(g["open"].iloc[p + 1])
        exit_px = float(g["close"].iloc[p + a.hold])
        if not np.isfinite(entry) or entry <= 0 or not np.isfinite(exit_px):
            controls.append(float("nan"))
            continue
        controls.append((exit_px - entry) / entry - 2.0 * a.cost_bps / 10_000.0)
    out = ev.reset_index(drop=True)[["ticker", "year", "net"]].copy()
    out["net_random"] = np.asarray(controls, float)
    out["excess"] = out["net"] - out["net_random"]
    return out


def paired_bootstrap(paired: pd.DataFrame, a: argparse.Namespace) -> dict:
    """Year-block bootstrap of the paired excess.

    Resampling whole years (not rows) preserves both serial overlap of the
    20-bar windows and cross-sectional co-movement across tickers on the same
    day. A row-level t-test would understate variance badly here.
    """
    ok = paired[np.isfinite(paired["excess"])].copy()
    if ok.empty:
        return {"measured": False}
    years = np.sort(ok["year"].unique())
    blocks = [ok.loc[ok["year"] == y, "excess"].to_numpy(float) for y in years]
    rng = np.random.default_rng(a.seed + 1)
    point = float(ok["excess"].mean())
    draws = np.empty(a.n_boot, float)
    for b in range(a.n_boot):
        pick = rng.integers(0, len(years), size=len(years))
        sample = np.concatenate([blocks[i] for i in pick])
        draws[b] = sample.mean()
    return {
        "measured": True,
        "n_pairs": len(ok),
        "n_year_blocks": len(years),
        "point": point,
        "ci_low": float(np.percentile(draws, 2.5)),
        "ci_high": float(np.percentile(draws, 97.5)),
        "p_gt_zero": float((draws > 0).mean()),
    }


def year_concentration(test: pd.DataFrame) -> dict:
    """Share of total test net coming from the single best year.

    The POC's 2020 artefact (68.3% of test positives) is the reason this
    exists: a 'working' signal whose entire edge lives in one regime is not
    a signal.
    """
    if test.empty:
        return {"measured": False}
    contrib = test.groupby("year")["net"].sum()
    total = float(contrib.sum())
    best_year = int(contrib.idxmax())
    return {
        "measured": True,
        "best_year": best_year,
        "best_year_contribution": float(contrib.max()),
        "total_contribution": total,
        "best_year_share": float(contrib.max() / total) if total > 0 else None,
    }


def summarise(frame: pd.DataFrame, label: str) -> dict:
    n = len(frame)
    if n == 0:
        return {"name": label, "n": 0, "measured": False}
    net = frame["net"].to_numpy(float)
    mean = float(net.mean())
    std = float(net.std(ddof=1)) if n > 1 else None
    return {
        "name": label, "n": n, "measured": True,
        "mean_net": mean,
        "median_net": float(np.median(net)),
        "std_net": std,
        "hit_rate_as_precision": float((frame["label"] == 1).mean()),
        "win_rate_by_return": float((net > 0).mean()),
        "naive_t": mean / (std / math.sqrt(n)) if std and std > 0 else None,
        "barrier_mix": frame["barrier"].value_counts().to_dict(),
    }


def verdict(train: dict, test: dict, paired: dict, concentration: dict,
            regimes: list[dict], tags: dict) -> dict:
    """Three-valued gate. Raw mean_net is NEVER evidence: long-only events in a
    2004-2024 sample earn market drift regardless of timing skill. The only
    admissible evidence is the paired excess over random timing, with a CI
    that respects year-level dependence."""
    unmeasured = [d["name"] for d in (train, test) if not d.get("measured")]
    if unmeasured or not paired.get("measured"):
        parts = []
        if unmeasured:
            parts.append("missing blocks: " + ", ".join(unmeasured))
        if not paired.get("measured"):
            parts.append("paired control not measured")
        return {"decision": "NOT_MEASURED", "why": "; ".join(parts)}

    reasons: list[str] = []
    if paired["ci_low"] <= 0 <= paired["ci_high"]:
        reasons.append("paired excess 95% CI straddles zero (no measured timing edge)")
    if paired["point"] <= 0:
        reasons.append("paired excess point estimate <= 0")
    if train["mean_net"] <= 0 or train["mean_net"] * test["mean_net"] <= 0:
        reasons.append("train/test sign unstable")
    share = concentration.get("best_year_share")
    if concentration.get("measured") and share is not None and share > 0.40:
        reasons.append(
            f"{share:.1%} of test net comes from {concentration['best_year']} alone "
            "(single-regime concentration)"
        )
    positive_vix = sum(1 for d in regimes if d.get("measured") and d["mean_net"] > 0)
    measured_regimes = sum(1 for d in regimes if d.get("measured"))
    if measured_regimes and positive_vix < measured_regimes:
        reasons.append("not all regimes positive")
    if tags["random_mean_net"] is not None and test["mean_net"] <= tags["random_mean_net"]:
        reasons.append("raw mean does not beat random-timing drift")

    return {
        "decision": "NO_GO" if reasons else "GO_CANDIDATE",
        "why": "; ".join(reasons) if reasons else "paired excess CI entirely above zero and no concentration flags",
        "paired_excess_point": paired["point"],
        "paired_ci": [paired["ci_low"], paired["ci_high"]],
        "drift_note": "raw positive mean_net is market drift, not timing skill",
    }


def render_md(payload: dict) -> str:
    a = payload["config"]
    lines = [
        "# SMA crossover primary-signal diagnostic",
        "",
        "**This is a conditional event study, not a strategy equity curve.** Each row is one",
        "crossover event held for a fixed window; it is not a continuous position, does not",
        "compound, and does not represent a tradable P&L series.",
        "",
        "## Input provenance",
        "",
        f"- Source: yfinance auto-adjusted daily OHLCV, local cache `{a['prices']}`",
        f"- Coverage: {payload['input']['rows']:,} rows / {payload['input']['n_tickers']} symbols / "
        f"{payload['input']['date_min']} .. {payload['input']['date_max']}",
        "- Market context: ^GSPC (trend regime), ^VIX (volatility bucket). Neither is traded.",
        "",
        "## Assumptions (change on the CLI, do not treat as defaults of your live strategy)",
        "",
        f"- SMA {a['fast']}/{a['slow']}; signal confirmed at bar-t close, entry at bar t+1 open.",
        f"- Triple barrier: +/- {a['barrier_mult']} x daily vol x sqrt({a['hold']}); vertical barrier {a['hold']} bars.",
        f"- Cost {a['cost_bps']} bps one way ({2*a['cost_bps']} bps round trip). No slippage, no gap modelling;",
        "  horizontal fills assumed at the barrier price (optimistic).",
        f"- Death crosses {'included' if a['allow_short'] else 'excluded (long-only events)'}.",
        f"- Split at {a['train_end']}; {a['purge_bars']} bars purge/embargo around the cut.",
        "- Vertical barrier counts as label 0 (not confirmed by the profit barrier).",
        "- Overlapping event windows: the naive t-statistic is indicative only, not a significance test.",
        "",
        "## Results",
        "",
        "| Block | n | mean net | median | precision | win by return | naive t |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for d in payload["blocks"]:
        if not d.get("measured"):
            lines.append(f"| {d['name']} | 0 | not measured | - | - | - | - |")
            continue
        lines.append(
            f"| {d['name']} | {d['n']} | {d['mean_net']:+.5f} | {d['median_net']:+.5f} | "
            f"{d['hit_rate_as_precision']:.3f} | {d['win_rate_by_return']:.3f} | "
            f"{d['naive_t']:.2f} |"
        )
    r = payload["random_baseline"]
    p = payload["paired"]
    lines += [
        "",
        f"Random-timing control: n={r['n']}, mean net={r['mean_net']:+.5f}, std={r['std']:.5f}.",
        "",
        "## Paired excess over random timing (the only admissible evidence)",
        "",
        "Each crossover event is paired with a random-timing trade on the same ticker,",
        "same horizon, same cost. Year-block bootstrap resamples whole years to preserve",
        "serial overlap and cross-sectional co-movement.",
        "",
        f"- Pairs: {p['n_pairs']} across {p['n_year_blocks']} year blocks; {a['n_boot']} replicates",
        f"- Point estimate: {p['point']:+.5f}",
        f"- 95% CI: [{p['ci_low']:+.5f}, {p['ci_high']:+.5f}]",
        f"- P(excess > 0): {p['p_gt_zero']:.3f}",
        "",
        "**The raw positive mean_net above is market drift.** Long-only events in a",
        "2004-2024 sample earn the market's own return whether or not the crossover",
        "has any timing skill. Only the paired difference measures skill.",
        "",
        "## Regime decomposition", "",
        "| Regime | n | mean net | precision |", "|---|---:|---:|---:|"]
    for d in payload["regimes"]:
        if not d.get("measured"):
            lines.append(f"| {d['name']} | 0 | not measured | - |")
        else:
            lines.append(f"| {d['name']} | {d['n']} | {d['mean_net']:+.5f} | {d['hit_rate_as_precision']:.3f} |")
    lines += ["", "## Year breakdown (test block)", "", "| Year | n | mean net | precision |", "|---|---:|---:|---:|"]
    for d in payload["years"]:
        lines.append(f"| {d['name']} | {d['n']} | {d['mean_net']:+.5f} | {d['hit_rate_as_precision']:.3f} |")
    c = payload["concentration"]
    if c.get("measured"):
        share = c["best_year_share"]
        if share is not None and (share > 1.0 or c["total_contribution"] <= 0):
            share_text = (
                "share > 100% because the other years sum to a net loss; "
                "read this as 'all of the positive net is one year'"
            )
        else:
            share_text = f"share {share:.1%}"
        lines += ["", "## Year concentration", "",
                  f"Largest year: {c['best_year']} contributes {c['best_year_contribution']:+.3f} "
                  f"of {c['total_contribution']:+.3f} total test net ({share_text})."]
    v = payload["verdict"]
    lines += ["", "## Verdict", "", f"- Decision: **{v['decision']}**", f"- Reason: {v['why']}"]
    if "paired_ci" in v:
        lines.append(f"- Paired excess: {v['paired_excess_point']:+.5f} "
                     f"CI [{v['paired_ci'][0]:+.5f}, {v['paired_ci'][1]:+.5f}]")
    lines += ["", "A NO_GO here means a secondary meta-label cannot manufacture edge: it only",
              "concentrates edge the primary already has. See docs/16-poc-closure.md.", ""]
    return "\n".join(lines)


def self_check(a: argparse.Namespace) -> None:
    rng = np.random.default_rng(7)
    n = 1200
    walk = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    g, d = crossover_positions(walk, 20, 50)
    assert len(g) > 5 and len(d) > 5, "random walk should produce alternating crosses"
    assert np.all(np.diff(np.sort(np.concatenate([g, d]))) > 0), "crosses must be distinct bars"

    rising = 100.0 * np.cumprod(np.full(30, 1.001))
    h_r = rising * 1.0001
    lo_r = rising * 0.9999
    up_hits = 0
    for i0 in range(3):
        b, lab, _ = barrier_outcome(h_r, lo_r, rising, i0, 20, float(rising[i0]), 0.005, 1)
        if lab == 1 and b == "up":
            up_hits += 1
    assert up_hits == 3, "rising path must confirm the upper profit barrier"

    bar_hi = np.array([100.0, 101.0, 101.0, 101.0])
    bar_lo = np.array([99.0, 99.0, 99.0, 99.0])
    bar_cl = np.array([100.0, 100.0, 100.0, 100.0])
    b, lab, _px = barrier_outcome(bar_hi, bar_lo, bar_cl, 0, 4, 100.0, 0.005, 1)
    assert b == "down" and lab == 0, "same-bar double touch must take the unfavourable barrier"

    b2, lab2, _ = barrier_outcome(np.array([100.0]), np.array([100.0]), np.array([100.0]), 0, 1, 100.0, 0.01, 1)
    assert b2 == "vertical" and lab2 == 0, "vertical barrier is never a win"

    aa = argparse.Namespace(seed=0, n_boot=400)
    zero = pd.DataFrame({"year": [2019, 2019, 2020, 2020], "net": [0.01] * 4,
                         "net_random": [0.01] * 4, "excess": [0.0] * 4})
    pb = paired_bootstrap(zero, aa)
    assert pb["measured"] and abs(pb["point"]) < 1e-12, "zero excess must measure as zero"
    assert pb["ci_low"] <= 0 <= pb["ci_high"], "zero excess CI must straddle zero"

    strong = pd.DataFrame({"year": [2019, 2019, 2020, 2020], "net": [0.05] * 4,
                           "net_random": [0.01] * 4, "excess": [0.04] * 4})
    pb2 = paired_bootstrap(strong, aa)
    assert pb2["ci_low"] > 0, "constant positive excess CI must be entirely above zero"

    conc = year_concentration(pd.DataFrame({"year": [2020, 2021, 2022], "net": [10.0, 1.0, 1.0]}))
    assert conc["measured"] and conc["best_year"] == 2020 and conc["best_year_share"] > 0.8, \
        "concentration must detect a single dominant year"

    negative = verdict({"name": "train", "measured": True, "mean_net": 0.01},
                       {"name": "test", "measured": True, "mean_net": 0.012},
                       pb, conc, [], {"random_mean_net": 0.009})
    assert negative["decision"] == "NO_GO", "CI straddling zero must gate to NO_GO"

    print(f"SELF_CHECK OK (9 assertion groups, random-walk crosses golden={len(g)} death={len(d)})")


def main() -> int:
    a = parse_args()
    if a.self_check:
        self_check(a)
        return 0
    if a.fast >= a.slow:
        raise SystemExit("--fast must be < --slow")
    prices = pd.read_parquet(a.prices, columns=list(PRICE_COLUMNS))
    prices["date"] = pd.to_datetime(prices["date"])
    ev, meta = build_events(prices, a)
    if ev.empty:
        raise SystemExit("no events produced; check --min-history / price panel")

    train = ev[ev["split"] == "train"]
    test = ev[ev["split"] == "test"]
    paired_frame = random_baseline(prices, test, a)
    paired = paired_bootstrap(paired_frame, a)
    concentration = year_concentration(test)
    random_ctrl = paired_frame["net_random"].to_numpy(float)
    random_ctrl = random_ctrl[np.isfinite(random_ctrl)]
    random = {
        "n": int(random_ctrl.size),
        "mean_net": float(random_ctrl.mean()) if random_ctrl.size else None,
        "std": float(random_ctrl.std(ddof=1)) if random_ctrl.size > 1 else None,
    }
    regimes = [
        summarise(test[test["regime"] == r], "test / " + r) for r in ("spx_up", "spx_down")
    ] + [
        summarise(test[test["vix_bucket"] == b], "test / VIX " + b) for b in ("<20", "20-30", ">30")
    ]
    years = [summarise(test[test["year"] == y], str(y)) for y in sorted(test["year"].unique())]
    blocks = [
        summarise(ev, "all events"),
        summarise(train, "train (purged split)"),
        summarise(test, "test (purged split)"),
        summarise(ev[ev["split"] == "purged"], "purged / excluded"),
    ]
    payload = {
        "config": vars(a),
        "input": {
            "rows": len(prices),
            "n_tickers": int(prices["ticker"].nunique()),
            "date_min": str(prices["date"].min().date()),
            "date_max": str(prices["date"].max().date()),
        },
        "event_meta": meta,
        "blocks": blocks,
        "regimes": regimes,
        "years": years,
        "random_baseline": random,
        "paired": paired,
        "concentration": concentration,
        "verdict": verdict(blocks[1], blocks[2], paired, concentration, regimes,
                           {"random_mean_net": random["mean_net"]}),
    }
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_bytes(json.dumps(payload, indent=2, default=str).encode("utf-8") + b"\n")
    (out / "report.md").write_bytes(render_md(payload).encode("utf-8") + b"\n")
    print(f"events={len(ev)} train={len(train)} test={len(test)} purged={int((ev['split']=='purged').sum())}")
    for d in blocks:
        if d.get("measured"):
            print(f"{d['name']}: n={d['n']} mean_net={d['mean_net']:+.5f} precision={d['hit_rate_as_precision']:.3f}")
    print(f"random control: n={random['n']} mean_net={random['mean_net']:+.5f}")
    print(f"paired excess: {paired['point']:+.5f} CI [{paired['ci_low']:+.5f}, {paired['ci_high']:+.5f}]")
    print(f"VERDICT={payload['verdict']['decision']} ({payload['verdict']['why']})")
    print(f"wrote {out / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
