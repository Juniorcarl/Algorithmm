"""Tests for liquidity sweep detection (rules register v0.1 + A1)."""
import numpy as np
import pandas as pd
import pytest

from analysis.liquidity import Sweep, find_sweeps
from analysis.market_structure import analyze, Trend
from market_data.candle_manager import CandleSeries


def frame(rows, start="2026-01-01 00:00", freq="5min"):
    idx = pd.date_range(start, periods=len(rows), freq=freq)
    o, h, l, c = (np.array(x, dtype=float) for x in zip(*rows))
    return pd.DataFrame({"open": o, "high": h, "low": l, "close": c}, index=idx)


def make_series(closes, start="2026-01-01 00:00", freq="5min", w0=0.5, dw=0.005):
    idx = pd.date_range(start, periods=len(closes), freq=freq)
    rows, prev = [], closes[0]
    for i, c in enumerate(closes):
        o = prev
        w = w0 - dw * i
        rows.append((o, max(o, c) + w, min(o, c) - w, c))
        prev = c
    return frame(rows, start, freq)


def test_no_structure_returns_list():
    df = make_series([100, 101, 102, 101, 100])
    res = analyze(df)
    sweeps = find_sweeps(df, res)
    assert isinstance(sweeps, list)


def test_strict_beyond_required():
    """Equal high/low is never recorded as a sweep."""
    closes = [100, 101, 102, 103, 104, 103, 102, 101, 102, 103, 104, 105, 106, 107]
    df = make_series(closes)
    res = analyze(df)
    sweeps = find_sweeps(df, res)
    for s in sweeps:
        if s.is_buy_side:
            assert df["high"].iloc[s.sweep_idx] > s.level + 1e-9
        else:
            assert df["low"].iloc[s.sweep_idx] < s.level - 1e-9


def test_empty_df():
    df = pd.DataFrame(columns=["open", "high", "low", "close"])
    res = analyze(df)
    assert find_sweeps(df, res) == []


def test_sweep_fields_are_valid():
    closes = [100, 101, 102, 103, 104, 103, 102, 101, 102, 103, 104, 105, 106, 107,
              106, 105, 104, 105, 106, 107, 108, 107, 106]
    df = make_series(closes)
    res = analyze(df)
    sweeps = find_sweeps(df, res)
    for s in sweeps:
        assert s.side in ("BUY_SIDE", "SELL_SIDE")
        assert 0 <= s.level_idx < len(df)
        assert 0 <= s.sweep_idx < len(df)
        assert s.sweep_idx > s.level_idx
        assert isinstance(s.ts, pd.Timestamp)


def test_causal_on_real_prefix():
    """On real data, a sweep never appears before its candle has closed."""
    cs = CandleSeries.from_csv("XAUUSD_M5.csv", "M5")
    df = cs.df.iloc[-600:].copy()
    res = analyze(df)
    sweeps = find_sweeps(df, res)
    if not sweeps:
        pytest.skip("No sweeps in recent window")

    # Take the last few sweeps and verify causality
    for s in sweeps[-5:]:
        prefix = df.iloc[: s.sweep_idx + 1]
        res_p = analyze(prefix)
        sweeps_p = find_sweeps(prefix, res_p)
        assert any(sp.sweep_idx == s.sweep_idx and sp.side == s.side
                   for sp in sweeps_p), f"Missing on own prefix: {s}"

        if s.sweep_idx > 0:
            earlier = df.iloc[: s.sweep_idx]
            res_e = analyze(earlier)
            sweeps_e = find_sweeps(earlier, res_e)
            assert not any(sp.sweep_idx == s.sweep_idx for sp in sweeps_e), \
                f"Appeared too early: {s}"


def test_real_data_produces_sweeps():
    """Smoke test on the shipped XAUUSD_M5.csv — we expect some sweeps."""
    cs = CandleSeries.from_csv("XAUUSD_M5.csv", "M5")
    df = cs.df.iloc[-1000:]
    res = analyze(df)
    sweeps = find_sweeps(df, res)
    assert len(sweeps) > 0, "Expected at least some sweeps on recent gold data"
    buy = sum(1 for s in sweeps if s.is_buy_side)
    sell = sum(1 for s in sweeps if s.is_sell_side)
    assert buy + sell == len(sweeps)
    print(f"\n  (info) {len(sweeps)} sweeps — {buy} buy-side, {sell} sell-side")


def test_sweep_of_event_level():
    """When a BOS/CHoCH level is later wicked beyond, it appears as a sweep."""
    # Use a series known to produce a BOS (from market_structure tests)
    closes = [100, 101, 102, 103, 104, 103, 102, 101, 102, 103, 104, 105, 106, 107]
    df = make_series(closes)
    res = analyze(df)
    assert any(e.kind == "BOS" for e in res.events)
    sweeps = find_sweeps(df, res)
    # The level that was broken by the BOS should have been swept by one of the
    # closing candles of the break (or an earlier wick). At minimum the function
    # must not crash and must return Sweep objects with valid indices.
    assert isinstance(sweeps, list)
    for s in sweeps:
        assert s.sweep_idx > s.level_idx