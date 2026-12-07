"""
sim.py - Core trade simulation for the exhaustive experiment grid.

Runs on a preprocessed numpy view of the DataFrame to be fast enough for
tens of thousands of simulated trades across combinations.

Every entry function returns either None (no valid setup) or a dict:
    {
        'side': 'long' | 'short',
        'entry': float,
        'sl': float,
        'tp': float,
        'fill_idx': int,
        'result': 'win' | 'loss' | 'open',
        'bars': int,
        'r': float,   # +rr_target on win, -1.0 on loss, 0.0 on open
    }
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from analysis.fvg import FVG
from analysis.liquidity import Sweep
from analysis.orderblocks import OrderBlock


# ============================================================
# Preprocessing
# ============================================================

def preprocess(df: pd.DataFrame) -> dict:
    """Prepare numpy views + ATR once for the whole grid search."""
    high = df["high"].to_numpy(dtype=float)
    low = df["low"].to_numpy(dtype=float)
    close = df["close"].to_numpy(dtype=float)

    # ATR(14) — Wilder's smoothing
    tr = np.maximum(
        high[1:] - low[1:],
        np.maximum(np.abs(high[1:] - close[:-1]), np.abs(low[1:] - close[:-1])),
    )
    atr = np.zeros(len(high), dtype=float)
    if len(tr) >= 14:
        atr[14] = float(np.mean(tr[:14]))
        for i in range(15, len(high)):
            atr[i] = (atr[i - 1] * 13 + tr[i - 1]) / 14
    # fill earlier NaNs with the first valid value
    if not np.isnan(atr[14]) if len(atr) > 14 else True:
        pass
    first_valid = next((i for i, a in enumerate(atr) if a > 0), 0)
    atr[:first_valid] = atr[first_valid] if first_valid < len(atr) else 0.0

    return {
        "df": df,
        "high": high,
        "low": low,
        "close": close,
        "atr": atr,
        "index": df.index,
        "n": len(df),
    }


# ============================================================
# Low-level helpers
# ============================================================

def _find_fill_idx(pre, entry_price: float, start_idx: int,
                   side: str, max_look: int = 100) -> Optional[int]:
    """Return first candle index >= start_idx where price touches entry_price."""
    high = pre["high"]
    low = pre["low"]
    end = min(pre["n"], start_idx + max_look)
    for i in range(start_idx, end):
        if side == "long" and low[i] <= entry_price:
            return i
        if side == "short" and high[i] >= entry_price:
            return i
    return None


def _track_trade(pre, fill_idx: int, entry: float, sl: float, tp: float,
                 side: str, rr_target: float, timeout: int = 100) -> dict:
    """Track from fill_idx forward (inclusive of fill candle for intrabar fill)."""
    high = pre["high"]
    low = pre["low"]
    end = min(pre["n"], fill_idx + timeout)

    for i in range(fill_idx, end):
        if side == "long":
            if low[i] <= sl:
                return {"result": "loss", "bars": i - fill_idx, "r": -1.0}
            if high[i] >= tp:
                return {"result": "win", "bars": i - fill_idx, "r": rr_target}
        else:
            if high[i] >= sl:
                return {"result": "loss", "bars": i - fill_idx, "r": -1.0}
            if low[i] <= tp:
                return {"result": "win", "bars": i - fill_idx, "r": rr_target}
    return {"result": "open", "bars": end - fill_idx, "r": 0.0}


def _apply_sl(pre, entry: float, sweep: Sweep, fvg: Optional[FVG],
              side: str, sl_type: str, sl_params: dict) -> Optional[float]:
    """Return SL price or None if this SL type can't be applied here."""
    atr_i = fvg.c3_idx if fvg is not None else sweep.sweep_idx
    atr = pre["atr"][min(atr_i, pre["n"] - 1)]
    buffer = sl_params.get("buffer", 0.05)

    if sl_type == "sweep_wick":
        return sweep.level - buffer if side == "long" else sweep.level + buffer

    if sl_type == "fvg_far":
        if fvg is None:
            return None
        return fvg.bottom - buffer if side == "long" else fvg.top + buffer

    if sl_type.startswith("atr_"):
        n = float(sl_type.split("_")[1])
        if atr <= 0:
            return None
        return entry - n * atr if side == "long" else entry + n * atr

    if sl_type.startswith("fixed_"):
        n = float(sl_type.split("_")[1])
        return entry - n if side == "long" else entry + n

    return None


def _resolve_tp(entry: float, sl: float, side: str, rr: float) -> float:
    dist = abs(entry - sl)
    return entry + dist * rr if side == "long" else entry - dist * rr


# ============================================================
# Entry type A: FVG_REVERSAL (classic ICT)
# ============================================================

def sim_fvg_reversal(pre, sweep: Sweep, fvgs: list,
                     sl_type: str, rr_target: float,
                     sl_params: dict) -> Optional[dict]:
    sweep_idx = sweep.sweep_idx
    side = "short" if sweep.is_buy_side else "long"
    fvg_dir = "DOWN" if side == "short" else "UP"

    fvg = next(
        (f for f in fvgs
         if f.direction == fvg_dir
         and sweep_idx - 2 <= f.c1_idx <= sweep_idx + 15
         and f.alive_at(f.c3_idx)),
        None,
    )
    if fvg is None:
        return None

    entry = fvg.top if side == "long" else fvg.bottom
    sl = _apply_sl(pre, entry, sweep, fvg, side, sl_type, sl_params)
    if sl is None:
        return None
    if (side == "long" and sl >= entry) or (side == "short" and sl <= entry):
        return None
    tp = _resolve_tp(entry, sl, side, rr_target)

    fill_idx = _find_fill_idx(pre, entry, fvg.c3_idx + 1, side, max_look=100)
    if fill_idx is None:
        return None

    # If SL was hit *before* entry filled, the setup effectively failed pre-entry.
    for i in range(fvg.c3_idx + 1, fill_idx):
        if side == "long" and pre["low"][i] <= sl:
            return None
        if side == "short" and pre["high"][i] >= sl:
            return None

    trade = _track_trade(pre, fill_idx, entry, sl, tp, side, rr_target)
    return {"side": side, "entry": entry, "sl": sl, "tp": tp, "fill_idx": fill_idx, **trade}


# ============================================================
# Entry type B: FVG_FAILURE (continuation after fakeout)
# ============================================================

def sim_fvg_failure(pre, sweep: Sweep, fvgs: list,
                    sl_type: str, rr_target: float,
                    sl_params: dict) -> Optional[dict]:
    """
    SELL_SIDE sweep -> bullish FVG -> if price closes BELOW fvg.bottom, SHORT.
    BUY_SIDE sweep  -> bearish FVG -> if price closes ABOVE fvg.top, LONG.
    Entry = close of the breaking candle.
    """
    sweep_idx = sweep.sweep_idx
    orig_side = "short" if sweep.is_buy_side else "long"
    fvg_dir = "DOWN" if orig_side == "short" else "UP"

    fvg = next(
        (f for f in fvgs
         if f.direction == fvg_dir
         and sweep_idx - 2 <= f.c1_idx <= sweep_idx + 15
         and f.alive_at(f.c3_idx)),
        None,
    )
    if fvg is None:
        return None

    # Reversal side is orig_side; failure side is opposite.
    trade_side = "short" if orig_side == "long" else "long"
    break_level = fvg.bottom if fvg_dir == "UP" else fvg.top

    # Find the candle that closes through the FVG
    fill_idx = None
    end = min(pre["n"], fvg.c3_idx + 100)
    for i in range(fvg.c3_idx + 1, end):
        if fvg_dir == "UP" and pre["close"][i] < break_level:
            fill_idx = i
            break
        if fvg_dir == "DOWN" and pre["close"][i] > break_level:
            fill_idx = i
            break
    if fill_idx is None:
        return None

    entry = float(pre["close"][fill_idx])

    # SL for the FAILURE trade: beyond the FVG far edge + buffer
    # For a short, FVG was UP, so SL above fvg.top.
    # For a long,  FVG was DOWN, so SL below fvg.bottom.
    if sl_type == "sweep_wick":
        return None  # sweep level is on the wrong side for this entry type
    sl = _apply_sl(pre, entry, sweep, fvg, trade_side, sl_type, sl_params)
    if sl is None:
        return None
    if (trade_side == "long" and sl >= entry) or (trade_side == "short" and sl <= entry):
        return None
    tp = _resolve_tp(entry, sl, trade_side, rr_target)

    # Since we enter AT the close, SL/TP begin on the next candle.
    trade = _track_trade(pre, fill_idx + 1, entry, sl, tp, trade_side, rr_target)
    return {"side": trade_side, "entry": entry, "sl": sl, "tp": tp,
            "fill_idx": fill_idx, **trade}


# ============================================================
# Entry type C: SWEEP_BREAK (pure momentum)
# ============================================================

def sim_sweep_break(pre, sweep: Sweep, fvgs: list,
                    sl_type: str, rr_target: float,
                    sl_params: dict) -> Optional[dict]:
    """
    Wait for a CLOSE beyond the swept level in the ORIGINAL sweep direction.
    BUY_SIDE sweep (level above) -> close above level -> LONG
    SELL_SIDE sweep (level below) -> close below level -> SHORT
    Entry = close of breaking candle.
    """
    sweep_idx = sweep.sweep_idx
    break_side = "long" if sweep.is_buy_side else "short"  # continuation
    level = sweep.level

    fill_idx = None
    end = min(pre["n"], sweep_idx + 100)
    for i in range(sweep_idx + 1, end):
        if break_side == "long" and pre["close"][i] > level:
            fill_idx = i
            break
        if break_side == "short" and pre["close"][i] < level:
            fill_idx = i
            break
    if fill_idx is None:
        return None

    entry = float(pre["close"][fill_idx])

    if sl_type == "sweep_wick":
        return None  # sweep level is behind us; not a valid SL for a break
    sl = _apply_sl(pre, entry, sweep, None, break_side, sl_type, sl_params)
    if sl is None:
        return None
    if (break_side == "long" and sl >= entry) or (break_side == "short" and sl <= entry):
        return None
    tp = _resolve_tp(entry, sl, break_side, rr_target)

    trade = _track_trade(pre, fill_idx + 1, entry, sl, tp, break_side, rr_target)
    return {"side": break_side, "entry": entry, "sl": sl, "tp": tp,
            "fill_idx": fill_idx, **trade}