"""
outcome.py - Forward-looking outcome metrics for a detected event.

This does NOT prescribe a trade. It records, per event:

  * Raw excursion from the event's reference level (MFE / MAE).
  * Whether an FVG in the expected direction appeared nearby.
  * If yes, whether price returned to it, and the hypothetical trade result
    under the default (Sweep + FVG) management rules — used only as one of
    several candidate outcome measurements, not as a verdict.

The same SweepOutcome row exists whether or not a trade was taken. Analysis
later decides which columns matter.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import pandas as pd

from analysis.fvg import FVG
from analysis.liquidity import Sweep


@dataclass
class SweepOutcome:
    # --- Sweep identity ---
    sweep_idx: int
    ts: pd.Timestamp
    side: str                     # "BUY_SIDE" | "SELL_SIDE"
    level: float
    trend_at_sweep: str           # "BULLISH" | "BEARISH" | "RANGING"

    # --- Raw excursion from the swept level (in expected-reversal direction) ---
    mfe_from_level: float = 0.0
    mae_from_level: float = 0.0
    mfe_idx: Optional[int] = None
    mae_idx: Optional[int] = None
    closed_back: bool = False
    bars_to_close_back: Optional[int] = None

    # --- First same-direction FVG after the sweep ---
    fvg_c1_idx: Optional[int] = None
    fvg_delay: Optional[int] = None      # candles between sweep and FVG c1
    fvg_returned: bool = False           # did price touch the entry edge?
    fvg_bars_to_return: Optional[int] = None
    fvg_hit_far_edge: bool = False       # did price close through the whole gap?

    # --- Hypothetical Sweep + FVG trade (only for descriptive comparison) ---
    trade_valid: bool = False            # enough info to define the trade
    trade_entry: Optional[float] = None
    trade_sl: Optional[float] = None
    trade_tp: Optional[float] = None
    trade_hit_tp: bool = False
    trade_hit_sl: bool = False
    trade_bars_to_resolution: Optional[int] = None
    trade_r: Optional[float] = None      # +3.0 win, -1.0 loss, None unresolved


def _expected_direction(side: str) -> str:
    """For a BUY_SIDE sweep (took a high), the reversal is DOWN. And vice versa."""
    return "DOWN" if side == "BUY_SIDE" else "UP"


def evaluate_sweep(
    df: pd.DataFrame,
    sweep: Sweep,
    fvgs: List[FVG],
    trend_at_sweep: str,
    excursion_window: int = 50,
    fvg_search_window: int = 15,
    sl_buffer: float = 0.05,
    min_rr: float = 3.0,
) -> SweepOutcome:
    """
    Follow a sweep forward in time and record what happened.

    All lookups use only candles strictly after sweep.sweep_idx.
    """
    n = len(df)
    hi = df["high"].to_numpy(dtype=float)
    lo = df["low"].to_numpy(dtype=float)
    cl = df["close"].to_numpy(dtype=float)
    idx = df.index

    out = SweepOutcome(
        sweep_idx=int(sweep.sweep_idx),
        ts=sweep.ts,
        side=sweep.side,
        level=float(sweep.level),
        trend_at_sweep=str(trend_at_sweep),
    )

    exp_dir = _expected_direction(sweep.side)

    # ---- 1. Raw excursion from the level ----
    start = sweep.sweep_idx + 1
    stop = min(n, start + excursion_window)
    if start >= stop:
        return out

    window_hi = hi[start:stop]
    window_lo = lo[start:stop]
    window_cl = cl[start:stop]

    if exp_dir == "DOWN":
        # MFE = furthest price dropped below the level
        drop = sweep.level - window_lo
        i_mfe = int(np.argmax(drop))
        out.mfe_from_level = float(drop[i_mfe])
        out.mfe_idx = start + i_mfe
        # MAE = furthest price pushed back above the level
        push = window_hi - sweep.level
        i_mae = int(np.argmax(push))
        out.mae_from_level = float(max(0.0, push[i_mae]))
        out.mae_idx = start + i_mae
        # Closed back through the level?
        closes_below = np.flatnonzero(window_cl < sweep.level)
        if closes_below.size:
            out.closed_back = True
            out.bars_to_close_back = int(closes_below[0])
    else:  # UP
        rise = window_hi - sweep.level
        i_mfe = int(np.argmax(rise))
        out.mfe_from_level = float(rise[i_mfe])
        out.mfe_idx = start + i_mfe
        drop_back = sweep.level - window_lo
        i_mae = int(np.argmax(drop_back))
        out.mae_from_level = float(max(0.0, drop_back[i_mae]))
        out.mae_idx = start + i_mae
        closes_above = np.flatnonzero(window_cl > sweep.level)
        if closes_above.size:
            out.closed_back = True
            out.bars_to_close_back = int(closes_above[0])

    # ---- 2. First same-direction FVG after the sweep ----
    desired_fvg_dir = "DOWN" if exp_dir == "DOWN" else "UP"
    search_lo = sweep.sweep_idx - 2
    search_hi = sweep.sweep_idx + fvg_search_window
    matching = [
        f for f in fvgs
        if f.direction == desired_fvg_dir and search_lo <= f.c1_idx <= search_hi
    ]
    if not matching:
        return out

    matching.sort(key=lambda f: f.c1_idx)
    fvg = matching[0]
    out.fvg_c1_idx = int(fvg.c1_idx)
    out.fvg_delay = int(fvg.c1_idx - sweep.sweep_idx)

    # ---- 3. Did price return to the FVG near edge? ----
    after_fvg = fvg.c3_idx + 1
    if after_fvg >= n:
        return out

    if fvg.direction == "DOWN":
        # Price is below the FVG after c3. Returning = high touches fvg.bottom.
        touches = np.flatnonzero(hi[after_fvg:] >= fvg.bottom)
        if touches.size:
            out.fvg_returned = True
            out.fvg_bars_to_return = int(touches[0])
            # Hit far edge: closed above fvg.top after return
            close_above = np.flatnonzero(cl[after_fvg:] > fvg.top)
            if close_above.size:
                out.fvg_hit_far_edge = True
    else:  # UP
        touches = np.flatnonzero(lo[after_fvg:] <= fvg.top)
        if touches.size:
            out.fvg_returned = True
            out.fvg_bars_to_return = int(touches[0])
            close_below = np.flatnonzero(cl[after_fvg:] < fvg.bottom)
            if close_below.size:
                out.fvg_hit_far_edge = True

    # ---- 4. Hypothetical Sweep+FVG trade (one of several possible measurements) ----
    if fvg.direction == "DOWN":
        entry = float(fvg.bottom)
        sl = float(sweep.level + sl_buffer)
        sl_dist = sl - entry
        if sl_dist <= 0:
            return out
        tp = entry - sl_dist * min_rr
    else:
        entry = float(fvg.top)
        sl = float(sweep.level - sl_buffer)
        sl_dist = entry - sl
        if sl_dist <= 0:
            return out
        tp = entry + sl_dist * min_rr

    out.trade_valid = True
    out.trade_entry = entry
    out.trade_sl = sl
    out.trade_tp = tp

    # Walk forward from FVG c3+1 checking SL / TP resolution
    start_check = after_fvg
    if start_check >= n:
        return out

    for i in range(start_check, n):
        # entry hasn't been touched yet? For SHORT we enter on the way up
        # (price must touch entry from below). For LONG, price must touch
        # entry from above. If entry isn't touched, we don't have a trade.
        # (We treat "trade_valid" as "setup existed"; "trade_r" reflects only
        #  cases where entry was actually touched.)
        pass

    # Simpler: assume entry fills on the return touch. Find the touch index.
    if not out.fvg_returned:
        return out   # never filled -> no hypothetical trade result

    fill_i = after_fvg + out.fvg_bars_to_return
    hit_tp = hit_sl = False
    for i in range(fill_i, n):
        if fvg.direction == "DOWN":     # short
            if hi[i] >= sl:
                hit_sl = True
                out.trade_hit_sl = True
                out.trade_bars_to_resolution = i - fill_i
                out.trade_r = -1.0
                break
            if lo[i] <= tp:
                hit_tp = True
                out.trade_hit_tp = True
                out.trade_bars_to_resolution = i - fill_i
                out.trade_r = min_rr
                break
        else:                           # long
            if lo[i] <= sl:
                hit_sl = True
                out.trade_hit_sl = True
                out.trade_bars_to_resolution = i - fill_i
                out.trade_r = -1.0
                break
            if hi[i] >= tp:
                hit_tp = True
                out.trade_hit_tp = True
                out.trade_bars_to_resolution = i - fill_i
                out.trade_r = min_rr
                break

    return out