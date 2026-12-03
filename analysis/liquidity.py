"""
liquidity.py - Liquidity Sweep detector for KYRO | TRADER

Rules (register v0.1 + A1)
--------------------------
* A sweep occurs when a candle's wick takes out a swing high (buy-side) or
  swing low (sell-side).
* Equal highs/lows do not count — the wick must go strictly beyond the level.
* No close-back is required. A pure wick beyond is enough.
* By A1: fewer than 3 consecutive closes beyond the level = sweep.
  (3+ closes would already have been classified as BOS/CHoCH by market_structure.)
* Session highs/lows are deferred until chart timezone is settled (open item).

Design
------
Collect every swing produced by market_structure. For each swing high/low,
find the first subsequent candle whose wick goes strictly beyond that price.
That candle is the sweep of the swing.

We also consider the final structural high/low reported by StructureResult
so that levels still being extended are covered.

Causal: a sweep is only known once the sweeping candle has closed.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Set, Tuple

import numpy as np
import pandas as pd

from analysis.market_structure import StructureResult, SwingPoint


@dataclass(frozen=True)
class Sweep:
    """A liquidity sweep of a swing high or low."""
    side: str                    # "BUY_SIDE" (high taken) | "SELL_SIDE" (low taken)
    level: float                 # the price that was swept
    level_idx: int               # candle index that set the level
    sweep_idx: int               # candle that did the wick
    ts: pd.Timestamp             # timestamp of the sweeping candle
    swing_kind: Optional[str]    # "HH" | "HL" | "LH" | "LL" if known
    event_kind: Optional[str] = None  # kept for future use / debugging

    @property
    def is_buy_side(self) -> bool:
        return self.side == "BUY_SIDE"

    @property
    def is_sell_side(self) -> bool:
        return self.side == "SELL_SIDE"


def _first_strict_beyond(arr: np.ndarray, level: float, start: int,
                         beyond_high: bool) -> Optional[int]:
    """Return the first index >= start where arr goes strictly beyond level."""
    if start >= len(arr):
        return None
    if beyond_high:
        hits = np.flatnonzero(arr[start:] > level)
    else:
        hits = np.flatnonzero(arr[start:] < level)
    if hits.size == 0:
        return None
    return int(hits[0]) + start


def find_sweeps(df: pd.DataFrame, structure: StructureResult) -> List[Sweep]:
    """
    Find all liquidity sweeps of swing highs and lows.

    Returns sweeps sorted by sweep_idx (chronological).
    """
    if len(df) == 0:
        return []

    highs = df["high"].to_numpy(dtype=float)
    lows = df["low"].to_numpy(dtype=float)
    index = df.index

    candidates: List[Tuple[str, float, int, Optional[str]]] = []
    # (side, level, level_idx, swing_kind)

    # 1. Every swing the structure module has labelled
    for sw in structure.swings:
        if sw.kind in ("HH", "LH"):
            candidates.append(("BUY_SIDE", float(sw.price), int(sw.idx), sw.kind))
        elif sw.kind in ("LL", "HL"):
            candidates.append(("SELL_SIDE", float(sw.price), int(sw.idx), sw.kind))

    # 2. Current structural high / low (covers levels that are still extending
    #    or that have not yet produced a labelled swing)
    if structure.high is not None and structure.high_idx is not None:
        candidates.append(("BUY_SIDE", float(structure.high), int(structure.high_idx), None))
    if structure.low is not None and structure.low_idx is not None:
        candidates.append(("SELL_SIDE", float(structure.low), int(structure.low_idx), None))

    # 3. Levels that were broken by events (the actual price that was taken)
    for ev in structure.events:
        if ev.direction == "UP":
            # broke a high -> that high was buy-side liquidity
            candidates.append(("BUY_SIDE", float(ev.level), int(ev.level_idx), None))
        else:
            candidates.append(("SELL_SIDE", float(ev.level), int(ev.level_idx), None))

    sweeps: List[Sweep] = []
    seen: Set[Tuple[str, int, int]] = set()  # (side, level_idx, sweep_idx)

    for side, level, level_idx, kind in candidates:
        if level_idx < 0 or level_idx >= len(df):
            continue

        beyond_high = side == "BUY_SIDE"
        arr = highs if beyond_high else lows
        sweep_i = _first_strict_beyond(arr, level, level_idx + 1, beyond_high)

        if sweep_i is None:
            continue

        key = (side, level_idx, sweep_i)
        if key in seen:
            continue
        seen.add(key)

        sweeps.append(Sweep(
            side=side,
            level=level,
            level_idx=level_idx,
            sweep_idx=sweep_i,
            ts=index[sweep_i],
            swing_kind=kind,
        ))

    sweeps.sort(key=lambda s: s.sweep_idx)
    return sweeps