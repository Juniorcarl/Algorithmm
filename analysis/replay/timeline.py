"""
timeline.py - Chronological event timeline.

Every detection module returns its events with a "known at" marker already
attached. This module merges them into a single ordered stream so the
replay engine can walk forward in time and emit events exactly when they
would have become visible.

No detection logic here - just ordering.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Union

import pandas as pd

from analysis.fvg import FVG
from analysis.liquidity import Sweep
from analysis.market_structure import StructureEvent, StructureResult
from analysis.orderblocks import OrderBlock


@dataclass(frozen=True)
class TimelineEvent:
    """One event, tagged with the candle index at which it becomes known."""
    idx: int
    ts: pd.Timestamp
    kind: str
    data: Any


def build_timeline(
    df: pd.DataFrame,
    structure: StructureResult,
    sweeps: List[Sweep],
    fvgs: List[FVG],
    order_blocks: List[OrderBlock],
) -> List[TimelineEvent]:
    """
    Merge every detection into one chronological event stream.

    Ordering key: (candle_index, kind_priority). Same-candle ties are ordered
    so consumers see structural events before sweeps, sweeps before FVGs,
    FVGs before OBs.
    """
    index = df.index
    events: List[TimelineEvent] = []

    # 1. Structure events (BOS / CHoCH) — known at ev.confirm_idx
    for ev in structure.events:
        events.append(TimelineEvent(
            idx=int(ev.confirm_idx),
            ts=index[int(ev.confirm_idx)],
            kind=str(ev.kind),            # "BOS" | "CHoCH"
            data=ev,
        ))

    # 2. Liquidity sweeps — known at sweep_idx (that candle's close)
    for sw in sweeps:
        events.append(TimelineEvent(
            idx=int(sw.sweep_idx),
            ts=sw.ts,
            kind="SWEEP",
            data=sw,
        ))

    # 3. FVGs — "born" at c3_idx (candle 3 close); "dead" at dead_idx if any
    for fvg in fvgs:
        events.append(TimelineEvent(
            idx=int(fvg.c3_idx),
            ts=index[int(fvg.c3_idx)],
            kind="FVG_BORN",
            data=fvg,
        ))
        if fvg.dead_idx is not None:
            events.append(TimelineEvent(
                idx=int(fvg.dead_idx),
                ts=index[int(fvg.dead_idx)],
                kind="FVG_DEAD",
                data=fvg,
            ))

    # 4. Order Blocks — "known" at known_at; "invalidated" at invalidated_at
    for ob in order_blocks:
        try:
            known_i = int(index.get_loc(ob.known_at))
        except KeyError:
            continue
        events.append(TimelineEvent(
            idx=known_i,
            ts=ob.known_at,
            kind="OB_BORN",
            data=ob,
        ))
        if ob.invalidated_at is not None:
            try:
                inv_i = int(index.get_loc(ob.invalidated_at))
            except KeyError:
                inv_i = None
            if inv_i is not None:
                events.append(TimelineEvent(
                    idx=inv_i,
                    ts=ob.invalidated_at,
                    kind="OB_INVALIDATED",
                    data=ob,
                ))

    # Sort by index, then by kind priority
    priority = {
        "BOS": 0, "CHoCH": 0,
        "SWEEP": 1,
        "FVG_BORN": 2, "FVG_DEAD": 2,
        "OB_BORN": 3, "OB_INVALIDATED": 3,
    }
    events.sort(key=lambda e: (e.idx, priority.get(e.kind, 9)))
    return events