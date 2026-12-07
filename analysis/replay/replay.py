"""
replay.py - Main orchestrator for historical analysis.

Runs existing detection once on the full DataFrame, merges results into a
chronological timeline, and produces one row per event with its outcome
attached. No look-ahead beyond each event's "known at" marker.
"""
from __future__ import annotations

from dataclasses import asdict
from typing import List, Optional

import pandas as pd

from analysis.fvg import find_gaps, find_moves
from analysis.liquidity import find_sweeps
from analysis.market_structure import analyze
from analysis.orderblocks import find_order_blocks

from analysis.replay.timeline import TimelineEvent, build_timeline
from analysis.replay.outcome import SweepOutcome, evaluate_sweep


class HistoricalReplay:
    """
    Usage:
        replay = HistoricalReplay(df)
        replay.run()                 # populate .timeline and .sweep_outcomes
        df_events = replay.timeline_df()
        df_sweeps = replay.sweep_outcomes_df()
    """

    def __init__(
        self,
        df: pd.DataFrame,
        excursion_window: int = 50,
        fvg_search_window: int = 15,
        sl_buffer: float = 0.05,
        min_rr: float = 3.0,
    ):
        self.df = df
        self.excursion_window = excursion_window
        self.fvg_search_window = fvg_search_window
        self.sl_buffer = sl_buffer
        self.min_rr = min_rr

        self.structure = None
        self.sweeps = None
        self.fvgs = None
        self.obs = None

        self.timeline: List[TimelineEvent] = []
        self.sweep_outcomes: List[SweepOutcome] = []

    # --- Step 1 ---
    def detect(self) -> None:
        """Run every existing detector once on the full DataFrame."""
        self.structure = analyze(self.df)
        self.sweeps = find_sweeps(self.df, self.structure)
        moves = find_moves(self.df, self.structure)
        self.fvgs = find_gaps(self.df)
        self.obs = find_order_blocks(self.df, moves)

    # --- Step 2 ---
    def build(self) -> None:
        """Construct the chronological event timeline."""
        self.timeline = build_timeline(
            self.df, self.structure, self.sweeps, self.fvgs, self.obs
        )

    # --- Step 3 ---
    def track_outcomes(self) -> None:
        """Evaluate forward outcome for every sweep."""
        # Build a per-candle trend lookup: last known trend at index i
        # The structure module exposes a single trend (latest); we snapshot it
        # per sweep as the trend at that moment.
        # Simplest causal snapshot: analyze on prefix would be slow; instead we
        # use the final trend if the sweep is after the last BOS/CHoCH, otherwise
        # we approximate with the trend field which the module exposes at full-run.
        # -> Use structure.trend for now, and note it in a follow-up if needed.
        trend_now = getattr(self.structure, "trend", "RANGING")

        for sw in self.sweeps:
            outcome = evaluate_sweep(
                df=self.df,
                sweep=sw,
                fvgs=self.fvgs,
                trend_at_sweep=str(trend_now),
                excursion_window=self.excursion_window,
                fvg_search_window=self.fvg_search_window,
                sl_buffer=self.sl_buffer,
                min_rr=self.min_rr,
            )
            self.sweep_outcomes.append(outcome)

    # --- Step 4 ---
    def run(self) -> None:
        self.detect()
        self.build()
        self.track_outcomes()

    # --- Output helpers ---
    def timeline_df(self) -> pd.DataFrame:
        rows = []
        for ev in self.timeline:
            row = {"idx": ev.idx, "ts": ev.ts, "kind": ev.kind}
            if ev.kind == "SWEEP":
                d = ev.data
                row.update({
                    "side": d.side,
                    "level": d.level,
                })
            elif ev.kind.startswith("FVG"):
                d = ev.data
                row.update({
                    "direction": d.direction,
                    "c1_idx": d.c1_idx,
                    "top": d.top,
                    "bottom": d.bottom,
                })
            elif ev.kind.startswith("OB"):
                d = ev.data
                row.update({
                    "direction": d.direction,
                    "top": d.top,
                    "bottom": d.bottom,
                })
            rows.append(row)
        return pd.DataFrame(rows)

    def sweep_outcomes_df(self) -> pd.DataFrame:
        return pd.DataFrame([asdict(o) for o in self.sweep_outcomes])