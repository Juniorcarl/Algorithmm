"""
signal_engine.py - FINAL ICT MASTER ENGINE (Proven Config)
"""
from dataclasses import dataclass
from typing import List
import pandas as pd

from analysis.market_structure import StructureResult
from analysis.liquidity import Sweep
from analysis.fvg import FVG

@dataclass(frozen=True)
class TradeSignal:
    side: str
    entry: float
    stop_loss: float
    take_profit: float
    rr_ratio: float
    sweep_idx: int
    fvg_idx: int
    rto_idx: int
    reason: str

def is_in_killzone(ts):
    return (7 <= ts.hour < 10) or (12 <= ts.hour < 15)

def generate_signals(
    df: pd.DataFrame,
    structure: StructureResult,
    sweeps: List[Sweep],
    fvgs: List[FVG],
    min_rr: float = 4.0, # Proven RR
    max_bars_to_fvg: int = 20,
    max_bars_rto: int = 500
) -> List[TradeSignal]:
    
    signals = []
    if len(df) == 0 or not sweeps:
        return signals

    stats = {"sweeps": 0, "fvg": 0, "rto": 0}

    for sweep in sweeps:
        stats["sweeps"] += 1
        
        if not is_in_killzone(sweep.ts): continue

        is_short = sweep.is_buy_side
        target_fvg_dir = "DOWN" if is_short else "UP"

        target_fvg = None
        for fvg in fvgs:
            if fvg.direction == target_fvg_dir:
                if sweep.sweep_idx < fvg.c1_idx <= sweep.sweep_idx + max_bars_to_fvg:
                    target_fvg = fvg
                    break

        if not target_fvg: continue
        stats["fvg"] += 1

        # Entry at FVG Edge
        if is_short:
            entry = target_fvg.bottom
            sl = target_fvg.top + 0.5 # Tight SL above FVG
        else:
            entry = target_fvg.top
            sl = target_fvg.bottom - 0.5 # Tight SL below FVG
            
        sl_dist = abs(sl - entry)
        if sl_dist <= 0: continue
        
        tp = entry - (sl_dist * min_rr) if is_short else entry + (sl_dist * min_rr)

        rto_idx = None
        start_search = target_fvg.c3_idx + 1
        end_search = min(len(df), sweep.sweep_idx + max_bars_rto)
        
        for i in range(start_search, end_search):
            if is_short and df['high'].iloc[i] >= entry:
                rto_idx = i
                break
            elif not is_short and df['low'].iloc[i] <= entry:
                rto_idx = i
                break

        if not rto_idx: continue
        stats["rto"] += 1

        signals.append(TradeSignal(
            side="SHORT" if is_short else "LONG",
            entry=entry,
            stop_loss=sl,
            take_profit=tp,
            rr_ratio=min_rr,
            sweep_idx=sweep.sweep_idx,
            fvg_idx=target_fvg.c1_idx,
            rto_idx=rto_idx,
            reason=f"Proven ICT: Raid -> FVG Edge -> 1:{min_rr}"
        ))

    print(f"\n[DEBUG] ICT Funnel: Raids: {stats['sweeps']} -> FVG: {stats['fvg']} -> RTO: {stats['rto']}")
    return signals