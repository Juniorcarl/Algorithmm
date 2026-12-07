"""
signal_engine.py - DUAL-DIRECTION PURE SMC ENGINE (M15 Optimized)
"""
from dataclasses import dataclass
from typing import List
import pandas as pd

from analysis.market_structure import StructureResult
from analysis.liquidity import Sweep
from analysis.orderblocks import OrderBlock
from analysis.fvg import FVG

@dataclass(frozen=True)
class TradeSignal:
    side: str
    entry: float
    stop_loss: float
    take_profit: float
    rr_ratio: float
    sweep_idx: int
    ob_idx: int
    rto_idx: int
    reason: str

def generate_signals(
    df: pd.DataFrame,
    structure: StructureResult,
    sweeps: List[Sweep],
    order_blocks: List[OrderBlock],
    fvgs: List[FVG], 
    min_rr: float = 5.0,
    max_bars_to_bms: int = 50,
    max_bars_to_rto: int = 150
) -> List[TradeSignal]:
    
    signals = []
    if len(df) == 0 or not sweeps:
        return signals

    stats = {"sweeps": 0, "has_bms": 0, "has_ob": 0, "has_rto": 0}

    for sweep in sweeps:
        stats["sweeps"] += 1
        
        is_short = sweep.is_buy_side
        target_dir = "DOWN" if is_short else "UP"
        ob_dir = "bearish" if is_short else "bullish"
        fvg_dir = "DOWN" if is_short else "UP"

        # 1. BMS
        target_event = None
        for ev in structure.events:
            if ev.direction == target_dir and sweep.sweep_idx < ev.confirm_idx <= sweep.sweep_idx + max_bars_to_bms:
                target_event = ev
                break
                
        if not target_event: continue
        stats["has_bms"] += 1

        # 2. ORDER BLOCK
        target_ob = None
        for ob in order_blocks:
            if ob.direction == ob_dir:
                ob_time = df.index.get_loc(ob.known_at)
                if ob_time == target_event.confirm_idx:
                    target_ob = ob
                    break
                    
        if not target_ob: continue
        stats["has_ob"] += 1

        # 3. RTO & Execution Logic
        ob_known_idx = df.index.get_loc(target_ob.known_at)
        rto_idx = None
        entry = None
        sl = None
        tp = None
        reason = ""
        
        buffer = 0.5 
        
        # --- PRIMARY RTO: Look for price returning to the OB ---
        if is_short:
            entry = target_ob.bottom
            sl = target_ob.top + buffer
            sl_dist = sl - entry
            if sl_dist <= 0: continue
            tp = entry - (sl_dist * min_rr)
            
            for i in range(ob_known_idx + 1, min(len(df), ob_known_idx + max_bars_to_rto)):
                if df['high'].iloc[i] >= entry:
                    rto_idx = i
                    reason = f"SMC OB RTO: SH @ {sweep.level:.2f}"
                    break
        else:
            entry = target_ob.top
            sl = target_ob.bottom - buffer
            sl_dist = entry - sl
            if sl_dist <= 0: continue
            tp = entry + (sl_dist * min_rr)
            
            for i in range(ob_known_idx + 1, min(len(df), ob_known_idx + max_bars_to_rto)):
                if df['low'].iloc[i] <= entry:
                    rto_idx = i
                    reason = f"SMC OB RTO: SH @ {sweep.level:.2f}"
                    break

        # --- SECONDARY RTO: FVG Fallback (Fixed Look-Ahead Bias) ---
        if not rto_idx:
            target_fvg = None
            for fvg in fvgs:
                if fvg.direction == fvg_dir and target_event.confirm_idx <= fvg.c1_idx <= target_event.confirm_idx + 20:
                    target_fvg = fvg
                    break
            
            if target_fvg:
                # THE FIX: The FVG is only known when Candle 3 closes!
                fvg_known_idx = target_fvg.c3_idx 
                
                if is_short:
                    entry = target_fvg.bottom
                    sl = target_fvg.top + buffer
                    sl_dist = sl - entry
                    if sl_dist <= 0: continue
                    tp = entry - (sl_dist * min_rr)
                    
                    # We only start looking for the RTO AFTER Candle 3 closes
                    for i in range(fvg_known_idx + 1, min(len(df), fvg_known_idx + max_bars_to_rto)):
                        if df['high'].iloc[i] >= entry:
                            rto_idx = i
                            reason = f"SMC FVG RTO: SH @ {sweep.level:.2f}"
                            break
                else:
                    entry = target_fvg.top
                    sl = target_fvg.bottom - buffer
                    sl_dist = entry - sl
                    if sl_dist <= 0: continue
                    tp = entry + (sl_dist * min_rr)
                    
                    for i in range(fvg_known_idx + 1, min(len(df), fvg_known_idx + max_bars_to_rto)):
                        if df['low'].iloc[i] <= entry:
                            rto_idx = i
                            reason = f"SMC FVG RTO: SH @ {sweep.level:.2f}"
                            break

        if not rto_idx: continue
        stats["has_rto"] += 1

        signals.append(TradeSignal(
            side="SHORT" if is_short else "LONG",
            entry=entry,
            stop_loss=sl,
            take_profit=tp,
            rr_ratio=min_rr,
            sweep_idx=sweep.sweep_idx,
            ob_idx=ob_known_idx,
            rto_idx=rto_idx,
            reason=reason
        ))

    print(f"\n[DEBUG] SMC Funnel: Sweeps: {stats['sweeps']} -> BMS: {stats['has_bms']} -> OB: {stats['has_ob']} -> RTO: {stats['has_rto']}")
    return signals