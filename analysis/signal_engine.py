"""
signal_engine.py - Links Structure + Sweeps + Real OBs + Real FVGs.
Now with HTF Bias and Premium/Discount filter.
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
    fvg_idx: int
    poi_idx: int
    reason: str

def generate_signals(
    df: pd.DataFrame,
    structure: StructureResult,
    sweeps: List[Sweep],
    order_blocks: List[OrderBlock],
    fvgs: List[FVG],
    df_htf: pd.DataFrame = None,  # <--- THIS IS THE NEW ARGUMENT
    min_rr: float = 3.0
) -> List[TradeSignal]:
    
    signals = []
    if len(df) == 0 or not sweeps:
        return signals

    # Pre-calculate HTF Trend if provided
    htf_trend = None
    if df_htf is not None and len(df_htf) > 0:
        from analysis.market_structure import analyze as analyze_htf
        htf_structure = analyze_htf(df_htf)
        htf_trend = htf_structure.trend
        print(f"[DEBUG] Higher Time Frame Trend: {htf_trend}")

    for sweep in sweeps:
        intended_side = "SHORT" if sweep.is_buy_side else "LONG"
        
        # --- HTF BIAS FILTER ---
        if htf_trend:
            if intended_side == "LONG" and htf_trend == "BEARISH":
                continue
            if intended_side == "SHORT" and htf_trend == "BULLISH":
                continue

        print(f"\n[DEBUG] Evaluating {sweep.side} sweep at idx {sweep.sweep_idx}, level {sweep.level:.2f}. Intended: {intended_side}")

        # --- 1. POI (OrderBlock) Check ---
        valid_poi = None
        poi_idx = -1
        
        for ob in order_blocks:
            try:
                ob_idx = df.index.get_loc(ob.known_at)
            except KeyError:
                continue
                
            if not (sweep.sweep_idx - 5 <= ob_idx <= sweep.sweep_idx + 20):
                continue

            is_bull_ob = ob.direction == "bullish"
            if intended_side == "LONG" and not is_bull_ob:
                continue
            if intended_side == "SHORT" and is_bull_ob:
                continue

            if ob.touched_at is not None:
                touched_idx = df.index.get_loc(ob.touched_at)
                if touched_idx < sweep.sweep_idx:
                    continue

            if intended_side == "LONG":
                if ob.bottom <= sweep.level <= ob.top:
                    print(f"  [POI] OK: Sweep tapped Bullish OB (idx {ob_idx}, {ob.bottom:.2f}-{ob.top:.2f})")
                    valid_poi = ob
                    poi_idx = ob_idx
                    break
            else: 
                if ob.bottom <= sweep.level <= ob.top:
                    print(f"  [POI] OK: Sweep tapped Bearish OB (idx {ob_idx}, {ob.bottom:.2f}-{ob.top:.2f})")
                    valid_poi = ob
                    poi_idx = ob_idx
                    break

        if not valid_poi:
            print("  [REJECT] No valid POI found.")
            continue

        # --- 2. Confirmation FVG Check ---
        confirmation_fvg = None
        fvg_idx = -1
        
        for fvg in fvgs:
            is_bull_fvg = fvg.direction == "UP"
            if intended_side == "LONG" and not is_bull_fvg:
                continue
            if intended_side == "SHORT" and is_bull_fvg:
                continue

            if not (sweep.sweep_idx - 2 <= fvg.c1_idx <= sweep.sweep_idx + 15):
                continue
                
            if not fvg.alive_at(fvg.c3_idx):
                continue

            print(f"  [FVG] OK: Found Confirmation FVG at idx {fvg.c1_idx}")
            confirmation_fvg = fvg
            fvg_idx = fvg.c1_idx
            break

        if not confirmation_fvg:
            print("  [REJECT] No valid confirmation FVG found.")
            continue

        # --- 3. Premium/Discount Check & R:R ---
        recent_high = df['high'].iloc[max(0, sweep.sweep_idx-50):sweep.sweep_idx].max()
        recent_low = df['low'].iloc[max(0, sweep.sweep_idx-50):sweep.sweep_idx].min()
        equilibrium = (recent_high + recent_low) / 2

        if intended_side == "LONG" and sweep.level > equilibrium:
            print("  [REJECT] Premium/Discount: LONG setup is in Premium zone (above 50%).")
            continue
        if intended_side == "SHORT" and sweep.level < equilibrium:
            print("  [REJECT] Premium/Discount: SHORT setup is in Discount zone (below 50%).")
            continue

        buffer = 0.05 
        
        if intended_side == "LONG":
            entry = confirmation_fvg.top
            stop_loss = sweep.level - buffer
            sl_distance = entry - stop_loss
            if sl_distance <= 0: continue
            take_profit = entry + (sl_distance * min_rr)
        else:
            entry = confirmation_fvg.bottom
            stop_loss = sweep.level + buffer
            sl_distance = stop_loss - entry
            if sl_distance <= 0: continue
            take_profit = entry - (sl_distance * min_rr)

        print(f"  [SUCCESS] Signal generated! Entry: {entry}, SL: {stop_loss}, TP: {take_profit}")
        
        signals.append(TradeSignal(
            side=intended_side,
            entry=entry,
            stop_loss=stop_loss,
            take_profit=take_profit,
            rr_ratio=abs(take_profit - entry) / abs(entry - stop_loss),
            sweep_idx=sweep.sweep_idx,
            fvg_idx=fvg_idx,
            poi_idx=poi_idx,
            reason=f"Sweep of {sweep.side} into POI, confirmed by FVG."
        ))

    return signals