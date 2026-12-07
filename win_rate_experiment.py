import pandas as pd
from market_data.candle_manager import CandleSeries
from analysis.market_structure import analyze
from analysis.liquidity import find_sweeps
from analysis.signal_engine import generate_signals

def simulate_trade(df, sig, variant):
    start_idx = sig.confirm_idx + 1
    end_idx = min(len(df), start_idx + 100)
    
    entry = sig.entry
    sl = sig.stop_loss
    tp = sig.take_profit
    risk = abs(entry - sl)  # 5.0
    
    sl_moved_to_be = False
    be_trigger_r = None
    if variant == "be_at_2r": be_trigger_r = 2.0
    elif variant == "be_at_3r": be_trigger_r = 3.0
    
    for i in range(start_idx, end_idx):
        high = df['high'].iloc[i]
        low = df['low'].iloc[i]
        
        # --- 1. Check Stop Loss FIRST (conservative) ---
        if high >= sl:
            if sl_moved_to_be:
                return "breakeven", 0.0
            return "loss", -1.0
            
        # --- 2. Check Take Profit ---
        if low <= tp:
            return "win", 5.0
            
        # --- 3. Check the BE trigger ---
        if be_trigger_r is not None and not sl_moved_to_be:
            trigger_level = entry - (risk * be_trigger_r)
            if low <= trigger_level:
                sl = entry  # Move SL to Breakeven
                sl_moved_to_be = True
                
    return "timeout", 0.0

def run_variant(df, signals, variant):
    wins, losses, be, timeouts = 0, 0, 0, 0
    total_r = 0.0
    
    for sig in signals:
        fill_time = df.index[sig.confirm_idx]
        if not (13 <= fill_time.hour < 21):
            continue
        
        result, r = simulate_trade(df, sig, variant)
        total_r += r
        if result == "win": wins += 1
        elif result == "loss": losses += 1
        elif result == "breakeven": be += 1
        else: timeouts += 1
        
    total = wins + losses + be + timeouts
    if total == 0:
        return None
    win_rate = (wins / total) * 100
    be_rate = (be / total) * 100
    
    print(f"{variant:15s} | Trades: {total:3d} | Wins: {wins:2d} | Loss: {losses:2d} | BE: {be:2d} | WR: {win_rate:5.1f}% | BE%: {be_rate:5.1f}% | Total R: {total_r:5.1f}")

if __name__ == "__main__":
    cs = CandleSeries.from_csv("XAUUSD_M5_LARGE.csv", "M5")
    df = cs.df
    
    structure = analyze(df)
    sweeps = find_sweeps(df, structure)
    signals = generate_signals(df, structure, sweeps, min_rr=5.0)
    
    print("="*105)
    print("🧪 TRADE MANAGEMENT EXPERIMENTS")
    print("="*105)
    print("Variant         | Trades | Wins | Loss | BE | WR (5R) | BE%   | Total R")
    print("-"*105)
    
    run_variant(df, signals, "baseline")
    run_variant(df, signals, "be_at_2r")
    run_variant(df, signals, "be_at_3r")