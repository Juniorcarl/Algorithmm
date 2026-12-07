import pandas as pd
from market_data.candle_manager import CandleSeries
from analysis.market_structure import analyze
from analysis.liquidity import find_sweeps
from analysis.fvg import find_moves
from analysis.orderblocks import find_order_blocks
from analysis.signal_engine import generate_signals

def run_smc_with_be(filename, label, timeframe="M5"):
    print(f"\n{'='*60}")
    print(f"🌍 Loading {label} ({timeframe})...")
    print(f"{'='*60}")
    
    try:
        cs = CandleSeries.from_csv(filename, timeframe)
        df = cs.df
    except FileNotFoundError:
        print(f"❌ File {filename} not found. Skipping.")
        return
    
    structure = analyze(df)
    sweeps = find_sweeps(df, structure)
    moves = find_moves(df, structure)
    obs = find_order_blocks(df, moves)
    
    print(f"Detected: {len(sweeps)} Sweeps | {len(structure.events)} BMS | {len(obs)} OBs")
    
    signals = generate_signals(df, structure, sweeps, obs, min_rr=5.0)
    
    if not signals:
        print("❌ No valid SMC setups found.")
        return

    wins, losses, be_hits, timeouts = 0, 0, 0, 0
    total_r = 0.0
    
    for sig in signals:
        start_check_idx = sig.rto_idx + 1
        end_check_idx = min(len(df), start_check_idx + 500)
        
        won, lost, hit_be = False, False, False
        current_sl = sig.stop_loss
        risk = abs(sig.entry - sig.stop_loss)
        
        # Calculate the 3R Breakeven Trigger Level
        if sig.side == "SHORT":
            be_trigger = sig.entry - (risk * 3.0) # <--- CHANGED TO 3.0
        else:
            be_trigger = sig.entry + (risk * 3.0) # <--- CHANGED TO 3.0
        
        for i in range(start_check_idx, end_check_idx):
            high = df['high'].iloc[i]
            low = df['low'].iloc[i]
            
            # --- Check Stop Loss FIRST (Conservative) ---
            if sig.side == "SHORT":
                if high >= current_sl:
                    if hit_be: 
                        be_hits += 1 
                    else: 
                        lost = True
                    break
            else:
                if low <= current_sl:
                    if hit_be: 
                        be_hits += 1
                    else: 
                        lost = True
                    break
                    
            # --- Check Take Profit ---
            if sig.side == "SHORT":
                if low <= sig.take_profit:
                    won = True
                    break
            else:
                if high >= sig.take_profit:
                    won = True
                    break
                    
            # --- Check 3R Breakeven Trigger ---
            if not hit_be:
                if sig.side == "SHORT" and low <= be_trigger:
                    hit_be = True
                    current_sl = sig.entry 
                elif sig.side == "LONG" and high >= be_trigger:
                    hit_be = True
                    current_sl = sig.entry 
                
        if won: 
            wins += 1
            total_r += 5.0
        elif lost: 
            losses += 1
            total_r -= 1.0
        elif hit_be:
            total_r += 0.0
        else: 
            timeouts += 1
            last_close = df['close'].iloc[end_check_idx - 1]
            if sig.side == "SHORT":
                actual_r = (sig.entry - last_close) / risk
            else:
                actual_r = (last_close - sig.entry) / risk
            total_r += actual_r

    total = wins + losses + be_hits
    wr = (wins / total * 100) if total > 0 else 0
    
    print(f"Wins: {wins} | Losses: {losses} | Breakevens: {be_hits} | Timeouts: {timeouts}")
    print(f"Win Rate: {wr:.1f}% (Excluding BE)")
    print(f"Total R:  {total_r:+.1f}R")
    print("="*60)

if __name__ == "__main__":
    print("🧪 SMC TRADE MANAGEMENT TRIAL: Move SL to BE at 1:3")
    
    run_smc_with_be("XAUUSD_M5_LARGE.csv", "Gold (XAUUSD)")
    run_smc_with_be("BTCUSD_M5.csv", "Bitcoin (BTCUSD)")