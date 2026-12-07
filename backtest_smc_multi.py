import pandas as pd
from market_data.candle_manager import CandleSeries
from analysis.market_structure import analyze
from analysis.liquidity import find_sweeps
from analysis.fvg import find_moves
from analysis.orderblocks import find_order_blocks
from analysis.signal_engine import generate_signals

def run_smc_on_asset(filename, label, timeframe="M5"):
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
    
    # 1:5 RR
    signals = generate_signals(df, structure, sweeps, obs, min_rr=5.0)
    
    if not signals:
        print("❌ No valid SMC setups found.")
        return

    wins, losses, timeouts, total_r = 0, 0, 0, 0.0
    longs, shorts = 0, 0
    
    for sig in signals:
        start_check_idx = sig.rto_idx + 1
        # INCREASED TIMEOUT: 500 candles (approx 1.5 days on M5)
        end_check_idx = min(len(df), start_check_idx + 500) 
        
        if sig.side == "LONG": longs += 1
        else: shorts += 1
        
        won, lost = False, False
        
        for i in range(start_check_idx, end_check_idx):
            high = df['high'].iloc[i]
            low = df['low'].iloc[i]
            
            if sig.side == "SHORT":
                if high >= sig.stop_loss: lost = True; break
                if low <= sig.take_profit: won = True; break
            else:
                if low <= sig.stop_loss: lost = True; break
                if high >= sig.take_profit: won = True; break
                
        if won: 
            wins += 1
            total_r += 5.0
        elif lost: 
            losses += 1
            total_r -= 1.0
        else: 
            # TIMEOUT FIX: Calculate actual R at the end of the timeout
            timeouts += 1
            last_close = df['close'].iloc[end_check_idx - 1]
            risk = abs(sig.entry - sig.stop_loss)
            
            if sig.side == "SHORT":
                actual_r = (sig.entry - last_close) / risk
            else:
                actual_r = (last_close - sig.entry) / risk
                
            total_r += actual_r

    # Print Results
    total = wins + losses
    wr = (wins / total * 100) if total > 0 else 0
    # PF now uses total R instead of assuming wins are 5R and losses are 1R
    gross_win = total_r if total_r > 0 else 0
    gross_loss = abs(total_r) if total_r < 0 else 1
    pf = (gross_win / gross_loss) if gross_loss > 0 else float('inf')
    
    print(f"Longs: {longs} | Shorts: {shorts}")
    print(f"Wins: {wins} | Losses: {losses} | Timeouts: {timeouts}")
    print(f"Win Rate: {wr:.1f}%")
    print(f"Total R:  {total_r:+.1f}R (Includes timeouts at market price)")
    print(f"Profit Factor: {pf:.2f}")

if __name__ == "__main__":
    print("🚀 MULTI-ASSET PURE SMC BACKTEST (1:5 RR, Realistic Timeouts)")
    
    run_smc_on_asset("EURUSD_M5.csv", "Euro (EURUSD)", "M5")
    run_smc_on_asset("NAS100_M5.csv", "Nasdaq (NAS100)", "M5")
    run_smc_on_asset("BTCUSD_M5.csv", "Bitcoin (BTCUSD)", "M5")