import pandas as pd
from market_data.candle_manager import CandleSeries
from analysis.market_structure import analyze
from analysis.liquidity import find_sweeps
from analysis.fvg import find_moves
from analysis.orderblocks import find_order_blocks
from analysis.signal_engine import generate_signals

def run_smc_on_asset(filename, label, timeframe="M5"):
    print(f"\n{'='*70}")
    print(f"🌍 Loading {label} ({timeframe})...")
    print(f"{'='*70}")
    
    try:
        cs = CandleSeries.from_csv(filename, timeframe)
        df = cs.df
    except FileNotFoundError:
        print(f"❌ File {filename} not found. Make sure you ran the download script.")
        return
    
    # 1. Run Detectors
    structure = analyze(df)
    sweeps = find_sweeps(df, structure)
    moves = find_moves(df, structure)
    obs = find_order_blocks(df, moves)
    
    print(f"Detected: {len(sweeps)} Sweeps | {len(structure.events)} BMS | {len(obs)} OBs")
    
    # 2. Generate Signals (1:5 RR, Structural Stop Loss)
    signals = generate_signals(df, structure, sweeps, obs, min_rr=5.0)
    
    if not signals:
        print("❌ No valid SMC setups found.")
        return

    wins, losses, timeouts = 0, 0, 0
    total_r = 0.0
    gross_profit = 0.0
    gross_loss = 0.0
    longs, shorts = 0, 0
    
    # 3. Simulate Trades
    for sig in signals:
        start_check_idx = sig.rto_idx + 1
        
        # 500 candle timeout (approx 1.5 days on M5)
        end_check_idx = min(len(df), start_check_idx + 500) 
        
        if sig.side == "LONG": 
            longs += 1
        else: 
            shorts += 1
        
        won, lost = False, False
        
        for i in range(start_check_idx, end_check_idx):
            high = df['high'].iloc[i]
            low = df['low'].iloc[i]
            
            if sig.side == "SHORT":
                if high >= sig.stop_loss: 
                    lost = True
                    break
                if low <= sig.take_profit: 
                    won = True
                    break
            else:
                if low <= sig.stop_loss: 
                    lost = True
                    break
                if high >= sig.take_profit: 
                    won = True
                    break
                
        # 4. Tally Results
        if won: 
            wins += 1
            total_r += 5.0
            gross_profit += 5.0
        elif lost: 
            losses += 1
            total_r -= 1.0
            gross_loss += 1.0
        else: 
            # TIMEOUT: Calculate actual R at the end of the timeout
            timeouts += 1
            last_close = df['close'].iloc[end_check_idx - 1]
            risk = abs(sig.entry - sig.stop_loss)
            
            if sig.side == "SHORT":
                actual_r = (sig.entry - last_close) / risk
            else:
                actual_r = (last_close - sig.entry) / risk
                
            total_r += actual_r
            
            # Add to gross profit/loss for accurate Profit Factor
            if actual_r > 0:
                gross_profit += actual_r
            else:
                gross_loss += abs(actual_r)

    # 5. Calculate Final Metrics
    total_closed = wins + losses + timeouts
    wr = (wins / total_closed * 100) if total_closed > 0 else 0
    
    # Correct Profit Factor = Gross Profit / Gross Loss
    pf = (gross_profit / gross_loss) if gross_loss > 0 else float('inf')
    
    print(f"Longs: {longs} | Shorts: {shorts}")
    print(f"Wins: {wins} | Losses: {losses} | Timeouts: {timeouts}")
    print(f"Total Trades: {total_closed}")
    print(f"Win Rate: {wr:.1f}%")
    print(f"Total R:  {total_r:+.1f}R")
    print(f"Profit Factor: {pf:.2f}")
    print("="*70)

if __name__ == "__main__":
    print("🚀 ULTIMATE 2-YEAR M5 BACKTEST (Pure SMC 1:5 RR)")
    
    # Test the new 2-Year files
    run_smc_on_asset("XAUUSD_M5_2YEAR.csv", "Gold (2-Year)", "M5")
    run_smc_on_asset("BTCUSD_M5_2YEAR.csv", "Bitcoin (2-Year)", "M5")