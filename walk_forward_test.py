import pandas as pd
from market_data.candle_manager import CandleSeries
from analysis.market_structure import analyze
from analysis.liquidity import find_sweeps
from analysis.signal_engine import generate_signals

def test_period(df, label):
    structure = analyze(df)
    sweeps = find_sweeps(df, structure)
    signals = generate_signals(df, structure, sweeps, min_rr=5.0)
    
    wins = 0
    losses = 0
    total_r = 0.0
    taken = 0
    
    for sig in signals:
        if sig.side != "SHORT": continue
        fill_time = df.index[sig.confirm_idx]
        if not (13 <= fill_time.hour < 21): continue

        taken += 1
        start_check_idx = sig.confirm_idx + 1
        end_check_idx = min(len(df), start_check_idx + 100)
        
        won = False
        lost = False
        
        for i in range(start_check_idx, end_check_idx):
            high = df['high'].iloc[i]
            low = df['low'].iloc[i]
            if high >= sig.stop_loss:
                lost = True; break
            if low <= sig.take_profit:
                won = True; break
                    
        if won:
            wins += 1
            total_r += sig.rr_ratio
        elif lost:
            losses += 1
            total_r -= 1.0
            
    pf = (wins * 5.0) / losses if losses > 0 else float('inf')
    wr = (wins / (wins + losses) * 100) if (wins + losses) > 0 else 0
    
    print(f"\n--- {label} ({len(df)} candles) ---")
    print(f"Trades: {taken} | Wins: {wins} | Losses: {losses}")
    print(f"Win Rate: {wr:.1f}% | Total R: {total_r:.1f}R | Profit Factor: {pf:.2f}")

if __name__ == "__main__":
    cs = CandleSeries.from_csv("XAUUSD_M5_LARGE.csv", "M5")
    df = cs.df
    
    # Split the data in half chronologically
    mid = len(df) // 2
    df_part1 = df.iloc[:mid]
    df_part2 = df.iloc[mid:]
    
    test_period(df_part1, "PART 1 (In-Sample / First 30 Days)")
    test_period(df_part2, "PART 2 (Out-of-Sample / Second 30 Days)")