import pandas as pd
import numpy as np
from market_data.candle_manager import CandleSeries
from analysis.market_structure import analyze
from analysis.liquidity import find_sweeps

def calculate_atr(df, period=14):
    high, low, close = df['high'], df['low'], df['close']
    tr = np.maximum(high - low, 
                    np.maximum(abs(high - close.shift()), abs(low - close.shift())))
    return tr.rolling(period).mean()

def run_h1_backtest(filename="XAUUSD_H1_HISTORY.csv"):
    cs = CandleSeries.from_csv(filename, "H1")
    df = cs.df
    df['atr'] = calculate_atr(df)
    
    structure = analyze(df)
    sweeps = find_sweeps(df, structure)
    
    print("="*80)
    print("📊 2-YEAR HISTORICAL BACKTEST (1-Hour Timeframe)")
    print("="*80)
    
    wins, losses, timeouts = 0, 0, 0
    total_r = 0.0
    
    for sweep in sweeps:
        if not sweep.is_buy_side: continue # Shorts only
        
        sweep_idx = sweep.sweep_idx
        atr = df['atr'].iloc[sweep_idx]
        if pd.isna(atr) or atr == 0: continue
        
        # Find break candle (close below swept level)
        fill_idx = None
        for i in range(sweep_idx + 1, min(len(df), sweep_idx + 10)):
            if df['close'].iloc[i] < sweep.level:
                fill_idx = i
                break
                
        if fill_idx is None: continue
        
        entry = float(df['close'].iloc[fill_idx])
        entry_time = df.index[fill_idx]
        sweep_high = float(df['high'].iloc[sweep_idx])
        break_drop = sweep_high - entry
        
        # ATR-Adapted Filters
        # In M5, we used $5 SL (~2x ATR) and $8 drop (~3x ATR)
        if break_drop > (3.0 * atr): continue # Too big, we are chasing
        if not (13 <= entry_time.hour < 21): continue # NY Session
        
        sl = entry + (2.0 * atr)
        tp = entry - (10.0 * atr) # 5R target
        
        # Simulate
        won, lost = False, False
        for i in range(fill_idx + 1, min(len(df), fill_idx + 100)):
            high = df['high'].iloc[i]
            low = df['low'].iloc[i]
            if high >= sl: lost = True; break
            if low <= tp: won = True; break
            
        if won:
            wins += 1
            total_r += 5.0
        elif lost:
            losses += 1
            total_r -= 1.0
        else:
            timeouts += 1

    total = wins + losses
    wr = (wins / total * 100) if total > 0 else 0
    pf = (wins * 5.0) / losses if losses > 0 else float('inf')
    
    print(f"Total Sweeps Analyzed: {len(sweeps)}")
    print(f"Valid Trades Taken:    {total + timeouts}")
    print(f"Wins:                  {wins}")
    print(f"Losses:                {losses}")
    print(f"Timeouts:              {timeouts}")
    print(f"Win Rate:              {wr:.1f}%")
    print(f"Total R:               {total_r:+.1f}R")
    print(f"Profit Factor:         {pf:.2f}")
    print("="*80)

if __name__ == "__main__":
    run_h1_backtest()