import pandas as pd
from market_data.candle_manager import CandleSeries
from analysis.market_structure import analyze
from analysis.liquidity import find_sweeps
from analysis.fvg import find_moves, find_gaps
from analysis.orderblocks import find_order_blocks
from analysis.signal_engine import generate_signals

def run_backtest(df):
    print(f"Backtesting on {len(df)} candles...\n")
    
    structure = analyze(df)
    sweeps = find_sweeps(df, structure)
    moves = find_moves(df, structure)
    fvgs = find_gaps(df)
    obs = find_order_blocks(df, moves)
    
    # Create HTF (15-Min) Data
    df_htf = df.resample('15T').agg({
        'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last'
    }).dropna()
    
    print(f"Detected: {len(sweeps)} Sweeps | {len(obs)} Order Blocks | {len(fvgs)} FVGs\n")
    
    signals = generate_signals(df, structure, sweeps, obs, fvgs, df_htf=df_htf, min_rr=3.0)
    
    if not signals:
        print("❌ No signals were generated.")
        return

    wins = 0
    losses = 0
    open_trades = 0
    total_r = 0.0
    
    for sig in signals:
        start_check_idx = sig.fvg_idx + 2
        if start_check_idx >= len(df):
            open_trades += 1
            continue
            
        won = False
        lost = False
        
        for i in range(start_check_idx, len(df)):
            high = df['high'].iloc[i]
            low = df['low'].iloc[i]
            
            if sig.side == "LONG":
                if low <= sig.stop_loss:
                    lost = True
                    break
                if high >= sig.take_profit:
                    won = True
                    break
            elif sig.side == "SHORT":
                if high >= sig.stop_loss:
                    lost = True
                    break
                if low <= sig.take_profit:
                    won = True
                    break
                    
        if won:
            wins += 1
            total_r += sig.rr_ratio
        elif lost:
            losses += 1
            total_r -= 1.0
        else:
            open_trades += 1
            
    total_completed = wins + losses
    win_rate = (wins / total_completed * 100) if total_completed > 0 else 0
    profit_factor = (wins * 3.0) / losses if losses > 0 else float('inf')
    
    print("\n" + "="*40)
    print("📊 BACKTEST RESULTS")
    print("="*40)
    print(f"Total Signals Found:     {len(signals)}")
    print(f"Completed Trades:        {total_completed}")
    print(f"Open / Unresolved:       {open_trades}")
    print(f"Wins:                    {wins} ✅")
    print(f"Losses:                  {losses} ❌")
    print(f"Win Rate:                {win_rate:.1f}%")
    print(f"Total R Gained:          {total_r:.1f}R")
    print(f"Profit Factor:           {profit_factor:.2f}")
    print("="*40)

if __name__ == "__main__":
    print("Loading data...")
    cs = CandleSeries.from_csv("XAUUSD_M5.csv", "M5")
    df = cs.df.iloc[-5000:]
    run_backtest(df)