import pandas as pd
from market_data.candle_manager import CandleSeries
from analysis.market_structure import analyze
from analysis.liquidity import find_sweeps
from analysis.fvg import find_moves, find_gaps
from analysis.orderblocks import find_order_blocks
from analysis.signal_engine import generate_signals

def resample_to_15m(df):
    return df.resample('15min').agg({
        'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last', 'volume': 'sum'
    }).dropna()

def test_asset(filename, label, target_rr):
    cs = CandleSeries.from_csv(filename, "M5")
    df = resample_to_15m(cs.df)
    
    structure = analyze(df)
    sweeps = find_sweeps(df, structure)
    moves = find_moves(df, structure)
    obs = find_order_blocks(df, moves)
    fvgs = find_gaps(df) # <--- Extract FVGs
    
    signals = generate_signals(df, structure, sweeps, obs, fvgs, min_rr=target_rr)
    
    if not signals: return

    wins, losses, timeouts, total_r = 0, 0, 0, 0.0
    for sig in signals:
        start_check_idx = sig.rto_idx + 1
        end_check_idx = min(len(df), start_check_idx + 500)
        won, lost = False, False
        for i in range(start_check_idx, end_check_idx):
            high, low = df['high'].iloc[i], df['low'].iloc[i]
            if sig.side == "SHORT":
                if high >= sig.stop_loss: lost = True; break
                if low <= sig.take_profit: won = True; break
            else:
                if low <= sig.stop_loss: lost = True; break
                if high >= sig.take_profit: won = True; break
                
        if won: wins += 1; total_r += target_rr
        elif lost: losses += 1; total_r -= 1.0
        else: 
            timeouts += 1
            last_close = df['close'].iloc[end_check_idx - 1]
            risk = abs(sig.entry - sig.stop_loss)
            actual_r = (sig.entry - last_close)/risk if sig.side == "SHORT" else (last_close - sig.entry)/risk
            total_r += actual_r

    total = wins + losses + timeouts
    wr = (wins / total * 100) if total > 0 else 0
    pf = (wins * target_rr) / losses if losses > 0 else float('inf')
    
    print(f"{label:15s} | 1:{target_rr:<4} | Trades: {total:<3} | WR: {wr:>5.1f}% | Total R: {total_r:>+6.1f}R | PF: {pf:.2f}")

if __name__ == "__main__":
    print("🧪 M15 BACKTEST (OB RTO + FVG Fallback)")
    print("="*80)
    print(f"{'Asset':<15} | {'R:R':<6} | {'Trades':<10} | {'Win Rate':<10} | {'Total R':<12} | {'PF'}")
    print("-" * 80)
    
    test_asset("BTCUSD_M5_2YEAR.csv", "Bitcoin", 3.0)
    test_asset("BTCUSD_M5_2YEAR.csv", "Bitcoin", 5.0)
    print("\n--- Gold (60-Day) ---")
    test_asset("XAUUSD_M5_LARGE.csv", "Gold", 3.0)
    test_asset("XAUUSD_M5_LARGE.csv", "Gold", 5.0)