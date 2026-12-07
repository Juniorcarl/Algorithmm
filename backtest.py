import pandas as pd
from market_data.candle_manager import CandleSeries
from analysis.market_structure import analyze
from analysis.liquidity import find_sweeps
from analysis.signal_engine import generate_signals


def run_backtest(df, label=""):
    structure = analyze(df)
    sweeps = find_sweeps(df, structure)
    signals = generate_signals(df, structure, sweeps)

    wins = losses = timeouts = 0
    total_r = 0.0

    for sig in signals:
        start_idx = sig.confirm_idx + 1
        end_idx = min(len(df), start_idx + 100)
        won = lost = False

        for i in range(start_idx, end_idx):
            high = df['high'].iloc[i]
            low = df['low'].iloc[i]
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
            timeouts += 1

    total = wins + losses
    wr = wins / total * 100 if total > 0 else 0
    pf = (wins * 5.0) / losses if losses > 0 else float('inf')

    print(f"\n{label}")
    print(f"  Signals:  {len(signals)}")
    print(f"  Wins:     {wins}   Losses: {losses}   Timeouts: {timeouts}")
    print(f"  Win Rate: {wr:.1f}%")
    print(f"  Total R:  {total_r:+.1f}R")
    print(f"  Profit Factor: {pf:.2f}")


if __name__ == "__main__":
    cs = CandleSeries.from_csv("XAUUSD_M5_LARGE.csv", "M5")
    df = cs.df
    mid = len(df) // 2

    print("="*70)
    print("📊 FINAL STRATEGY — Full Backtest")
    print("="*70)
    print("Rules: BUY_SIDE sweep → fast small break → SL $5 / TP 5R")
    print("Filters: bars≤10, drop≤8pts, hours {13,14,17,20}")

    run_backtest(df.iloc[:mid], "PART 1 (In-Sample)")
    run_backtest(df.iloc[mid:], "PART 2 (Out-of-Sample)")
    run_backtest(df,           "FULL DATASET")