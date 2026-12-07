"""
filter_experiment.py - Test which filters actually improve results.

Runs the winning strategy with progressively more filters, split by
Part 1 (in-sample) and Part 2 (out-of-sample), to detect overfitting.
"""
import pandas as pd
from market_data.candle_manager import CandleSeries
from analysis.market_structure import analyze
from analysis.liquidity import find_sweeps
from analysis.signal_engine import generate_signals


def analyze_trade(df, sig):
    """Return enriched info about one trade's entry and outcome."""
    entry = sig.entry
    sl = sig.stop_loss
    tp = sig.take_profit
    risk = abs(entry - sl)

    sweep_high = float(df['high'].iloc[sig.sweep_idx])
    entry_time = df.index[sig.confirm_idx]

    diag = {
        "entry_time": entry_time,
        "hour": entry_time.hour,
        "sweep_to_entry_bars": sig.confirm_idx - sig.sweep_idx,
        "break_drop": sweep_high - entry,
        "result": "timeout",
        "r": 0.0,
    }

    start_idx = sig.confirm_idx + 1
    end_idx = min(len(df), start_idx + 100)
    for i in range(start_idx, end_idx):
        high = df['high'].iloc[i]
        low = df['low'].iloc[i]
        if high >= sl:
            diag["result"] = "loss"
            diag["r"] = -1.0
            return diag
        if low <= tp:
            diag["result"] = "win"
            diag["r"] = 5.0
            return diag

    return diag


def evaluate(df, filter_fn, label):
    structure = analyze(df)
    sweeps = find_sweeps(df, structure)
    signals = generate_signals(df, structure, sweeps, min_rr=5.0)

    trades = []
    for sig in signals:
        diag = analyze_trade(df, sig)
        if filter_fn(diag):
            trades.append(diag)

    if not trades:
        print(f"  {label:35s} | 0 trades")
        return

    tdf = pd.DataFrame(trades)
    wins = (tdf["result"] == "win").sum()
    losses = (tdf["result"] == "loss").sum()
    total_r = tdf["r"].sum()
    total = wins + losses
    wr = wins / total * 100 if total > 0 else 0
    pf = (wins * 5.0) / losses if losses > 0 else float('inf')

    print(f"  {label:35s} | {total:3d} trades | {wins:2d}W {losses:2d}L | "
          f"WR {wr:5.1f}% | PF {pf:5.2f} | Total R {total_r:+6.1f}")


def run_suite(df, part_label):
    print(f"\n{'='*110}")
    print(f"  {part_label}  ({len(df)} candles)")
    print(f"{'='*110}")
    print(f"  {'Filter':35s} | Trades    | W/L  | WR      | PF    | Total R")
    print(f"  {'-'*105}")

    # Baseline: NY session only (13-20)
    evaluate(df, lambda d: 13 <= d["hour"] < 21, "Baseline: NY session only")

    # + Fast break filter
    evaluate(df, lambda d: 13 <= d["hour"] < 21 and d["sweep_to_entry_bars"] <= 10,
             "+ Fast break (≤10 bars)")

    # + Small drop filter
    evaluate(df, lambda d: 13 <= d["hour"] < 21 and d["break_drop"] <= 8.0,
             "+ Small drop (≤8 pts)")

    # + Dead-zone time filter
    evaluate(df, lambda d: d["hour"] in (13, 14, 17, 20),
             "+ Time filter (13,14,17,20 only)")

    # Combos
    evaluate(df, lambda d: 13 <= d["hour"] < 21
                        and d["sweep_to_entry_bars"] <= 10
                        and d["break_drop"] <= 8.0,
             "Fast break + Small drop")

    evaluate(df, lambda d: d["hour"] in (13, 14, 17, 20)
                        and d["sweep_to_entry_bars"] <= 10
                        and d["break_drop"] <= 8.0,
             "ALL THREE filters")


if __name__ == "__main__":
    cs = CandleSeries.from_csv("XAUUSD_M5_LARGE.csv", "M5")
    df = cs.df
    mid = len(df) // 2

    print("="*110)
    print("🧪 FILTER EXPERIMENT — What actually improves the strategy?")
    print("="*110)

    run_suite(df.iloc[:mid], "PART 1 (In-Sample)")
    run_suite(df.iloc[mid:], "PART 2 (Out-of-Sample)")

    print(f"\n{'='*110}")
    print("  ⚠️  With only 26 trades total, every 'improvement' here needs")
    print("     confirmation on MORE data. If a filter helps Part 2 but NOT")
    print("     Part 1, it is overfitting. Look for filters that help BOTH.")
    print(f"{'='*110}")