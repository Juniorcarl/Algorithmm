"""
loss_analysis.py - Forensic analysis of every losing trade.

For each NY-session SHORT trade, track:
  - Max Favorable Excursion (MFE) before SL was hit
  - Whether price ever reached 1R, 2R, 3R, 4R before stopping out
  - Time to hit SL
  - Sweep characteristics (how big was the sweep, how far did price break before entry)
  - Hour of day
  - Day of week

Then group losses by pattern to find the "worst offenders."
"""
import pandas as pd
from market_data.candle_manager import CandleSeries
from analysis.market_structure import analyze
from analysis.liquidity import find_sweeps
from analysis.signal_engine import generate_signals


def analyze_trade_forensics(df, sig):
    """Return detailed diagnostics for one trade."""
    start_idx = sig.confirm_idx + 1
    end_idx = min(len(df), start_idx + 100)

    entry = sig.entry
    sl = sig.stop_loss
    tp = sig.take_profit
    risk = abs(entry - sl)  # 5.0

    max_low = float('inf')
    max_profit_r = 0.0
    reached_1r = reached_2r = reached_3r = reached_4r = False
    resolved = "timeout"
    bars_to_result = end_idx - start_idx

    for i in range(start_idx, end_idx):
        high = df['high'].iloc[i]
        low = df['low'].iloc[i]

        # Track MFE (for SHORT: how far low went below entry)
        if low < max_low:
            max_low = low
            max_profit_r = (entry - low) / risk

        if max_profit_r >= 1.0: reached_1r = True
        if max_profit_r >= 2.0: reached_2r = True
        if max_profit_r >= 3.0: reached_3r = True
        if max_profit_r >= 4.0: reached_4r = True

        # SL is checked FIRST (conservative)
        if high >= sl:
            resolved = "loss"
            bars_to_result = i - start_idx
            break
        if low <= tp:
            resolved = "win"
            bars_to_result = i - start_idx
            break

    # Sweep characteristics
    sweep_high = float(df['high'].iloc[sig.sweep_idx])
    entry_time = df.index[sig.confirm_idx]
    sweep_time = df.index[sig.sweep_idx]
    bars_sweep_to_entry = sig.confirm_idx - sig.sweep_idx
    sweep_to_entry_drop = sweep_high - entry  # how far price fell before entry

    return {
        "entry_time": entry_time,
        "hour": entry_time.hour,
        "weekday": entry_time.day_name(),
        "sweep_high": sweep_high,
        "entry": entry,
        "sl": sl,
        "tp": tp,
        "sweep_to_entry_bars": bars_sweep_to_entry,
        "sweep_to_entry_drop": sweep_to_entry_drop,
        "result": resolved,
        "bars_to_result": bars_to_result,
        "max_profit_r": round(max_profit_r, 2),
        "reached_1r": reached_1r,
        "reached_2r": reached_2r,
        "reached_3r": reached_3r,
        "reached_4r": reached_4r,
    }


def main():
    cs = CandleSeries.from_csv("XAUUSD_M5_LARGE.csv", "M5")
    df = cs.df

    structure = analyze(df)
    sweeps = find_sweeps(df, structure)
    signals = generate_signals(df, structure, sweeps, min_rr=5.0)

    rows = []
    for sig in signals:
        fill_time = df.index[sig.confirm_idx]
        if not (13 <= fill_time.hour < 21):
            continue  # NY session only
        rows.append(analyze_trade_forensics(df, sig))

    df_diag = pd.DataFrame(rows)
    losses = df_diag[df_diag["result"] == "loss"].copy()
    wins = df_diag[df_diag["result"] == "win"].copy()

    print("=" * 100)
    print(f"📊 FORENSIC ANALYSIS — {len(df_diag)} total trades ({len(wins)} wins, {len(losses)} losses)")
    print("=" * 100)

    # ============================================================
    # 1. What were the losses doing BEFORE they died?
    # ============================================================
    print("\n" + "=" * 100)
    print("🔍 1. WHAT WERE THE LOSSES DOING BEFORE THEY HIT SL?")
    print("=" * 100)

    loss_patterns = {
        "Immediate reversal (never reached 1R)": (losses["reached_1r"] == False).sum(),
        "Reached 1R but not 2R": ((losses["reached_1r"]) & (~losses["reached_2r"])).sum(),
        "Reached 2R but not 3R": ((losses["reached_2r"]) & (~losses["reached_3r"])).sum(),
        "Reached 3R but not 4R": ((losses["reached_3r"]) & (~losses["reached_4r"])).sum(),
        "Reached 4R (gave back big profit)": (losses["reached_4r"]).sum(),
    }
    for label, count in loss_patterns.items():
        pct = (count / len(losses) * 100) if len(losses) > 0 else 0
        bar = "█" * int(pct / 2)
        print(f"  {label:45s} {count:3d} ({pct:5.1f}%) {bar}")

    # ============================================================
    # 2. Time-to-loss distribution
    # ============================================================
    print("\n" + "=" * 100)
    print("⏱️  2. HOW FAST DO LOSSES DIE?")
    print("=" * 100)
    bins = [0, 5, 15, 30, 60, 100]
    labels = ["0-5 bars (25m)", "5-15 bars (75m)", "15-30 bars (2.5h)", "30-60 bars (5h)", "60-100 bars (8h)"]
    for label, lo, hi in zip(labels, bins[:-1], bins[1:]):
        count = ((losses["bars_to_result"] >= lo) & (losses["bars_to_result"] < hi)).sum()
        pct = (count / len(losses) * 100) if len(losses) > 0 else 0
        print(f"  {label:25s} {count:3d} ({pct:5.1f}%)")

    # ============================================================
    # 3. Loss rate by hour of day
    # ============================================================
    print("\n" + "=" * 100)
    print("🕐 3. LOSS RATE BY HOUR (NY SESSION)")
    print("=" * 100)
    print(f"  {'Hour':<8} {'Trades':<8} {'Wins':<6} {'Losses':<8} {'Win Rate':<10}")
    for hour in sorted(df_diag["hour"].unique()):
        subset = df_diag[df_diag["hour"] == hour]
        w = (subset["result"] == "win").sum()
        l = (subset["result"] == "loss").sum()
        total = w + l
        if total == 0:
            continue
        wr = w / total * 100
        print(f"  {hour:02d}:00    {total:<8} {w:<6} {l:<8} {wr:5.1f}%")

    # ============================================================
    # 4. Loss rate by weekday
    # ============================================================
    print("\n" + "=" * 100)
    print("📅 4. LOSS RATE BY WEEKDAY")
    print("=" * 100)
    print(f"  {'Day':<12} {'Trades':<8} {'Wins':<6} {'Losses':<8} {'Win Rate':<10}")
    for day in ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]:
        subset = df_diag[df_diag["weekday"] == day]
        w = (subset["result"] == "win").sum()
        l = (subset["result"] == "loss").sum()
        total = w + l
        if total == 0:
            print(f"  {day:<12} {0:<8} {'-':<6} {'-':<8} {'-':<10}")
            continue
        wr = w / total * 100
        print(f"  {day:<12} {total:<8} {w:<6} {l:<8} {wr:5.1f}%")

    # ============================================================
    # 5. Sweep size vs outcome
    # ============================================================
    print("\n" + "=" * 100)
    print("📏 5. DOES THE SIZE OF THE BREAK MATTER? (sweep_high → entry drop)")
    print("=" * 100)
    if len(wins) > 0 and len(losses) > 0:
        print(f"  Wins   — Avg break drop: {wins['sweep_to_entry_drop'].mean():.2f} points")
        print(f"  Losses — Avg break drop: {losses['sweep_to_entry_drop'].mean():.2f} points")
        print(f"\n  Wins   — Avg bars sweep→entry: {wins['sweep_to_entry_bars'].mean():.1f}")
        print(f"  Losses — Avg bars sweep→entry: {losses['sweep_to_entry_bars'].mean():.1f}")

    # ============================================================
    # 6. Print every losing trade (raw data)
    # ============================================================
    print("\n" + "=" * 100)
    print("📋 6. FULL LIST OF LOSING TRADES (sorted by max favorable excursion)")
    print("=" * 100)
    display_cols = ["entry_time", "hour", "weekday", "sweep_to_entry_bars",
                    "sweep_to_entry_drop", "bars_to_result", "max_profit_r"]
    print(losses.sort_values("max_profit_r")[display_cols].to_string(index=False))

    # Save for further analysis
    df_diag.to_csv("trade_forensics.csv", index=False)
    print("\n💾 Full diagnostics saved to trade_forensics.csv")


if __name__ == "__main__":
    main()