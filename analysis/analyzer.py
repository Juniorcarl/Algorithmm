"""
analyzer.py - Descriptive statistics on the historical outcome dataset.

Reads sweep_outcomes.csv and groups by conditions (side, trend, session,
FVG presence) to find which combinations actually produce favorable MFE.
"""
import pandas as pd

def analyze_sweeps(csv_path="sweep_outcomes.csv"):
    df = pd.read_csv(csv_path)
    df["ts"] = pd.to_datetime(df["ts"])
    
    print("="*60)
    print("📊 HISTORICAL RELATIONSHIP ANALYSIS")
    print("="*60)
    
    # 1. Baseline MFE / MAE (how far does price move?)
    print("\n--- 1. Raw Excursion (Average MFE / MAE in $) ---")
    print(f"Average MFE (Favorable): ${df['mfe_from_level'].mean():.2f}")
    print(f"Average MAE (Adverse):   ${df['mae_from_level'].mean():.2f}")
    print(f"Percent that closed back through level: {df['closed_back'].mean()*100:.1f}%")
    
    # 2. Longs vs Shorts
    print("\n--- 2. Longs (SELL_SIDE sweeps) vs Shorts (BUY_SIDE sweeps) ---")
    for side in ["SELL_SIDE", "BUY_SIDE"]:
        subset = df[df["side"] == side]
        if len(subset) == 0: continue
        print(f"{side}:")
        print(f"  Count: {len(subset)}")
        print(f"  Avg MFE: ${subset['mfe_from_level'].mean():.2f}")
        print(f"  Avg MAE: ${subset['mae_from_level'].mean():.2f}")
        if "trade_r" in subset.columns:
            valid_trades = subset.dropna(subset=["trade_r"])
            if len(valid_trades) > 0:
                print(f"  Win Rate (1:3 RR): {(valid_trades['trade_r'] > 0).mean()*100:.1f}%")

    # 3. Did an FVG presence matter?
    print("\n--- 3. Sweeps with FVG vs Without FVG ---")
    with_fvg = df[df["fvg_c1_idx"].notna()]
    without_fvg = df[df["fvg_c1_idx"].isna()]
    
    print(f"With FVG ({len(with_fvg)} sweeps):")
    print(f"  Avg MFE: ${with_fvg['mfe_from_level'].mean():.2f}")
    print(f"  Avg MAE: ${with_fvg['mae_from_level'].mean():.2f}")
    print(f"  Far Edge Hit Rate: {with_fvg['fvg_hit_far_edge'].mean()*100:.1f}%")
    
    print(f"Without FVG ({len(without_fvg)} sweeps):")
    print(f"  Avg MFE: ${without_fvg['mfe_from_level'].mean():.2f}")
    print(f"  Avg MAE: ${without_fvg['mae_from_level'].mean():.2f}")
    
    # 4. Time of Day (Session)
    print("\n--- 4. Time of Day (Session) ---")
    df["hour"] = df["ts"].dt.hour
    # Group by Asian (0-7), London (8-12), NY (13-20)
    def session(h):
        if 0 <= h < 8: return "Asia"
        if 8 <= h < 13: return "London"
        if 13 <= h < 21: return "New York"
        return "Late"
    df["session"] = df["hour"].apply(session)
    
    for sess in ["Asia", "London", "New York"]:
        subset = df[df["session"] == sess]
        if len(subset) == 0: continue
        print(f"{sess} ({len(subset)} sweeps): Avg MFE ${subset['mfe_from_level'].mean():.2f} | Avg MAE ${subset['mae_from_level'].mean():.2f}")

if __name__ == "__main__":
    analyze_sweeps()