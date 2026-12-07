"""
run_historical_analysis.py - Load data, replay historically, save datasets.

Run from the project root:
    python run_historical_analysis.py

Outputs:
    sweep_outcomes.csv       - one row per sweep with all forward metrics
    timeline.csv             - chronological event stream
"""
import pandas as pd

from market_data.candle_manager import CandleSeries
from analysis.replay.replay import HistoricalReplay


def main():
    print("Loading XAUUSD M5...")
    cs = CandleSeries.from_csv("XAUUSD_M5.csv", "M5")
    df = cs.df.iloc[-5000:]
    print(f"Candles: {len(df)}  Range: {df.index[0]} -> {df.index[-1]}")

    replay = HistoricalReplay(
        df,
        excursion_window=50,
        fvg_search_window=15,
        sl_buffer=0.05,
        min_rr=3.0,
    )
    print("\nRunning detection modules once on full data...")
    replay.detect()
    print(
        f"  Sweeps: {len(replay.sweeps)} | FVGs: {len(replay.fvgs)} "
        f"| OBs: {len(replay.obs)} | Structure events: {len(replay.structure.events)}"
    )

    print("\nBuilding chronological timeline...")
    replay.build()
    print(f"  Timeline events: {len(replay.timeline)}")

    print("\nTracking forward outcomes for every sweep...")
    replay.track_outcomes()
    print(f"  Sweep outcome rows: {len(replay.sweep_outcomes)}")

    timeline_df = replay.timeline_df()
    sweeps_df = replay.sweep_outcomes_df()

    timeline_df.to_csv("timeline.csv", index=False)
    sweeps_df.to_csv("sweep_outcomes.csv", index=False)

    print("\nSaved: timeline.csv  /  sweep_outcomes.csv")

    print("\n=== Sweep outcome summary ===")
    print(f"  Total sweeps:              {len(sweeps_df)}")
    print(f"  Had FVG after sweep:       {sweeps_df['fvg_c1_idx'].notna().sum()}")
    print(f"  FVG was returned to:       {sweeps_df['fvg_returned'].sum()}")
    print(f"  FVG far edge was hit:      {sweeps_df['fvg_hit_far_edge'].sum()}")
    print(f"  Hypothetical trade valid:  {sweeps_df['trade_valid'].sum()}")
    print(f"  Of those, hit TP:          {int(sweeps_df['trade_hit_tp'].sum())}")
    print(f"  Of those, hit SL:          {int(sweeps_df['trade_hit_sl'].sum())}")
    print(f"  Closed back through level: {int(sweeps_df['closed_back'].sum())}")


if __name__ == "__main__":
    main()