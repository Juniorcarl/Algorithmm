"""
run_exhaustive_search.py - Run the full experiment sweep.

    python run_exhaustive_search.py
"""
import time

from market_data.candle_manager import CandleSeries
from analysis.market_structure import analyze
from analysis.liquidity import find_sweeps
from analysis.fvg import find_moves, find_gaps
from analysis.orderblocks import find_order_blocks

from analysis.experiments.grid import precompute_results, run_grid
from analysis.experiments.report import report


def main():
    print("Loading data...")
    cs = CandleSeries.from_csv("XAUUSD_M5_LARGE.csv", "M5")
    df = cs.df
    print(f"Candles: {len(df)}")

    print("\nRunning detectors (once)...")
    structure = analyze(df)
    sweeps = find_sweeps(df, structure)
    fvgs = find_gaps(df)
    moves = find_moves(df, structure)
    obs = find_order_blocks(df, moves)
    print(f"  Sweeps: {len(sweeps)} | FVGs: {len(fvgs)} | OBs: {len(obs)}")

    print("\nHTF trend snapshot...")
    df_htf = df.resample("15T").agg({
        "open": "first", "high": "max", "low": "min", "close": "last"
    }).dropna()
    htf_trend = str(analyze(df_htf).trend.value)
    print(f"  HTF trend: {htf_trend}")

    print("\nPrecomputing every (sweep × entry × sl × rr) combination...")
    t0 = time.time()
    precomputed = precompute_results(df, sweeps, fvgs, obs, htf_trend)
    print(f"  Generated {len(precomputed)} trade records in {time.time()-t0:.1f}s")

    print("\nAggregating filter combinations...")
    t0 = time.time()
    grid = run_grid(precomputed, min_trades=10)
    print(f"  Evaluated {len(grid)} config combinations in {time.time()-t0:.1f}s")

    report(grid, min_trades=10, out_csv="exhaustive_results.csv")


if __name__ == "__main__":
    main()