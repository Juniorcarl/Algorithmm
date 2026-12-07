"""
report.py - Rank, filter, and analyse the grid results.

Produces:
  1. Top-N tables by expectancy, profit factor, win rate (with min trades).
  2. Marginal analysis — average expectancy across all configs sharing
     each parameter value. This is what tells us what really matters,
     independent of any single winning combo.
  3. A CSV dump of all results.
"""
from __future__ import annotations

import pandas as pd


def _print_table(df: pd.DataFrame, title: str, n: int = 10):
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)
    if df.empty:
        print("  (no rows)")
        return
    cols = ["entry_type", "sl_type", "rr_target", "direction", "trend", "session",
            "trades", "win_rate", "expectancy", "profit_factor", "total_r"]
    view = df[cols].head(n).copy()
    view["win_rate"] = (view["win_rate"] * 100).round(1).astype(str) + "%"
    view["expectancy"] = view["expectancy"].round(3)
    view["profit_factor"] = view["profit_factor"].round(2)
    view["total_r"] = view["total_r"].round(1)
    print(view.to_string(index=False))


def _marginal(results: pd.DataFrame, col: str) -> pd.DataFrame:
    """Average of expectancy across all rows sharing each value of `col`,
    weighted equally (each config counts once)."""
    g = results.groupby(col).agg(
        n_configs=("expectancy", "count"),
        mean_expectancy=("expectancy", "mean"),
        mean_win_rate=("win_rate", "mean"),
        mean_profit_factor=("profit_factor", "mean"),
        total_trades=("trades", "sum"),
        total_r=("total_r", "sum"),
    ).reset_index()
    return g.sort_values("mean_expectancy", ascending=False)


def report(results: pd.DataFrame, min_trades: int = 10,
           out_csv: str = "exhaustive_results.csv"):
    if results.empty:
        print("No results to report.")
        return

    results = results[results["trades"] >= min_trades].copy()

    _print_table(
        results.sort_values("expectancy", ascending=False),
        f"🏆 TOP 10 BY EXPECTANCY (min {min_trades} trades)",
    )
    _print_table(
        results.sort_values("profit_factor", ascending=False),
        f"💰 TOP 10 BY PROFIT FACTOR (min {min_trades} trades)",
    )
    _print_table(
        results.sort_values(["win_rate", "trades"], ascending=[False, False]),
        f"🎯 TOP 10 BY WIN RATE (min {min_trades} trades)",
    )
    _print_table(
        results.sort_values("total_r", ascending=False),
        f"📈 TOP 10 BY TOTAL R (min {min_trades} trades)",
    )

    # Marginal analysis — this is where the real signal is
    print("\n" + "=" * 78)
    print("🔬 MARGINAL ANALYSIS — Which parameters actually matter?")
    print("=" * 78)
    print("(Each row shows the AVERAGE expectancy across every config with")
    print(" that value. High mean_expectancy + high n_configs = real edge.)\n")

    for col in ["entry_type", "sl_type", "rr_target", "direction", "trend", "session"]:
        print(f"\n--- by {col.upper()} ---")
        print(_marginal(results, col).to_string(index=False))

    results.to_csv(out_csv, index=False)
    print(f"\n💾 Full results saved to {out_csv}")