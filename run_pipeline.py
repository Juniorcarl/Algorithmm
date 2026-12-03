import pandas as pd
from market_data.candle_manager import CandleSeries
from analysis.market_structure import analyze
from analysis.liquidity import find_sweeps
from analysis.fvg import find_moves, find_gaps
from analysis.orderblocks import find_order_blocks
from analysis.signal_engine import generate_signals

def main():
    # 1. Load Real Data
    print("Loading XAUUSD data...")
    try:
        cs = CandleSeries.from_csv("XAUUSD_M5.csv", "M5")
        df = cs.df.iloc[-1000:] # Look at the last 1000 candles
    except Exception as e:
        print(f"Error loading CSV: {e}")
        return
    
    # 2. Run Detection Modules
    print("Finding structure...")
    structure = analyze(df)
    
    print("Finding sweeps...")
    sweeps = find_sweeps(df, structure)
    
    print("Finding FVGs...")
    moves = find_moves(df, structure)
    fvgs = find_gaps(df)
    
    print("Finding Order Blocks...")
    obs = find_order_blocks(df, moves)
    
    # 3. Generate Signals
    print(f"\nRunning Signal Engine on {len(sweeps)} sweeps, {len(obs)} OBs, {len(fvgs)} FVGs...")
    signals = generate_signals(
        df=df,
        structure=structure,
        sweeps=sweeps,
        order_blocks=obs,
        fvgs=fvgs,
        min_rr=3.0
    )
    
    # 4. Output Results
    print("\n" + "="*50)
    print(f"RESULTS: Found {len(signals)} valid setups.")
    print("="*50)
    
    for sig in signals:
        print(f"\n--- {sig.side} SIGNAL ---")
        print(f"Time:        {df.index[sig.sweep_idx]}")
        print(f"Entry:       {sig.entry:.2f}")
        print(f"Stop Loss:   {sig.stop_loss:.2f}")
        print(f"Take Profit: {sig.take_profit:.2f}")
        print(f"R:R Ratio:   1:{sig.rr_ratio:.2f}")
        print(f"Reason:      {sig.reason}")

if __name__ == "__main__":
    main()