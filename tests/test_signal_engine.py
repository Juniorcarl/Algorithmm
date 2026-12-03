import numpy as np
import pandas as pd

from analysis.market_structure import analyze
from analysis.liquidity import find_sweeps
from analysis.signal_engine import generate_signals
from analysis.orderblocks import OrderBlock
from analysis.fvg import FVG

def make_series(closes, w0=0.5, dw=0.005):
    idx = pd.date_range("2026-01-01", periods=len(closes), freq="5min")
    rows, prev = [], closes[0]
    for i, c in enumerate(closes):
        o = prev
        w = w0 - dw * i
        rows.append((o, max(o, c) + w, min(o, c) - w, c))
        prev = c
    return pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=idx)

def test_optimal_long_setup_real_objects():
    closes = [100, 101, 102, 103, 104, 103, 102, 101, 102, 103, 104, 105, 106, 107, 106, 105, 104, 103, 102, 101, 100, 99, 100, 101, 102]
    df = make_series(closes)
    
    structure = analyze(df)
    sweeps = find_sweeps(df, structure)
    
    sell_sweeps = [s for s in sweeps if s.is_sell_side]
    assert len(sell_sweeps) > 0, "No sell-side sweeps found"
    sweep = sell_sweeps[-1]

    # Create REAL OrderBlock (uses 'known_at' timestamp)
    ob = OrderBlock(
        direction="bullish",
        top=102.0,
        bottom=100.0,
        anchor_ts=df.index[7],
        known_at=df.index[8], # Confirmed 1 candle later
        kind="CHoCH"
    )
    
    # Create REAL FVG (uses c1_idx and alive_at)
    fvg = FVG(
        direction="UP",
        c1_idx=sweep.sweep_idx + 1,
        ts=df.index[sweep.sweep_idx + 2],
        bottom=101.5,
        top=103.0,
        kill_level=100.0,
        touched_idx=None,
        dead_idx=None
    )

    signals = generate_signals(
        df=df,
        structure=structure,
        sweeps=sweeps,
        order_blocks=[ob],
        fvgs=[fvg],
        min_rr=3.0
    )

    assert len(signals) == 1, f"Expected 1 signal, got {len(signals)}"
    signal = signals[0]
    
    assert signal.side == "LONG"
    assert signal.entry == 103.0
    assert signal.stop_loss == sweep.level 
    assert signal.rr_ratio >= 3.0

def test_reject_wrong_direction_fvg_real_objects():
    closes = [100, 101, 102, 103, 104, 103, 102, 101, 102, 103, 104, 105, 106, 107, 106, 105, 104, 103, 102, 101, 100, 99, 100, 101, 102]
    df = make_series(closes)
    structure = analyze(df)
    sweeps = find_sweeps(df, structure)
    
    sell_sweeps = [s for s in sweeps if s.is_sell_side]
    assert len(sell_sweeps) > 0
    sweep = sell_sweeps[-1]

    ob = OrderBlock(
        direction="bullish", top=102.0, bottom=100.0,
        anchor_ts=df.index[7], known_at=df.index[8], kind="CHoCH"
    )
    
    # FVG is DOWN (bearish), but we need a LONG. Engine should reject.
    fvg_wrong = FVG(
        direction="DOWN", c1_idx=sweep.sweep_idx + 1, ts=df.index[sweep.sweep_idx + 2],
        bottom=101.5, top=103.0, kill_level=104.0, touched_idx=None, dead_idx=None
    )

    signals = generate_signals(
        df=df, structure=structure, sweeps=sweeps,
        order_blocks=[ob], fvgs=[fvg_wrong], min_rr=3.0
    )
    assert len(signals) == 0