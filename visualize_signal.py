import pandas as pd
import plotly.graph_objects as go
from market_data.candle_manager import CandleSeries
from analysis.market_structure import analyze
from analysis.liquidity import find_sweeps
from analysis.fvg import find_moves, find_gaps
from analysis.orderblocks import find_order_blocks
from analysis.signal_engine import generate_signals

def plot_signal(df, signal, ob, fvg):
    # 1. Slice data to focus on the setup (50 candles before sweep, 50 after FVG)
    start_idx = max(0, signal.sweep_idx - 50)
    end_idx = min(len(df), signal.sweep_idx + 50)
    plot_df = df.iloc[start_idx:end_idx]

    # 2. Create the Base Candlestick Chart
    fig = go.Figure(data=[go.Candlestick(
        x=plot_df.index,
        open=plot_df['open'], high=plot_df['high'],
        low=plot_df['low'], close=plot_df['close'],
        name='XAUUSD'
    )])

    # 3. Draw the Order Block (POI)
    # We extend the rectangle to the right
    fig.add_shape(type="rect",
        x0=df.index[signal.poi_idx], y0=ob.bottom,
        x1=plot_df.index[-1], y1=ob.top,
        fillcolor="rgba(0, 255, 0, 0.2)", # Green
        line=dict(color="green", width=1),
        name="Order Block"
    )

    # 4. Draw the Confirmation FVG
    fig.add_shape(type="rect",
        x0=df.index[signal.fvg_idx], y0=fvg.bottom,
        x1=plot_df.index[-1], y1=fvg.top,
        fillcolor="rgba(0, 0, 255, 0.2)", # Blue
        line=dict(color="blue", width=1),
        name="FVG"
    )

    # 5. Draw the Entry, SL, and TP lines
    # Entry
    fig.add_trace(go.Scatter(
        x=[plot_df.index[0], plot_df.index[-1]], y=[signal.entry, signal.entry],
        mode="lines", line=dict(color="white", width=2, dash="solid"),
        name=f"Entry ({signal.entry:.2f})"
    ))
    # Stop Loss
    fig.add_trace(go.Scatter(
        x=[plot_df.index[0], plot_df.index[-1]], y=[signal.stop_loss, signal.stop_loss],
        mode="lines", line=dict(color="red", width=2, dash="dash"),
        name=f"SL ({signal.stop_loss:.2f})"
    ))
    # Take Profit
    fig.add_trace(go.Scatter(
        x=[plot_df.index[0], plot_df.index[-1]], y=[signal.take_profit, signal.take_profit],
        mode="lines", line=dict(color="green", width=2, dash="dash"),
        name=f"TP ({signal.take_profit:.2f})"
    ))

    # 6. Mark the Sweep
    sweep_time = df.index[signal.sweep_idx]
    sweep_price = df.loc[sweep_time, 'high'] if signal.side == "SHORT" else df.loc[sweep_time, 'low']
    fig.add_annotation(
        x=sweep_time, y=sweep_price,
        text="SWEEP", showarrow=True, arrowhead=2, arrowcolor="yellow",
        font=dict(color="yellow", size=12), bgcolor="black", opacity=0.8
    )

    # 7. Formatting
    fig.update_layout(
        title=f"{signal.side} Signal - Sweep + OB + FVG (1:{signal.rr_ratio:.1f} R:R)",
        yaxis_title="Price",
        xaxis_title="Time",
        xaxis_rangeslider_visible=False,
        template="plotly_dark", # Dark mode makes SMC colors pop
        legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01)
    )

    # Save to HTML
    fig.write_html("signal_chart.html")
    print("\n✅ Chart saved as 'signal_chart.html'. Open it in your browser to view!")

def main():
    print("Loading data...")
    cs = CandleSeries.from_csv("XAUUSD_M5.csv", "M5")
    df = cs.df.iloc[-1000:]
    
    print("Running pipeline...")
    structure = analyze(df)
    sweeps = find_sweeps(df, structure)
    moves = find_moves(df, structure)
    fvgs = find_gaps(df)
    obs = find_order_blocks(df, moves)
    
    # We temporarily silence the engine prints so the terminal is clean
    import sys, os
    old_stdout = sys.stdout
    sys.stdout = open(os.devnull, 'w') 
    signals = generate_signals(df, structure, sweeps, obs, fvgs)
    sys.stdout = old_stdout # Restore prints

    if not signals:
        print("No valid signals found to plot.")
        return

    # Get the most recent signal
    sig = signals[-1]
    print(f"Found signal: {sig.side} at {df.index[sig.sweep_idx]}")

    # Find the exact OB and FVG objects that triggered this signal
    matched_ob = next(ob for ob in obs if df.index.get_loc(ob.known_at) == sig.poi_idx)
    matched_fvg = next(f for f in fvgs if f.c1_idx == sig.fvg_idx)

    # Generate the chart
    plot_signal(df, sig, matched_ob, matched_fvg)

if __name__ == "__main__":
    main()