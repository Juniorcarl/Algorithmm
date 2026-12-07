import pandas as pd
import plotly.graph_objects as go
from market_data.candle_manager import CandleSeries
from analysis.market_structure import analyze
from analysis.liquidity import find_sweeps
from analysis.signal_engine import generate_signals

def plot_sweep_break(df, sig):
    # Slice chart (30 candles before sweep, 60 after break)
    start_idx = max(0, sig.sweep_idx - 30)
    end_idx = min(len(df), sig.confirm_idx + 60)
    plot_df = df.iloc[start_idx:end_idx]

    fig = go.Figure(data=[go.Candlestick(
        x=plot_df.index,
        open=plot_df['open'], high=plot_df['high'],
        low=plot_df['low'], close=plot_df['close'],
        name='XAUUSD'
    )])

    # Draw the Sweep Level (The horizontal line they broke)
    fig.add_trace(go.Scatter(
        x=plot_df.index, y=[df['high'].iloc[sig.sweep_idx]]*len(plot_df),
        mode="lines", line=dict(color="yellow", width=1, dash="dot"),
        name="Swept Level"
    ))

    # Draw Entry, SL, TP
    fig.add_trace(go.Scatter(x=plot_df.index, y=[sig.entry]*len(plot_df), mode="lines", line=dict(color="white", width=2), name=f"Entry ({sig.entry:.2f})"))
    fig.add_trace(go.Scatter(x=plot_df.index, y=[sig.stop_loss]*len(plot_df), mode="lines", line=dict(color="red", width=2, dash="dash"), name=f"SL ({sig.stop_loss:.2f})"))
    fig.add_trace(go.Scatter(x=plot_df.index, y=[sig.take_profit]*len(plot_df), mode="lines", line=dict(color="green", width=2, dash="dash"), name=f"TP ({sig.take_profit:.2f})"))

    # Mark the Sweep
    sweep_time = df.index[sig.sweep_idx]
    sweep_price = df['high'].iloc[sig.sweep_idx]
    fig.add_annotation(
        x=sweep_time, y=sweep_price, text="SWEEP", showarrow=True, arrowhead=2, arrowcolor="yellow",
        font=dict(color="yellow", size=14), bgcolor="black", opacity=0.8
    )
    
    # Mark the Entry
    entry_time = df.index[sig.confirm_idx]
    fig.add_annotation(
        x=entry_time, y=sig.entry, text="BREAK ENTRY", showarrow=True, arrowhead=2, arrowcolor="white",
        font=dict(color="white", size=12), bgcolor="black", opacity=0.8
    )

    fig.update_layout(
        title=f"🏆 Validated Short Setup (5R Target)",
        yaxis_title="Price", xaxis_title="Time", xaxis_rangeslider_visible=False,
        template="plotly_dark",
        legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01)
    )

    fig.write_html("winning_trade.html")
    print("\n✅ Chart saved as 'winning_trade.html'.")

if __name__ == "__main__":
    print("Loading data...")
    cs = CandleSeries.from_csv("XAUUSD_M5_LARGE.csv", "M5")
    df = cs.df.iloc[:6687] # Use Part 1 data (the 5.00 PF winner)
    
    print("Running pipeline...")
    structure = analyze(df)
    sweeps = find_sweeps(df, structure)
    signals = generate_signals(df, structure, sweeps, min_rr=5.0)
    
    # Get the first valid signal that occurred during NY session
    for sig in signals:
        fill_time = df.index[sig.confirm_idx]
        if 13 <= fill_time.hour < 21:
            plot_sweep_break(df, sig)
            break