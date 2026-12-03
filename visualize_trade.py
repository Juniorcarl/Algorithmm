import pandas as pd
import plotly.graph_objects as go
from market_data.candle_manager import CandleSeries
from analysis.market_structure import analyze
from analysis.fvg import find_moves, find_gaps
from analysis.orderblocks import find_order_blocks
from analysis.signal_engine import TradeSignal

def plot_specific_trade(df, sig, obs, fvgs):
    # Find the exact OB and FVG objects
    matched_ob = next(ob for ob in obs if df.index.get_loc(ob.known_at) == sig.poi_idx)
    matched_fvg = next(f for f in fvgs if f.c1_idx == sig.fvg_idx)

    # Slice the chart (30 candles before sweep, 30 after FVG)
    start_idx = max(0, sig.sweep_idx - 30)
    end_idx = min(len(df), sig.fvg_idx + 30)
    plot_df = df.iloc[start_idx:end_idx]

    # Base Candlestick Chart
    fig = go.Figure(data=[go.Candlestick(
        x=plot_df.index,
        open=plot_df['open'], high=plot_df['high'],
        low=plot_df['low'], close=plot_df['close'],
        name='XAUUSD'
    )])

    # Draw the Order Block
    ob_color = "rgba(255, 0, 0, 0.2)" if sig.side == "SHORT" else "rgba(0, 255, 0, 0.2)"
    fig.add_shape(type="rect",
        x0=df.index[sig.poi_idx], y0=matched_ob.bottom,
        x1=plot_df.index[-1], y1=matched_ob.top,
        fillcolor=ob_color, line=dict(color="red" if sig.side == "SHORT" else "green", width=1),
        name="Order Block"
    )

    # Draw the FVG
    fig.add_shape(type="rect",
        x0=df.index[sig.fvg_idx], y0=matched_fvg.bottom,
        x1=plot_df.index[-1], y1=matched_fvg.top,
        fillcolor="rgba(0, 0, 255, 0.2)", line=dict(color="blue", width=1),
        name="FVG"
    )

    # Draw Entry, SL, TP
    fig.add_trace(go.Scatter(x=plot_df.index, y=[sig.entry]*len(plot_df), mode="lines", line=dict(color="white", width=2), name=f"Entry ({sig.entry:.2f})"))
    fig.add_trace(go.Scatter(x=plot_df.index, y=[sig.stop_loss]*len(plot_df), mode="lines", line=dict(color="red", width=2, dash="dash"), name=f"SL ({sig.stop_loss:.2f})"))
    fig.add_trace(go.Scatter(x=plot_df.index, y=[sig.take_profit]*len(plot_df), mode="lines", line=dict(color="green", width=2, dash="dash"), name=f"TP ({sig.take_profit:.2f})"))

    # Mark the Sweep
    sweep_time = df.index[sig.sweep_idx]
    sweep_price = df.loc[sweep_time, 'high'] if sig.side == "SHORT" else df.loc[sweep_time, 'low']
    fig.add_annotation(
        x=sweep_time, y=sweep_price,
        text="SWEEP", showarrow=True, arrowhead=2, arrowcolor="yellow",
        font=dict(color="yellow", size=14), bgcolor="black", opacity=0.8
    )

    fig.update_layout(
        title=f"🏆 {sig.side} Setup (1:{sig.rr_ratio:.1f} R:R)",
        yaxis_title="Price", xaxis_title="Time", xaxis_rangeslider_visible=False,
        template="plotly_dark",
        legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01)
    )

    fig.write_html("winning_trade.html")
    print("\n✅ Chart saved as 'winning_trade.html'.")
    print("👉 Go to your 'Algorithmm' folder and double-click 'winning_trade.html'!")

if __name__ == "__main__":
    print("Loading data and finding objects...")
    cs = CandleSeries.from_csv("XAUUSD_M5.csv", "M5")
    df = cs.df.iloc[-5000:]
    
    structure = analyze(df)
    moves = find_moves(df, structure)
    fvgs = find_gaps(df)
    obs = find_order_blocks(df, moves)
    
    # Hardcode the exact winning signal we found in the backtest
    winning_sig = TradeSignal(
        side="SHORT",
        entry=3556.10,
        stop_loss=3563.85,
        take_profit=3532.85,
        rr_ratio=3.0,
        sweep_idx=4842,
        fvg_idx=4843,
        poi_idx=4854,
        reason="Sweep of BUY_SIDE into POI, confirmed by FVG."
    )
    
    plot_specific_trade(df, winning_sig, obs, fvgs)