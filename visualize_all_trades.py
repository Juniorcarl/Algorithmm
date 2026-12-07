import pandas as pd
import plotly.graph_objects as go
from market_data.candle_manager import CandleSeries
from analysis.market_structure import analyze
from analysis.liquidity import find_sweeps
from analysis.fvg import find_moves, find_gaps
from analysis.orderblocks import find_order_blocks
from analysis.signal_engine import generate_signals

def resample_to_15m(df):
    return df.resample('15min').agg({
        'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last', 'volume': 'sum'
    }).dropna()

def simulate_trade(df, sig):
    start = sig.rto_idx + 1
    end = min(len(df), start + 500)
    for i in range(start, end):
        high, low = df['high'].iloc[i], df['low'].iloc[i]
        if sig.side == "SHORT":
            if high >= sig.stop_loss: return "LOSS"
            if low <= sig.take_profit: return "WIN"
        else:
            if low <= sig.stop_loss: return "LOSS"
            if high >= sig.take_profit: return "WIN"
    return "TIMEOUT"

def plot_interactive_report(df, signals, asset_name, timeframe, filename):
    if not signals:
        print(f"No signals to plot for {asset_name}")
        return

    fig = go.Figure()
    buttons = []
    
    # Each trade will have 5 traces: Candles, OB Box, Entry, SL, TP
    traces_per_trade = 5
    total_traces = len(signals) * traces_per_trade
    
    # Initially, only the first trade is visible
    initial_visible = [True] * traces_per_trade + [False] * (total_traces - traces_per_trade)

    for i, sig in enumerate(signals):
        outcome = simulate_trade(df, sig)
        
        # Slice the data to zoom in on the trade
        start_idx = max(0, sig.sweep_idx - 20)
        end_idx = min(len(df), sig.rto_idx + 30)
        window = df.iloc[start_idx:end_idx]
        
        visible = (i == 0)
        
        # 1. Candlesticks
        fig.add_trace(go.Candlestick(
            x=window.index, open=window['open'], high=window['high'],
            low=window['low'], close=window['close'], name="Price", visible=visible, showlegend=False
        ))
        
        # 2. Order Block Box (Using filled Scatter instead of shape to allow toggling)
        ob_high = df['high'].iloc[sig.ob_idx]
        ob_low = df['low'].iloc[sig.ob_idx]
        ob_color = 'rgba(255,0,0,0.2)' if sig.side == 'SHORT' else 'rgba(0,255,0,0.2)'
        ob_line_color = 'red' if sig.side == 'SHORT' else 'green'
        
        fig.add_trace(go.Scatter(
            x=[df.index[sig.ob_idx], window.index[-1], window.index[-1], df.index[sig.ob_idx], df.index[sig.ob_idx]],
            y=[ob_low, ob_low, ob_high, ob_high, ob_low],
            fill='toself', fillcolor=ob_color, line=dict(color=ob_line_color, width=1),
            hoverinfo='skip', visible=visible, showlegend=False
        ))
        
        # 3. Entry, SL, TP Lines
        fig.add_trace(go.Scatter(x=window.index, y=[sig.entry]*len(window), mode="lines", line=dict(color="white", width=2), hoverinfo='skip', visible=visible, showlegend=False))
        fig.add_trace(go.Scatter(x=window.index, y=[sig.stop_loss]*len(window), mode="lines", line=dict(color="red", width=2, dash="dash"), hoverinfo='skip', visible=visible, showlegend=False))
        fig.add_trace(go.Scatter(x=window.index, y=[sig.take_profit]*len(window), mode="lines", line=dict(color="green", width=2, dash="dash"), hoverinfo='skip', visible=visible, showlegend=False))

        # Add to Sweep and RTO annotations via text on the chart
        # (Adding as annotation per trade is tricky with dropdowns, so we'll put it in the title)
        
        # Create the dropdown button for this specific trade
        args = [dict(visible=[False] * total_traces)]
        for j in range(traces_per_trade):
            args[0]['visible'][i * traces_per_trade + j] = True
            
        buttons.append(dict(
            label=f"Trade {i+1}: {sig.side} ({outcome})",
            method="update",
            args=args
        ))

    fig.update_layout(
        title_text=f"{asset_name} ({timeframe}) — Select a trade from the dropdown menu ↙",
        template="plotly_dark",
        xaxis_rangeslider_visible=False,
        updatemenus=[dict(
            active=0,
            buttons=buttons,
            direction="down",
            pad={"r": 10, "t": 10},
            showactive=True,
            x=0.0,
            xanchor="left",
            y=1.15,
            yanchor="top"
        )],
        height=800
    )
    
    fig.write_html(filename)
    print(f"✅ Saved interactive report to {filename}")

def run_visualization(filename, asset_name, timeframe, rr):
    print(f"\n🔍 Processing {asset_name} ({timeframe})...")
    cs = CandleSeries.from_csv(filename, "M5")
    df = cs.df
    
    if timeframe == "M15":
        df = resample_to_15m(df)
        
    structure = analyze(df)
    sweeps = find_sweeps(df, structure)
    moves = find_moves(df, structure)
    obs = find_order_blocks(df, moves)
    fvgs = find_gaps(df)
    
    signals = generate_signals(df, structure, sweeps, obs, fvgs, min_rr=rr)
    
    if signals:
        plot_interactive_report(df, signals, asset_name, timeframe, f"trades_{asset_name.lower()}.html")

if __name__ == "__main__":
    # Plot Bitcoin (M15, 1:3 RR)
    run_visualization("BTCUSD_M5_2YEAR.csv", "Bitcoin", "M15", 3.0)
    
    # Plot Gold (M5, 1:5 RR)
    run_visualization("XAUUSD_M5_LARGE.csv", "Gold", "M5", 5.0)