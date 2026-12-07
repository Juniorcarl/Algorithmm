import pandas as pd
import yfinance as yf
import json
import os
import requests
from datetime import datetime
from market_data.candle_manager import CandleSeries
from analysis.market_structure import analyze
from analysis.liquidity import find_sweeps
from analysis.fvg import find_moves, find_gaps
from analysis.orderblocks import find_order_blocks
from analysis.signal_engine import generate_signals

# ==========================================
# 🔑 TELEGRAM CONFIGURATION (PASTE HERE)
# ==========================================
TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN", "9017221773:AAH55PDUB79IJSBBFS5qbdl5lXH8TO8-uMQ")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "5125794565")
# ==========================================

STATE_FILE = "active_trades.json"

def send_telegram_message(message):
    """Sends a message to your Telegram bot."""
    # Don't try to send if user hasn't configured it
    if TELEGRAM_TOKEN == "YOUR_NEW_TOKEN_HERE" or TELEGRAM_CHAT_ID == "YOUR_CHAT_ID_HERE":
        print("⚠️ Telegram credentials not set. Skipping alert.")
        return 
        
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    
    # Using 'data' instead of 'json' is the most reliable way for plain text
    payload = {
        "chat_id": TELEGRAM_CHAT_ID,
        "text": message
    }
    
    try:
        response = requests.post(url, data=payload)
        response.raise_for_status()
        print("✅ Telegram message sent successfully!")
    except Exception as e:
        print(f"❌ Failed to send Telegram message: {e}")
        # This prints Telegram's exact reason for failing (e.g. "chat not found")
        print(f"Error Details: {response.text}")

def load_active_trades():
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, "r") as f:
            return json.load(f)
    return []

def save_active_trades(trades):
    with open(STATE_FILE, "w") as f:
        json.dump(trades, f, indent=4)

def download_data(ticker, interval, period="5d"):
    """Download latest data and format it for the engine."""
    data = yf.download(tickers=ticker, period=period, interval=interval, progress=False)
    if data.empty:
        return None
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    data = data.rename(columns={"Open": "open", "High": "high", "Low": "low", "Close": "close", "Volume": "volume"}).dropna()
    return data

def check_active_trades(active_trades, asset, data):
    """Check if any open trades hit TP or SL on the new candles."""
    if not active_trades:
        return active_trades
        
    still_open = []
    
    for trade in active_trades:
        if trade["asset"] != asset:
            still_open.append(trade)
            continue
            
        # Find where the trade was opened in the new dataframe
        try:
            start_idx = data.index.get_loc(pd.Timestamp(trade["rto_time"])) + 1
        except KeyError:
            still_open.append(trade)
            continue
            
        trade_closed = False
        
        for i in range(start_idx, len(data)):
            high = data['high'].iloc[i]
            low = data['low'].iloc[i]
            
            if trade["side"] == "SHORT":
                if high >= trade["sl"]:
                    msg = f"🛑 STOP LOSS HIT on {asset} {trade['side']}!\nPrice hit {trade['sl']:.2f}. Loss: -1R"
                    print(f"\n{msg}")
                    send_telegram_message(msg)
                    trade_closed = True
                    break
                if low <= trade["tp"]:
                    msg = f"🎯 TAKE PROFIT HIT on {asset} {trade['side']}!\nPrice hit {trade['tp']:.2f}. Win: +{trade['rr']}R"
                    print(f"\n{msg}")
                    send_telegram_message(msg)
                    trade_closed = True
                    break
            else: # LONG
                if low <= trade["sl"]:
                    msg = f"🛑 STOP LOSS HIT on {asset} {trade['side']}!\nPrice hit {trade['sl']:.2f}. Loss: -1R"
                    print(f"\n{msg}")
                    send_telegram_message(msg)
                    trade_closed = True
                    break
                if high >= trade["tp"]:
                    msg = f"🎯 TAKE PROFIT HIT on {asset} {trade['side']}!\nPrice hit {trade['tp']:.2f}. Win: +{trade['rr']}R"
                    print(f"\n{msg}")
                    send_telegram_message(msg)
                    trade_closed = True
                    break
                    
        if not trade_closed:
            still_open.append(trade)
            
    return still_open

def scan_asset(asset_name, ticker, interval, timeframe_label, target_rr, active_trades):
    print(f"\n🔍 Scanning {asset_name} ({timeframe_label})...")
    data = download_data(ticker, interval)
    
    if data is None or len(data) < 100:
        print(f"❌ Failed to download data for {asset_name}.")
        return active_trades

    # Check existing trades first
    active_trades = check_active_trades(active_trades, asset_name, data)

    # Prepare data for engine
    temp_csv = f"temp_{asset_name}.csv"
    data.to_csv(temp_csv)
    cs = CandleSeries.from_csv(temp_csv, timeframe_label)
    df = cs.df
    os.remove(temp_csv)
    
    # Run Detectors
    structure = analyze(df)
    sweeps = find_sweeps(df, structure)
    moves = find_moves(df, structure)
    obs = find_order_blocks(df, moves)
    fvgs = find_gaps(df)
    
    signals = generate_signals(df, structure, sweeps, obs, fvgs, min_rr=target_rr)
    
    if not signals:
        print(f"⏳ No recent setups found for {asset_name}.")
        return active_trades

    # Check the latest signal
    latest_sig = signals[-1]
    candles_ago = len(df) - 1 - latest_sig.rto_idx
    
    # If the RTO happened on the last closed candle
    if candles_ago == 0:
        # Check if we already have this trade logged
        already_logged = any(
            t["asset"] == asset_name and t["rto_time"] == str(df.index[latest_sig.rto_idx]) 
            for t in active_trades
        )
        
        if not already_logged:
            new_trade = {
                "asset": asset_name,
                "side": latest_sig.side,
                "entry": latest_sig.entry,
                "sl": latest_sig.stop_loss,
                "tp": latest_sig.take_profit,
                "rr": latest_sig.rr_ratio,
                "rto_time": str(df.index[latest_sig.rto_idx]),
                "status": "OPEN"
            }
            active_trades.append(new_trade)
            
            print("\n" + "="*50)
            print(f"🚨 NEW SMC SIGNAL ON {asset_name} 🚨")
            print("="*50)
            print(f"Direction: {latest_sig.side}")
            print(f"Entry:     {latest_sig.entry:.2f}")
            print(f"Stop Loss: {latest_sig.stop_loss:.2f}")
            print(f"Take Prof: {latest_sig.take_profit:.2f}")
            print(f"R:R:       1:{latest_sig.rr_ratio:.1f}")
            print("="*50)

            # Formatted WITHOUT markdown to prevent 400 errors
            alert_msg = (
                f"🚨 NEW SMC SIGNAL 🚨\n"
                f"Asset: {asset_name}\n"
                f"Direction: {latest_sig.side}\n"
                f"Entry: {latest_sig.entry:.2f}\n"
                f"Stop Loss: {latest_sig.stop_loss:.2f}\n"
                f"Take Profit: {latest_sig.take_profit:.2f}\n"
                f"R:R: 1:{latest_sig.rr_ratio:.1f}"
            )
            send_telegram_message(alert_msg)
        else:
            print(f"ℹ️ {asset_name} trade is already open and being tracked.")
    else:
        print(f"⏳ Latest {asset_name} setup was {candles_ago} candles ago. No new entry.")

    return active_trades

if __name__ == "__main__":
    print(f"🚀 SMC LIVE SCANNER — {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Send a startup ping to Telegram so you know it's running
    send_telegram_message("🚀 SMC Scanner started successfully. Monitoring Gold and Bitcoin...")
    
    active_trades = load_active_trades()
    print(f"📂 Loaded {len(active_trades)} active trade(s) from memory.")
    
    # 1. Scan Bitcoin (M15, 1:3 RR)
    active_trades = scan_asset("BTCUSD", "BTC-USD", "15m", "M15", 3.0, active_trades)
    
    # 2. Scan Gold (M5, 1:5 RR)
    active_trades = scan_asset("XAUUSD", "GC=F", "5m", "M5", 5.0, active_trades)
    
    save_active_trades(active_trades)
    
    print("\n✅ Scan complete.")
    print(f"📂 Currently tracking {len(active_trades)} active trade(s).")