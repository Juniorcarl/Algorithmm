import pandas as pd
import yfinance as yf
import requests
import time
from datetime import datetime, timedelta

def download_binance_btc_2years():
    print("📥 Downloading 2 years of Bitcoin M5 from Binance...")
    symbol = "BTCUSDT"
    interval = "5m"
    end_time = int(datetime.now().timestamp() * 1000)
    start_time = int((datetime.now() - timedelta(days=730)).timestamp() * 1000)
    
    all_data = []
    current_start = start_time
    
    while current_start < end_time:
        url = f"https://api.binance.com/api/v3/klines?symbol={symbol}&interval={interval}&startTime={current_start}&limit=1000"
        res = requests.get(url).json()
        
        if not res or isinstance(res, dict): 
            break
            
        df = pd.DataFrame(res, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume', 'close_time', 'qav', 'num_trades', 'taker_base', 'taker_quote', 'ignore'])
        all_data.append(df)
        
        current_start = int(res[-1][0]) + 1
        time.sleep(0.1) # Avoid rate limits
        
        if len(all_data) % 10 == 0:
            print(f"   Downloaded {len(all_data) * 1000} candles...")
            
    final_df = pd.concat(all_data)
    final_df['timestamp'] = pd.to_datetime(final_df['timestamp'], unit='ms')
    final_df.set_index('timestamp', inplace=True)
    
    # Keep only what we need
    final_df = final_df[['open', 'high', 'low', 'close', 'volume']].astype(float)
    final_df.to_csv("BTCUSD_M5_2YEAR.csv")
    print(f"✅ BTC Saved: {len(final_df)} candles.")

def download_gold_yahoo_chunks():
    print("\n📥 Downloading 2 years of Gold M5 from Yahoo (in 60-day chunks)...")
    end_date = datetime.now()
    start_date = end_date - timedelta(days=730)
    
    all_data = []
    current_end = end_date
    
    # We have to go backwards in 50-day chunks to avoid Yahoo's 60-day limit
    while current_end > start_date:
        current_start = current_end - timedelta(days=50)
        print(f"   Fetching chunk: {current_start.date()} to {current_end.date()}...")
        
        data = yf.download("GC=F", start=current_start, end=current_end, interval="5m", progress=False)
        if not data.empty:
            if isinstance(data.columns, pd.MultiIndex):
                data.columns = data.columns.get_level_values(0)
            all_data.append(data)
            
        current_end = current_start - timedelta(days=1)
        time.sleep(1) # Avoid rate limits
        
    if not all_data:
        print("❌ Failed to download Gold data.")
        return
        
    final_df = pd.concat(all_data)
    final_df.sort_index(inplace=True)
    final_df = final_df.rename(columns={"Open": "open", "High": "high", "Low": "low", "Close": "close", "Volume": "volume"}).dropna()
    
    # Remove duplicates that might have occurred at chunk boundaries
    final_df = final_df[~final_df.index.duplicated(keep='first')]
    
    final_df.to_csv("XAUUSD_M5_2YEAR.csv")
    print(f"✅ Gold Saved: {len(final_df)} candles.")

if __name__ == "__main__":
    download_binance_btc_2years()
    download_gold_yahoo_chunks()