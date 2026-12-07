import yfinance as yf
import pandas as pd

def download_gold_h1():
    print("Downloading 2 years of 1-Hour Gold data from Yahoo Finance...")
    
    # Download 2 years of H1 data
    data = yf.download(tickers="GC=F", period="2y", interval="1h", progress=False)
    
    if data.empty:
        print("❌ Failed to download data.")
        return

    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    data = data.rename(columns={
        "Open": "open", "High": "high", "Low": "low", "Close": "close", "Volume": "volume"
    })
    
    data = data.dropna(subset=["open", "high", "low", "close"])
    data.to_csv("XAUUSD_H1_HISTORY.csv")
    
    print(f"✅ Success! Downloaded {len(data)} H1 candles.")
    print(f"Date Range: {data.index[0]} to {data.index[-1]}")
    print("Saved as 'XAUUSD_H1_HISTORY.csv'")

if __name__ == "__main__":
    download_gold_h1()