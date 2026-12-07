import yfinance as yf
import pandas as pd

def download_gold():
    print("Downloading 60 days of 5-minute Gold data from Yahoo Finance...")
    
    # GC=F is Gold Futures. It tracks XAUUSD almost perfectly.
    ticker = "GC=F"
    
    # Download max allowed for 5m data (60 days)
    data = yf.download(tickers=ticker, period="60d", interval="5m")
    
    if data.empty:
        print("Failed to download data.")
        return

    # yfinance returns MultiIndex columns, we need to flatten them
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    # Rename columns to match your CandleSeries format
    data = data.rename(columns={
        "Open": "open",
        "High": "high",
        "Low": "low",
        "Close": "close",
        "Volume": "volume"
    })
    
    # Drop rows with NaN prices
    data = data.dropna(subset=["open", "high", "low", "close"])
    
    # Save to CSV
    data.to_csv("XAUUSD_M5_LARGE.csv")
    
    print(f"\n✅ Success! Downloaded {len(data)} candles.")
    print(f"Date Range: {data.index[0]} to {data.index[-1]}")
    print("Saved as 'XAUUSD_M5_LARGE.csv'")

if __name__ == "__main__":
    download_gold()