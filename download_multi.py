import yfinance as yf
import pandas as pd

def download_asset(ticker, filename):
    print(f"Downloading {ticker}...")
    data = yf.download(tickers=ticker, period="60d", interval="5m", progress=False)
    
    if data.empty:
        print(f"❌ Failed to download {ticker}.")
        return
        
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
        
    data = data.rename(columns={"Open": "open", "High": "high", "Low": "low", "Close": "close", "Volume": "volume"})
    data = data.dropna(subset=["open", "high", "low", "close"])
    data.to_csv(filename)
    print(f"✅ Saved {len(data)} candles to {filename}")

if __name__ == "__main__":
    download_asset("EURUSD=X", "EURUSD_M5.csv")
    download_asset("NQ=F", "NAS100_M5.csv")
    download_asset("BTC-USD", "BTCUSD_M5.csv")