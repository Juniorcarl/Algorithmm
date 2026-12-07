from market_data.candle_manager import CandleSeries

cs = CandleSeries.from_csv("XAUUSD_M5.csv", "M5")
df = cs.df

print(f"Total Candles: {len(df)}")
print(f"Start Date:    {df.index[0]}")
print(f"End Date:      {df.index[-1]}")
print(f"Timeframe:     5 Minutes")