# preprocessing/build_features.py
import config
import pandas as pd

DATA_PATH = config.RAW_DATA_DIR + "fund_prices.csv"

start = config.START_DATE
end = config.END_DATE
windows = config.FEATURE_WINDOWS

df = pd.read_csv(DATA_PATH)
df["Date"] = pd.to_datetime(df["Date"])

df = df[(df["Date"] >= start) & (df["Date"] <= end)]

for w in windows:
    df[f"return_{w}m"] = df.groupby("Fund")["Price"].pct_change(w * config.TRADING_DAYS_PER_MONTH)

