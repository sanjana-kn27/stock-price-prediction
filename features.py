import numpy as np
import pandas as pd

FEATURES = [
    "Return", "Return_lag_1", "Return_lag_2", "Return_lag_3",
    "Return_lag_5", "Return_lag_10",
    "RSI_14", "MACD_norm", "HL_Range", "Volume_Ratio",
    "Volatility_20", "Close_MA20_ratio", "Close_MA50_ratio",
]

def build_features(df):
    d = df.copy()
    d["Return"] = d["Close"].pct_change()
    for lag in [1, 2, 3, 5, 10]:
        d[f"Return_lag_{lag}"] = d["Return"].shift(lag)

    ema12 = d["Close"].ewm(span=12, adjust=False).mean()
    ema26 = d["Close"].ewm(span=26, adjust=False).mean()
    d["MACD_norm"] = (ema12 - ema26) / d["Close"]

    delta = d["Close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    d["RSI_14"] = 100 - 100 / (1 + gain / loss)

    d["HL_Range"] = (d["High"] - d["Low"]) / d["Close"]
    d["Volume_Ratio"] = d["Volume"] / d["Volume"].rolling(20).mean()
    d["Volatility_20"] = d["Return"].rolling(20).std()
    d["Close_MA20_ratio"] = d["Close"] / d["Close"].rolling(20).mean()
    d["Close_MA50_ratio"] = d["Close"] / d["Close"].rolling(50).mean()

    d["Target_Return"] = d["Close"].shift(-1) / d["Close"] - 1
    return d