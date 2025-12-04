import pandas as pd
import numpy as np


def add_technical_indicators(df):
    df["return_1"] = df["Close"].pct_change()

    df["sma_10"] = df["Close"].rolling(10).mean()
    df["sma_20"] = df["Close"].rolling(20).mean()
    df["ema_10"] = df["Close"].ewm(span=10).mean()

    delta = df["Close"].diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)
    avg_gain = gain.rolling(14).mean()
    avg_loss = loss.rolling(14).mean()
    rs = avg_gain / avg_loss
    df["rsi_14"] = 100 - (100 / (1 + rs))

    df = df.ffill().bfill()
    return df


def make_lagged_dataset(df, feature_cols, target_col, lags=20):
    X, y = [], []
    values = df[feature_cols].values
    target = df[target_col].values

    for i in range(lags, len(df)):
        X.append(values[i - lags:i])
        y.append(target[i])

    return np.array(X), np.array(y), df.index[lags:]
