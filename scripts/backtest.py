import numpy as np
import pandas as pd
from joblib import load
import torch

from src.data.download import download_ticker
from src.data.preprocess import fill_and_align
from src.features.featurize import add_technical_indicators, make_lagged_dataset
from src.models.lstm import SimpleLSTM


def simple_backtest(ticker='AAPL', period='2y', threshold=0.0, lags=20):
    df = download_ticker(ticker, period=period)
    df = fill_and_align(df)
    df = add_technical_indicators(df)
    feature_cols = ['Close', 'rsi_14', 'sma_10', 'sma_20', 'ema_10', 'return_1']
    X, y, idx = make_lagged_dataset(df, feature_cols, target_col='Close', lags=lags)

    scaler = load(f"models/{ticker}_scaler.joblib")
    mean = scaler['mean']; std = scaler['std']
    X_scaled = (X - mean) / std

    model = SimpleLSTM(n_features=X.shape[2])
    model.load_state_dict(torch.load(f"models/{ticker}_lstm.pt", map_location='cpu'))
    model.eval()

    preds = []
    with torch.no_grad():
        for i in range(len(X_scaled)):
            inp = torch.tensor(X_scaled[i:i+1]).float()
            p = model(inp).squeeze().item()
            preds.append(p)

    preds = np.array(preds)
    # generate signals
    last_price = y[:-0]  # aligned
    returns = (preds[1:] - y[:-1]) / y[:-1]

    # For simplicity generate daily PnL using a naive rule: long if predicted next close > last close
    positions = (preds > np.concatenate([[np.nan], preds[:-1]]))[:-0].astype(int)
    # Align positions with price changes
    price_changes = np.concatenate([[0], np.diff(y)])
    pnl = positions * price_changes
    cum_pnl = np.cumsum(pnl)
    df_bt = pd.DataFrame({'date': idx, 'close': y, 'pred': preds, 'position': np.concatenate([[0], positions])})
    df_bt['pnl'] = np.nan
    # crude PnL: change in close * position(t)
    df_bt['pnl'].iloc[1:] = df_bt['position'].shift(1).iloc[1:] * (df_bt['close'].diff().iloc[1:])
    df_bt['cum_pnl'] = df_bt['pnl'].cumsum().fillna(0)
    return df_bt


if __name__ == '__main__':
    df = simple_backtest('AAPL', period='2y')
    print(df.tail())
