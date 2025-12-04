import numpy as np
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error
from joblib import load
from pathlib import Path

from src.features.featurize import make_lagged_dataset
from src.data.download import download_ticker
from src.data.preprocess import fill_and_align
from src.models.lstm import SimpleLSTM

MODEL_DIR = Path('models')


def load_model(ticker: str, device=None):
    device = device or (torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu'))
    scaler = load(MODEL_DIR / f'{ticker}_scaler.joblib')
    model = SimpleLSTM(n_features=len(scaler['feature_cols']))
    model.load_state_dict(torch.load(MODEL_DIR / f'{ticker}_lstm.pt', map_location=device))
    model.to(device)
    model.eval()
    return model, scaler


def evaluate(ticker='AAPL', period='1y', lags=20):
    df = download_ticker(ticker, period=period)
    df = fill_and_align(df)
    df = df.dropna()
    # add indicators same as training
    from src.features.featurize import add_technical_indicators
    df = add_technical_indicators(df)
    feature_cols = ['Close', 'rsi_14', 'sma_10', 'sma_20', 'ema_10', 'return_1']
    X, y, idx = make_lagged_dataset(df, feature_cols, target_col='Close', lags=lags)

    model, scaler = load_model(ticker)
    mean = scaler['mean']
    std = scaler['std']
    X = (X - mean) / std

    import torch
    with torch.no_grad():
        preds = model(torch.tensor(X).float()).squeeze().numpy()
    mae = mean_absolute_error(y, preds)
    rmse = mean_squared_error(y, preds, squared=False)
    print(f"Evaluation on {ticker} | MAE={mae:.4f} RMSE={rmse:.4f}")
    return preds, y, idx


if __name__ == '__main__':
    evaluate()
