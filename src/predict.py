import torch
import numpy as np
import pandas as pd
from joblib import load
from pathlib import Path

from src.data.download import download_ticker
from src.data.preprocess import fill_and_align
from src.features.featurize import add_technical_indicators, make_lagged_dataset
from src.models.lstm import SimpleLSTM

MODEL_DIR = Path("models")


def predict_next(ticker="AAPL", period="1y", lags=20):
    # Load scaler
    scaler_path = MODEL_DIR / f"{ticker}_scaler.joblib"
    if not scaler_path.exists():
        raise FileNotFoundError("❌ No scaler found. Run train.py first.")

    scaler = load(scaler_path)
    mean = scaler["mean"]
    std = scaler["std"]
    feature_cols = scaler["feature_cols"]

    # Load model
    model_path = MODEL_DIR / f"{ticker}_lstm.pt"
    if not model_path.exists():
        raise FileNotFoundError("❌ No model found. Run train.py first.")

    df = download_ticker(ticker, period=period)
    df = fill_and_align(df)
    df = add_technical_indicators(df)

    # Build dataset
    X, y, idx = make_lagged_dataset(df, feature_cols, target_col="Close", lags=lags)

    # Normalize
    X = (X - mean) / std

    # Latest sample
    X_latest = torch.tensor(X[-1:]).float()

    # Load model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SimpleLSTM(n_features=X.shape[2])
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    with torch.no_grad():
        pred = model(X_latest.to(device)).cpu().numpy()[0][0]

    last_price = float(df["Close"].iloc[-1])
    pred = float(pred)

    print(f"Last Close Price: {last_price:.2f}")
    print(f"Predicted Next Price: {pred:.2f}")

    return pred



if __name__ == "__main__":
    predict_next()
