from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel
from typing import Optional
from joblib import load
import torch
import numpy as np

from src.data.download import download_ticker
from src.data.preprocess import fill_and_align
from src.features.featurize import add_technical_indicators, make_lagged_dataset
from src.models.lstm import SimpleLSTM

app = FastAPI(title='StockPredictor API')
MODEL_DIR = 'models'


class PredictResponse(BaseModel):
    ticker: str
    prediction: float
    last_close: float


def load_model(ticker: str):
    scaler = load(f"{MODEL_DIR}/{ticker}_scaler.joblib")
    model = SimpleLSTM(n_features=len(scaler['feature_cols']))
    model.load_state_dict(torch.load(f"{MODEL_DIR}/{ticker}_lstm.pt", map_location='cpu'))
    model.eval()
    return model, scaler


@app.get('/predict', response_model=PredictResponse)
async def predict(ticker: str = Query(..., min_length=1), period: str = Query('3y')):
    try:
        df = download_ticker(ticker, period=period)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
    df = fill_and_align(df)
    df = add_technical_indicators(df)
    feature_cols = ['Close', 'rsi_14', 'sma_10', 'sma_20', 'ema_10', 'return_1']
    lags = 20
    X, y, idx = make_lagged_dataset(df, feature_cols, target_col='Close', lags=lags)
    if len(X) == 0:
        raise HTTPException(status_code=400, detail='Not enough data to make prediction')
    model, scaler = load_model(ticker)
    mean = scaler['mean']
    std = scaler['std']
    X_last = (X[-1:] - mean) / std
    with torch.no_grad():
        pred = model(torch.tensor(X_last).float()).squeeze().item()
    last_close = df['Close'].iloc[-1]
    return PredictResponse(ticker=ticker, prediction=float(pred), last_close=float(last_close))
