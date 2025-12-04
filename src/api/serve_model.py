# helper utilities for loading models in other scripts
from joblib import load
import torch
from src.models.lstm import SimpleLSTM

MODEL_DIR = 'models'


def get_model_and_scaler(ticker: str):
    scaler = load(f"{MODEL_DIR}/{ticker}_scaler.joblib")
    model = SimpleLSTM(n_features=len(scaler['feature_cols']))
    model.load_state_dict(torch.load(f"{MODEL_DIR}/{ticker}_lstm.pt", map_location='cpu'))
    model.eval()
    return model, scaler
