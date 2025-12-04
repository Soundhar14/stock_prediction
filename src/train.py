import argparse
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from joblib import dump

from src.data.download import download_ticker
from src.data.preprocess import fill_and_align, train_test_split_time_series
from src.features.featurize import add_technical_indicators, make_lagged_dataset
from src.models.lstm import SimpleLSTM

MODEL_DIR = Path('models')
MODEL_DIR.mkdir(exist_ok=True)


def create_dataloaders(X, y, batch_size=64):
    ds = TensorDataset(torch.tensor(X), torch.tensor(y).unsqueeze(1))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True)
    return loader


def train(ticker='AAPL', period='3y', lags=20, epochs=20, lr=1e-3):
    df = download_ticker(ticker, period=period)
    df = fill_and_align(df)
    df = add_technical_indicators(df)

    feature_cols = ['Close', 'rsi_14', 'sma_10', 'sma_20', 'ema_10', 'return_1']
    X, y, idx = make_lagged_dataset(df, feature_cols, target_col='Close', lags=lags)

    # simple train/test split (time-aware)
    split = int(len(X) * 0.8)
    X_train, y_train = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]

    # normalize by train mean/std (per-feature)
    mean = X_train.mean(axis=(0,1), keepdims=True)
    std = X_train.std(axis=(0,1), keepdims=True) + 1e-8
    X_train = (X_train - mean) / std
    X_val = (X_val - mean) / std

    dump({'mean': mean, 'std': std, 'feature_cols': feature_cols}, MODEL_DIR / f'{ticker}_scaler.joblib')

    train_loader = create_dataloaders(X_train, y_train)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = SimpleLSTM(n_features=X.shape[2]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = torch.nn.MSELoss()

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for xb, yb in train_loader:
            xb = xb.to(device).float()
            yb = yb.to(device).float().unsqueeze(1)
            pred = model(xb)
            loss = loss_fn(pred, yb)
            opt.zero_grad(); loss.backward(); opt.step()
            total_loss += loss.item()
        # val
        model.eval()
        with torch.no_grad():
            xv = torch.tensor(X_val).to(device).float()
            yv = torch.tensor(y_val).to(device).float().unsqueeze(1)
            val_loss = loss_fn(model(xv), yv).item()
        print(f"Epoch {epoch+1}/{epochs} train_loss={total_loss/len(train_loader):.6f} val_loss={val_loss:.6f}")

    # save model
    torch.save(model.state_dict(), MODEL_DIR / f'{ticker}_lstm.pt')
    print(f"Saved model to {MODEL_DIR / f'{ticker}_lstm.pt'}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--ticker', default='AAPL')
    parser.add_argument('--period', default='3y')
    parser.add_argument('--lags', type=int, default=20)
    parser.add_argument('--epochs', type=int, default=20)
    args = parser.parse_args()
    train(ticker=args.ticker, period=args.period, lags=args.lags, epochs=args.epochs)
