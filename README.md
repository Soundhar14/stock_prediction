# StockPredictor

Educational project demonstrating a reproducible pipeline to fetch historical stock prices, engineer features, train models (baseline, LSTM), evaluate with time-aware splits, backtest signals, and serve predictions via a small API.

**Not financial advice.** Use for learning only.

## Quickstart

1. Clone the repo
2. Create virtualenv & install:
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # or .venv\\Scripts\\activate on Windows
   pip install -r requirements.txt
   ```
3. Download example data and train a demo model:
   ```bash
   python src/train.py --ticker AAPL --period 3y
   ```
4. Start the API server:
   ```bash
   uvicorn src.api.app:app --reload --port 8000
   ```

## Structure
See the `project_files` folder listing in this repo (or the file-by-file listing in the docs).

## Notes
- Uses `yfinance` for prototyping. Check API terms of providers you use for production.
- Persist scalers/models and use time-aware validation.
