# 📈 Stock Price Prediction

Next-day stock price forecasting using time-series machine learning, with an interactive Streamlit app.

**Live demo:** <https://stock-price-prediction-sanjana.streamlit.app>
## Overview
This project tests whether machine learning can predict the next-day closing price of Reliance Industries (NSE). The focus is on a correct evaluation workflow: chronological splits, no data leakage, and comparison against a naive baseline.

## Approach
- **Data:** Yahoo Finance via yfinance (2015 to 2026, ~2,900 trading days)
- **EDA:** price trend, daily returns, moving averages, rolling volatility
- **Features:** lagged returns, RSI, MACD, volatility, moving-average ratios, volume ratio, high-low range
- **Target:** next-day return, converted back to price
- **Models:** Naive baseline, Random Forest, XGBoost
- **Validation:** chronological 80/20 split + 5-fold walk-forward validation (no shuffling)

## Results (test set)
| Model | RMSE | Directional accuracy |
|---|---|---|
| Naive (tomorrow = today) | 18.23 | n/a |
| Random Forest | 18.42 | 48.9% |
| XGBoost | 18.48 | 47.7% |

Always-up baseline: 49.9%

## Key finding
Neither model beat the naive baseline, and directional accuracy was no better than a coin flip. This is consistent with daily stock prices behaving close to a random walk. An "Actual vs Predicted" plot can look impressive, but it mostly shows the prediction lagging the actual price by one day, which is why comparing against a baseline matters.

## Project structure
- app.py: Streamlit app
- features.py: feature engineering
- stockprice.ipynb: full analysis (EDA, models, validation)
- requirements.txt: dependencies
- README.md: this file

## Run locally
pip install -r requirements.txt
streamlit run app.py

## Tech stack
Python, pandas, NumPy, scikit-learn, XGBoost, Streamlit, yfinance, matplotlib

## Disclaimer
Educational project only. Not financial advice.
