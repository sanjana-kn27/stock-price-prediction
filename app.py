import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
from sklearn.metrics import mean_squared_error
from xgboost import XGBRegressor
from features import build_features, FEATURES

st.set_page_config(page_title="Stock Price Predictor", layout="wide")
st.title("📈 Stock Price Prediction (Next-Day)")
st.caption("Educational project. Not financial advice.")

ticker = st.sidebar.text_input("Ticker (Yahoo Finance)", "RELIANCE.NS")
start = st.sidebar.date_input("Start date", pd.to_datetime("2015-01-01"))
test_size = st.sidebar.slider("Test set size (%)", 10, 40, 20)

@st.cache_data(ttl=3600)
def load_data(ticker, start):
    df = yf.download(ticker, start=str(start), progress=False)
    if df.empty:
        return df
    df.columns = df.columns.get_level_values(0)
    return df.dropna()

df = load_data(ticker, start)
if df.empty:
    st.error("No data found. Check the ticker (NSE stocks end with .NS).")
    st.stop()

data = build_features(df)
latest_row = data[FEATURES].iloc[[-1]]
train_data = data.dropna(subset=FEATURES + ["Target_Return"])

split = int(len(train_data) * (1 - test_size / 100))
train, test = train_data.iloc[:split], train_data.iloc[split:]

@st.cache_resource
def train_model(ticker, start, split):
    m = XGBRegressor(n_estimators=300, max_depth=3, learning_rate=0.03,
                     subsample=0.8, colsample_bytree=0.8, random_state=42)
    m.fit(train[FEATURES], train["Target_Return"])
    return m

model = train_model(ticker, start, split)

pred_ret = model.predict(test[FEATURES])
pred_price = test["Close"] * (1 + pred_ret)
actual = test["Close"] * (1 + test["Target_Return"])

rmse_model = np.sqrt(mean_squared_error(actual, pred_price))
rmse_naive = np.sqrt(mean_squared_error(actual, test["Close"]))
dir_acc = np.mean(np.sign(pred_ret) == np.sign(test["Target_Return"])) * 100
always_up = (test["Target_Return"] > 0).mean() * 100

c1, c2, c3, c4 = st.columns(4)
c1.metric("Model RMSE", f"{rmse_model:.2f}")
c2.metric("Naive RMSE", f"{rmse_naive:.2f}")
c3.metric("Directional accuracy", f"{dir_acc:.1f}%")
c4.metric("Always-up baseline", f"{always_up:.1f}%")

next_ret = model.predict(latest_row)[0]
last_close = df["Close"].iloc[-1]
st.subheader("Next trading day estimate")
st.metric("Predicted close", f"₹{last_close * (1 + next_ret):,.2f}",
          f"{next_ret * 100:+.2f}% vs last close ₹{last_close:,.2f}")
st.warning("Daily stock prices behave close to a random walk. "
           "Compare the model against the naive baseline above before trusting any number.")

# Actual vs predicted (fixed chart)
st.subheader("Actual vs predicted (test set)")
chart_df = pd.DataFrame({"Actual": actual, "Predicted": pred_price}).reset_index()
chart_df = chart_df.rename(columns={chart_df.columns[0]: "Date"})
st.line_chart(chart_df, x="Date", y=["Actual", "Predicted"])

# Price history (fixed the same way)
st.subheader("Price history")
hist_df = df[["Close"]].reset_index()
hist_df = hist_df.rename(columns={hist_df.columns[0]: "Date"})
st.line_chart(hist_df, x="Date", y="Close")

st.subheader("Feature importance")
st.bar_chart(pd.Series(model.feature_importances_, index=FEATURES).sort_values())