import streamlit as st
import yfinance as yf
import pandas as pd
import matplotlib.pyplot as plt
import joblib

# Load ML model (Random Forest)
model = joblib.load("stock_model.pkl")

# Features used for training
features = ["sma_5", "sma_10", "rsi"]

# Function to fetch stock data
def get_data(ticker):
    df = yf.download(ticker, period="90d", interval="1d")
    df['return'] = df['Close'].pct_change()
    df['sma_5'] = df['Close'].rolling(window=5).mean()
    df['sma_10'] = df['Close'].rolling(window=10).mean()
    df['rsi'] = 100 - (100 / (1 + (df['return'].rolling(14).mean() / df['return'].rolling(14).std())))
    df = df.dropna()
    return df

# Streamlit UI
st.set_page_config(page_title="AI Stock Trading Assistant", layout="wide")
st.title("📊 AI Stock Trading Assistant")

ticker = st.text_input("Enter Stock Ticker (e.g. AAPL, TSLA, INFY.NS):", "AAPL")

if st.button("Analyze"):
    df = get_data(ticker)

    # ML Prediction
    latest = df[features].iloc[-1].values.reshape(1, -1)
    pred = model.predict(latest)[0]

    price = df['Close'].iloc[-1]
    st.subheader(f"Latest Price: ${price:.2f}")

    if pred == 1:
        st.success
