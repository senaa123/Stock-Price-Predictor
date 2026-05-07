# 📈 Stock Price Predictor

A machine learning-based stock price prediction web application built with **Python**, **Streamlit**, **Keras/TensorFlow**, **yFinance**, and **SQLite**.

This project allows users to enter a stock symbol, fetch historical stock market data, visualize price trends using moving averages, evaluate model performance, retrain an LSTM model, and generate future stock price predictions through an interactive Streamlit dashboard.

---

## 🚀 Project Overview

The **Stock Price Predictor** is designed to predict future stock prices using historical market data. It collects stock data from Yahoo Finance, stores it locally in an SQLite database, and uses an LSTM deep learning model to analyze stock price patterns.

The system includes:

- Historical stock data fetching
- Local database storage using SQLite
- LSTM-based stock price prediction
- Model retraining option
- Moving average visualizations
- Actual vs predicted price comparison
- Future price forecasting
- Model performance metrics

---

## ✨ Features

### 📊 Stock Data Collection
- Fetches historical stock data using `yfinance`
- Stores stock data locally in `stocks.db`
- Automatically checks whether data already exists
- Updates the database with only new records

### 🧠 LSTM Prediction Model
- Uses a deep learning LSTM model for time-series prediction
- Uses `Close` price and `Volume` as input features
- Predicts stock closing prices based on the previous 100 days of data
- Supports retraining models for different stock symbols

### 📈 Data Visualization
The Streamlit dashboard shows:

- Closing price trend
- 50-day moving average
- 100-day moving average
- 200-day moving average
- Original price vs predicted price
- Future predicted stock prices
- Error distribution chart

### 📉 Model Evaluation
The app calculates:

- MAE — Mean Absolute Error
- RMSE — Root Mean Squared Error
- MAPE — Mean Absolute Percentage Error
- Direction Accuracy

### 🔮 Future Price Prediction
- Allows users to select how many future days to predict
- Supports prediction from 1 to 90 days
- Displays predicted future prices in a table and chart

---

## 🛠️ Tech Stack

- **Python**
- **Streamlit**
- **TensorFlow / Keras**
- **LSTM Neural Network**
- **Pandas**
- **NumPy**
- **Scikit-learn**
- **Matplotlib**
- **yFinance**
- **SQLite**

---

## 📁 Project Structure

```text
Stock-Price-Predictor/
│
├── app.py                         # Main Streamlit web application
├── model_trainer.py               # LSTM model training and retraining logic
├── predict_future.py              # Future stock price prediction logic
├── stock_database.py              # SQLite database handling
├── requirements.txt               # Project dependencies
├── stocks.db                      # Local SQLite stock database
├── Stock Prediction Model.keras   # Base trained model
├── models/                        # Folder for symbol-specific trained models
└── Untitled.ipynb                 # Notebook used during development/testing
