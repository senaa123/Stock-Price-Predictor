import numpy as np 
import pandas as pd
import yfinance as yf
from keras.models import load_model
import streamlit as st
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
from stock_database import StockDatabase
from predict_future import predict_future_price
from model_trainer import Modeltrainer
import os
import shutil

db = StockDatabase('stocks.db')

def get_model(symbol):
    specific_path = os.path.join('models', f"{symbol}.keras")
    base_path = 'Stock Prediction Model.keras'

    if not os.path.exists('models'):
        os.makedirs('models')

    if os.path.exists(specific_path):
        return load_model(specific_path)
    
    elif os.path.exists(base_path):
        st.info(f"Using base model to initialize {symbol}...")
        shutil.copy(base_path,specific_path)
        return load_model(specific_path)
    
    return None

st.header('Stock Market Predictor')

stock = st.text_input('Enter Stock Symbol', 'GOOG')

if db.check_data_exists(stock):

    last_date = db.get_last_date(stock)

    start_date = (datetime.strptime(last_date, '%Y-%m-%d') + 
                  timedelta(days=1)).strftime('%Y-%m-%d')
    end_date = (datetime.now() + timedelta(days=1)).strftime('%Y-%m-%d')

    st.info(f"Fetching new data from {start_date} to {end_date}...")
    new_data = yf.download(stock, start=start_date, end=end_date, progress=False) 

    if not new_data.empty:
        db.update_stock_data(stock, new_data)
        st.success(f"Added {len(new_data)} new records successfully!")
    else:
        st.info("Data is already up-to-date")
    
    data = db.get_stock_data(stock) #load all data

else:
    #no data in database
    st.info(f"Downloading data for {stock}...")
    start='2012-01-01'
    end = datetime.now().strftime('%Y-%m-%d')

    data = yf.download(stock, start=start, end=end, progress=False)

    #save
    if not data.empty:
        db.insert_stock_data(stock, data)
        st.success(f"Saved {len(data)} records successfully!")

st.sidebar.header('model retraining')
if st.sidebar.button('Retrain Model on All Data'):
    with st.spinner('Retraining model...'):
        trainer = Modeltrainer('stocks.db')
        success = trainer.train_model(stock, epochs=50)

        if success:
            st.sidebar.success("Model Retrained Successfully!")
            model = get_model(stock)

        else:
            st.sidebar.error("Model Retraining Failed!")

model = get_model(stock)

if model is None:
    st.error(f"Trained model for {stock} not found.")
    st.info("Please retrain the model.")
    st.stop()

#Database status
st.sidebar.divider()
st.sidebar.subheader("Database Status")

if db.check_data_exists(stock):
    last_date_db = db.get_last_date(stock)
    st.sidebar.write(f"**Stock:** {stock}")
    st.sidebar.write(f"**Last Updated:** {last_date_db}")

    today = datetime.now().strftime('%Y-%m-%d')
    if last_date_db == today:
        st.sidebar.success("Data is up to date !")
    else:
        st.sidebar.warning("Data is not up to date. New data may be available.")

st.subheader('Stock Price Data')
st.write(data)

# Safety check
if data.empty:
    st.error("No data downloaded. Check stock symbol or date range.")
    st.stop()

# Train-test split
split = int(len(data) * 0.8)
data_train = data[['Close', 'Volume']].iloc[:split]
data_test  = data[['Close', 'Volume']].iloc[split:]

# fit ONLY on training data
scaler = MinMaxScaler(feature_range=(0, 1))
data_train_scaled = scaler.fit_transform(data_train)

# Take last 100 days from training
past_100_days = data_train.tail(100)
data_test = pd.concat([past_100_days, data_test], ignore_index=True)
data_test_scaled = scaler.transform(data_test)

st.subheader('Price vs Moving Average 50 Days')
ma_50_days =  data.Close.rolling(50).mean()
fig1 = plt.figure(figsize=(10,8))
plt.plot(ma_50_days,'r')
plt.plot(data.Close,'g')
plt.legend(['MA 50 Days','Closing Price'])
plt.xlabel('Date')
plt.show()
st.pyplot(fig1)

st.subheader('Price vs Moving Average of 50 Days vs 100 Days')
ma_100_days = data.Close.rolling(100).mean()
fig2 = plt.figure(figsize=(10,8))
plt.plot(ma_50_days,'r')
plt.plot(ma_100_days,'b')
plt.plot(data.Close,'g')
plt.legend(['MA 50 Days','MA 100 Days','Closing Price'])
plt.xlabel('Date')
plt.show()
st.pyplot(fig2)

st.subheader('Price vs Moving Average of 100 Days vs 200 Days')
ma_200_days = data.Close.rolling(200).mean()
fig3 = plt.figure(figsize=(10,8))
plt.plot(ma_100_days,'r')
plt.plot(ma_200_days,'b')
plt.plot(data.Close,'g')
plt.legend(['MA 100 Days','MA 200 Days','Closing Price'])
plt.xlabel('Date')
plt.show()
st.pyplot(fig3)


# Create sequences
x = []
y = []

for i in range(100, data_test_scaled.shape[0]):
    x.append(data_test_scaled[i-100:i])
    y.append(data_test_scaled[i, 0])

x, y = np.array(x), np.array(y)

predict = model.predict(x)

# Create dummy 2-column arrays so the scaler can understand them
y_dummy = np.zeros((len(y), 2))
y_dummy[:, 0] = y
y = scaler.inverse_transform(y_dummy)[:, 0]

predict_dummy = np.zeros((len(predict), 2))
predict_dummy[:, 0] = predict.flatten()
predict = scaler.inverse_transform(predict_dummy)[:, 0]


st.subheader('Orginal Price vs Predicted Price')
fig4 = plt.figure(figsize=(8,6))
plt.plot(predict,'r', label='Predicted Price')
plt.plot(y,'g', label='Orginal price')
plt.legend()
plt.xlabel('Time')
plt.ylabel('Price')
plt.show()
st.pyplot(fig4)

st.subheader('Model Performance Metrics')

mae = mean_absolute_error(y , predict)
rmse = np.sqrt(mean_squared_error(y , predict))
mape = np.mean(np.abs((y - predict) / y)) * 100

actual_diff = np.diff(y)
pred_diff = predict[1:].flatten() - y[:-1]
matches = (actual_diff > 0) == (pred_diff > 0)
dir_acc = np.mean(matches) * 100

col_m1, col_m2, col_m3, col_m4 = st.columns(4)
col_m1.metric("Avg Error (MAE)", f"${mae:.2f}")
col_m2.metric("RMSE", f"${rmse:.2f}")
col_m3.metric("Error Rate(MAPE)", f"{mape:.2f}%")
col_m4.metric("Direction Accuracy", f"{dir_acc:.2f}%")

#Error analasis chart
st.write("Error Distribution (Actual - Predicted)")
errors = y - predict.flatten()
fig_err = plt.figure(figsize=(10,4))
plt.hist(errors, bins=50, color='skyblue', edgecolor='black')
plt.axvline(0, color='red', linestyle='--')
plt.xlabel('Price Difference ($)')
plt.ylabel('Frequency')
plt.show()
st.pyplot(fig_err)



st.header('Future price predictions')

last_100_days = data[['Close', 'Volume']].tail(100)#get 100 days of data

# Create a scaler fitted on ALL data for future predictions
scaler_full = MinMaxScaler(feature_range=(0, 1))
scaler_full.fit(data[['Close', 'Volume']])
days_to_predict = st.slider('Days to predict into future:',1,90,30)

#predict
future_predictions = predict_future_price(
    model=model,
    scaler=scaler_full,  # Use scaler fitted on all data
    last_100_days=last_100_days,
    num_days=days_to_predict
)

#display 
st.subheader(f'Predicted Price for Next {days_to_predict} days')
st.write(future_predictions)

fig6 = plt.figure(figsize=(12,6))
plt.plot(data.index[-100:], data['Close'].tail(100),'b-',
         label='Historical Prices', linewidth=2)
plt.plot(future_predictions.index,future_predictions['Predicted_price'],
         'r--', label='Future Predictions', linewidth=2)
plt.axvline(x = data.index[-1],color='gray', linestyle=':', label='Today')
plt.legend()
plt.grid(True, alpha = 0.3)
plt.xticks(rotation = 45)
plt.tight_layout()
plt.show()
st.pyplot(fig6)

#show ssummary
col1,col2, col3 = st.columns(3) 

with col1:
    st.metric("Current Price", f"${data['Close'].iloc[-1]:.2f}")
with col2:
    predicted_price = future_predictions['Predicted_price'].iloc[-1]
    st.metric(f"predicted({days_to_predict}d)",
              f"${predicted_price:.2f}")
with col3:
    change = ((predicted_price - data['Close'].iloc[-1])/data['Close'].iloc[-1] *100)
    st.metric("Expected Change",f"{change:+.2f}%")



db.close()
