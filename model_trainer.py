import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from datetime import datetime, timedelta
from keras.layers import LSTM, Dense, Dropout
from keras.models import Sequential
from stock_database import StockDatabase
import os

class Modeltrainer:
    def __init__(self, db_path='stocks.db'):
        self.db_path = db_path
        self.scaler = MinMaxScaler(feature_range=(0,1))
    
    def load_and_prepare_data(self, symbol):
        #load data from database
        db = StockDatabase(self.db_path)
        data = db.get_stock_data(symbol)
        db.close()

        if data.empty:
            return None, None
        
        # extract 'close' and volume
        features = data[['Close','Volume']].values
        scaled_data = self.scaler.fit_transform(features)

        #create sequences

        x, y = [], []
        for i in range(100, len(scaled_data)):
            x.append(scaled_data[i-100:i])
            y.append(scaled_data[i, 0])

        return np.array(x).reshape(-1, 100, 2), np.array(y)
    
    def train_model(self,symbol, epochs=10, model_path=None):

        if not os.path.exists('models'):
            os.makedirs('models')

        if model_path is None:
            model_path = os.path.join('models', f"{symbol}.keras")
            
        x_train, y_train = self.load_and_prepare_data(symbol)
        if x_train is None:
            print("No data available for retraining")
            return False
        
        #Build same model Achitecture
        model = Sequential()
        model.add(LSTM(units=50, activation = 'relu', return_sequences=True, input_shape=(100, 2)))
        model.add(Dropout(0.2))

        model.add(LSTM(units=60, activation='relu', return_sequences=True))
        model.add(Dropout(0.3))

        model.add(LSTM(units=80, activation='relu', return_sequences=True))
        model.add(Dropout(0.4))

        model.add(LSTM(units=120, activation='relu'))
        model.add(Dropout(0.5))
        model.add(Dense(units=1))

        model.compile(optimizer='adam', loss='mean_squared_error')

        #Train the model
        model.fit(x_train, y_train, epochs=epochs, batch_size=32, shuffle=True, validation_split=0.1)

        model.save(model_path)
        return True
