import numpy as np
import pandas as pd
from datetime import datetime, timedelta

def predict_future_price(model, scaler, last_100_days, num_days=30):
    
    #scale last 100 days
    scaled_data = scaler.transform(last_100_days)
    
    #store predictions
    predictions = []
    current_sequence = scaled_data.copy()  # Shape: (100, 1)

    last_volume_scaled = scaled_data[-1, 1]
    
    for i in range(num_days):
        
        #Reshape for model input
        x_input = current_sequence[-100:].reshape(1, 100, 2)
        x_input = np.array(x_input, dtype = np.float32)
        
         
        predicted_tensor = model(x_input, training=False)
        pred_close_scaled = predicted_tensor.numpy()[0][0]
        
        # Inverse transform to get actual price
        temp_now = np.array([[pred_close_scaled, last_volume_scaled]])
        predicted_price = scaler.inverse_transform(temp_now)[0][0]
        predictions.append(predicted_price)
        
        # sequence: remove first day, add predicted day
        
        new_value = np.array([[pred_close_scaled, last_volume_scaled]])
        current_sequence = np.concatenate([current_sequence[1:], new_value], axis=0)
    
    #create dataframe with future dates
    last_date = last_100_days.index[-1]
    future_dates = [last_date + timedelta(days=i+1) for  i in range(num_days)]

    predictions_df = pd.DataFrame({
        'Date': future_dates,
        'Predicted_price': predictions
    })
    predictions_df.set_index('Date', inplace= True)

    return predictions_df



