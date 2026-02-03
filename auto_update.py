import yfinance as yf
from datetime import datetime, timedelta
from stock_database import StockDatabase

def refresh_all_data():

    db = StockDatabase('stocks.db')

    symbols = db.get_all_symbols()

    print(f"Starting automatic update for {len(symbols)} stocks...")

    for  symbol in symbols:
        last_date = db.get_last_date(symbol)
        start_date = (datetime.strptime(last_date, '%Y-%m-%d') + 
                      timedelta(days=1)).strftime('%Y-%m-%d')
        end_date = (datetime.now() + timedelta(days=1)).strftime('%Y-%m-%d')

        if start_date < end_date:
            print(f"Fetching {symbol}: {start_date} to {end_date}")
            new_data = yf.download(symbol, start=start_date, end=end_date, progress=False)

            if not new_data.empty:
                db.update_stock_data(symbol, new_data)
                print(f"{symbol} Updated")
            else:
                print(f"{symbol} is already up to date")
        else:
            print(f"{symbol} is Current")
        
    db.close()
    print("Automatic update completed.")
    
if __name__ == "__main__":
    refresh_all_data()


