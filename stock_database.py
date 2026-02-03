import sqlite3
import pandas as pd
from datetime import datetime
import os

class StockDatabase:
    def __init__(self, db_name='stocks.db'):
        self.db_name = db_name
        self.conn = sqlite3.connect(self.db_name)
        self.create_table()
    
    def create_table(self):
        """Create stock_prices table if it doesn't exist"""
        query = '''
        CREATE TABLE IF NOT EXISTS stock_prices (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol TEXT NOT NULL,
            date DATE NOT NULL,
            open REAL,
            high REAL,
            low REAL,
            close REAL,
            volume INTEGER,
            fetched_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(symbol, date)
        )
        '''
        self.conn.execute(query)
        self.conn.commit()
        print(f" Table 'stock_prices' ready in {self.db_name}")
    
    def insert_stock_data(self, symbol, data):
        """
        Insert stock data from yfinance DataFrame into database
        
        Args:
            symbol (str): Stock symbol (e.g., 'GOOG')
            data (pd.DataFrame): DataFrame with columns: Open, High, Low, Close, Volume
        
        Returns:
            int: Number of rows inserted
        """
        if data.empty:
            print(f"⚠️ No data to insert for {symbol}")
            return 0
        
        # Prepare data for insertion
        data_copy = data.copy()
        data_copy['symbol'] = symbol
        data_copy['date'] = data_copy.index
        
        # Handle multi-level columns from yfinance first
        if isinstance(data_copy.columns, pd.MultiIndex):
            data_copy.columns = data_copy.columns.get_level_values(0)
        
        # Convert all column names to lowercase strings
        data_copy.columns = [str(col).lower() for col in data_copy.columns]
        
        try:
            # Insert data, ignore duplicates
            inserted = 0
            for _, row in data_copy.iterrows():
                try:
                    self.conn.execute('''
                        INSERT OR IGNORE INTO stock_prices 
                        (symbol, date, open, high, low, close, volume)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                    ''', (
                        symbol,
                        row['date'].strftime('%Y-%m-%d') if hasattr(row['date'], 'strftime') else str(row['date']),
                        float(row['open']) if pd.notna(row['open']) else None,
                        float(row['high']) if pd.notna(row['high']) else None,
                        float(row['low']) if pd.notna(row['low']) else None,
                        float(row['close']) if pd.notna(row['close']) else None,
                        int(row['volume']) if pd.notna(row['volume']) else None
                    ))
                    inserted += 1
                except Exception as e:
                    continue
            
            self.conn.commit()
            print(f"✅ Inserted {inserted} records for {symbol}")
            return inserted
        
        except Exception as e:
            print(f"❌ Error inserting data for {symbol}: {e}")
            self.conn.rollback()
            return 0
    
    def get_stock_data(self, symbol, start_date=None, end_date=None):
        """
        Retrieve stock data from database as pandas DataFrame
        
        Args:
            symbol (str): Stock symbol
            start_date (str): Start date in 'YYYY-MM-DD' format (optional)
            end_date (str): End date in 'YYYY-MM-DD' format (optional)
        
        Returns:
            pd.DataFrame: Stock data with Date as index
        """
        query = "SELECT date, open, high, low, close, volume FROM stock_prices WHERE symbol = ?"
        params = [symbol]
        
        if start_date:
            query += " AND date >= ?"
            params.append(start_date)
        
        if end_date:
            query += " AND date <= ?"
            params.append(end_date)
        
        query += " ORDER BY date ASC"
        
        try:
            df = pd.read_sql_query(query, self.conn, params=params)
            
            if df.empty:
                print(f"⚠️ No data found for {symbol}")
                return pd.DataFrame()
            
            # Convert date to datetime and set as index
            df['date'] = pd.to_datetime(df['date'])
            df.set_index('date', inplace=True)
            
            # Capitalize column names to match yfinance format
            df.columns = [col.capitalize() for col in df.columns]
            
            print(f"✅ Retrieved {len(df)} records for {symbol}")
            return df
        
        except Exception as e:
            print(f" Error retrieving data for {symbol}: {e}")
            return pd.DataFrame()
    
    def get_last_date(self, symbol):
        """
        Get the most recent date for a stock in the database
        
        Args:
            symbol (str): Stock symbol
        
        Returns:
            str: Last date in 'YYYY-MM-DD' format, or None if no data exists
        """
        query = "SELECT MAX(date) as last_date FROM stock_prices WHERE symbol = ?"
        
        try:
            cursor = self.conn.execute(query, (symbol,))
            result = cursor.fetchone()
            last_date = result[0] if result and result[0] else None
            
            if last_date:
                print(f" Last date for {symbol}: {last_date}")
            else:
                print(f" No data found for {symbol}")
            
            return last_date
        
        except Exception as e:
            print(f" Error getting last date for {symbol}: {e}")
            return None
    
    def update_stock_data(self, symbol, new_data):
        """
        Update database with new stock data (only adds new records)
        
        Args:
            symbol (str): Stock symbol
            new_data (pd.DataFrame): New data to add
        
        Returns:
            int: Number of new records added
        """
        return self.insert_stock_data(symbol, new_data)
    
    def check_data_exists(self, symbol):
        """
        Check if data exists for a given stock symbol
        
        Args:
            symbol (str): Stock symbol
        
        Returns:
            bool: True if data exists, False otherwise
        """
        query = "SELECT COUNT(*) FROM stock_prices WHERE symbol = ?"
        
        try:
            cursor = self.conn.execute(query, (symbol,))
            count = cursor.fetchone()[0]
            exists = count > 0
            
            if exists:
                print(f" Found {count} records for {symbol}")
            else:
                print(f" No records found for {symbol}")
            
            return exists
        
        except Exception as e:
            print(f" Error checking data for {symbol}: {e}")
            return False
    
    def get_all_symbols(self):
        """
        Get list of all unique stock symbols in database
        
        Returns:
            list: List of stock symbols
        """
        query = "SELECT DISTINCT symbol FROM stock_prices ORDER BY symbol"
        
        try:
            cursor = self.conn.execute(query)
            symbols = [row[0] for row in cursor.fetchall()]
            print(f" Found {len(symbols)} unique symbols in database")
            return symbols
        
        except Exception as e:
            print(f" Error getting symbols: {e}")
            return []
    
    def delete_stock_data(self, symbol):
        """
        Delete all data for a specific stock symbol
        
        Args:
            symbol (str): Stock symbol to delete
        
        Returns:
            int: Number of records deleted
        """
        query = "DELETE FROM stock_prices WHERE symbol = ?"
        
        try:
            cursor = self.conn.execute(query, (symbol,))
            self.conn.commit()
            deleted = cursor.rowcount
            print(f" Deleted {deleted} records for {symbol}")
            return deleted
        
        except Exception as e:
            print(f" Error deleting data for {symbol}: {e}")
            self.conn.rollback()
            return 0
    
    def close(self):
        """Close database connection"""
        if self.conn:
            self.conn.close()
            print(f" Database connection closed")
        