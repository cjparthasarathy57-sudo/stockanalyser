import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

try:
    from tensorflow import keras
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout
    TENSORFLOW_AVAILABLE = True
except:
    TENSORFLOW_AVAILABLE = False

class AIPredictionEngine:
    
    @staticmethod
    def prepare_lstm_data(df: pd.DataFrame, lookback: int = 60) -> tuple:
        if df.empty or len(df) < lookback + 10:
            return None, None, None
        
        data = df[['Close']].values
        
        scaler = MinMaxScaler(feature_range=(0, 1))
        scaled_data = scaler.fit_transform(data)
        
        X, y = [], []
        for i in range(lookback, len(scaled_data)):
            X.append(scaled_data[i-lookback:i, 0])
            y.append(scaled_data[i, 0])
        
        X, y = np.array(X), np.array(y)
        X = np.reshape(X, (X.shape[0], X.shape[1], 1))
        
        return X, y, scaler
    
    @staticmethod
    def create_lstm_model(lookback: int = 60) -> Sequential:
        if not TENSORFLOW_AVAILABLE:
            return None
        
        model = Sequential([
            LSTM(units=50, return_sequences=True, input_shape=(lookback, 1)),
            Dropout(0.2),
            LSTM(units=50, return_sequences=False),
            Dropout(0.2),
            Dense(units=25),
            Dense(units=1)
        ])
        
        model.compile(optimizer='adam', loss='mean_squared_error')
        return model
    
    @staticmethod
    def predict_price(df: pd.DataFrame, days_ahead: int = 5, trading_style: str = 'Swing') -> dict:
        if not TENSORFLOW_AVAILABLE:
            return AIPredictionEngine._fallback_prediction(df, days_ahead)
        
        if df.empty or len(df) < 100:
            return AIPredictionEngine._fallback_prediction(df, days_ahead)
        
        lookback = 60 if trading_style in ['Swing', 'Positional'] else 30
        
        try:
            X, y, scaler = AIPredictionEngine.prepare_lstm_data(df, lookback)
            
            if X is None or len(X) < 50:
                return AIPredictionEngine._fallback_prediction(df, days_ahead)
            
            model = AIPredictionEngine.create_lstm_model(lookback)
            
            split_idx = int(len(X) * 0.8)
            X_train, X_test = X[:split_idx], X[split_idx:]
            y_train, y_test = y[:split_idx], y[split_idx:]
            
            model.fit(X_train, y_train, batch_size=32, epochs=10, verbose=0, validation_split=0.1)
            
            last_sequence = X[-1]
            predictions = []
            
            for _ in range(days_ahead):
                pred = model.predict(last_sequence.reshape(1, lookback, 1), verbose=0)
                predictions.append(pred[0, 0])
                
                last_sequence = np.append(last_sequence[1:], pred[0, 0])
            
            predictions = scaler.inverse_transform(np.array(predictions).reshape(-1, 1))
            
            current_price = df['Close'].iloc[-1]
            predicted_price = float(predictions[-1][0])
            price_change_pct = ((predicted_price - current_price) / current_price) * 100
            
            train_pred = model.predict(X_train, verbose=0)
            train_error = np.mean(np.abs(train_pred - y_train))
            confidence = max(30, min(95, int((1 - train_error) * 100)))
            
            direction = 'UP' if predicted_price > current_price else 'DOWN'
            
            return {
                'current_price': round(current_price, 2),
                'predicted_price': round(predicted_price, 2),
                'price_change': round(predicted_price - current_price, 2),
                'price_change_pct': round(price_change_pct, 2),
                'confidence': confidence,
                'direction': direction,
                'model': 'LSTM',
                'predictions': [round(p[0], 2) for p in predictions]
            }
        
        except Exception as e:
            return AIPredictionEngine._fallback_prediction(df, days_ahead)
    
    @staticmethod
    def _fallback_prediction(df: pd.DataFrame, days_ahead: int = 5) -> dict:
        if df.empty or len(df) < 10:
            return {
                'current_price': 0,
                'predicted_price': 0,
                'price_change': 0,
                'price_change_pct': 0,
                'confidence': 50,
                'direction': 'NEUTRAL',
                'model': 'Simple Moving Average',
                'predictions': []
            }
        
        recent_data = df.tail(min(20, len(df)))
        
        trend = np.polyfit(range(len(recent_data)), recent_data['Close'].values, 1)[0]
        
        current_price = df['Close'].iloc[-1]
        predicted_price = current_price + (trend * days_ahead)
        
        volatility = recent_data['Close'].std()
        confidence = max(40, min(85, int(70 - (volatility / current_price) * 100)))
        
        price_change_pct = ((predicted_price - current_price) / current_price) * 100
        direction = 'UP' if predicted_price > current_price else 'DOWN'
        
        predictions = [current_price + (trend * i) for i in range(1, days_ahead + 1)]
        
        return {
            'current_price': round(current_price, 2),
            'predicted_price': round(predicted_price, 2),
            'price_change': round(predicted_price - current_price, 2),
            'price_change_pct': round(price_change_pct, 2),
            'confidence': confidence,
            'direction': direction,
            'model': 'Linear Regression',
            'predictions': [round(p, 2) for p in predictions]
        }
