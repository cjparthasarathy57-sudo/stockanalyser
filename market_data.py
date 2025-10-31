import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional
import streamlit as st

class MarketDataEngine:
    
    NSE_INDICES = {
        'NIFTY 50': '^NSEI',
        'NIFTY BANK': '^NSEBANK',
        'NIFTY FIN SERVICE': 'NIFTY_FIN_SERVICE.NS',
        'SENSEX': '^BSESN'
    }
    
    POPULAR_STOCKS = [
        'RELIANCE.NS', 'TCS.NS', 'HDFCBANK.NS', 'INFY.NS', 'ICICIBANK.NS',
        'HINDUNILVR.NS', 'ITC.NS', 'SBIN.NS', 'BHARTIARTL.NS', 'KOTAKBANK.NS',
        'LT.NS', 'AXISBANK.NS', 'WIPRO.NS', 'ASIANPAINT.NS', 'MARUTI.NS',
        'BAJFINANCE.NS', 'HCLTECH.NS', 'TITAN.NS', 'SUNPHARMA.NS', 'ULTRACEMCO.NS'
    ]
    
    @staticmethod
    @st.cache_data(ttl=300)
    def fetch_stock_data(symbol: str, period: str = '1y', interval: str = '1d') -> pd.DataFrame:
        try:
            if not symbol.endswith('.NS') and symbol not in MarketDataEngine.NSE_INDICES.values():
                if symbol in MarketDataEngine.NSE_INDICES:
                    symbol = MarketDataEngine.NSE_INDICES[symbol]
                elif not symbol.startswith('^'):
                    symbol = f"{symbol}.NS"
            
            ticker = yf.Ticker(symbol)
            df = ticker.history(period=period, interval=interval)
            
            if df.empty:
                return pd.DataFrame()
            
            df.reset_index(inplace=True)
            df.columns = [col.capitalize() if col != 'Date' else col for col in df.columns]
            
            return df
        except Exception as e:
            st.error(f"Error fetching data for {symbol}: {str(e)}")
            return pd.DataFrame()
    
    @staticmethod
    @st.cache_data(ttl=300)
    def fetch_options_chain(symbol: str = '^NSEI') -> Dict:
        try:
            ticker = yf.Ticker(symbol)
            expirations = ticker.options
            
            if not expirations:
                return {}
            
            nearest_expiry = expirations[0]
            opt_chain = ticker.option_chain(nearest_expiry)
            
            calls = opt_chain.calls
            puts = opt_chain.puts
            
            total_call_oi = calls['openInterest'].sum()
            total_put_oi = puts['openInterest'].sum()
            pcr_ratio = total_put_oi / total_call_oi if total_call_oi > 0 else 0
            
            return {
                'expiry': nearest_expiry,
                'calls': calls,
                'puts': puts,
                'pcr_ratio': pcr_ratio,
                'total_call_oi': total_call_oi,
                'total_put_oi': total_put_oi
            }
        except Exception as e:
            st.error(f"Error fetching options chain: {str(e)}")
            return {}
    
    @staticmethod
    @st.cache_data(ttl=300)
    def get_stock_info(symbol: str) -> Dict:
        try:
            if not symbol.endswith('.NS') and not symbol.startswith('^'):
                symbol = f"{symbol}.NS"
            
            ticker = yf.Ticker(symbol)
            info = ticker.info
            
            return {
                'name': info.get('longName', symbol),
                'sector': info.get('sector', 'N/A'),
                'industry': info.get('industry', 'N/A'),
                'market_cap': info.get('marketCap', 0),
                'pe_ratio': info.get('trailingPE', 0),
                'pb_ratio': info.get('priceToBook', 0),
                'dividend_yield': info.get('dividendYield', 0),
                'eps': info.get('trailingEps', 0),
                'beta': info.get('beta', 0),
                '52w_high': info.get('fiftyTwoWeekHigh', 0),
                '52w_low': info.get('fiftyTwoWeekLow', 0),
            }
        except Exception as e:
            return {'name': symbol, 'error': str(e)}
    
    @staticmethod
    def get_timeframe_config(trading_style: str) -> Tuple[str, str]:
        configs = {
            'Scalping': ('5d', '1m'),
            'Intraday': ('5d', '5m'),
            'Swing': ('3mo', '1d'),
            'Positional': ('1y', '1d')
        }
        return configs.get(trading_style, ('3mo', '1d'))
    
    @staticmethod
    @st.cache_data(ttl=10)
    def get_live_price(symbol: str) -> Dict:
        try:
            if not symbol.endswith('.NS') and not symbol.startswith('^'):
                symbol = f"{symbol}.NS"
            
            ticker = yf.Ticker(symbol)
            
            data = ticker.history(period='1d', interval='1m')
            
            if not data.empty:
                current_price = float(data['Close'].iloc[-1])
                prev_close = ticker.info.get('previousClose', current_price)
                
                change = current_price - prev_close
                change_pct = (change / prev_close * 100) if prev_close > 0 else 0
                
                return {
                    'price': round(current_price, 2),
                    'change': round(change, 2),
                    'change_pct': round(change_pct, 2),
                    'prev_close': round(prev_close, 2),
                    'high': round(float(data['High'].max()), 2),
                    'low': round(float(data['Low'].min()), 2),
                    'volume': int(data['Volume'].sum()),
                    'timestamp': data.index[-1].strftime('%Y-%m-%d %H:%M:%S')
                }
            
            info = ticker.info
            current = info.get('currentPrice', info.get('regularMarketPrice', 0))
            prev_close = info.get('previousClose', current)
            
            if current > 0:
                change = current - prev_close
                change_pct = (change / prev_close * 100) if prev_close > 0 else 0
                
                return {
                    'price': round(current, 2),
                    'change': round(change, 2),
                    'change_pct': round(change_pct, 2),
                    'prev_close': round(prev_close, 2),
                    'high': round(info.get('dayHigh', current), 2),
                    'low': round(info.get('dayLow', current), 2),
                    'volume': info.get('volume', 0),
                    'timestamp': 'Market data'
                }
            
            return {
                'price': 0,
                'change': 0,
                'change_pct': 0,
                'prev_close': 0,
                'high': 0,
                'low': 0,
                'volume': 0,
                'timestamp': 'N/A'
            }
        except Exception as e:
            return {
                'price': 0,
                'change': 0,
                'change_pct': 0,
                'prev_close': 0,
                'high': 0,
                'low': 0,
                'volume': 0,
                'timestamp': f'Error: {str(e)}'
            }
    
    @staticmethod
    def get_realtime_price(symbol: str) -> Optional[float]:
        try:
            live_data = MarketDataEngine.get_live_price(symbol)
            return live_data['price'] if live_data['price'] > 0 else None
        except:
            return None
