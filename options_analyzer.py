import pandas as pd
import numpy as np
from typing import Dict, List
from scipy.stats import norm
import warnings
warnings.filterwarnings('ignore')

class OptionsAnalyzer:
    
    @staticmethod
    def analyze_options_chain(options_data: Dict, spot_price: float) -> Dict:
        if not options_data or 'calls' not in options_data:
            return OptionsAnalyzer._empty_analysis()
        
        calls = options_data['calls']
        puts = options_data['puts']
        
        call_oi_by_strike = calls.groupby('strike')['openInterest'].sum().sort_values(ascending=False)
        put_oi_by_strike = puts.groupby('strike')['openInterest'].sum().sort_values(ascending=False)
        
        max_call_oi_strike = call_oi_by_strike.index[0] if len(call_oi_by_strike) > 0 else spot_price
        max_put_oi_strike = put_oi_by_strike.index[0] if len(put_oi_by_strike) > 0 else spot_price
        
        pcr = options_data.get('pcr_ratio', 1.0)
        
        if pcr > 1.3:
            market_sentiment = 'Bullish'
            sentiment_desc = 'High PUT writing indicates bullish stance'
        elif pcr < 0.7:
            market_sentiment = 'Bearish'
            sentiment_desc = 'High CALL writing indicates bearish stance'
        else:
            market_sentiment = 'Neutral'
            sentiment_desc = 'Balanced PUT-CALL ratio'
        
        atm_strike = OptionsAnalyzer._find_atm_strike(calls, spot_price)
        
        atm_call = calls[calls['strike'] == atm_strike].iloc[0] if len(calls[calls['strike'] == atm_strike]) > 0 else None
        atm_put = puts[puts['strike'] == atm_strike].iloc[0] if len(puts[puts['strike'] == atm_strike]) > 0 else None
        
        iv_data = {}
        if atm_call is not None and pd.notna(atm_call.get('impliedVolatility')):
            iv_data['atm_call_iv'] = round(atm_call['impliedVolatility'] * 100, 2)
        if atm_put is not None and pd.notna(atm_put.get('impliedVolatility')):
            iv_data['atm_put_iv'] = round(atm_put['impliedVolatility'] * 100, 2)
        
        strategy_recommendation = OptionsAnalyzer._recommend_strategy(
            pcr, market_sentiment, spot_price, max_call_oi_strike, max_put_oi_strike
        )
        
        return {
            'pcr_ratio': round(pcr, 3),
            'market_sentiment': market_sentiment,
            'sentiment_description': sentiment_desc,
            'max_call_oi_strike': float(max_call_oi_strike),
            'max_put_oi_strike': float(max_put_oi_strike),
            'total_call_oi': options_data.get('total_call_oi', 0),
            'total_put_oi': options_data.get('total_put_oi', 0),
            'atm_strike': float(atm_strike),
            'implied_volatility': iv_data,
            'strategy_recommendation': strategy_recommendation,
            'expiry': options_data.get('expiry', 'N/A')
        }
    
    @staticmethod
    def _find_atm_strike(options_df: pd.DataFrame, spot_price: float) -> float:
        if options_df.empty:
            return spot_price
        
        strikes = options_df['strike'].unique()
        atm_strike = min(strikes, key=lambda x: abs(x - spot_price))
        return atm_strike
    
    @staticmethod
    def _recommend_strategy(pcr: float, sentiment: str, spot: float, max_call_oi: float, max_put_oi: float) -> Dict:
        if sentiment == 'Bullish':
            if pcr > 1.5:
                return {
                    'strategy': 'Bull Call Spread',
                    'description': 'Buy ATM Call, Sell OTM Call',
                    'rationale': 'Strong bullish sentiment with controlled risk',
                    'risk': 'Limited',
                    'reward': 'Limited'
                }
            else:
                return {
                    'strategy': 'Long Call',
                    'description': 'Buy ATM or slightly OTM Call',
                    'rationale': 'Moderate bullish view with leveraged upside',
                    'risk': 'Premium paid',
                    'reward': 'Unlimited'
                }
        
        elif sentiment == 'Bearish':
            if pcr < 0.5:
                return {
                    'strategy': 'Bear Put Spread',
                    'description': 'Buy ATM Put, Sell OTM Put',
                    'rationale': 'Strong bearish sentiment with controlled risk',
                    'risk': 'Limited',
                    'reward': 'Limited'
                }
            else:
                return {
                    'strategy': 'Long Put',
                    'description': 'Buy ATM or slightly OTM Put',
                    'rationale': 'Moderate bearish view with leveraged downside profit',
                    'risk': 'Premium paid',
                    'reward': 'High'
                }
        
        else:
            return {
                'strategy': 'Iron Condor',
                'description': 'Sell OTM Call & Put spreads',
                'rationale': 'Neutral market - profit from range-bound movement',
                'risk': 'Limited',
                'reward': 'Limited premium collected'
            }
    
    @staticmethod
    def calculate_greeks(spot: float, strike: float, time_to_expiry: float, 
                        iv: float, rate: float = 0.05, option_type: str = 'call') -> Dict:
        try:
            if time_to_expiry <= 0 or iv <= 0:
                return {}
            
            d1 = (np.log(spot / strike) + (rate + 0.5 * iv**2) * time_to_expiry) / (iv * np.sqrt(time_to_expiry))
            d2 = d1 - iv * np.sqrt(time_to_expiry)
            
            if option_type.lower() == 'call':
                delta = norm.cdf(d1)
                price = spot * norm.cdf(d1) - strike * np.exp(-rate * time_to_expiry) * norm.cdf(d2)
            else:
                delta = -norm.cdf(-d1)
                price = strike * np.exp(-rate * time_to_expiry) * norm.cdf(-d2) - spot * norm.cdf(-d1)
            
            gamma = norm.pdf(d1) / (spot * iv * np.sqrt(time_to_expiry))
            
            vega = spot * norm.pdf(d1) * np.sqrt(time_to_expiry) / 100
            
            if option_type.lower() == 'call':
                theta = (-spot * norm.pdf(d1) * iv / (2 * np.sqrt(time_to_expiry)) 
                        - rate * strike * np.exp(-rate * time_to_expiry) * norm.cdf(d2)) / 365
            else:
                theta = (-spot * norm.pdf(d1) * iv / (2 * np.sqrt(time_to_expiry)) 
                        + rate * strike * np.exp(-rate * time_to_expiry) * norm.cdf(-d2)) / 365
            
            return {
                'price': round(price, 2),
                'delta': round(delta, 4),
                'gamma': round(gamma, 6),
                'theta': round(theta, 4),
                'vega': round(vega, 4)
            }
        except:
            return {}
    
    @staticmethod
    def _empty_analysis() -> Dict:
        return {
            'pcr_ratio': 1.0,
            'market_sentiment': 'Neutral',
            'sentiment_description': 'No data available',
            'max_call_oi_strike': 0,
            'max_put_oi_strike': 0,
            'total_call_oi': 0,
            'total_put_oi': 0,
            'atm_strike': 0,
            'implied_volatility': {},
            'strategy_recommendation': {
                'strategy': 'N/A',
                'description': 'Insufficient data',
                'rationale': 'Options data not available',
                'risk': 'N/A',
                'reward': 'N/A'
            },
            'expiry': 'N/A'
        }
