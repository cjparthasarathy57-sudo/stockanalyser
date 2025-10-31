import pandas as pd
import numpy as np
from typing import List, Dict

class PatternRecognition:
    
    @staticmethod
    def detect_candlestick_patterns(df: pd.DataFrame) -> List[Dict]:
        if df.empty or len(df) < 3:
            return []
        
        patterns = []
        latest = df.iloc[-1]
        prev = df.iloc[-2] if len(df) > 1 else None
        prev2 = df.iloc[-3] if len(df) > 2 else None
        
        body = abs(latest['Close'] - latest['Open'])
        total_range = latest['High'] - latest['Low']
        upper_shadow = latest['High'] - max(latest['Open'], latest['Close'])
        lower_shadow = min(latest['Open'], latest['Close']) - latest['Low']
        
        if total_range == 0:
            return patterns
        
        if body / total_range < 0.1:
            patterns.append({
                'pattern': 'Doji',
                'signal': 'Neutral/Reversal',
                'strength': 'Moderate',
                'description': 'Indecision in the market, potential reversal'
            })
        
        is_bullish = latest['Close'] > latest['Open']
        
        if body / total_range < 0.3 and lower_shadow > body * 2 and upper_shadow < body * 0.5:
            if not is_bullish:
                patterns.append({
                    'pattern': 'Hammer',
                    'signal': 'Bullish Reversal',
                    'strength': 'Strong',
                    'description': 'Bullish reversal pattern after downtrend'
                })
        
        if body / total_range < 0.3 and upper_shadow > body * 2 and lower_shadow < body * 0.5:
            if is_bullish:
                patterns.append({
                    'pattern': 'Shooting Star',
                    'signal': 'Bearish Reversal',
                    'strength': 'Strong',
                    'description': 'Bearish reversal pattern after uptrend'
                })
        
        if prev is not None:
            prev_body = abs(prev['Close'] - prev['Open'])
            prev_is_bullish = prev['Close'] > prev['Open']
            
            if not prev_is_bullish and is_bullish:
                if latest['Open'] <= prev['Close'] and latest['Close'] > prev['Open']:
                    if body > prev_body:
                        patterns.append({
                            'pattern': 'Bullish Engulfing',
                            'signal': 'Bullish Reversal',
                            'strength': 'Very Strong',
                            'description': 'Strong bullish reversal - large green candle engulfs previous red'
                        })
            
            if prev_is_bullish and not is_bullish:
                if latest['Open'] >= prev['Close'] and latest['Close'] < prev['Open']:
                    if body > prev_body:
                        patterns.append({
                            'pattern': 'Bearish Engulfing',
                            'signal': 'Bearish Reversal',
                            'strength': 'Very Strong',
                            'description': 'Strong bearish reversal - large red candle engulfs previous green'
                        })
        
        if prev is not None and prev2 is not None:
            prev_is_bullish = prev['Close'] > prev['Open']
            prev2_is_bullish = prev2['Close'] > prev2['Open']
            
            if not prev2_is_bullish and not prev_is_bullish and is_bullish:
                if latest['Close'] > (prev2['Open'] + prev2['Close']) / 2:
                    patterns.append({
                        'pattern': 'Morning Star',
                        'signal': 'Bullish Reversal',
                        'strength': 'Very Strong',
                        'description': 'Three-candle bullish reversal pattern'
                    })
            
            if prev2_is_bullish and prev_is_bullish and not is_bullish:
                if latest['Close'] < (prev2['Open'] + prev2['Close']) / 2:
                    patterns.append({
                        'pattern': 'Evening Star',
                        'signal': 'Bearish Reversal',
                        'strength': 'Very Strong',
                        'description': 'Three-candle bearish reversal pattern'
                    })
        
        if body / total_range > 0.85:
            patterns.append({
                'pattern': 'Marubozu',
                'signal': 'Bullish' if is_bullish else 'Bearish',
                'strength': 'Strong',
                'description': f'Strong {"buying" if is_bullish else "selling"} pressure - no wicks'
            })
        
        return patterns
    
    @staticmethod
    def detect_support_resistance(df: pd.DataFrame, window: int = 20) -> Dict:
        if df.empty or len(df) < window:
            return {'support': [], 'resistance': []}
        
        support_levels = []
        resistance_levels = []
        
        recent_data = df.tail(min(100, len(df)))
        
        highs = recent_data['High'].values
        lows = recent_data['Low'].values
        
        for i in range(window, len(highs) - window):
            if highs[i] == max(highs[i-window:i+window+1]):
                resistance_levels.append(highs[i])
            
            if lows[i] == min(lows[i-window:i+window+1]):
                support_levels.append(lows[i])
        
        support_levels = sorted(set([round(s, 2) for s in support_levels]))[-3:]
        resistance_levels = sorted(set([round(r, 2) for r in resistance_levels]))[:3]
        
        return {
            'support': support_levels,
            'resistance': resistance_levels
        }
    
    @staticmethod
    def detect_chart_patterns(df: pd.DataFrame) -> List[Dict]:
        patterns = []
        
        if len(df) < 50:
            return patterns
        
        recent = df.tail(50)
        closes = recent['Close'].values
        
        trend = np.polyfit(range(len(closes)), closes, 1)[0]
        
        if trend > 0:
            patterns.append({
                'pattern': 'Uptrend',
                'signal': 'Bullish',
                'strength': 'Moderate',
                'description': 'Price making higher highs and higher lows'
            })
        elif trend < 0:
            patterns.append({
                'pattern': 'Downtrend',
                'signal': 'Bearish',
                'strength': 'Moderate',
                'description': 'Price making lower highs and lower lows'
            })
        
        volatility = recent['Close'].std()
        mean_price = recent['Close'].mean()
        
        if volatility / mean_price < 0.02:
            patterns.append({
                'pattern': 'Consolidation',
                'signal': 'Neutral',
                'strength': 'Moderate',
                'description': 'Price consolidating in a tight range - breakout expected'
            })
        
        return patterns
