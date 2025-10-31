import pandas as pd
import numpy as np
from typing import Dict, List
from technical_analysis import TechnicalAnalysisEngine
from pattern_recognition import PatternRecognition
from ai_predictor import AIPredictionEngine

class TradeSignalGenerator:
    
    @staticmethod
    def generate_trade_recommendation(df: pd.DataFrame, symbol: str, trading_style: str = 'Swing') -> Dict:
        if df.empty or len(df) < 50:
            return TradeSignalGenerator._empty_recommendation(symbol)
        
        tech_score = TechnicalAnalysisEngine.calculate_technical_score(df)
        
        patterns = PatternRecognition.detect_candlestick_patterns(df)
        chart_patterns = PatternRecognition.detect_chart_patterns(df)
        support_resistance = PatternRecognition.detect_support_resistance(df)
        
        days_ahead = {'Scalping': 1, 'Intraday': 1, 'Swing': 5, 'Positional': 10}.get(trading_style, 5)
        ai_prediction = AIPredictionEngine.predict_price(df, days_ahead, trading_style)
        
        combined_confidence = int((tech_score['score'] * 0.6 + ai_prediction['confidence'] * 0.4))
        
        current_price = df['Close'].iloc[-1]
        atr = df['ATR'].iloc[-1] if 'ATR' in df.columns and pd.notna(df['ATR'].iloc[-1]) else current_price * 0.02
        
        if tech_score['signal'] == 'BUY' and ai_prediction['direction'] == 'UP':
            final_signal = 'BUY'
            
            stop_loss_multiplier = {'Scalping': 1.0, 'Intraday': 1.5, 'Swing': 2.0, 'Positional': 2.5}.get(trading_style, 2.0)
            stop_loss = current_price - (atr * stop_loss_multiplier)
            
            target_multiplier = {'Scalping': 1.5, 'Intraday': 2.0, 'Swing': 3.0, 'Positional': 4.0}.get(trading_style, 3.0)
            target_1 = current_price + (atr * target_multiplier)
            target_2 = current_price + (atr * target_multiplier * 1.5)
            
            risk = current_price - stop_loss
            reward = target_1 - current_price
            risk_reward = f"1:{round(reward/risk, 1)}" if risk > 0 else "1:2"
            
        elif tech_score['signal'] == 'SELL' and ai_prediction['direction'] == 'DOWN':
            final_signal = 'SELL'
            
            stop_loss_multiplier = {'Scalping': 1.0, 'Intraday': 1.5, 'Swing': 2.0, 'Positional': 2.5}.get(trading_style, 2.0)
            stop_loss = current_price + (atr * stop_loss_multiplier)
            
            target_multiplier = {'Scalping': 1.5, 'Intraday': 2.0, 'Swing': 3.0, 'Positional': 4.0}.get(trading_style, 3.0)
            target_1 = current_price - (atr * target_multiplier)
            target_2 = current_price - (atr * target_multiplier * 1.5)
            
            risk = stop_loss - current_price
            reward = current_price - target_1
            risk_reward = f"1:{round(reward/risk, 1)}" if risk > 0 else "1:2"
            
        else:
            final_signal = 'HOLD'
            stop_loss = current_price * 0.97
            target_1 = current_price * 1.03
            target_2 = current_price * 1.05
            risk_reward = "1:1.5"
        
        reasoning = TradeSignalGenerator._generate_reasoning(
            tech_score, ai_prediction, patterns, chart_patterns, final_signal
        )
        
        return {
            'symbol': symbol,
            'signal': final_signal,
            'confidence': combined_confidence,
            'entry_price': round(current_price, 2),
            'target_1': round(target_1, 2),
            'target_2': round(target_2, 2),
            'stop_loss': round(stop_loss, 2),
            'risk_reward': risk_reward,
            'trading_style': trading_style,
            'technical_score': tech_score['score'],
            'ai_confidence': ai_prediction['confidence'],
            'ai_prediction': ai_prediction['predicted_price'],
            'price_forecast_pct': ai_prediction['price_change_pct'],
            'reasoning': reasoning,
            'key_levels': {
                'support': support_resistance.get('support', []),
                'resistance': support_resistance.get('resistance', [])
            },
            'patterns': patterns,
            'chart_patterns': chart_patterns
        }
    
    @staticmethod
    def _generate_reasoning(tech_score: Dict, ai_prediction: Dict, patterns: List, chart_patterns: List, signal: str) -> str:
        reasons = []
        
        if signal == 'BUY':
            reasons.append(f"Technical analysis shows {tech_score['strength'].lower()} bullish momentum (Score: {tech_score['score']}/100)")
            reasons.append(f"AI model predicts {ai_prediction['price_change_pct']:+.1f}% price movement with {ai_prediction['confidence']}% confidence")
        elif signal == 'SELL':
            reasons.append(f"Technical analysis shows {tech_score['strength'].lower()} bearish pressure (Score: {tech_score['score']}/100)")
            reasons.append(f"AI model forecasts {ai_prediction['price_change_pct']:+.1f}% downward movement with {ai_prediction['confidence']}% confidence")
        else:
            reasons.append(f"Mixed signals detected - Technical score: {tech_score['score']}/100")
            reasons.append(f"AI prediction shows limited directional conviction ({ai_prediction['confidence']}% confidence)")
        
        key_signals = tech_score.get('signals', [])[:3]
        if key_signals:
            reasons.append("Key indicators: " + ", ".join(key_signals))
        
        if patterns:
            pattern_names = [p['pattern'] for p in patterns[:2]]
            reasons.append(f"Candlestick patterns detected: {', '.join(pattern_names)}")
        
        if chart_patterns:
            chart_pattern_names = [p['pattern'] for p in chart_patterns]
            reasons.append(f"Chart structure: {', '.join(chart_pattern_names)}")
        
        return " | ".join(reasons)
    
    @staticmethod
    def _empty_recommendation(symbol: str) -> Dict:
        return {
            'symbol': symbol,
            'signal': 'HOLD',
            'confidence': 50,
            'entry_price': 0,
            'target_1': 0,
            'target_2': 0,
            'stop_loss': 0,
            'risk_reward': '1:1',
            'trading_style': 'N/A',
            'technical_score': 50,
            'ai_confidence': 50,
            'ai_prediction': 0,
            'price_forecast_pct': 0,
            'reasoning': 'Insufficient data for analysis',
            'key_levels': {'support': [], 'resistance': []},
            'patterns': [],
            'chart_patterns': []
        }
