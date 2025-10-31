import pandas as pd
import pandas_ta as ta
import numpy as np
from typing import Dict, List, Tuple

class TechnicalAnalysisEngine:
    
    @staticmethod
    def _safe_get_column(result, patterns: list, default_name: str = None):
        if result is None or (isinstance(result, pd.DataFrame) and result.empty):
            return None
        
        if isinstance(result, pd.Series):
            return result
        
        if isinstance(result, pd.DataFrame):
            for pattern in patterns:
                matching_cols = [c for c in result.columns if pattern in str(c)]
                if matching_cols:
                    return result[matching_cols[0]]
        
        return None
    
    @staticmethod
    def calculate_all_indicators(df: pd.DataFrame, trading_style: str = 'Swing') -> pd.DataFrame:
        if df.empty or len(df) < 50:
            return df
        
        df = df.copy()
        
        try:
            rsi_period = TechnicalAnalysisEngine.get_rsi_period(trading_style)
            ema_fast, ema_slow = TechnicalAnalysisEngine.get_ema_periods(trading_style)
            
            rsi_result = ta.rsi(df['Close'], length=rsi_period)
            if rsi_result is not None:
                df['RSI'] = rsi_result
            
            macd = ta.macd(df['Close'], fast=12, slow=26, signal=9)
            if macd is not None and not macd.empty:
                macd_col = TechnicalAnalysisEngine._safe_get_column(macd, ['MACD_'])
                signal_col = TechnicalAnalysisEngine._safe_get_column(macd, ['MACDs_', 'signal'])
                hist_col = TechnicalAnalysisEngine._safe_get_column(macd, ['MACDh_', 'histogram'])
                
                if macd_col is not None:
                    df['MACD'] = macd_col
                if signal_col is not None:
                    df['MACD_signal'] = signal_col
                if hist_col is not None:
                    df['MACD_hist'] = hist_col
            
            bbands = ta.bbands(df['Close'], length=20, std=2)
            if bbands is not None and not bbands.empty:
                upper_col = TechnicalAnalysisEngine._safe_get_column(bbands, ['BBU'])
                middle_col = TechnicalAnalysisEngine._safe_get_column(bbands, ['BBM'])
                lower_col = TechnicalAnalysisEngine._safe_get_column(bbands, ['BBL'])
                
                if upper_col is not None:
                    df['BB_upper'] = upper_col
                if middle_col is not None:
                    df['BB_middle'] = middle_col
                if lower_col is not None:
                    df['BB_lower'] = lower_col
            
            ema_f = ta.ema(df['Close'], length=ema_fast)
            if ema_f is not None:
                df['EMA_fast'] = ema_f
            
            ema_s = ta.ema(df['Close'], length=ema_slow)
            if ema_s is not None:
                df['EMA_slow'] = ema_s
            
            sma20 = ta.sma(df['Close'], length=20)
            if sma20 is not None:
                df['SMA_20'] = sma20
            
            sma50 = ta.sma(df['Close'], length=50)
            if sma50 is not None:
                df['SMA_50'] = sma50
            
            sma200 = ta.sma(df['Close'], length=200)
            if sma200 is not None:
                df['SMA_200'] = sma200
            
            atr = ta.atr(df['High'], df['Low'], df['Close'], length=14)
            if atr is not None:
                df['ATR'] = atr
            
            adx = ta.adx(df['High'], df['Low'], df['Close'], length=14)
            if adx is not None and not adx.empty:
                adx_col = TechnicalAnalysisEngine._safe_get_column(adx, ['ADX'])
                dmp_col = TechnicalAnalysisEngine._safe_get_column(adx, ['DMP'])
                dmn_col = TechnicalAnalysisEngine._safe_get_column(adx, ['DMN'])
                
                if adx_col is not None:
                    df['ADX'] = adx_col
                if dmp_col is not None:
                    df['DI_plus'] = dmp_col
                if dmn_col is not None:
                    df['DI_minus'] = dmn_col
            
            stoch = ta.stoch(df['High'], df['Low'], df['Close'], k=14, d=3)
            if stoch is not None and not stoch.empty:
                k_col = TechnicalAnalysisEngine._safe_get_column(stoch, ['STOCHk'])
                d_col = TechnicalAnalysisEngine._safe_get_column(stoch, ['STOCHd'])
                
                if k_col is not None:
                    df['Stoch_K'] = k_col
                if d_col is not None:
                    df['Stoch_D'] = d_col
            
            cci = ta.cci(df['High'], df['Low'], df['Close'], length=20)
            if cci is not None:
                df['CCI'] = cci
            
            willr = ta.willr(df['High'], df['Low'], df['Close'], length=14)
            if willr is not None:
                df['Williams_R'] = willr
            
            obv = ta.obv(df['Close'], df['Volume'])
            if obv is not None:
                df['OBV'] = obv
            
            mfi = ta.mfi(df['High'], df['Low'], df['Close'], df['Volume'], length=14)
            if mfi is not None:
                df['MFI'] = mfi
            
            try:
                df_with_index = df.set_index('Date')
                vwap = ta.vwap(df_with_index['High'], df_with_index['Low'], df_with_index['Close'], df_with_index['Volume'])
                if vwap is not None:
                    df['VWAP'] = vwap.values
            except:
                pass
            
            supertrend = ta.supertrend(df['High'], df['Low'], df['Close'], length=10, multiplier=3)
            if supertrend is not None and not supertrend.empty:
                st_col = TechnicalAnalysisEngine._safe_get_column(supertrend, ['SUPERT'])
                std_col = TechnicalAnalysisEngine._safe_get_column(supertrend, ['SUPERTd'])
                
                if st_col is not None:
                    df['SuperTrend'] = st_col
                if std_col is not None:
                    df['SuperTrend_direction'] = std_col
            
            try:
                ichimoku = ta.ichimoku(df['High'], df['Low'], df['Close'])
                if ichimoku is not None and len(ichimoku) > 0:
                    ich_df = ichimoku[0]
                    if not ich_df.empty:
                        its_col = TechnicalAnalysisEngine._safe_get_column(ich_df, ['ITS'])
                        iks_col = TechnicalAnalysisEngine._safe_get_column(ich_df, ['IKS'])
                        isa_col = TechnicalAnalysisEngine._safe_get_column(ich_df, ['ISA'])
                        isb_col = TechnicalAnalysisEngine._safe_get_column(ich_df, ['ISB'])
                        
                        if its_col is not None:
                            df['Ichimoku_conversion'] = its_col
                        if iks_col is not None:
                            df['Ichimoku_base'] = iks_col
                        if isa_col is not None:
                            df['Ichimoku_span_a'] = isa_col
                        if isb_col is not None:
                            df['Ichimoku_span_b'] = isb_col
            except:
                pass
            
            psar = ta.psar(df['High'], df['Low'], df['Close'])
            if psar is not None and not psar.empty:
                psarl_col = TechnicalAnalysisEngine._safe_get_column(psar, ['PSARl'])
                psars_col = TechnicalAnalysisEngine._safe_get_column(psar, ['PSARs'])
                
                if psarl_col is not None:
                    df['PSAR'] = psarl_col
                    if psars_col is not None:
                        df['PSAR'] = df['PSAR'].fillna(psars_col)
                elif psars_col is not None:
                    df['PSAR'] = psars_col
            
            kc = ta.kc(df['High'], df['Low'], df['Close'], length=20, scalar=2)
            if kc is not None and not kc.empty:
                kcu_col = TechnicalAnalysisEngine._safe_get_column(kc, ['KCU'])
                kcb_col = TechnicalAnalysisEngine._safe_get_column(kc, ['KCB'])
                kcl_col = TechnicalAnalysisEngine._safe_get_column(kc, ['KCL'])
                
                if kcu_col is not None:
                    df['KC_upper'] = kcu_col
                if kcb_col is not None:
                    df['KC_middle'] = kcb_col
                if kcl_col is not None:
                    df['KC_lower'] = kcl_col
            
            roc = ta.roc(df['Close'], length=12)
            if roc is not None:
                df['ROC'] = roc
            
            tsi = ta.tsi(df['Close'], fast=13, slow=25)
            if tsi is not None:
                df['TSI'] = tsi
            
            wma = ta.wma(df['Close'], length=20)
            if wma is not None:
                df['WMA_20'] = wma
            
            hma = ta.hma(df['Close'], length=20)
            if hma is not None:
                df['HMA'] = hma
            
            tema = ta.tema(df['Close'], length=20)
            if tema is not None:
                df['TEMA'] = tema
            
            dema = ta.dema(df['Close'], length=20)
            if dema is not None:
                df['DEMA'] = dema
            
            cmo = ta.cmo(df['Close'], length=14)
            if cmo is not None:
                df['CMO'] = cmo
            
            cmf = ta.cmf(df['High'], df['Low'], df['Close'], df['Volume'], length=20)
            if cmf is not None:
                df['CMF'] = cmf
            
            aroon = ta.aroon(df['High'], df['Low'], length=25)
            if aroon is not None and not aroon.empty:
                aroonu_col = TechnicalAnalysisEngine._safe_get_column(aroon, ['AROONU'])
                aroond_col = TechnicalAnalysisEngine._safe_get_column(aroon, ['AROOND'])
                aroonosc_col = TechnicalAnalysisEngine._safe_get_column(aroon, ['AROONOSC'])
                
                if aroonu_col is not None:
                    df['Aroon_Up'] = aroonu_col
                if aroond_col is not None:
                    df['Aroon_Down'] = aroond_col
                if aroonosc_col is not None:
                    df['Aroon_Osc'] = aroonosc_col
            
            uo = ta.uo(df['High'], df['Low'], df['Close'])
            if uo is not None:
                df['UO'] = uo
            
        except Exception as e:
            print(f"Error calculating indicators: {e}")
        
        return df
    
    @staticmethod
    def get_rsi_period(trading_style: str) -> int:
        periods = {
            'Scalping': 9,
            'Intraday': 14,
            'Swing': 14,
            'Positional': 21
        }
        return periods.get(trading_style, 14)
    
    @staticmethod
    def get_ema_periods(trading_style: str) -> Tuple[int, int]:
        periods = {
            'Scalping': (5, 13),
            'Intraday': (9, 21),
            'Swing': (20, 50),
            'Positional': (50, 200)
        }
        return periods.get(trading_style, (20, 50))
    
    @staticmethod
    def calculate_technical_score(df: pd.DataFrame) -> Dict:
        if df.empty or len(df) < 2:
            return {'score': 50, 'signal': 'HOLD', 'strength': 'Neutral'}
        
        latest = df.iloc[-1]
        prev = df.iloc[-2]
        
        score = 50
        signals = []
        
        if pd.notna(latest.get('RSI')):
            rsi = latest['RSI']
            if rsi < 30:
                score += 10
                signals.append('RSI Oversold (Bullish)')
            elif rsi > 70:
                score -= 10
                signals.append('RSI Overbought (Bearish)')
            elif 40 <= rsi <= 60:
                signals.append('RSI Neutral')
        
        if pd.notna(latest.get('MACD')) and pd.notna(latest.get('MACD_signal')):
            if latest['MACD'] > latest['MACD_signal'] and prev['MACD'] <= prev['MACD_signal']:
                score += 15
                signals.append('MACD Bullish Crossover')
            elif latest['MACD'] < latest['MACD_signal'] and prev['MACD'] >= prev['MACD_signal']:
                score -= 15
                signals.append('MACD Bearish Crossover')
            elif latest['MACD'] > latest['MACD_signal']:
                score += 5
                signals.append('MACD Bullish')
            else:
                score -= 5
                signals.append('MACD Bearish')
        
        if pd.notna(latest.get('EMA_fast')) and pd.notna(latest.get('EMA_slow')):
            if latest['EMA_fast'] > latest['EMA_slow']:
                score += 10
                signals.append('EMA Bullish Trend')
            else:
                score -= 10
                signals.append('EMA Bearish Trend')
        
        if pd.notna(latest.get('BB_upper')) and pd.notna(latest.get('BB_lower')):
            if latest['Close'] < latest['BB_lower']:
                score += 8
                signals.append('Price Below Lower BB (Bullish)')
            elif latest['Close'] > latest['BB_upper']:
                score -= 8
                signals.append('Price Above Upper BB (Bearish)')
        
        if pd.notna(latest.get('ADX')):
            adx = latest['ADX']
            if adx > 25:
                if pd.notna(latest.get('DI_plus')) and pd.notna(latest.get('DI_minus')):
                    if latest['DI_plus'] > latest['DI_minus']:
                        score += 8
                        signals.append(f'Strong Uptrend (ADX: {adx:.1f})')
                    else:
                        score -= 8
                        signals.append(f'Strong Downtrend (ADX: {adx:.1f})')
        
        if pd.notna(latest.get('SuperTrend_direction')):
            if latest['SuperTrend_direction'] == 1:
                score += 10
                signals.append('SuperTrend Bullish')
            else:
                score -= 10
                signals.append('SuperTrend Bearish')
        
        if pd.notna(latest.get('Stoch_K')) and pd.notna(latest.get('Stoch_D')):
            if latest['Stoch_K'] < 20:
                score += 7
                signals.append('Stochastic Oversold')
            elif latest['Stoch_K'] > 80:
                score -= 7
                signals.append('Stochastic Overbought')
        
        if len(df) > 5:
            volume_avg = df['Volume'].tail(20).mean()
            if latest['Volume'] > volume_avg * 1.5:
                score += 5
                signals.append('High Volume Activity')
        
        score = max(0, min(100, score))
        
        if score >= 65:
            signal = 'BUY'
            strength = 'Strong'
        elif score >= 55:
            signal = 'BUY'
            strength = 'Moderate'
        elif score >= 45:
            signal = 'HOLD'
            strength = 'Neutral'
        elif score >= 35:
            signal = 'SELL'
            strength = 'Moderate'
        else:
            signal = 'SELL'
            strength = 'Strong'
        
        return {
            'score': score,
            'signal': signal,
            'strength': strength,
            'signals': signals
        }
