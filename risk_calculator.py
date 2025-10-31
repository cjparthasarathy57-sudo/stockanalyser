import pandas as pd
import numpy as np
from typing import Dict

class RiskManagementCalculator:
    
    @staticmethod
    def calculate_position_size(account_balance: float, risk_per_trade_pct: float, 
                                entry_price: float, stop_loss: float) -> Dict:
        if entry_price <= 0 or stop_loss <= 0 or account_balance <= 0:
            return RiskManagementCalculator._empty_position_sizing()
        
        risk_amount = account_balance * (risk_per_trade_pct / 100)
        
        risk_per_share = abs(entry_price - stop_loss)
        
        if risk_per_share == 0:
            return RiskManagementCalculator._empty_position_sizing()
        
        position_size = int(risk_amount / risk_per_share)
        
        total_investment = position_size * entry_price
        
        investment_pct = (total_investment / account_balance) * 100 if account_balance > 0 else 0
        
        max_loss = position_size * risk_per_share
        
        return {
            'position_size': position_size,
            'total_investment': round(total_investment, 2),
            'investment_percentage': round(investment_pct, 2),
            'risk_amount': round(risk_amount, 2),
            'risk_per_share': round(risk_per_share, 2),
            'max_loss': round(max_loss, 2)
        }
    
    @staticmethod
    def calculate_reward_risk_ratio(entry: float, target: float, stop_loss: float) -> Dict:
        if entry <= 0:
            return {'ratio': '1:1', 'risk': 0, 'reward': 0}
        
        risk = abs(entry - stop_loss)
        reward = abs(target - entry)
        
        if risk == 0:
            return {'ratio': '1:1', 'risk': 0, 'reward': round(reward, 2)}
        
        ratio = reward / risk
        
        return {
            'ratio': f"1:{round(ratio, 2)}",
            'risk': round(risk, 2),
            'reward': round(reward, 2),
            'risk_pct': round((risk / entry) * 100, 2),
            'reward_pct': round((reward / entry) * 100, 2)
        }
    
    @staticmethod
    def calculate_stop_loss_levels(entry_price: float, atr: float, trading_style: str = 'Swing') -> Dict:
        multipliers = {
            'Scalping': {'tight': 0.5, 'normal': 1.0, 'wide': 1.5},
            'Intraday': {'tight': 1.0, 'normal': 1.5, 'wide': 2.0},
            'Swing': {'tight': 1.5, 'normal': 2.0, 'wide': 2.5},
            'Positional': {'tight': 2.0, 'normal': 2.5, 'wide': 3.0}
        }
        
        mults = multipliers.get(trading_style, multipliers['Swing'])
        
        return {
            'tight_sl': round(entry_price - (atr * mults['tight']), 2),
            'normal_sl': round(entry_price - (atr * mults['normal']), 2),
            'wide_sl': round(entry_price - (atr * mults['wide']), 2),
            'atr_value': round(atr, 2)
        }
    
    @staticmethod
    def calculate_target_levels(entry_price: float, atr: float, trading_style: str = 'Swing') -> Dict:
        multipliers = {
            'Scalping': {'conservative': 1.0, 'moderate': 1.5, 'aggressive': 2.0},
            'Intraday': {'conservative': 1.5, 'moderate': 2.0, 'aggressive': 3.0},
            'Swing': {'conservative': 2.0, 'moderate': 3.0, 'aggressive': 4.5},
            'Positional': {'conservative': 3.0, 'moderate': 4.5, 'aggressive': 6.0}
        }
        
        mults = multipliers.get(trading_style, multipliers['Swing'])
        
        return {
            'conservative_target': round(entry_price + (atr * mults['conservative']), 2),
            'moderate_target': round(entry_price + (atr * mults['moderate']), 2),
            'aggressive_target': round(entry_price + (atr * mults['aggressive']), 2)
        }
    
    @staticmethod
    def portfolio_allocation_strategy(total_capital: float, num_positions: int = 5, 
                                     max_allocation_pct: float = 20) -> Dict:
        if total_capital <= 0 or num_positions <= 0:
            return {'per_position': 0, 'max_positions': 0}
        
        per_position_equal = total_capital / num_positions
        
        max_per_position = total_capital * (max_allocation_pct / 100)
        
        recommended_allocation = min(per_position_equal, max_per_position)
        
        actual_max_positions = int(total_capital / recommended_allocation) if recommended_allocation > 0 else 0
        
        return {
            'total_capital': total_capital,
            'recommended_per_position': round(recommended_allocation, 2),
            'max_positions': actual_max_positions,
            'allocation_percentage': round((recommended_allocation / total_capital) * 100, 2),
            'diversification_level': 'Good' if num_positions >= 5 else 'Improve'
        }
    
    @staticmethod
    def _empty_position_sizing() -> Dict:
        return {
            'position_size': 0,
            'total_investment': 0,
            'investment_percentage': 0,
            'risk_amount': 0,
            'risk_per_share': 0,
            'max_loss': 0
        }
