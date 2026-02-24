import numpy as np
import pandas as pd
from typing import Dict, Any, List
from src.config import ProjectConfig

class OptionsPricer:
    def __init__(self, options_df: pd.DataFrame, config: ProjectConfig):
        self.df = options_df.copy()
        self.config = config
        self.cf = config.business_assumptions.conversion_factor
        
        # Ensure standard columns exist
        if 'Strike_CBOT' not in self.df.columns:
            self.df['Strike_CBOT'] = self.df['Strike'] / 100.0
            
        # Put Premiums proxy
        if 'Put Premium' not in self.df.columns:
            if 'Put Last' in self.df.columns:
                self.df['Put Premium'] = self.df['Put Last'].fillna(self.df['Put Theo Price'])
            elif 'Put Theo Price' in self.df.columns:
                self.df['Put Premium'] = self.df['Put Theo Price']
            else:
                self.df['Put Premium'] = 0.0

    def get_market_call(self, strike_target: float) -> float:
        """Find the nearest strike and return the call premium."""
        idx = (self.df['Strike_CBOT'] - strike_target).abs().idxmin()
        return self.df.loc[idx, 'Call Premium'] / 100.0 # Premiums are in points, div 100 to decimal
        
    def get_market_put(self, strike_target: float) -> float:
        """Find the nearest strike and return the put premium."""
        idx = (self.df['Strike_CBOT'] - strike_target).abs().idxmin()
        return self.df.loc[idx, 'Put Premium'] / 100.0

    def get_actual_strike(self, strike_target: float) -> float:
        idx = (self.df['Strike_CBOT'] - strike_target).abs().idxmin()
        return self.df.loc[idx, 'Strike_CBOT']

    def evaluate_long_call(self, S: np.ndarray, strike: float, premium: float = None) -> np.ndarray:
        """
        Payoff for buying a call.
        Net CBOT cost = min(S, K) + Premium
        Returns Array of costs
        """
        K = self.get_actual_strike(strike)
        P = premium if premium is not None else self.get_market_call(strike)
        payoff = np.maximum(S - K, 0)
        net_cbot = S - payoff + P
        return net_cbot
        
    def evaluate_call_spread(self, S: np.ndarray, k_lower: float, k_upper: float) -> np.ndarray:
        """
        Buy lower call, sell higher call.
        Net CBOT = S - (max(S-K1, 0) - max(S-K2, 0)) + P1 - P2
        """
        K1 = self.get_actual_strike(k_lower)
        K2 = self.get_actual_strike(k_upper)
        P1 = self.get_market_call(K1)
        P2 = self.get_market_call(K2)
        
        payoff = np.maximum(S - K1, 0) - np.maximum(S - K2, 0)
        net_cbot = S - payoff + (P1 - P2)
        return net_cbot
        
    def evaluate_collar(self, S: np.ndarray, k_put: float, k_call: float) -> np.ndarray:
        """
        Buy call (cap), Sell put (floor) to finance.
        Net CBOT = S - max(S-Kc, 0) + max(Kp-S, 0) + Pc - Pp
        """
        Kc = self.get_actual_strike(k_call)
        Kp = self.get_actual_strike(k_put)
        Pc = self.get_market_call(Kc)
        Pp = self.get_market_put(Kp)
        
        hedge_payoff = np.maximum(S - Kc, 0) - np.maximum(Kp - S, 0)
        net_cbot = S - hedge_payoff + (Pc - Pp)
        return net_cbot
