import numpy as np
import pandas as pd
from typing import Dict, Any

from src.config import ProjectConfig
from src.options import OptionsPricer

class StrategyEvaluator:
    def __init__(self, cbot_paths: np.ndarray, basis_paths: np.ndarray, pricer: OptionsPricer, config: ProjectConfig):
        """
        cbot_paths: shape (horizon+1, num_paths)
        basis_paths: shape (horizon+1, num_paths)
        """
        self.cbot_final = cbot_paths[-1] # Shape (num_paths,)
        self.basis_final = basis_paths[-1]
        self.basis_initial = basis_paths[0][0] if len(basis_paths.shape) > 1 else basis_paths[0]
        if isinstance(self.basis_initial, np.ndarray):
             self.basis_initial = self.basis_initial[0]
        self.pricer = pricer
        self.cf = config.business_assumptions.conversion_factor
        self.config = config
        
    def eval_prime_wait(self) -> np.ndarray:
        # Fix both later
        return (self.cbot_final + self.basis_final) * self.cf
        
    def eval_prime_full_basis_now(self) -> np.ndarray:
        # Fix basis now, CBOT later
        return (self.cbot_final + self.basis_initial) * self.cf
        
    def eval_prime_partial_basis(self, pct_now: float) -> np.ndarray:
        eff_basis = pct_now * self.basis_initial + (1 - pct_now) * self.basis_final
        return (self.cbot_final + eff_basis) * self.cf
        
    def eval_flat_now(self, flat_initial: float) -> np.ndarray:
        # Cost is known and deterministic. FLAT is natively quoted, do not apply CF.
        return np.full_like(self.cbot_final, flat_initial)
        
    def eval_long_call(self, strike: float, pct_basis_now: float = 1.0) -> np.ndarray:
        net_cbot = self.pricer.evaluate_long_call(self.cbot_final, strike)
        eff_basis = pct_basis_now * self.basis_initial + (1 - pct_basis_now) * self.basis_final
        return (net_cbot + eff_basis) * self.cf
        
    def eval_call_spread(self, k_lower: float, k_upper: float, pct_basis_now: float = 1.0) -> np.ndarray:
        net_cbot = self.pricer.evaluate_call_spread(self.cbot_final, k_lower, k_upper)
        eff_basis = pct_basis_now * self.basis_initial + (1 - pct_basis_now) * self.basis_final
        return (net_cbot + eff_basis) * self.cf
        
    def eval_collar(self, k_put: float, k_call: float, pct_basis_now: float = 1.0) -> np.ndarray:
        net_cbot = self.pricer.evaluate_collar(self.cbot_final, k_put, k_call)
        eff_basis = pct_basis_now * self.basis_initial + (1 - pct_basis_now) * self.basis_final
        return (net_cbot + eff_basis) * self.cf

    def run_all_strategies(self, flat_initial: float, strikes: Dict[str, float]) -> pd.DataFrame:
        results = {}
        
        results['PRIME_Wait'] = self.eval_prime_wait()
        results['PRIME_Full_Basis_Now'] = self.eval_prime_full_basis_now()
        results['FLAT_Now'] = self.eval_flat_now(flat_initial)
        
        for pct in self.config.strategies.partial_basis_fixation_pcts:
            results[f'PRIME_Basis_{int(pct*100)}pct_Now'] = self.eval_prime_partial_basis(pct)
            
        # Options overlays (100% basis fixed now for baseline comparison to remove basis risk noise)
        s0 = self.cbot_final.mean() # proxy if strikes not provided well
        k_call = strikes.get('call_strike', s0 * 1.05)
        k_spread_lower = strikes.get('spread_lower', s0 * 1.05)
        k_spread_upper = strikes.get('spread_upper', s0 * 1.15)
        k_put = strikes.get('put_strike', s0 * 0.95)
        
        results['PRIME_Long_Call'] = self.eval_long_call(k_call, pct_basis_now=1.0)
        results['PRIME_Call_Spread'] = self.eval_call_spread(k_spread_lower, k_spread_upper, pct_basis_now=1.0)
        results['PRIME_Collar'] = self.eval_collar(k_put, k_call, pct_basis_now=1.0)
        
        return pd.DataFrame(results)
