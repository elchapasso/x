import numpy as np
import pandas as pd
from typing import Dict, Any
from src.options import OptionsPricer
from src.strategy import StrategyEvaluator
from src.config import ProjectConfig

class ScenarioEngine:
    def __init__(self, cbot_init: float, basis_init: float, flat_init: float, pricer: OptionsPricer, config: ProjectConfig):
        self.cbot_init = cbot_init
        self.basis_init = basis_init
        self.flat_init = flat_init
        self.pricer = pricer
        self.config = config
        
    def generate_scenarios(self) -> Dict[str, Dict[str, float]]:
        """
        Define stress scenarios: final CBOT and BASIS states.
        """
        return {
            "Base_Case": {"cbot": self.cbot_init, "basis": self.basis_init},
            "Bull_Market_Moderate": {"cbot": self.cbot_init * 1.10, "basis": self.basis_init},
            "Bull_Market_Extreme": {"cbot": self.cbot_init * 1.25, "basis": self.basis_init},
            "Bear_Market_Moderate": {"cbot": self.cbot_init * 0.90, "basis": self.basis_init},
            "Bear_Market_Extreme": {"cbot": self.cbot_init * 0.75, "basis": self.basis_init},
            "Basis_Widening_Bad": {"cbot": self.cbot_init, "basis": self.basis_init + 2.0},
            "Basis_Tightening_Good": {"cbot": self.cbot_init, "basis": self.basis_init - 2.0},
            "Combined_Bad_Stress": {"cbot": self.cbot_init * 1.25, "basis": self.basis_init + 2.5},
            "Combined_Good": {"cbot": self.cbot_init * 0.75, "basis": self.basis_init - 2.5}
        }
        
    def run_scenarios(self, strikes: Dict[str, float]) -> pd.DataFrame:
        scenarios = self.generate_scenarios()
        cbot_states = np.array([v["cbot"] for v in scenarios.values()])
        basis_states = np.array([v["basis"] for v in scenarios.values()])
        
        # Trick StrategyEvaluator by providing a mock path
        # shape expected: (horizon+1, num_paths). We provide (2, num_paths)
        cbot_paths = np.vstack([np.repeat(self.cbot_init, len(cbot_states)), cbot_states])
        basis_paths = np.vstack([np.repeat(self.basis_init, len(basis_states)), basis_states])
        
        evaluator = StrategyEvaluator(cbot_paths, basis_paths, self.pricer, self.config)
        df_results = evaluator.run_all_strategies(self.flat_init, strikes)
        
        df_results.index = list(scenarios.keys())
        return df_results

    def sensitivity_grid(self, strikes: Dict[str, float], cbot_range_pct: list, basis_range_abs: list) -> pd.DataFrame:
        """
        Generates a 2D sensitivity grid for a specific strategy (e.g. PRIME_Wait)
        cbot_range_pct: [-0.2, -0.1, 0, 0.1, 0.2]
        basis_range_abs: [-2, -1, 0, 1, 2]
        """
        cbot_vals = [self.cbot_init * (1 + pct) for pct in cbot_range_pct]
        basis_vals = [self.basis_init + shift for shift in basis_range_abs]
        
        cbot_grid, basis_grid = np.meshgrid(cbot_vals, basis_vals)
        cbot_flat = cbot_grid.flatten()
        basis_flat = basis_grid.flatten()
        
        cbot_paths = np.vstack([np.repeat(self.cbot_init, len(cbot_flat)), cbot_flat])
        basis_paths = np.vstack([np.repeat(self.basis_init, len(basis_flat)), basis_flat])
        
        evaluator = StrategyEvaluator(cbot_paths, basis_paths, self.pricer, self.config)
        df_results = evaluator.run_all_strategies(self.flat_init, strikes)
        
        df_results['CBOT_Shift_Pct'] = np.repeat(cbot_range_pct, len(basis_range_abs))
        df_results['Basis_Shift_Abs'] = np.tile(basis_range_abs, len(cbot_range_pct))
        
        return df_results
