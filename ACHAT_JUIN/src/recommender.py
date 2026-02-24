import numpy as np
import pandas as pd
from typing import Dict, List

class Recommender:
    def __init__(self, mc_results: pd.DataFrame, scenario_results: pd.DataFrame):
        """
        mc_results: DataFrame with paths per column, shape (num_paths, num_strategies)
        scenario_results: DataFrame with strategies as columns, scenarios as index
        """
        self.mc_df = mc_results
        self.scen_df = scenario_results
        
    def generate_summary_metrics(self) -> pd.DataFrame:
        metrics = []
        for col in self.mc_df.columns:
            costs = self.mc_df[col]
            metrics.append({
                "Strategy": col,
                "Expected_Cost": costs.mean(),
                "Median_Cost": costs.median(),
                "Std_Dev": costs.std(),
                "VaR_95": np.percentile(costs, 95), # 95% worst case cost (since cost is positive, 95th percentile is high cost)
                "CVaR_95": costs[costs >= np.percentile(costs, 95)].mean(),
                "Best_Case_5pct": np.percentile(costs, 5)
            })
        df = pd.DataFrame(metrics).set_index("Strategy")
        return df

    def get_recommendations(self) -> Dict[str, str]:
        """
        Returns the best strategy name for each risk profile.
        """
        df = self.generate_summary_metrics()
        
        # Conservative: minimizes 95% CVaR (worst case tail risk).
        cons_best = df['CVaR_95'].idxmin()
        
        # Aggressive: minimizes Expected Cost (assumes willing to take tail risk for upside).
        agg_best = df['Expected_Cost'].idxmin()
        
        # Balanced: minimizes combo of Expected Cost and CVaR (50/50 weighting of normalized scores)
        norm_expected = (df['Expected_Cost'] - df['Expected_Cost'].min()) / (df['Expected_Cost'].max() - df['Expected_Cost'].min() + 1e-9)
        norm_cvar = (df['CVaR_95'] - df['CVaR_95'].min()) / (df['CVaR_95'].max() - df['CVaR_95'].min() + 1e-9)
        
        score = norm_expected * 0.5 + norm_cvar * 0.5
        bal_best = score.idxmin()
            
        return {
            "Conservative": cons_best,
            "Balanced": bal_best,
            "Aggressive": agg_best
        }
