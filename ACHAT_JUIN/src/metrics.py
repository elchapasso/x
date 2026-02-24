import pandas as pd
import numpy as np
import scipy.stats as stats
from dataclasses import dataclass
from typing import Dict, Any

@dataclass
class RiskMetrics:
    annualized_vol: Dict[str, float]
    var_95: Dict[str, float]
    cvar_95: Dict[str, float]
    var_99: Dict[str, float]
    cvar_99: Dict[str, float]
    max_drawdown: Dict[str, float]
    skewness: Dict[str, float]
    kurtosis: Dict[str, float]
    correlations: pd.DataFrame
    beta: Dict[str, float]
    variance_decomposition: Dict[str, float]

class MetricsCalculator:
    def __init__(self, prices_df: pd.DataFrame, conversion_factor: float = 22.04622):
        self.df = prices_df.copy()
        self.cf = conversion_factor
        
    def compute_all_metrics(self) -> RiskMetrics:
        # Annualized Volatility (assuming 252 trading days)
        ann_vol = {}
        for col in ['FLAT_ret', 'PRIME_ret', 'CBOT_ret']:
            ann_vol[col.replace('_ret', '')] = self.df[col].std() * np.sqrt(252)
            
        # Tail Metrics (using empirical historical simulation)
        var_95, cvar_95, var_99, cvar_99 = {}, {}, {}, {}
        for col in ['FLAT_ret', 'PRIME_ret']:
            name = col.replace('_ret', '')
            rets = self.df[col].dropna()
            var_95[name] = np.percentile(rets, 5)
            cvar_95[name] = rets[rets <= var_95[name]].mean()
            var_99[name] = np.percentile(rets, 1)
            cvar_99[name] = rets[rets <= var_99[name]].mean()
            
        # Max Drawdown
        max_dd = {}
        for col in ['FLAT', 'PRIME']:
            roll_max = self.df[col].cummax()
            drawdown = (self.df[col] - roll_max) / roll_max
            max_dd[col] = drawdown.min()
            
        # Distribution Diagnostics
        skewness, kurtosis = {}, {}
        for col in ['FLAT_ret', 'PRIME_ret', 'CBOT_ret']:
            name = col.replace('_ret', '')
            skewness[name] = self.df[col].skew()
            kurtosis[name] = self.df[col].kurtosis()
            
        # Correlations
        corr_cols = ['FLAT', 'PRIME', 'close_cbot', 'fut_basis']
        correlations = self.df[corr_cols].corr()
        
        # Betas
        # Beta of PRIME to CBOT: Cov(PRIME_ret, CBOT_ret) / Var(CBOT_ret)
        cov_matrix = self.df[['FLAT_ret', 'PRIME_ret', 'CBOT_ret']].cov()
        betas = {
            'PRIME_to_CBOT': cov_matrix.loc['PRIME_ret', 'CBOT_ret'] / cov_matrix.loc['CBOT_ret', 'CBOT_ret'],
            'FLAT_to_PRIME': cov_matrix.loc['FLAT_ret', 'PRIME_ret'] / cov_matrix.loc['PRIME_ret', 'PRIME_ret']
        }
        
        # Variance Decomposition (PRIME variance explained by CBOT vs BASIS)
        # We work in absolute diffs since PRIME = (CBOT + BASIS) * cf
        var_cbot_conv = self.df['CBOT_conv_diff'].var()
        var_basis_conv = (self.df['BASIS_diff'] * self.cf).var()
        cov_cb = self.df['CBOT_conv_diff'].cov(self.df['BASIS_diff'] * self.cf)
        var_prime = self.df['PRIME_diff'].var()
        
        var_decomp = {
            'CBOT_contribution': var_cbot_conv / var_prime,
            'BASIS_contribution': var_basis_conv / var_prime,
            'Interaction_contribution': (2 * cov_cb) / var_prime
        }
        
        return RiskMetrics(
            annualized_vol=ann_vol,
            var_95=var_95,
            cvar_95=cvar_95,
            var_99=var_99,
            cvar_99=cvar_99,
            max_drawdown=max_dd,
            skewness=skewness,
            kurtosis=kurtosis,
            correlations=correlations,
            beta=betas,
            variance_decomposition=var_decomp
        )
        
    def generate_rolling_vols(self, window: int = 20) -> pd.DataFrame:
        rolling = pd.DataFrame(index=self.df.index)
        rolling['FLAT_vol'] = self.df['FLAT_ret'].rolling(window).std() * np.sqrt(252)
        rolling['PRIME_vol'] = self.df['PRIME_ret'].rolling(window).std() * np.sqrt(252)
        rolling['CBOT_vol'] = self.df['CBOT_ret'].rolling(window).std() * np.sqrt(252)
        return rolling
