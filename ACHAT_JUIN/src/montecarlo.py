import numpy as np
import pandas as pd
from typing import Tuple, Dict

class MonteCarloEngine:
    def __init__(self, prices_df: pd.DataFrame, num_paths: int = 10000, horizon_days: int = 100, seed: int = 42):
        self.df = prices_df.copy()
        self.num_paths = num_paths
        self.horizon = horizon_days
        self.seed = seed
        self.dt = 1.0 / 252.0
        self.is_calibrated = False
        
    def calibrate(self):
        """
        Calibrate CBOT to Geometric Brownian Motion (GBM).
        Calibrate Basis to Ornstein-Uhlenbeck (OU) mean-reverting process.
        """
        # CBOT params
        cbot_rets = self.df['CBOT_ret'].dropna()
        self.mu_cbot = cbot_rets.mean() * 252 
        self.sigma_cbot = cbot_rets.std() * np.sqrt(252)
        self.s0_cbot = self.df['close_cbot'].iloc[-1]
        
        # Basis params (OU) using linear regression X_{t} - X_{t-1} = a + b * X_{t-1} + e
        basis = self.df['BASIS'].dropna().values
        self.s0_basis = basis[-1]
        y = basis[1:] - basis[:-1]
        x = basis[:-1]
        
        b, a = np.polyfit(x, y, 1)
        # b = -theta * dt -> theta = -b / dt
        if b < 0:
            self.theta_basis = -b / self.dt 
            self.mu_basis = -a / b 
        else:
            self.theta_basis = 0.5 # fallback weak mean reversion
            self.mu_basis = basis.mean()
            
        residuals = y - (a + b * x)
        self.sigma_basis = np.std(residuals) / np.sqrt(self.dt)
        
        # Correlation between CBOT log returns and Basis diff residuals
        # Need to align lengths
        min_len = min(len(cbot_rets[1:]), len(residuals))
        self.correlation = np.corrcoef(cbot_rets[1:min_len+1], residuals[:min_len])[0, 1]
        self.is_calibrated = True
        
    def simulate(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Simulate correlated paths.
        Returns: 
        cbot_paths: shape (horizon, num_paths)
        basis_paths: shape (horizon, num_paths)
        """
        if not self.is_calibrated:
            self.calibrate()
            
        np.random.seed(self.seed)
        
        # Correlated standard normal shocks
        Z1 = np.random.normal(0, 1, (self.horizon, self.num_paths))
        Z2 = np.random.normal(0, 1, (self.horizon, self.num_paths))
        
        # Cholesky 
        # W1 = Z1
        # W2 = corr * Z1 + sqrt(1 - corr^2) * Z2
        W_cbot = Z1
        W_basis = self.correlation * Z1 + np.sqrt(1 - self.correlation**2) * Z2
        
        # Initialize paths
        cbot_paths = np.zeros((self.horizon + 1, self.num_paths))
        basis_paths = np.zeros((self.horizon + 1, self.num_paths))
        
        cbot_paths[0] = self.s0_cbot
        basis_paths[0] = self.s0_basis
        
        for t in range(1, self.horizon + 1):
            # GBM for CBOT
            drift_cbot = (self.mu_cbot - 0.5 * self.sigma_cbot**2) * self.dt
            diffusion_cbot = self.sigma_cbot * np.sqrt(self.dt) * W_cbot[t-1]
            cbot_paths[t] = cbot_paths[t-1] * np.exp(drift_cbot + diffusion_cbot)
            
            # OU for Basis
            drift_basis = self.theta_basis * (self.mu_basis - basis_paths[t-1]) * self.dt
            diffusion_basis = self.sigma_basis * np.sqrt(self.dt) * W_basis[t-1]
            basis_paths[t] = basis_paths[t-1] + drift_basis + diffusion_basis
            
        return cbot_paths, basis_paths

