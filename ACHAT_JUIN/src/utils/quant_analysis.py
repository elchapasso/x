import pandas as pd
import numpy as np
from scipy.stats import norm
import streamlit as st

@st.cache_data
def load_uploaded_file(uploaded_file) -> pd.DataFrame:
    """Helper to load CSV or Excel safely."""
    if uploaded_file.name.endswith('.csv'):
        return pd.read_csv(uploaded_file, sep=None, engine='python')
    else:
        return pd.read_excel(uploaded_file)

def clean_harmonize_data(df: pd.DataFrame, mapping: dict, conv_cbot: float) -> pd.DataFrame:
    """
    Standardizes the uploaded DataFrame into a uniform format expected by the quant module.
    Dates are parsed, missing values forward-filled, units converted to USD/MT.
    """
    # Create mapped dataframe
    mapped_df = pd.DataFrame()
    mapped_df['date'] = pd.to_datetime(df[mapping['date_col']])
    mapped_df.set_index('date', inplace=True)
    mapped_df.sort_index(inplace=True)

    mapped_df['flat_price'] = pd.to_numeric(df[mapping['flat_col']].values, errors='coerce')
    mapped_df['cbot_price'] = pd.to_numeric(df[mapping['cbot_col']].values, errors='coerce')
    mapped_df['basis_price'] = pd.to_numeric(df[mapping['basis_col']].values, errors='coerce')
    
    # Forward fill missing daily spots
    mapped_df.ffill(inplace=True)
    mapped_df.dropna(inplace=True)

    # Unit Conversion assuming Flat is already correct, CBOT + basis needs multiplier
    mapped_df['PRIME'] = (mapped_df['cbot_price'] + mapped_df['basis_price']) * conv_cbot
    mapped_df['FLAT'] = mapped_df['flat_price']
    
    # Spread Calculation
    mapped_df['SPREAD'] = mapped_df['FLAT'] - mapped_df['PRIME']

    return mapped_df

def compute_returns(df: pd.DataFrame, ret_type: str = 'log') -> pd.DataFrame:
    """Computes basic returns (Log or Simple) on primary underlying assets."""
    ret_df = pd.DataFrame(index=df.index)
    if ret_type == 'log':
        ret_df['r_flat'] = np.log(df['FLAT'] / df['FLAT'].shift(1))
        ret_df['r_prime'] = np.log(df['PRIME'] / df['PRIME'].shift(1))
        ret_df['r_cbot'] = np.log(df['cbot_price'] / df['cbot_price'].shift(1))
    else:
        ret_df['r_flat'] = df['FLAT'].pct_change()
        ret_df['r_prime'] = df['PRIME'].pct_change()
        ret_df['r_cbot'] = df['cbot_price'].pct_change()
        
    ret_df.dropna(inplace=True)
    return ret_df

def get_descriptive_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Generate basic descriptive summary statistics for N, Mean, Median, Min, Max, Std, CV"""
    metrics = ['FLAT', 'PRIME', 'SPREAD']
    stats = []
    
    for m in metrics:
        s = {
            'Metric': m,
            'N': df[m].count(),
            'Mean': df[m].mean(),
            'Median': df[m].median(),
            'Min': df[m].min(),
            'Max': df[m].max(),
            'Range': df[m].max() - df[m].min(),
            'Std_Dev': df[m].std(),
            'CV': df[m].std() / df[m].mean() if df[m].mean() != 0 else np.nan
        }
        stats.append(s)
        
    return pd.DataFrame(stats).set_index('Metric')

def compute_volatility(ret_df: pd.DataFrame, window: int, ann_factor: float) -> pd.DataFrame:
    """Calculates rolling and full annualized volatilities."""
    vols = pd.DataFrame(index=ret_df.index)
    
    vols['flat_roll_vol'] = ret_df['r_flat'].rolling(window).std() * np.sqrt(ann_factor)
    vols['prime_roll_vol'] = ret_df['r_prime'].rolling(window).std() * np.sqrt(ann_factor)
    
    return vols.dropna()

def compute_downside_risk(ret_df: pd.DataFrame, prices_df: pd.DataFrame, method: str = 'historical', conf_lvl_95: float = 0.05, conf_lvl_99: float = 0.01) -> dict:
    """Calculates downside risk. Method handles Historical or Parametric distributions."""
    risk_metrics = {}
    
    for col, p_col in zip(['r_flat', 'r_prime'], ['FLAT', 'PRIME']):
        current_price = prices_df[p_col].iloc[-1]
        returns = ret_df[col].dropna().values
        
        if method == 'historical':
            var_95_pct = np.percentile(returns, conf_lvl_95 * 100)
            var_99_pct = np.percentile(returns, conf_lvl_99 * 100)
            es_95_pct = returns[returns <= var_95_pct].mean()
        else:
            # Parametric Normal
            mu = np.mean(returns)
            sigma = np.std(returns)
            var_95_pct = norm.ppf(conf_lvl_95, mu, sigma)
            var_99_pct = norm.ppf(conf_lvl_99, mu, sigma)
            
            # ES under normal distribution
            es_95_pct = mu - sigma * (norm.pdf(norm.ppf(conf_lvl_95)) / conf_lvl_95)

        # Convert back to USD impact
        risk_metrics[p_col] = {
            'VaR_95_USD': abs(current_price * var_95_pct),
            'VaR_99_USD': abs(current_price * var_99_pct),
            'ES_95_USD': abs(current_price * es_95_pct),
            'Max_Drawdown_Pct': (prices_df[p_col] / prices_df[p_col].cummax() - 1).min() * 100
        }
        
    return risk_metrics

def compute_spread_metrics(df: pd.DataFrame) -> dict:
    """Analyzes the raw price differential between strategies."""
    spread = df['SPREAD']
    mean_spread = spread.mean()
    std_spread = spread.std()
    
    z_scores = (spread - mean_spread) / std_spread if std_spread != 0 else np.zeros(len(spread))
    
    return {
        'mean': mean_spread,
        'std': std_spread,
        'pct_time_positive': (spread > 0).mean() * 100,
        'current_z_score': z_scores.iloc[-1],
        'z_series': z_scores
    }

def run_scenarios(base_cbot: float, base_basis: float, base_flat: float, volume_mt: float, conv_factor: float) -> pd.DataFrame:
    """Runs deterministic shocks against the CBOT/Basis legs."""
    shocks = [-0.20, -0.15, -0.10, -0.05, -0.02, 0.0, 0.02, 0.05, 0.10, 0.15, 0.20]
    results = []
    
    baseline_flat_total = base_flat * volume_mt
    
    for s in shocks:
        cbot_shocked = base_cbot * (1 + s)
        # Assuming basis remains static in this basic scenario layout for brevity, but can be matrix crossed
        prime_shocked_punit = (cbot_shocked + base_basis) * conv_factor
        prime_shocked_total = prime_shocked_punit * volume_mt
        
        results.append({
            'CBOT_Shock': f"{s*100:+.0f}%",
            'CBOT_Price': cbot_shocked,
            'Basis_Applied': base_basis,
            'Math_Formula': f"({cbot_shocked:.2f} CBOT + {base_basis:.2f} Basis) * {conv_factor:.5f} CF",
            'Prime_Unit_Cost': prime_shocked_punit,
            'Prime_Total_Cost': prime_shocked_total,
            'Diff_vs_Flat_Total': baseline_flat_total - prime_shocked_total,
        })
        
    return pd.DataFrame(results).set_index('CBOT_Shock')
