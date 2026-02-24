import pandas as pd
import numpy as np
import logging

def clean_options_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Cleans raw options data, primarily handling European decimal commas
    and standardizing column names for robust matching.
    """
    cleaned_df = df.copy()
    
    # Standardize column names (strip whitespace, title case)
    cleaned_df.columns = [str(c).strip().title() for c in cleaned_df.columns]
    
    # Common column mappings if variations exist
    col_mappings = {
        'Callprice': 'Call Price',
        'Putprice': 'Put Price',
        'Strikes': 'Strike',
        'Call 18 Kt': 'Call 18KT',
        'Put 18 Kt': 'Put 18KT'
    }
    cleaned_df.rename(columns=col_mappings, inplace=True)
    
    # Required columns check
    req_cols = ['Call Price', 'Strike', 'Put Price']
    missing = [c for c in req_cols if c not in cleaned_df.columns]
    if missing:
        raise ValueError(f"Missing required columns in upload: {missing}")
        
    # Convert numerical columns robustly (European commas to dots)
    numeric_cols = req_cols + [c for c in ['Call 18KT', 'Put 18KT'] if c in cleaned_df.columns]
    
    for col in numeric_cols:
        if cleaned_df[col].dtype == 'object':
            # Replace European decimal comma with dot
            cleaned_df[col] = cleaned_df[col].str.replace(',', '.', regex=False)
            # Remove any thousands separators if misformatted (assuming space or apostrophe, rare for decimals)
            cleaned_df[col] = cleaned_df[col].str.replace(' ', '', regex=False)
        cleaned_df[col] = pd.to_numeric(cleaned_df[col], errors='coerce')
        
    # Drop rows where Strike or prices are NaN
    cleaned_df.dropna(subset=req_cols, inplace=True)
    
    # Ensure no negative prices or strikes
    if (cleaned_df[req_cols] < 0).any().any():
        raise ValueError("Options data cannot contain negative prices or strikes.")
        
    cleaned_df = cleaned_df.sort_values(by='Strike').reset_index(drop=True)
    return cleaned_df

def simulate_strategy_pnl(df: pd.DataFrame, strategy: str, 
                          s_min: float, s_max: float, steps: int,
                          strikes_dict: dict, multiplier: float = 1.0) -> pd.DataFrame:
    """
    Calculates PnL for selected option strategies across a range of final underlying prices (S_T).
    
    strategy: 'Single Call', 'Single Put', 'Call Spread', 'Put Spread', 'Collar'
    strikes_dict: {'k1': 45.0, 'k2': 50.0} containing required strikes for the strategy
    multiplier: Scalar to apply to raw Call/Put prices to get total premium cost (ignored if 18KT column used)
    """
    
    S_T = np.linspace(s_min, s_max, steps)
    results = pd.DataFrame({'S_T': S_T})
    
    total_premium = 0.0
    total_payoff = np.zeros(steps)
    
    def get_premium(k: float, opt_type: str) -> float:
        """Helper to extract premium from the dataframe."""
        row = df[df['Strike'] == k]
        if row.empty:
            raise ValueError(f"Strike {k} not found in the dataset.")
            
        # Prefer the pre-scaled 18KT column if it exists, otherwise use raw price * multiplier
        if opt_type == 'Call' and 'Call 18KT' in df.columns and not pd.isna(row['Call 18KT'].iloc[0]):
            return float(row['Call 18KT'].iloc[0])
        elif opt_type == 'Put' and 'Put 18KT' in df.columns and not pd.isna(row['Put 18KT'].iloc[0]):
            return float(row['Put 18KT'].iloc[0])
        else:
            col_name = f"{opt_type} Price"
            return float(row[col_name].iloc[0]) * multiplier

    try:
        if strategy == 'Single Call':
            k = strikes_dict['k1']
            prem = get_premium(k, 'Call')
            payoff = np.maximum(S_T - k, 0) * multiplier # Scale payoff by volume as well
            total_premium += prem # Cost to buy
            total_payoff += payoff
            
        elif strategy == 'Single Put':
            k = strikes_dict['k1']
            prem = get_premium(k, 'Put')
            payoff = np.maximum(k - S_T, 0) * multiplier
            total_premium += prem # Cost to buy
            total_payoff += payoff
            
        elif strategy == 'Call Spread':
            # Buy K1, Sell K2 (Bull Call Spread assumed, K1 < K2)
            k1, k2 = strikes_dict['k1'], strikes_dict['k2']
            if k1 >= k2:
                raise ValueError("For a Call Spread, Long Strike (K1) must be less than Short Strike (K2).")
            
            prem_buy = get_premium(k1, 'Call')
            prem_sell = get_premium(k2, 'Call')
            
            payoff_buy = np.maximum(S_T - k1, 0) * multiplier
            payoff_sell = -np.maximum(S_T - k2, 0) * multiplier # Negative because we are short
            
            total_premium += (prem_buy - prem_sell) # Net cost = Buy cost - Sell credit
            total_payoff += (payoff_buy + payoff_sell)
            
        elif strategy == 'Put Spread':
            # Buy K1, Sell K2 (Bear Put Spread assumed, K1 > K2)
            k1, k2 = strikes_dict['k1'], strikes_dict['k2']
            if k1 <= k2:
                raise ValueError("For a Put Spread, Long Strike (K1) must be greater than Short Strike (K2).")
                
            prem_buy = get_premium(k1, 'Put')
            prem_sell = get_premium(k2, 'Put')
            
            payoff_buy = np.maximum(k1 - S_T, 0) * multiplier
            payoff_sell = -np.maximum(k2 - S_T, 0) * multiplier
            
            total_premium += (prem_buy - prem_sell)
            total_payoff += (payoff_buy + payoff_sell)
            
        elif strategy == 'Collar':
            # Buy Put K1, Sell Call K2 (Zero-cost collar goal, K1 < K2)
            k_put, k_call = strikes_dict['k1'], strikes_dict['k2']
            if k_put >= k_call:
                raise ValueError("For a Collar, Put Strike (Floor) must be less than Call Strike (Cap).")
                
            prem_put_buy = get_premium(k_put, 'Put')
            prem_call_sell = get_premium(k_call, 'Call')
            
            payoff_put = np.maximum(k_put - S_T, 0) * multiplier
            payoff_call = -np.maximum(S_T - k_call, 0) * multiplier # Negative payoff obligation
            
            total_premium += (prem_put_buy - prem_call_sell) # Net cost
            total_payoff += (payoff_put + payoff_call)
            
        else:
            raise ValueError(f"Unknown strategy: {strategy}")
            
    except Exception as e:
        raise RuntimeError(f"Simulation Error: {str(e)}")

    results['Payoff_Gross'] = total_payoff
    results['Net_Premium_Cost'] = total_premium # Constant across all S_T
    results['PnL_Net'] = total_payoff - total_premium # Final mathematical profit/loss
    
    return results
