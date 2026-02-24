import pandas as pd
import numpy as np
import logging

def simulate_strategy(df: pd.DataFrame, params: dict, rules: dict) -> tuple:
    """
    Simulates a time-constrained grid procurement strategy.
    
    params: 
        total_contracts (int): Target volume
        start_date (datetime): Start of execution window
        end_date (datetime): Deadline to reach total_contracts
        ref_price_type (str): 'Start Price', 'Rolling Average', 'Last Executed'
        rolling_window (int): Window if 'Rolling Average'
        slippage_pct (float): Percentage slippage per trade
        commission (float): Fixed cost per contract
        max_daily_cap (int): Safety cap avoiding massive block buys
        
    rules:
        rule_type (str): 'Step Grid', 'Volatility-Scaled'
        grid_levels (list): List of negative percentages [-1, -2, -5]
        grid_multipliers (list): List of floats [1.0, 1.5, 2.5]
        vol_k (float): Scaling factor if rule_type is 'Volatility-Scaled'
        catchup_enforced (bool): If True, forces minimum TWAP speed
    """
    
    # Filter working data
    work_df = df.copy()
    work_df = work_df[(work_df.index >= params['start_date']) & (work_df.index <= params['end_date'])]
    
    if work_df.empty:
        raise ValueError("No data available in the selected date range.")
    
    trading_days = len(work_df)
    total_target = params['total_contracts']
    base_daily_qty = total_target / trading_days
    
    # Pre-calculate references
    start_price = work_df['PRICE_SERIES'].iloc[0]
    work_df['Roll_Avg'] = work_df['PRICE_SERIES'].rolling(params.get('rolling_window', 5), min_periods=1).mean()
    
    # State tracking
    contracts_bought = 0
    trades = []
    last_executed_price = start_price
    
    for i in range(trading_days):
        current_date = work_df.index[i]
        current_price = work_df['PRICE_SERIES'].iloc[i]
        
        days_remaining = trading_days - i
        contracts_remaining = total_target - contracts_bought
        
        if contracts_remaining <= 0:
            break
            
        # 1. Determine Reference Price
        if params['ref_price_type'] == 'Start Price':
            ref_price = start_price
        elif params['ref_price_type'] == 'Rolling Average':
            ref_price = work_df['Roll_Avg'].iloc[i]
        else: # 'Last Executed'
            ref_price = last_executed_price
            
        # Calculate % Drop from reference
        pct_change = (current_price - ref_price) / ref_price * 100
        
        # 2. Apply Sizing Rules
        buy_qty = base_daily_qty
        
        if rules['rule_type'] == 'Step Grid':
            # Find the largest triggered multiplier
            multiplier = 1.0 # default logic: market goes up, buy 1x (or could be 0x conditionally)
            for level, mult in zip(sorted(rules['grid_levels'], reverse=True), rules['grid_multipliers']):
                if pct_change <= level:
                    multiplier = mult
                    break # Found the deepest triggered bucket
            
            buy_qty = base_daily_qty * multiplier
            
        elif rules['rule_type'] == 'Volatility-Scaled':
            # Formula: base_size * (1 + k * drop_magnitude / volatility)
            # Simulated vol proxy: recent 20d standard deviation of returns
            # For simplicity, if dropping, we scale up.
            if pct_change < 0:
                recent_vol = work_df['PRICE_SERIES'].iloc[max(0, i-20):i+1].pct_change().std() * np.sqrt(252)
                vol_proxy = recent_vol if recent_vol > 0.01 else 0.15 # Fallback
                drop_mag = abs(pct_change) / 100
                buy_qty = base_daily_qty * (1 + rules['vol_k'] * (drop_mag / vol_proxy))
            else:
                buy_qty = base_daily_qty # If market is rallying, stick to base
                
        # 3. Catch-Up Logic
        min_required_speed = contracts_remaining / days_remaining
        if rules['catchup_enforced']:
            buy_qty = max(buy_qty, min_required_speed)
            
        # 4. Caps & Limits
        buy_qty = min(buy_qty, params['max_daily_cap'])
        buy_qty = min(buy_qty, contracts_remaining) # Don't overshoot 660
        
        # 5. Execute Trade
        # Slippage + transaction costs
        price_w_slippage = current_price * (1 + (params['slippage_pct']/100))
        trade_cost = (buy_qty * price_w_slippage) + (buy_qty * params['commission'])
        
        trades.append({
            'Date': current_date,
            'Price_Raw': current_price,
            'Ref_Price': ref_price,
            'Pct_Change_from_Ref': pct_change,
            'Qty_Bought': buy_qty,
            'Exec_Price': price_w_slippage,
            'Gross_Cost': trade_cost,
            'Cumulative_Qty': contracts_bought + buy_qty
        })
        
        contracts_bought += buy_qty
        if buy_qty > 0:
            last_executed_price = current_price
            
    # Compile Results
    trades_df = pd.DataFrame(trades).set_index('Date')
    
    # --- Benchmarks ---
    # TWAP: Buy exactly base_daily_qty every day
    twap_qty = total_target / trading_days
    twap_cost = sum([twap_qty * p * (1 + (params['slippage_pct']/100)) + (twap_qty * params['commission']) for p in work_df['PRICE_SERIES']])
    
    start_cost = total_target * start_price * (1 + (params['slippage_pct']/100)) + (total_target * params['commission'])
    end_cost = total_target * work_df['PRICE_SERIES'].iloc[-1] * (1 + (params['slippage_pct']/100)) + (total_target * params['commission'])
    
    # Calculate Metrics
    actual_total_cost = trades_df['Gross_Cost'].sum()
    avg_exec_price = actual_total_cost / total_target if total_target > 0 else 0
    worst_day_qty = trades_df['Qty_Bought'].max()
    
    best_possible_price = work_df['PRICE_SERIES'].min()
    best_possible_cost = total_target * best_possible_price * (1 + (params['slippage_pct']/100)) + (total_target * params['commission'])
    
    metrics = {
        'Total_Cost': actual_total_cost,
        'Avg_Exec_Price': avg_exec_price,
        'Contracts_Filled': contracts_bought,
        'Target_Reached': contracts_bought >= (total_target - 0.01), # Float tolerance
        'Worst_Day_Qty': worst_day_qty,
        'TWAP_Cost': twap_cost,
        'Start_Cost': start_cost,
        'End_Cost': end_cost,
        'Savings_vs_TWAP': twap_cost - actual_total_cost,
        'Savings_vs_Start': start_cost - actual_total_cost,
        'Regret_vs_Perfect': actual_total_cost - best_possible_cost
    }
    
    return trades_df, metrics

def run_monte_carlo_resampling(df: pd.DataFrame, params: dict, rules: dict, n_paths: int = 500) -> dict:
    """Bootstraps index returns to create synthetic paths and scores the strategy against TWAP."""
    base_returns = df['PRICE_SERIES'].pct_change().dropna().values
    start_price = df['PRICE_SERIES'].iloc[0]
    trading_days = len(df[(df.index >= params['start_date']) & (df.index <= params['end_date'])])
    
    results = []
    twaps = []
    
    for _ in range(n_paths):
        # Sample returns with replacement
        synth_rets = np.random.choice(base_returns, size=trading_days)
        # Reconstruct path
        path = start_price * np.exp(np.cumsum(synth_rets))
        
        synth_df = pd.DataFrame({'PRICE_SERIES': path}, index=pd.date_range(params['start_date'], periods=trading_days))
        
        try:
            _, m = simulate_strategy(synth_df, params, rules)
            results.append(m['Total_Cost'])
            twaps.append(m['TWAP_Cost'])
        except Exception as e:
            continue
            
    if not results:
        return {}
        
    results_arr = np.array(results)
    twaps_arr = np.array(twaps)
    
    beats_twap = np.mean(results_arr < twaps_arr) * 100
    
    return {
        'Exp_Cost_Mean': np.mean(results_arr),
        'P5_Cost': np.percentile(results_arr, 5),
        'P50_Cost': np.percentile(results_arr, 50),
        'P95_Cost': np.percentile(results_arr, 95),
        'Prob_Beat_TWAP': beats_twap
    }
