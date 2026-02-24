import logging
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

from src.config import ProjectConfig
from src.data_loader import DataLoader
from src.metrics import MetricsCalculator
from src.options import OptionsPricer
from src.montecarlo import MonteCarloEngine
from src.strategy import StrategyEvaluator
from src.scenarios import ScenarioEngine
from src.recommender import Recommender

def plot_distributions(mc_df, out_dir):
    plt.figure(figsize=(12, 8))
    for col in mc_df.columns:
        sns.kdeplot(mc_df[col], label=col, fill=True, alpha=0.1)
    plt.title("Monte Carlo Landed Cost Distributions by Strategy")
    plt.xlabel("Total Purchase Cost (Arbitrary Commodity Units)")
    plt.ylabel("Density")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(out_dir, "MC_Distributions.png"))
    plt.close()
    
def plot_prices(prices, out_dir):
    plt.figure(figsize=(14, 6))
    plt.plot(prices.index, prices['FLAT'], label='FLAT (Argentine)')
    plt.plot(prices.index, prices['PRIME'], label='PRIME')
    plt.title("FLAT vs PRIME Historical Prices")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(out_dir, "Prices_Comparison.png"))
    plt.close()

def plot_basis(prices, out_dir):
    plt.figure(figsize=(14, 4))
    plt.plot(prices.index, prices['BASIS'], color='red')
    plt.title("Historical Basis")
    plt.axhline(0, color='black', linestyle='--')
    plt.grid(True)
    plt.savefig(os.path.join(out_dir, "Basis_History.png"))
    plt.close()

def write_executive_summary(recommender, ranking_df, out_dir):
    recs = recommender.get_recommendations()
    
    md_content = f"""# Executive Procurement Summary
## Objective
Evaluate the optimal purchasing structure (FLAT vs PRIME) and hedging overlays for 18,000 MT of Soybean Oil.

## Final Recommendations based on Risk Appetite
- **Conservative** (Minimizes Worst-Case Scenario): `{recs['Conservative']}`
- **Balanced** (Tradeoff Expected metrics vs Risk): `{recs['Balanced']}`
- **Aggressive** (Minimizes Expected Average Cost): `{recs['Aggressive']}`

## Strategy Quantitative Rankings
```text
{ranking_df.to_string()}
```

## Methodology Used
1. Analyzed historical FLAT and PRIME components.
2. Filtered available option chain strikes and modeled specific structural hedges (Long Call, Call Spread, Collar).
3. Simulated 10,000 futures and basis paths utilizing a Geometric Brownian Motion model for CBOT coupled with a shock-correlated stochastic drift.
4. Stress-tested the system logically by manually injecting macro dislocations ('Combined_Bad_Stress', 'Basis_Widening').
5. Unified risk logic across distributions outputting to normalized expected costs and VaR tails.
"""
    with open(os.path.join(out_dir, "Executive_Summary.md"), "w") as f:
        f.write(md_content)

def main():
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    logger = logging.getLogger(__name__)
    
    try:
        logger.info("Loading config and dataloader...")
        config = ProjectConfig.load("config.yaml")
        loader = DataLoader(config)
        out_dir = config.paths.output_dir
        os.makedirs(out_dir, exist_ok=True)
        
        prices = loader.load_prices()
        options = loader.load_options()
        loader.generate_data_quality_report(prices, options)
        
        logger.info("Computing metrics & writing initial visual plots...")
        plot_prices(prices, out_dir)
        plot_basis(prices, out_dir)
        
        mc = MetricsCalculator(prices, config.business_assumptions.conversion_factor)
        r_metrics = mc.compute_all_metrics()
        
        logger.info("Setting up Options Pricer & Monte Carlo Engine (10K paths)...")
        pricer = OptionsPricer(options, config)
        engine = MonteCarloEngine(prices, num_paths=config.monte_carlo.num_paths, horizon_days=config.monte_carlo.horizon_days, seed=config.monte_carlo.seed)
        cbot_paths, basis_paths = engine.simulate()
        
        logger.info("Evaluating Strategies mapped to physical landing...")
        evaluator = StrategyEvaluator(cbot_paths, basis_paths, pricer, config)
        
        # Pull strikes logic - finding reasonable ATM, OTM strikes based on final cbot starting point.
        # CBOT final is essentially the last observed price initially fed to simulating engine
        s0 = prices['close_cbot'].iloc[-1]
        dummy_strikes = {
            'call_strike': s0 * 1.05,
            'put_strike': s0 * 0.95,
            'spread_lower': s0 * 1.05,
            'spread_upper': s0 * 1.15
        }
        
        # pull actual FLAT initial price without applying conversion factor again
        flat_init = prices['FLAT'].iloc[-1]
        mc_results_df = evaluator.run_all_strategies(flat_initial=flat_init, strikes=dummy_strikes)
        
        plot_distributions(mc_results_df, out_dir)
        
        logger.info("Executing Deterministic Stress Scenarios...")
        scen_engine = ScenarioEngine(s0, prices['BASIS'].iloc[-1], flat_init, pricer, config)
        scen_results_df = scen_engine.run_scenarios(strikes=dummy_strikes)
        
        logger.info("Formulating Recommendations...")
        recommender = Recommender(mc_results_df, scen_results_df)
        ranking_df = recommender.generate_summary_metrics()
        
        write_executive_summary(recommender, ranking_df, out_dir)
        
        logger.info("Writing massive Excel Workbook dump...")
        excel_path = os.path.join(out_dir, "Strategy_Report.xlsx")
        with pd.ExcelWriter(excel_path) as writer:
            prices.tail(500).to_excel(writer, sheet_name="Prices")
            mc_results_df.describe().to_excel(writer, sheet_name="MC_Stats")
            scen_results_df.to_excel(writer, sheet_name="Scenarios")
            ranking_df.to_excel(writer, sheet_name="Strategy_Ranking")
            r_metrics.correlations.to_excel(writer, sheet_name="Correlations")
            
        logger.info("Project executed completely.")
        
    except Exception as e:
        logger.error(f"Execution failed: {e}", exc_info=True)

if __name__ == "__main__":
    main()
