import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import os

from src.config import ProjectConfig
from src.data_loader import DataLoader
from src.options import OptionsPricer
from src.metrics import MetricsCalculator
from src.montecarlo import MonteCarloEngine
from src.strategy import StrategyEvaluator
from src.scenarios import ScenarioEngine
from src.recommender import Recommender

# Must be called first
st.set_page_config(page_title="Soybean Oil Procurement Engine", layout="wide")

# Navigation Sidebar
st.sidebar.title("Navigation")
app_mode = st.sidebar.radio(
    "Choose a module:",
    (
        "Monte Carlo Simulator", 
        "Flat vs Prime - Risk & Volatility",
        "Grid Procurement Backtest",
        "Options Chain Simulator"
    )
)

# === MODULE 1: MONTE CARLO SIMULATOR (Existing) ===
if app_mode == "Monte Carlo Simulator":
    st.title("🛢️ Soybean Oil Quantitative Procurement & Hedging")

    def load_environment():
        config = ProjectConfig.load("config.yaml")
        loader = DataLoader(config)
        prices = loader.load_prices()
        options = loader.load_options()
        return config, prices, options

    try:
        config, prices, options = load_environment()
    except Exception as e:
        st.error(f"Failed to load data. Ensure CSVs are in the root directory: {e}")
        st.stop()

    st.sidebar.header("⚙️ Assumptions")
    tons = st.sidebar.number_input("Quantity (MT)", value=float(config.business_assumptions.quantity_tons), step=1000.0)
    contracts = st.sidebar.number_input("CBOT Contracts", value=int(config.business_assumptions.contracts), step=10)
    cf = st.sidebar.number_input("Conversion Factor", value=float(config.business_assumptions.conversion_factor), step=0.1)
    mc_paths = st.sidebar.slider("Monte Carlo Paths", min_value=1000, max_value=20000, value=int(config.monte_carlo.num_paths), step=1000)

    config.business_assumptions.quantity_tons = tons
    config.business_assumptions.contracts = contracts
    config.business_assumptions.conversion_factor = cf
    config.monte_carlo.num_paths = mc_paths

    st.sidebar.markdown("---")
    st.sidebar.header("📈 Historical Drivers")
    st.sidebar.metric(label="Last CBOT Close", value=round(prices['close_cbot'].iloc[-1], 2))
    st.sidebar.metric(label="Last Basis", value=round(prices['BASIS'].iloc[-1], 2))

    s0 = prices['close_cbot'].iloc[-1]
    st.sidebar.header("🛡️ Hedge Option Strikes")
    call_strike = st.sidebar.number_input("Call Cap Strike", value=round(s0 * 1.05, 2), step=1.0)
    put_strike = st.sidebar.number_input("Put Floor Strike", value=round(s0 * 0.95, 2), step=1.0)
    spread_lower = st.sidebar.number_input("Spread Buy Strike", value=round(s0 * 1.05, 2), step=1.0)
    spread_upper = st.sidebar.number_input("Spread Sell Strike", value=round(s0 * 1.15, 2), step=1.0)

    strikes = {
        'call_strike': call_strike,
        'put_strike': put_strike,
        'spread_lower': spread_lower,
        'spread_upper': spread_upper
    }

    pricer = OptionsPricer(options, config)
    flat_init = prices['FLAT'].iloc[-1]

    st.markdown("### 1. Historical Context (FLAT vs PRIME)")
    st.write("Visualizing historical landed cost per unit based on standard translation vectors.")
    fig_prices = px.line(prices, x=prices.index, y=['FLAT', 'PRIME'], title="Historical Price Comparisons")
    st.plotly_chart(fig_prices, use_container_width=True)

    st.markdown("### 2. Monte Carlo Simulation Engine")
    col1, col2 = st.columns([1, 4])
    with col1:
        st.write("Simulating future joint dynamics of CBOT (GBM model) and FUT_BASIS (Ornstein-Uhlenbeck) over the physical fixing horizon.")
        run_sim = st.button("Run Monte Carlo 🚀", type="primary")

    if run_sim:
        with st.spinner("Generating Correlated Stochastics..."):
            engine = MonteCarloEngine(prices, num_paths=mc_paths, horizon_days=config.monte_carlo.horizon_days)
            cbot_paths, basis_paths = engine.simulate()
            
            evaluator = StrategyEvaluator(cbot_paths, basis_paths, pricer, config)
            mc_results_df = evaluator.run_all_strategies(flat_init, strikes)
            
            fig_mc = go.Figure()
            for col in mc_results_df.columns:
                hist = np.histogram(mc_results_df[col], bins=100)
                fig_mc.add_trace(go.Violin(x=mc_results_df[col], name=col, box_visible=True, meanline_visible=True))
            
            fig_mc.update_layout(title_text="Landed Cost Distributions (Violin Plot)", xaxis_title="Total Purchase Cost", margin=dict(l=0, r=0, t=30, b=0))
            st.plotly_chart(fig_mc, use_container_width=True)
            
            st.markdown("### 3. Strategy Recommendations")
            scen_engine = ScenarioEngine(s0, prices['BASIS'].iloc[-1], flat_init, pricer, config)
            scen_results_df = scen_engine.run_scenarios(strikes)
            
            recommender = Recommender(mc_results_df, scen_results_df)
            recs = recommender.get_recommendations()
            
            m1, m2, m3 = st.columns(3)
            m1.metric("🛡️ Conservative Choice (Minimizes Risk)", recs["Conservative"])
            m2.metric("⚖️ Balanced Choice", recs["Balanced"])
            m3.metric("🔥 Aggressive Choice (Lowest Avg Cost)", recs["Aggressive"])
            
            st.dataframe(recommender.generate_summary_metrics().style.background_gradient(cmap="viridis"), use_container_width=True)

            st.markdown("### 4. Deterministic Scenario Matrices")
            st.write("Stress testing the options logic unconditionally beneath distinct macro regimes.")
            st.dataframe(scen_results_df.style.background_gradient(cmap="coolwarm", axis=1), use_container_width=True)

# === MODULE 2: FLAT VS PRIME RISK AND VOLATILITY (New Tab) ===
elif app_mode == "Flat vs Prime - Risk & Volatility":
    try:
        from src.ui.flat_prime_tab import render_flat_prime_tab
        render_flat_prime_tab()
    except Exception as e:
        st.error(f"Failed to load Flat vs Prime module: {str(e)}")
        st.write("Please check the backend quantitative logs.")

# === MODULE 3: GRID PROCUREMENT BACKTEST (New Tab) ===
elif app_mode == "Grid Procurement Backtest":
    try:
        from src.ui.grid_backtest_tab import render_grid_backtest_tab
        render_grid_backtest_tab()
    except Exception as e:
        st.error(f"Failed to load Grid Backtest module: {str(e)}")
        st.write("Please check the backend quantitative logs.")

# === MODULE 4: OPTIONS CHAIN SIMULATOR (New Tab) ===
elif app_mode == "Options Chain Simulator":
    try:
        from src.ui.options_simulator_tab import render_options_simulator_tab
        render_options_simulator_tab()
    except Exception as e:
        st.error(f"Failed to load Options Simulator module: {str(e)}")
        st.write("Please check the backend quantitative logs.")

