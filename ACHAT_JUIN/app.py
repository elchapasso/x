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
        "Flat vs Prime - Risk & Volatility",
        "Grid Procurement Backtest",
        "Options Chain Simulator",
        "CBOT Required (Target → CBOT)"
    )
)

# === MODULE 1: FLAT VS PRIME RISK AND VOLATILITY (New Tab) ===
if app_mode == "Flat vs Prime - Risk & Volatility":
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

# === MODULE 5: CBOT REQUIRED (Target -> CBOT) ===
elif app_mode == "CBOT Required (Target → CBOT)":
    try:
        from src.ui.cbot_required_tab import render_cbot_required_tab
        render_cbot_required_tab()
    except Exception as e:
        st.error(f"Failed to load CBOT Required module: {str(e)}")
        st.write("Please check the backend quantitative logs.")
