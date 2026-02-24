import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from src.utils.quant_analysis import (
    clean_harmonize_data, 
    compute_returns, 
    get_descriptive_stats, 
    compute_volatility, 
    compute_downside_risk, 
    compute_spread_metrics, 
    run_scenarios
)

@st.cache_data
def load_uploaded_file(uploaded_file):
    """Caches the heavy data parsing from the user's uploaded CSV or XLSX"""
    if uploaded_file.name.endswith('.csv'):
        return pd.read_csv(uploaded_file)
    elif uploaded_file.name.endswith(('.xls', '.xlsx')):
        return pd.read_excel(uploaded_file)
    return None

def render_flat_prime_tab():
    st.markdown("## ⚖️ Flat vs Prime - Quantitative Risk & Volatility")
    st.write("Compare the historical behavior, downside risk, and volatility of the Argentine Flat structure versus the CBOT + Basis Prime structure.")

    # --- UPLOAD & CONFIGURATION ---
    with st.expander("📂 1. Data Upload & Column Mapping", expanded=True):
        col1, col2 = st.columns([1, 2])
        with col1:
            uploaded_file = st.file_uploader("Upload Price History (CSV/XLSX)", type=['csv', 'xlsx'])
            
        with col2:
            if uploaded_file is not None:
                raw_df = load_uploaded_file(uploaded_file)
                st.success("File loaded successfully!")
                
                # Column Mapper
                cols = raw_df.columns.tolist()
                st.write("**Map your columns:**")
                
                # Try to auto-guess defaults safely
                def_date = cols[0] if len(cols)>0 else None
                def_flat = cols[1] if len(cols)>1 else None
                def_cbot = cols[2] if len(cols)>2 else None
                def_basis = cols[3] if len(cols)>3 else None

                c1, c2, c3, c4 = st.columns(4)
                with c1: map_date = st.selectbox("Date Column", cols, index=cols.index('date') if 'date' in cols else 0)
                with c2: map_flat = st.selectbox("Flat Price Column", cols, index=cols.index('close_argentine') if 'close_argentine' in cols else 1)
                with c3: map_cbot = st.selectbox("CBOT Close Column", cols, index=cols.index('close_cbot') if 'close_cbot' in cols else 2)
                with c4: map_basis = st.selectbox("FUT_BASIS Column", cols, index=cols.index('fut_basis') if 'fut_basis' in cols else 3)
                
                col_mapping = {
                    'date_col': map_date,
                    'flat_col': map_flat,
                    'cbot_col': map_cbot,
                    'basis_col': map_basis
                }

    # If no file, stop execution of the rest of the tab to keep UI clean
    if uploaded_file is None:
        st.info("👆 Please upload a dataset to begin the analysis.")
        return

    # --- SIDEBAR PARAMETERS SPECIFIC TO THIS TAB ---
    st.sidebar.markdown("---")
    st.sidebar.header("🧮 Model Parameters")
    
    analysis_window = st.sidebar.selectbox("Rolling Volatility Window (Days)", [10, 20, 30, 60, 90], index=1)
    ret_type = st.sidebar.radio("Returns Calculation", ["Log Returns", "Simple Returns"], index=0)
    ret_type_arg = 'log' if ret_type == "Log Returns" else 'simple'
    
    var_method = st.sidebar.selectbox("VaR Method", ["Historical", "Parametric (Normal)"], index=0)
    var_method_arg = 'historical' if var_method == "Historical" else 'parametric'
    
    ann_factor = st.sidebar.number_input("Annualization Factor (Days)", value=252)
    
    st.sidebar.header("🏭 Physical Units")
    vol_mt = st.sidebar.number_input("Volume (MT)", value=18000.0, step=1000.0)
    conv_cbot = st.sidebar.number_input("Multiplier (CBOT -> USD/MT)", value=22.04622, format="%.5f")
    
    # Analyze Trigger
    run_analysis = st.sidebar.button("Run Quantitative Analysis 🚀", type="primary")

    if not run_analysis and 'df' not in st.session_state:
        st.write("Configured! Click **Run Quantitative Analysis** in the sidebar.")
        return

    # --- DATA PROCESSING (Cached or stateful) ---
    with st.spinner("Crunching vectors..."):
        # Harmonize into standard Flat vs Prime framework
        df = clean_harmonize_data(raw_df, col_mapping, conv_cbot)
        ret_df = compute_returns(df, ret_type=ret_type_arg)
        
        # Stash in session state to persist through tab switching if you hit other buttons
        st.session_state['df'] = df
        st.session_state['ret_df'] = ret_df

    # --- UI SUB-TABS ---
    tab_overview, tab_vol, tab_risk, tab_spread, tab_scenarios = st.tabs([
        "📊 Overview", "📉 Volatility", "⚠️ Risk Metrics", "↔️ Spread Analysis", "🔮 Scenarios"
    ])

    with tab_overview:
        c1, c2 = st.columns([1, 1])
        with c1:
            st.subheader("Descriptive Statistics")
            stats_df = get_descriptive_stats(df)
            st.dataframe(stats_df.style.format("{:.2f}"))
            
        with c2:
            st.subheader("Time Series Context")
            fig = px.line(df, x=df.index, y=['FLAT', 'PRIME'], title="Flat vs Prime (USD/MT)")
            st.plotly_chart(fig, use_container_width=True)

        st.subheader("Correlation Heatmap")
        corr = ret_df[['r_flat', 'r_prime', 'r_cbot']].join(df[['basis_price']]).corr()
        fig_corr = px.imshow(corr, text_auto=True, color_continuous_scale='RdBu_r', zmin=-1, zmax=1)
        st.plotly_chart(fig_corr, use_container_width=True)

    with tab_vol:
        st.subheader("Rolling Volatility")
        vols_df = compute_volatility(ret_df, window=analysis_window, ann_factor=ann_factor)
        fig_vol = px.line(vols_df, x=vols_df.index, y=['flat_roll_vol', 'prime_roll_vol'], 
                          title=f"{analysis_window}-Day Rolling Annualized Volatility")
        st.plotly_chart(fig_vol, use_container_width=True)
        
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Returns Distribution")
            fig_hist = go.Figure()
            fig_hist.add_trace(go.Histogram(x=ret_df['r_flat'], name='Flat Returns', opacity=0.6, nbinsx=50))
            fig_hist.add_trace(go.Histogram(x=ret_df['r_prime'], name='Prime Returns', opacity=0.6, nbinsx=50))
            fig_hist.update_layout(barmode='overlay', title="Empirical Returns Density")
            st.plotly_chart(fig_hist, use_container_width=True)
            
        with c2:
            st.subheader("FUT_BASIS Distribution")
            fig_basis = px.histogram(df, x="basis_price", nbins=50, title="Historical Basis Points Distribution", 
                                     opacity=0.7, color_discrete_sequence=['indianred'])
            st.plotly_chart(fig_basis, use_container_width=True)

    with tab_risk:
        st.subheader(f"Downside Risk ({var_method} model)")
        risk_metrics = compute_downside_risk(ret_df, df, method=var_method_arg, conf_lvl_95=0.05, conf_lvl_99=0.01)
        
        m1, m2 = st.columns(2)
        with m1:
            st.info("### Flat Price Risk")
            st.metric("95% Value at Risk (USD/MT)", f"${risk_metrics['FLAT']['VaR_95_USD']:.2f} /MT")
            st.metric("99% Value at Risk (USD/MT)", f"${risk_metrics['FLAT']['VaR_99_USD']:.2f} /MT")
            st.metric("Expected Shortfall 95%", f"${risk_metrics['FLAT']['ES_95_USD']:.2f} /MT")
            st.metric("Max Trailing Drawdown", f"{risk_metrics['FLAT']['Max_Drawdown_Pct']:.2f}%")
        with m2:
            st.success("### Prime Price Risk")
            st.metric("95% Value at Risk (USD/MT)", f"${risk_metrics['PRIME']['VaR_95_USD']:.2f} /MT")
            st.metric("99% Value at Risk (USD/MT)", f"${risk_metrics['PRIME']['VaR_99_USD']:.2f} /MT")
            st.metric("Expected Shortfall 95%", f"${risk_metrics['PRIME']['ES_95_USD']:.2f} /MT")
            st.metric("Max Trailing Drawdown", f"{risk_metrics['PRIME']['Max_Drawdown_Pct']:.2f}%")
            
        st.write("*Note: Drawdowns represent maximum peak-to-trough cost reduction paths assuming continuous exposure.*")
        
        st.markdown("#### 🧠 Interpretation of Risk Metrics")
        st.info(f'''
        * **95% Value at Risk (VaR):** Under normal market conditions, there is only a 5% historical probability that your daily procurement cost increases by more than the VaR amount. Currently, the worst-case 5% daily shock for Flat is **${risk_metrics['FLAT']['VaR_95_USD']:.2f}/MT**, compared to **${risk_metrics['PRIME']['VaR_95_USD']:.2f}/MT** for Prime.
        * **99% Value at Risk (VaR):** This is the extreme tail risk (the worst 1% of days). This represents a "black swan" or severe market dislocation.
        * **Expected Shortfall (CVaR):** *If* a 5% worst-case scenario happens, this is the average amount of money you are expected to lose on that day. It measures the severity of the tail risk.
        * **Max Trailing Drawdown:** The maximum percentage the price has historically crashed from its highest peak. A massive drawdown (e.g., -50%) means the underlying asset is capable of shedding half its value in a single sustained bear market.
        ''')
        
        with st.expander("🔬 Math Breakdown: How these metrics are calculated", expanded=False):
            st.markdown("### Value at Risk (VaR) Methodology")
            
            if var_method == "Historical":
                st.write("**Historical Simulation Model:** Employs empirical historical returns without assuming a normal distribution.")
                st.markdown("> **VaR (95%)** = The 5th percentile of historical daily returns vector.")
                st.latex(r"VaR_{95\%} = P_{t} \times \text{Percentile}(Returns_{historical}, 5\%)")
                st.markdown("> **Expected Shortfall (CVaR)** = The average loss *given* that the VaR threshold has been breached. (i.e. What happens in the worst 5% of days?).")
                st.latex(r"ES_{95\%} = P_{t} \times \frac{1}{|N_{tail}|} \sum_{i \in N_{tail}} Return_{i}")
            else:
                st.write("**Parametric (Normal) Model:** Assumes returns follow a normal Gaussian bell-curve.")
                st.markdown("> **VaR (95%)** = Based on the standard deviation ($\sigma$) and Z-score of the returns.")
                st.latex(r"VaR_{\alpha} = P_{t} \times (\mu + \sigma \cdot \Phi^{-1}(\alpha))")
                st.markdown("> **Expected Shortfall (CVaR)** = Integral of the tail probability density function.")
                st.latex(r"ES_{\alpha} = P_{t} \times \left( \mu - \sigma \frac{f(\Phi^{-1}(\alpha))}{\alpha} \right)")
                
            st.markdown("---")
            st.write(f"**Current Price Context ($P_t$):** FLAT = ${df['FLAT'].iloc[-1]:.2f} / PRIME = ${df['PRIME'].iloc[-1]:.2f}")

    with tab_spread:
        st.subheader("Flat vs Prime Differential (Spread)")
        spread_stats = compute_spread_metrics(df)
        
        sm1, sm2, sm3, sm4 = st.columns(4)
        sm1.metric("Mean Spread", f"${spread_stats['mean']:.2f} /MT")
        sm2.metric("Spread Volatility (Std)", f"${spread_stats['std']:.2f} /MT")
        sm3.metric("% Time Positive (Flat > Prime)", f"{spread_stats['pct_time_positive']:.1f}%")
        sm4.metric("Current Z-Score", f"{spread_stats['current_z_score']:.2f}σ")
        
        fig_spread = px.line(df, x=df.index, y='SPREAD', title="Historical Premium of Flat over Prime")
        fig_spread.add_hline(y=0, line_dash="dash", line_color="black")
        st.plotly_chart(fig_spread, use_container_width=True)
        
        st.markdown("#### 🧠 Interpretation of Spread Dynamics")
        st.info(f'''
        * **Mean Spread (${spread_stats['mean']:.2f} /MT):** On average historically, the Flat structure has priced a {"premium" if spread_stats['mean'] > 0 else "discount"} compared to the Prime equivalent.
        * **Spread Volatility (${spread_stats['std']:.2f} /MT):** The differential between the two structures fluctuates by roughly ±${spread_stats['std']:.2f} per metric ton, representing the "basis risk" or structural inefficiency between the two markets.
        * **Frequency ({spread_stats['pct_time_positive']:.1f}%):** Flat was numerically more expensive than Prime {spread_stats['pct_time_positive']:.1f}% of the time in this dataset.
        * **Current Z-Score ({spread_stats['current_z_score']:.2f}σ):** Today's pricing differential is {"above" if spread_stats['current_z_score'] > 0 else "below"} its long-term historical mean by {abs(spread_stats['current_z_score']):.2f} standard deviations. {"A high positive Z-score suggests Flat is historically overvalued right now compared to Prime." if spread_stats['current_z_score'] > 0.5 else "A highly negative Z-score suggests Prime is heavily overpriced relative to Flat today." if spread_stats['current_z_score'] < -0.5 else "The relationship is currently trading near its historical equilibrium."}
        ''')

    with tab_scenarios:
        st.subheader("Deterministic Shocks (Impact on Physical Procurement)")
        st.write(f"Assuming base procurement of {vol_mt:,.0f} MT.")
        
        base_cbot = df['cbot_price'].iloc[-1]
        base_basis = df['basis_price'].iloc[-1]
        base_flat = df['FLAT'].iloc[-1]
        
        scen_df = run_scenarios(base_cbot, base_basis, base_flat, vol_mt, conv_cbot)
        
        # Color coding difference: Green is good (Flat is more expensive, Prime saves money), Red is bad (Flat was cheaper, Prime loses money)
        st.dataframe(scen_df.style.background_gradient(cmap='RdYlGn', subset=['Diff_vs_Flat_Total'], vmin=-500000, vmax=500000).format({
            'CBOT_Price': "{:.2f}",
            'Basis_Applied': "{:.2f}",
            'Prime_Unit_Cost': "${:.2f}",
            'Prime_Total_Cost': "${:,.0f}",
            'Diff_vs_Flat_Total': "${:,.0f}"
        }), use_container_width=True)
        
        with st.expander("🔬 Math Breakdown: How these Scenarios are calculated", expanded=False):
            st.markdown("### Deterministic Shock Methodology")
            st.write(f"This matrix mathematically simulates exactly what happens to your **{vol_mt:,.0f} MT** physical purchase if the CBOT markets rally or crash instantaneously, assuming the basis stays constant at its current value ({base_basis:.2f}).")
            
            st.markdown("#### 1. Calculating Shocked CBOT")
            st.latex(r"CBOT_{shocked} = CBOT_{current} \times (1 + \Delta_{shock})")
            
            st.markdown("#### 2. Calculating Expected Prime Unit Cost")
            st.write(f"The structural formula converts the underlying US cents/lb into USD/MT using your parameterized conversion factor ($\gamma = {conv_cbot:.5f}$).")
            st.latex(r"Cost_{PrimeUnit} = (CBOT_{shocked} + Basis_{current}) \times \gamma")
            
            st.markdown("#### 3. Calculating Total Procurement Cost")
            st.latex(r"Cost_{PrimeTotal} = Cost_{PrimeUnit} \times Volume_{MT}")
            
            st.markdown("#### 4. Calculating the Differential vs Flat Strategy")
            st.write("We compare the simulated Prime cost against the absolute baseline of just locking the *current* Flat Argentine price and multiplying it by the volume.")
            st.latex(r"Cost_{FlatTotal} = Flat_{current} \times Volume_{MT}")
            st.latex(r"\Delta_{Strategy} = Cost_{FlatTotal} - Cost_{PrimeTotal}")
            st.info("💡 **Interpretation:** A positive (Green) difference means the Prime strategy resulted in a cheaper overall procurement compared to the Flat baseline under that specific shock.")
            
        st.markdown("#### 🧠 Scenario Interpretation & Strategy")
        st.info('''
        * **Green Zones (Positive Differential):** In these scenarios, the CBOT market has crashed fast enough to offset the current basis. By remaining on a Prime (variable) contract structure, you capture the falling CBOT index and **save money** compared to having locked in a rigid Flat price today.
        * **Red Zones (Negative Differential):** In these scenarios, the CBOT market has rallied (bull market). Because your Prime contract is tied to the CBOT, your costs skyrocket. In hindsight, locking the Flat physical price early would have act as a hard ceiling, shielding you from this inflation.
        * **Breakeven Point:** Look for the row where the 'Diff_vs_Flat_Total' flips from Green (positive) to Red (negative). That exact % shock represents your threshold of pain: if you believe the CBOT will rally higher than that percentage, you should buy Flat immediately. If you believe the CBOT will drop, float on Prime.
        ''')
        
    # --- EXECUTIVE SUMMARY BLOCK ---
    st.markdown("---")
    st.subheader("📝 Executive Summary & Intelligence")
    
    current_flat = df['FLAT'].iloc[-1]
    current_prime = df['PRIME'].iloc[-1]
    cheaper = "PRIME" if current_prime < current_flat else "FLAT"
    savings = abs(current_flat - current_prime)
    
    flat_vol = vols_df['flat_roll_vol'].iloc[-1]
    prime_vol = vols_df['prime_roll_vol'].iloc[-1]
    more_vol = "PRIME" if prime_vol > flat_vol else "FLAT"
    
    st.info(f"""
    * **Cost Leadership:** Currently, **{cheaper}** is mathematically cheaper by **${savings:.2f} / MT**.
    * **Volatility Regime:** **{more_vol}** is currently experiencing higher localized volatility (trailing {analysis_window}d metric).
    * **Risk Bias:** Historical distribution mapping indicates that while Prime holds a basis risk, Flat pricing inherently masks a structural premium historically {spread_stats['pct_time_positive']:.1f}% of the time. 
    """)
    
    # --- EXPORT CONTROLS ---
    st.download_button(
        label="Download Full Statistics (CSV)",
        data=stats_df.to_csv().encode('utf-8'),
        file_name='flat_vs_prime_stats.csv',
        mime='text/csv'
    )
