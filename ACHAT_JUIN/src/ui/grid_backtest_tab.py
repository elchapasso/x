import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from src.utils.grid_backtest import simulate_strategy, run_monte_carlo_resampling

@st.cache_data
def load_uploaded_file(uploaded_file) -> pd.DataFrame:
    """Helper to load CSV or Excel safely."""
    if uploaded_file.name.endswith('.csv'):
        return pd.read_csv(uploaded_file, sep=None, engine='python')
    else:
        return pd.read_excel(uploaded_file)

def render_grid_backtest_tab():
    st.markdown("## 🛒 Grid Procurement Backtest (Time-Constrained)")
    st.write("Backtest a dynamic execution algorithm that accelerates purchases when the market falls and slows down when the market rallies, ensuring you still hit your target volume by a hard deadline.")

    # --- UPLOAD & CONFIGURATION ---
    with st.expander("📂 1. Data Upload & Series Mapping", expanded=True):
        col1, col2 = st.columns([1, 2])
        with col1:
            uploaded_file = st.file_uploader("Upload Price History (CSV/XLSX) for Backtest", type=['csv', 'xlsx'], key='grid_upload')
            
        with col2:
            if uploaded_file is not None:
                raw_df = load_uploaded_file(uploaded_file)
                st.success("File loaded successfully!")
                
                cols = raw_df.columns.tolist()
                st.write("**Select the Instrument to Execute On:**")
                
                exec_type = st.radio("Execution Instrument", ["CBOT Only (cents/lb)", "Prime Total (CBOT + Basis in USD/MT)", "Flat Price"], horizontal=True)
                
                c1, c2 = st.columns(2)
                with c1: map_date = st.selectbox("Date Column", cols, index=cols.index('date') if 'date' in cols else 0, key='gb_date')
                
                if exec_type == "CBOT Only (cents/lb)":
                    with c2: map_price = st.selectbox("CBOT Column", cols, index=cols.index('close_cbot') if 'close_cbot' in cols else 0)
                elif exec_type == "Prime Total (CBOT + Basis in USD/MT)":
                    with c2: map_price = st.selectbox("Prime Column (Already calculated)", cols, index=cols.index('PRIME') if 'PRIME' in cols else 0)
                else:
                    with c2: map_price = st.selectbox("Flat Column", cols, index=cols.index('close_argentine') if 'close_argentine' in cols else 0)

    if uploaded_file is None:
        st.info("👆 Please upload a dataset to begin the backtest.")
        return

    # Process Initial DataFrame Structure
    try:
        df = pd.DataFrame()
        df['date'] = pd.to_datetime(raw_df[map_date])
        df['PRICE_SERIES'] = pd.to_numeric(raw_df[map_price].values, errors='coerce')
        df.set_index('date', inplace=True)
        df.sort_index(inplace=True)
        df.dropna(inplace=True)
    except Exception as e:
        st.error(f"Error mapping columns: {e}")
        return

    min_date, max_date = df.index.min(), df.index.max()

    # --- SIDEBAR PARAMETERS ---
    st.sidebar.markdown("---")
    st.sidebar.header("🎯 1. Target & Constraints")
    
    total_contracts = st.sidebar.number_input("Target Contracts / Lots", value=660, step=10)
    
    d1, d2 = st.sidebar.columns(2)
    start_date = d1.date_input("Start Date", value=min_date, min_value=min_date, max_value=max_date)
    end_date = d2.date_input("Deadline Date", value=max_date, min_value=min_date, max_value=max_date)
    
    start_dt = pd.to_datetime(start_date)
    end_dt = pd.to_datetime(end_date)
    
    if start_dt >= end_dt:
        st.sidebar.error("Start Date must be before Deadline.")
        return

    st.sidebar.header("⚙️ 2. Grid Logic")
    rule_type = st.sidebar.selectbox("Sizing Algorithm", ["Step Grid", "Volatility-Scaled"])
    
    ref_price_type = st.sidebar.selectbox("Reference Price Anchor", ["Start Price", "Rolling Average", "Last Executed Price"])
    roll_window = 5
    if ref_price_type == "Rolling Average":
        roll_window = st.sidebar.slider("Rolling Window (Days)", 2, 20, 5)

    catchup_enforced = st.sidebar.checkbox("Enforce Hard Deadline (Catch-up Mode)", value=True, help="If True, the system will aggressively buy at whatever price necessary near the end of the window to guarantee exactly 660 contracts are filled by the deadline.")

    grid_levels = [-1.0, -2.0, -5.0]
    grid_multipliers = [1.0, 1.5, 2.5]
    vol_k = 1.0

    if rule_type == "Step Grid":
        st.sidebar.markdown("**Step Grid Configuration:**")
        st.sidebar.caption("Multiplier applied to base daily TWAP qty if price drops below Reference.")
        
        lvls_str = st.sidebar.text_input("Trigger Drops (%)", value="-1.0, -2.0, -5.0")
        mults_str = st.sidebar.text_input("Multipliers (x)", value="1.0, 1.5, 2.5")
        
        try:
            grid_levels = [float(x.strip()) for x in lvls_str.split(',')]
            grid_multipliers = [float(x.strip()) for x in mults_str.split(',')]
            if len(grid_levels) != len(grid_multipliers):
                st.sidebar.error("Length of Triggers must equal length of Multipliers.")
                return
        except:
            st.sidebar.error("Invalid format in Triggers/Multipliers. Use comma-separated numbers.")
            return
            
    elif rule_type == "Volatility-Scaled":
        vol_k = st.sidebar.slider("Aggressiveness Factor (k)", 0.1, 5.0, 1.5, help="Higher k means buying exponentially more when dips exceed recent volatility.")

    st.sidebar.header("💸 3. Real-World Costs")
    c1, c2 = st.sidebar.columns(2)
    slp_pct = c1.number_input("Slippage (%)", value=0.05, step=0.01)
    comm = c2.number_input("Comm/Fee ($)", value=2.50, step=0.50)
    max_cap = st.sidebar.number_input("Max Daily Cap (Qty)", value=150, help="Prevents the algorithm from dumping all contracts on a single day.")
    
    run_mc = st.sidebar.checkbox("Run Monte Carlo Resampling (Heavy)", value=False)
    
    run_backtest = st.sidebar.button("Run Grid Backtest 🚀", type="primary")

    if not run_backtest and 'backtest_trades' not in st.session_state:
        st.write("Configured! Click **Run Grid Backtest** in the sidebar.")
        return

    # --- EXECUTION ---
    params = {
        'total_contracts': total_contracts,
        'start_date': start_dt,
        'end_date': end_dt,
        'ref_price_type': ref_price_type,
        'rolling_window': roll_window,
        'slippage_pct': slp_pct,
        'commission': comm,
        'max_daily_cap': max_cap
    }
    
    rules = {
        'rule_type': rule_type,
        'grid_levels': grid_levels,
        'grid_multipliers': grid_multipliers,
        'vol_k': vol_k,
        'catchup_enforced': catchup_enforced
    }

    with st.spinner("Simulating execution grid through historical data..."):
        try:
            trades_df, metrics = simulate_strategy(df, params, rules)
            st.session_state['backtest_trades'] = trades_df
            st.session_state['backtest_metrics'] = metrics
            
            if run_mc:
                st.session_state['mc_results'] = run_monte_carlo_resampling(df, params, rules, n_paths=1000)
            else:
                st.session_state['mc_results'] = {}
                
        except Exception as e:
            st.error(f"Backtest Failed: {str(e)}")
            return

    # --- RESULTS LAYOUT ---
    tdf = st.session_state['backtest_trades']
    m = st.session_state['backtest_metrics']
    mc = st.session_state.get('mc_results', {})

    tab_summary, tab_charts, tab_ledger = st.tabs(["🏆 Execution Summary", "📈 Visualizations", "🧾 Trade Ledger"])
    
    c_unit = "USD" if "USD" in exec_type else "Cents"

    with tab_summary:
        st.subheader("1. Procurement Performance")
        
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Contracts Executed", f"{m['Contracts_Filled']:.0f} / {total_contracts}", 
                  "Target Hit" if m['Target_Reached'] else "Missed Deadline", 
                  delta_color="normal" if m['Target_Reached'] else "inverse")
        m2.metric(f"Avg Exec Price ({c_unit})", f"{m['Avg_Exec_Price']:,.2f}")
        m3.metric(f"Total Strategy Cost", f"${m['Total_Cost']:,.0f}")
        m4.metric("Worst Execution Day", f"{m['Worst_Day_Qty']:.0f} Cont.")

        st.subheader("2. Regret / Benchmark Matrix")
        st.markdown(f"Comparing the **{rule_type}** dynamic algorithmic execution against passive benchmarks:")
        
        b1, b2, b3 = st.columns(3)
        b1.metric("vs Passive TWAP", f"${m['Savings_vs_TWAP']:,.0f}", 
                  "Cheaper" if m['Savings_vs_TWAP'] > 0 else "More Expensive", delta_color="normal")
        b2.metric("vs Buy All Day 1", f"${m['Savings_vs_Start']:,.0f}", 
                  "Cheaper" if m['Savings_vs_Start'] > 0 else "More Expensive", delta_color="normal")
        b3.metric("Regret vs Perfect Foresight", f"${m['Regret_vs_Perfect']:,.0f}", 
                  "Missed Savings", delta_color="off")
                  
        if mc:
            st.info(f"**Monte Carlo Robustness ({1000} paths):** The {rule_type} algorithm beat the TWAP passive schedule in **{mc['Prob_Beat_TWAP']:.1f}%** of synthetic randomized market paths. Median Expected Cost: ${mc['P50_Cost']:,.0f}.")

    with tab_charts:
        st.subheader("Execution Trace Timeline")
        
        # Plotly chart combining Line (price) and Scatter (buys sized by qty)
        fig_trace = go.Figure()
        
        # Underlying Price
        fig_trace.add_trace(go.Scatter(x=df[(df.index >= start_dt) & (df.index <= end_dt)].index, 
                                       y=df[(df.index >= start_dt) & (df.index <= end_dt)]['PRICE_SERIES'], 
                                       mode='lines', name='Market Price', line=dict(color='gray', width=1)))
        
        # Anchor price if it's dynamic
        if ref_price_type == "Rolling Average":
            fig_trace.add_trace(go.Scatter(x=tdf.index, y=tdf['Ref_Price'], mode='lines', name='Reference Anchor', line=dict(color='orange', dash='dot')))
        elif ref_price_type == "Start Price":
            fig_trace.add_hline(y=tdf['Ref_Price'].iloc[0], line_dash="dot", line_color="orange", annotation_text="Start Anchor")
            
        # Executions (Size = Qty)
        # Avoid size=0 errors in Plotly
        plot_tdf = tdf[tdf['Qty_Bought'] > 0].copy()
        
        fig_trace.add_trace(go.Scatter(
            x=plot_tdf.index, 
            y=plot_tdf['Exec_Price'], 
            mode='markers',
            name='Grid Buys',
            marker=dict(
                size=plot_tdf['Qty_Bought'],
                sizemode='area',
                sizeref=2.*max(plot_tdf['Qty_Bought'])/(40.**2),
                sizemin=4,
                color='rgba(0, 255, 100, 0.6)',
                line=dict(width=1, color='DarkSlateGrey')
            ),
            hovertemplate="<b>Date:</b> %{x}<br><b>Exec Price:</b> %{y:.2f}<br><b>Qty Bought:</b> %{marker.size:.1f}<extra></extra>"
        ))
        
        fig_trace.update_layout(title="Dynamic Grid Buying Overlay", yaxis_title=c_unit)
        st.plotly_chart(fig_trace, use_container_width=True)

        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Cumulative Contracts Profile")
            fig_cum = px.area(tdf, x=tdf.index, y='Cumulative_Qty', title="Procurement Pace towards 660")
            fig_cum.add_hline(y=total_contracts, line_dash="dash", line_color="red")
            st.plotly_chart(fig_cum, use_container_width=True)
            
        with c2:
            st.subheader("Cost Comparison Benchmarks")
            bench_df = pd.DataFrame({
                'Strategy': ['Algorithmic Grid', 'Linear TWAP', 'Buy All Start', 'Buy All End'],
                'Total Cost': [m['Total_Cost'], m['TWAP_Cost'], m['Start_Cost'], m['End_Cost']]
            })
            # Color the grid algorithm differently
            colors = ['indianred' if s == 'Algorithmic Grid' else 'lightslategray' for s in bench_df['Strategy']]
            fig_bar = go.Figure(data=[go.Bar(x=bench_df['Strategy'], y=bench_df['Total Cost'], marker_color=colors)])
            fig_bar.update_layout(title="Total USD Output (Lower is Better)")
            # Set y-axis range tight so differences are visible
            min_y = bench_df['Total Cost'].min() * 0.95
            max_y = bench_df['Total Cost'].max() * 1.05
            fig_bar.update_yaxes(range=[min_y, max_y])
            st.plotly_chart(fig_bar, use_container_width=True)

    with tab_ledger:
        st.subheader("End-of-Day Trading Ledger")
        st.write("Complete footprint of automated algorithmic execution decisions.")
        st.dataframe(tdf.style.format({
            'Price_Raw': "{:.2f}",
            'Ref_Price': "{:.2f}",
            'Pct_Change_from_Ref': "{:.2f}%",
            'Qty_Bought': "{:.2f}",
            'Exec_Price': "{:.2f}",
            'Gross_Cost': "${:,.2f}",
            'Cumulative_Qty': "{:.2f}"
        }), use_container_width=True)
        
        st.download_button(
            label="Download Ledger (CSV)",
            data=tdf.to_csv().encode('utf-8'),
            file_name='grid_backtest_ledger.csv',
            mime='text/csv'
        )
