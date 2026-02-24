import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from src.utils.options_simulator import clean_options_data, simulate_strategy_pnl

def render_options_simulator_tab():
    st.markdown("## 📈 Options Chain Simulator")
    st.write("Upload raw options chain data to visualize premiums, explore strikes, and simulate the Payoff / PnL at expiry for various hedge structures.")

    # --- UPLOAD & PARSING ---
    with st.expander("📂 1. Upload Option Chain Data", expanded=True):
        uploaded_file = st.file_uploader("Upload CSV/Excel (European format supported)", type=['csv', 'xlsx'], key='opts_upload')
        
        if uploaded_file is not None:
            try:
                if uploaded_file.name.endswith('.csv'):
                    # Try to autodetect separator by reading first line or forcing pandas to sniff
                    raw_df = pd.read_csv(uploaded_file, sep=None, engine='python')
                else:
                    raw_df = pd.read_excel(uploaded_file)
                    
                df = clean_options_data(raw_df)
                st.success(f"Data parsed successfully! Found {len(df)} valid strikes.")
            except Exception as e:
                st.error(f"Error parsing file: {e}")
                return
        else:
            st.info("👆 Upload an option chain to begin.")
            return

    # --- MAIN UI LAYOUT ---
    tab_data, tab_curves, tab_sim = st.tabs(["🗃️ Data Explorer", "📉 Raw Premium Curves", "🕹️ PnL Simulator"])

    # 1. Data Explorer
    with tab_data:
        st.subheader("Cleaned Option Chain")
        # Let Streamlit handle default formatting or subset floats specifically to avoid string formatting errors
        st.dataframe(df, use_container_width=True)
        
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Available Strikes", f"{df['Strike'].min():.2f} - {df['Strike'].max():.2f}")
        c2.metric("Total Strikes", len(df))
        c3.metric("Call Premiums Range", f"{df['Call Price'].min():.2f} - {df['Call Price'].max():.2f}")
        c4.metric("Put Premiums Range", f"{df['Put Price'].min():.2f} - {df['Put Price'].max():.2f}")

    # 2. Raw Curves
    with tab_curves:
        st.subheader("Call & Put Prices vs Strike")
        fig_raw = go.Figure()
        fig_raw.add_trace(go.Scatter(x=df['Strike'], y=df['Call Price'], mode='lines+markers', name='Call Price', marker_color='green'))
        fig_raw.add_trace(go.Scatter(x=df['Strike'], y=df['Put Price'], mode='lines+markers', name='Put Price', marker_color='red'))
        fig_raw.update_layout(xaxis_title="Strike Price", yaxis_title="Premium Cost")
        st.plotly_chart(fig_raw, use_container_width=True)

        # Plot 18KT versions if available
        if 'Call 18KT' in df.columns and 'Put 18KT' in df.columns:
            st.subheader("Scaled 18KT Premiums ($USD)")
            fig_18 = go.Figure()
            fig_18.add_trace(go.Scatter(x=df['Strike'], y=df['Call 18KT'], mode='lines', name='Call 18KT', marker_color='lightgreen'))
            fig_18.add_trace(go.Scatter(x=df['Strike'], y=df['Put 18KT'], mode='lines', name='Put 18KT', marker_color='salmon'))
            fig_18.update_layout(xaxis_title="Strike Price", yaxis_title="Total Premium Cost ($)")
            st.plotly_chart(fig_18, use_container_width=True)

    # 3. PnL Simulator
    with tab_sim:
        with st.expander("ℹ️ Guide des Stratégies et des Paramètres (Comment ça marche ?)", expanded=False):
            st.markdown("""
            **💼 1. Comprendre les Stratégies d'Assurance :**
            * **Single Call :** L'assurance **classique contre la hausse**. Vous fixez un prix plafond (le Strike K1). Si le marché s'envole, l'assurance paie la différence. Si le marché chute, vous perdez juste le prix de l'assurance aujourd'hui (la prime).
            * **Single Put :** Le droit de **vendre** au Strike (K1). Principalement utilisé pour sécuriser une marge si le marché s'effondre.
            * **Call Spread :** L'assurance **plafonnée (moins chère)**. Vous achetez un Call pour la hausse (K1), mais vous revendez un Call encore plus haut (K2) pour financer le premier. Inconvénient : votre protection s'arrête si ça monte au-dessus de K2.
            * **Put Spread :** Le droit de vente plafonné. Achat d'un Put (K1), revente d'un Put plus bas (K2).
            * **Collar (Le Tunnel) :** La protection **à "coût zéro"**. Vous fixez un plafond d'achat (Call K2) que vous financez en fixant un plancher (Put K1). Conséquence : ça ne coûte "rien" à signer aujourd'hui, mais vous n'avez plus le droit de profiter des crashs boursiers.

            **⚙️ 2. Comprendre les Paramètres du Simulateur (Panneau de Gauche) :**
            * **Min / Max Expiry Spot ($S_T$) :** C'est vous qui définissez les limites de la simulation ! Si vous pensez que d'ici l'expiration, le marché (Spot) évoluera entre 30$ et 80$, entrez ces chiffres pour observer ce que fera votre portefeuille dans ces extrêmes.
            * **Premium Multiplier :** Si votre fichier initial n'a pas de colonne "Call 18KT" ou "Put 18KT" (calculée pour votre volume total), ce coefficient multiplie le prix unitaire brut de l'option (Call/Put Price) pour refléter le coût financier total de votre couverture (ex: 18000 tonnes).
            """)

        st.sidebar.markdown("---")
        st.sidebar.header("🕹️ Strategy Constructor")
        
        strategy = st.sidebar.selectbox("Strategy Type", ["Single Call", "Single Put", "Call Spread", "Put Spread", "Collar"])
        
        all_strikes = df['Strike'].tolist()
        
        strikes_dict = {}
        if strategy in ['Single Call', 'Single Put']:
            k1 = st.sidebar.selectbox("Select Strike (K1)", all_strikes, index=len(all_strikes)//2)
            strikes_dict['k1'] = k1
        
        elif strategy in ['Call Spread', 'Put Spread']:
            k1 = st.sidebar.selectbox("Long Strike (K1 - Buy)", all_strikes, index=len(all_strikes)//3)
            k2 = st.sidebar.selectbox("Short Strike (K2 - Sell)", all_strikes, index=2*len(all_strikes)//3)
            strikes_dict['k1'] = k1
            strikes_dict['k2'] = k2
            
        elif strategy == 'Collar':
            k1 = st.sidebar.selectbox("Put Floor Strike (K_put - Buy)", all_strikes, index=len(all_strikes)//3)
            k2 = st.sidebar.selectbox("Call Cap Strike (K_call - Sell)", all_strikes, index=2*len(all_strikes)//3)
            strikes_dict['k1'] = k1
            strikes_dict['k2'] = k2

        st.sidebar.markdown("---")
        st.sidebar.header("📊 Simulation Bounds")
        mid_k = df['Strike'].median()
        s_min = st.sidebar.number_input("Min Expiry Spot ($S_T$)", value=float(mid_k * 0.7), step=1.0)
        s_max = st.sidebar.number_input("Max Expiry Spot ($S_T$)", value=float(mid_k * 1.3), step=1.0)
        
        multiplier = 1.0
        if 'Call 18KT' not in df.columns:
            st.sidebar.markdown("---")
            multiplier = st.sidebar.number_input("Premium Multiplier (Contracts * Factor)", value=1.0, step=0.1, help="Scales the raw Call/Put price to total dollar cost if pre-scaled 18KT columns are missing.")
        else:
            st.sidebar.info("Using pre-scaled '18KT' columns for Premium defaults.")

        if st.sidebar.button("Simulate Expiry PnL 🚀", type="primary"):
            try:
                res_df = simulate_strategy_pnl(df, strategy, s_min, s_max, steps=100, strikes_dict=strikes_dict, multiplier=multiplier)
                
                st.subheader(f"Expiry Profile: {strategy}")
                
                m1, m2, m3 = st.columns(3)
                net_prem = res_df['Net_Premium_Cost'].iloc[0]
                m1.metric("Initial Net Premium", f"${net_prem:,.2f}", "Cost" if net_prem > 0 else "Credit", delta_color="inverse")
                
                max_loss = res_df['PnL_Net'].min()
                max_gain = res_df['PnL_Net'].max()
                m2.metric("Max Theoretical Loss", f"${max_loss:,.2f}")
                m3.metric("Max Theoretical Gain", f"${max_gain:,.2f}")

                fig_pnl = go.Figure()
                # Payoff (Gross)
                fig_pnl.add_trace(go.Scatter(x=res_df['S_T'], y=res_df['Payoff_Gross'], mode='lines', name='Gross Payoff', line=dict(dash='dot', color='gray')))
                # PnL (Net)
                fig_pnl.add_trace(go.Scatter(x=res_df['S_T'], y=res_df['PnL_Net'], mode='lines', name='Net PnL', line=dict(color='orange', width=3)))
                # Zero Line
                fig_pnl.add_hline(y=0, line_color='white', line_dash='solid')
                
                # Markers for strikes
                for k_val in strikes_dict.values():
                    fig_pnl.add_vline(x=k_val, line_color='cyan', line_dash='dash', annotation_text=f"Strike {k_val}")

                fig_pnl.update_layout(title=f"Net PnL at Expiry vs Underlying Price ($S_T$)",
                                      xaxis_title="Final Underlying Spot Price at Expiry ($S_T$)",
                                      yaxis_title="Profit / Loss ($)")
                st.plotly_chart(fig_pnl, use_container_width=True)
                
                with st.expander("Show Raw Simulation Table"):
                    st.dataframe(res_df.style.format("{:.2f}"))
                    st.download_button("Download Scenario CSV", data=res_df.to_csv(index=False).encode('utf-8'), file_name=f"pnl_{strategy.replace(' ', '_')}.csv", mime='text/csv')
            
            except Exception as e:
                st.error(f"Cannot simulate strategy: {e}")
        else:
            st.info("Configure your strikes in the sidebar and click **Simulate Expiry PnL**.")
