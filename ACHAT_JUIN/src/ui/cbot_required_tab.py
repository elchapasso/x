import streamlit as st
import pandas as pd
import datetime

CONV = 22.04622

def basis_to_usdmt(basis_value: float, basis_unit: str) -> float:
    """Convert BASIS to USD/MT if currently in cents/lb."""
    if basis_unit == "cents/lb":
        return basis_value * CONV
    return basis_value

def basis_to_centslb(basis_value: float, basis_unit: str) -> float:
    """Convert BASIS to cents/lb if currently in USD/MT."""
    if basis_unit == "USD/MT":
        return basis_value / CONV
    return basis_value

def compute_cbot_required(target_usdmt: float, basis_value: float, basis_unit: str, bogey_usdmt: float) -> float:
    """Calculates CBOT required in cents/lb."""
    basis_centslb = basis_to_centslb(basis_value, basis_unit)
    return (target_usdmt - bogey_usdmt) / CONV - basis_centslb

def recompute_target(cbot_centslb: float, basis_value: float, basis_unit: str, bogey_usdmt: float) -> float:
    """Recomputes Target in USD/MT from CBOT in cents/lb."""
    basis_centslb = basis_to_centslb(basis_value, basis_unit)
    return (cbot_centslb + basis_centslb) * CONV + bogey_usdmt

def render_cbot_required_tab():
    st.markdown("## 🎯 CBOT Required Calculator (Target → CBOT)")
    st.write("Calculate the required CBOT futures price (in cents/lb) to achieve a specific target landed cost (USD/MT).")
    
    st.markdown("---")
    
    # Defaults and Reset
    if 'cbot_target' not in st.session_state:
        st.session_state['cbot_target'] = 1200.0
    if 'cbot_basis' not in st.session_state:
        st.session_state['cbot_basis'] = -8.00
    if 'cbot_bogey' not in st.session_state:
        st.session_state['cbot_bogey'] = 0.0
    if 'cbot_basis_unit' not in st.session_state:
        st.session_state['cbot_basis_unit'] = "cents/lb"

    def reset_defaults():
        st.session_state['cbot_target'] = 1200.0
        st.session_state['cbot_basis'] = -8.00
        st.session_state['cbot_bogey'] = 0.0
        st.session_state['cbot_basis_unit'] = "cents/lb"

    c1, c2 = st.columns([4, 1])
    with c2:
        st.button("🔄 Reset Defaults", on_click=reset_defaults)

    with st.container():
        st.subheader("📝 Input Parameters")
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            target_usdmt = st.number_input(
                "Target Price (USD/MT)", 
                value=float(st.session_state['cbot_target']), 
                step=10.0,
                format="%.2f",
                help="The final landed cost you want to achieve per Metric Ton."
            )
            
        with col2:
            basis_unit = st.selectbox(
                "BASIS Unit", 
                ["cents/lb", "USD/MT"],
                index=0 if st.session_state['cbot_basis_unit'] == "cents/lb" else 1,
                help="Select the contractual unit of your physical BASIS."
            )
            
        with col3:
            basis_value = st.number_input(
                f"Fixed BASIS ({basis_unit})", 
                value=float(st.session_state['cbot_basis']), 
                step=0.5,
                format="%.2f",
                help="The physical premium or discount applied to the futures contract."
            )
            
        with col4:
            bogey_usdmt = st.number_input(
                "Bogey (USD/MT)", 
                value=float(st.session_state['cbot_bogey']), 
                step=1.0,
                format="%.2f",
                help="Additional fixed costs (freight, insurance, execution fees, etc.) in USD per Metric Ton."
            )

    # Re-sync session state for persistency across interactions
    st.session_state['cbot_target'] = target_usdmt
    st.session_state['cbot_basis'] = basis_value
    st.session_state['cbot_bogey'] = bogey_usdmt
    st.session_state['cbot_basis_unit'] = basis_unit

    if pd.isna(target_usdmt) or pd.isna(basis_value) or pd.isna(bogey_usdmt):
        st.warning("⚠️ Please ensure all inputs are valid numeric values.")
        return

    st.markdown("---")
    
    # Core Computations
    cbot_req_centslb = compute_cbot_required(target_usdmt, basis_value, basis_unit, bogey_usdmt)
    cbot_req_usdmt = cbot_req_centslb * CONV
    
    basis_in_centslb = basis_to_centslb(basis_value, basis_unit)
    
    st.subheader("📊 Results: Required CBOT Price")
    
    r1, r2 = st.columns(2)
    with r1:
        st.metric("Required CBOT (cents/lb)", f"{cbot_req_centslb:.2f} ¢")
    with r2:
        st.metric("Equivalent CBOT (USD/MT)", f"${cbot_req_usdmt:,.2f}")

    with st.expander("🧮 View Mathematical Formula & Step-by-Step", expanded=True):
        st.latex(r"CBOT_{\text{cents/lb}} = \frac{\text{Target Price} - \text{Bogey}}{22.04622} - BASIS_{\text{cents/lb}}")
        
        step1 = target_usdmt - bogey_usdmt
        step2 = step1 / CONV
        
        st.markdown(f"""
        **Step-by-Step Breakdown:**
        1. **Net Target** = Target Price - Bogey = `{target_usdmt:,.2f} - {bogey_usdmt:,.2f} = {step1:,.2f}` USD/MT
        2. **Equivalent in cents/lb** = Net Target / 22.04622 = `{step1:,.2f} / 22.04622 = {step2:.2f}` cents/lb
        3. **BASIS in cents/lb** = `{basis_in_centslb:.2f}` cents/lb
        4. **Required CBOT** = Equivalent - BASIS = `{step2:.2f} - ({basis_in_centslb:.2f}) = {cbot_req_centslb:.2f}` cents/lb
        """)

    st.markdown("---")
    
    st.subheader("✅ Sanity Check")
    st.write("Re-simulating Target Price using calculated CBOT to ensure math matches the base formula: `Target Price = (CBOT + BASIS) * 22.04622 + Bogey`")
    recomputed_target = recompute_target(cbot_req_centslb, basis_value, basis_unit, bogey_usdmt)
    diff = abs(target_usdmt - recomputed_target)
    
    s1, s2 = st.columns(2)
    with s1:
        st.metric("Recomputed Target (USD/MT)", f"${recomputed_target:,.2f}")
    with s2:
        if diff < 0.01:
            st.success(f"Match! (Diff: {diff:.4f} USD/MT)")
        else:
            st.error(f"Mismatch! (Diff: {diff:.4f} USD/MT)")

    st.markdown("---")
    
    st.subheader("💾 Export Calculations")
    export_df = pd.DataFrame([{
        "Timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Target_Price_USDMT": target_usdmt,
        "Basis_Unit": basis_unit,
        "Basis_Value": basis_value,
        "Basis_centslb": basis_in_centslb,
        "Bogey_USDMT": bogey_usdmt,
        "Computed_CBOT_centslb": cbot_req_centslb,
        "Computed_CBOT_USDMT": cbot_req_usdmt,
        "Recomputed_Target_USDMT": recomputed_target,
        "Match_Status": "PASS" if diff < 0.01 else "FAIL"
    }])
    
    csv_data = export_df.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="📥 Download Scenario as CSV",
        data=csv_data,
        file_name="cbot_required_scenario.csv",
        mime="text/csv",
        type="primary"
    )
