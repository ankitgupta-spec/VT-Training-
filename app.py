"""
CreditShield AI - Interactive Credit Delinquency Risk & Agentic Collections Dashboard
Run with: streamlit run app.py
"""

import os
import pandas as pd
import streamlit as st
from train_model import (
    FEATURES,
    load_and_clean_data,
    train_delinquency_model,
    classify_tier_and_action,
    explain_prediction,
    run_fairness_audit,
)

st.set_page_config(
    page_title="CreditShield AI | Delinquency Risk Engine",
    page_icon="🛡️",
    layout="wide",
)

st.title("🛡️ CreditShield AI: Credit Delinquency Risk & Collections Engine")
st.caption(
    "Practical Training Project (CS110595) | Built by Ankit Gupta (AIML, SSTC/SSPU Bhilai) | "
    "Inspired by Tata GenAI-Powered Data Analytics Simulation"
)

DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "geldium_credit_data.csv")


@st.cache_resource
def init_engine():
    df_clean = load_and_clean_data(DATA_PATH)
    model, scaler, metrics = train_delinquency_model(df_clean)
    return df_clean, model, scaler, metrics


df, model, scaler, metrics = init_engine()

# Top KPI Row
k1, k2, k3, k4 = st.columns(4)
k1.metric("Accounts Analyzed", f"{len(df):,}")
k2.metric("Model Recall (Priority)", f"{metrics['recall']*100:.1f}%")
k3.metric("ROC-AUC Score", f"{metrics['roc_auc']:.2f}")
k4.metric("Portfolio Delinquency Rate", f"{metrics['delinquency_rate']*100:.1f}%")

st.divider()

tab1, tab2, tab3 = st.tabs([
    "🔍 Single Account Risk Simulator",
    "📊 Portfolio Watchlist & Routing",
    "⚖️ Responsible AI & Fairness Audit",
])

with tab1:
    st.subheader("Predict Delinquency Risk & Explain Drivers in Plain Language")
    col1, col2 = st.columns(2)
    with col1:
        credit_util = st.slider("Credit Utilization Ratio", 0.05, 1.00, 0.78, 0.01)
        missed_payments = st.slider("Missed Payments (Last 6 Months)", 0, 5, 3)
        dti = st.slider("Debt-to-Income (DTI) Ratio", 0.05, 0.90, 0.54, 0.01)
        credit_score = st.slider("Credit Score", 350, 850, 540, 5)
    with col2:
        income = st.number_input("Annual Income ($)", min_value=10000, max_value=500000, value=48000, step=1000)
        loan_balance = st.number_input("Current Loan Balance ($)", min_value=500, max_value=150000, value=24500, step=500)
        age = st.slider("Customer Age", 21, 70, 34)
        tenure = st.slider("Account Tenure (Years)", 1, 15, 3)

    sample = pd.DataFrame([{
        "Age": age,
        "Income": income,
        "Credit_Score": credit_score,
        "Credit_Utilization": credit_util,
        "Missed_Payments": missed_payments,
        "Loan_Balance": loan_balance,
        "Debt_to_Income_Ratio": dti,
        "Account_Tenure": tenure,
    }])

    prob = float(model.predict_proba(scaler.transform(sample[FEATURES]))[0, 1])
    tier, mode, action = classify_tier_and_action(prob)
    reasons = explain_prediction(sample, model, scaler)

    st.markdown("---")
    r1, r2, r3 = st.columns(3)
    r1.metric("Predicted Delinquency Risk", f"{prob*100:.1f}%")
    r2.metric("Risk Tier", tier)
    r3.metric("Governance Mode", mode)

    if tier == "High Risk":
        st.error(f"**Recommended Action:** {action}")
    elif tier == "Medium Risk":
        st.warning(f"**Recommended Action:** {action}")
    else:
        st.success(f"**Recommended Action:** {action}")

    st.markdown("**Plain-Language Explanation (Model-Grounded Top Drivers):**")
    for r in reasons:
        st.write(f"- {r}")

with tab2:
    st.subheader("Scored Portfolio & Agentic Collections Routing")
    df_scored = df.copy()
    df_scored["Risk_Probability"] = model.predict_proba(scaler.transform(df[FEATURES]))[:, 1]
    tiers = df_scored["Risk_Probability"].apply(lambda p: classify_tier_and_action(p)[0])
    modes = df_scored["Risk_Probability"].apply(lambda p: classify_tier_and_action(p)[1])
    df_scored["Risk_Tier"] = tiers
    df_scored["Routing_Mode"] = modes

    tier_filter = st.multiselect(
        "Filter by Risk Tier",
        options=["High Risk", "Medium Risk", "Low Risk"],
        default=["High Risk", "Medium Risk"],
    )
    filtered = df_scored[df_scored["Risk_Tier"].isin(tier_filter)].sort_values(
        "Risk_Probability", ascending=False
    )

    st.bar_chart(df_scored["Risk_Tier"].value_counts())
    st.dataframe(
        filtered[[
            "Customer_ID", "Credit_Score", "Credit_Utilization",
            "Missed_Payments", "Debt_to_Income_Ratio",
            "Risk_Probability", "Risk_Tier", "Routing_Mode"
        ]].head(30),
        use_container_width=True,
    )

with tab3:
    st.subheader("Proxy-Bias & Disparate Impact Audit")
    st.info(
        "**Guardrail Active:** Geographic `Location` is intentionally excluded from model training "
        "to prevent redlining / proxy discrimination. Below is a post-hoc audit verifying flag parity."
    )
    audit_df = run_fairness_audit(df, model, scaler, "Location")
    st.dataframe(audit_df, use_container_width=True)
    st.bar_chart(audit_df.set_index("Location")["High_Risk_Flag_Rate"])
