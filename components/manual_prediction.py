import shap as _shap
import streamlit as st
import matplotlib.pyplot as plt

from config import CHURN_THRESHOLD
from utils.data_processor import process_single_customer, risk_tier
from utils.reasoning import get_detailed_rgcra_explanation


def render_manual_prediction(preprocessor, xgb_model, bilstm_model,
                              selected_features, feature_names, explainer):
    st.markdown("<div class='page-title'>Single Customer Prediction</div>", unsafe_allow_html=True)
    st.markdown("<div class='panel'>", unsafe_allow_html=True)
    st.markdown(f"Enter customer attributes to generate an on-demand churn risk score. "
                f"Classification threshold: `{CHURN_THRESHOLD:.0%}`")

    with st.form("manual_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("**Demographics**")
            age       = st.number_input("Age",      18,  100,  35, 1)
            gender    = st.selectbox("Gender",   ["Male","Female"])
            geography = st.selectbox("Geography",["France","Germany","Spain"])

        with col2:
            st.markdown("**Financial Profile**")
            credit_score      = st.number_input("Credit Score",       300,    850,  650,  10)
            balance           = st.number_input("Account Balance ($)",  0.0, 250000.0, 50000.0, 1000.0)
            estimated_salary  = st.number_input("Estimated Salary ($)", 0.0, 200000.0, 60000.0, 1000.0)

        with col3:
            st.markdown("**Account Behaviour**")
            tenure          = st.number_input("Tenure (years)", 0, 10, 5, 1)
            num_products    = st.number_input("Products Held",  1,  4,  2, 1)
            has_credit_card = st.selectbox("Credit Card",
                                           [0,1], format_func=lambda x:"Yes" if x else "No")
            is_active       = st.selectbox("Active Member",
                                           [0,1], format_func=lambda x:"Yes" if x else "No")

        submitted = st.form_submit_button("Run Prediction", use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

    if not submitted:
        return

    input_dict = {
        "CreditScore":     credit_score,
        "Geography":       geography,
        "Gender":          gender,
        "Age":             age,
        "Tenure":          tenure,
        "Balance":         balance,
        "NumOfProducts":   num_products,
        "HasCrCard":       has_credit_card,
        "IsActiveMember":  is_active,
        "EstimatedSalary": estimated_salary,
    }
    X_manual, p_xgb, p_lstm, p_hybrid = process_single_customer(
        input_dict, preprocessor, xgb_model, bilstm_model, selected_features)
    shap_vals = explainer.shap_values(X_manual)[0]

    # ── Score summary ─────────────────────────────────────────────────────────
    st.markdown("<div class='panel'>", unsafe_allow_html=True)
    st.markdown("**Risk Score Summary**")
    m1, m2, m3, m4 = st.columns(4)
    with m1: st.metric("XGBoost Score",  f"{p_xgb:.1%}")
    with m2: st.metric("BiLSTM Score",   f"{p_lstm:.1%}")
    with m3:
        tier = risk_tier(p_hybrid)
        st.metric("Hybrid Score", f"{p_hybrid:.1%}",
                  delta="CHURN" if p_hybrid >= CHURN_THRESHOLD else "STAY",
                  delta_color="inverse" if p_hybrid >= CHURN_THRESHOLD else "normal")
    with m4:
        icons = {"Low":"🟢","Medium":"🟡","High":"🔴"}
        st.metric("Risk Tier", f"{icons[tier]} {tier}")
    st.markdown("</div>", unsafe_allow_html=True)

    # ── RGCRA analysis ────────────────────────────────────────────────────────
    st.markdown("<div class='panel'>", unsafe_allow_html=True)
    st.markdown("**Risk Assessment**")
    exp = get_detailed_rgcra_explanation(X_manual[0], shap_vals, p_hybrid, feature_names)
    cls = "callout-danger" if p_hybrid >= CHURN_THRESHOLD else "callout-success"
    st.markdown(f"<div class='callout {cls}'>{exp['narrative']}</div>", unsafe_allow_html=True)

    if exp["primary_factors"]:
        st.markdown("**Primary Drivers**")
        for i, factor in enumerate(exp["primary_factors"], 1):
            label = factor["factor"].split("__")[-1].replace("_"," ").title()
            st.markdown(f"**{i}. {label}** — {factor['impact']} impact weight")

    if exp["recommendations"]:
        st.markdown("**Recommended Actions**")
        for i, rec in enumerate(exp["recommendations"], 1):
            st.markdown(f"{i}. {rec}")
    st.markdown("</div>", unsafe_allow_html=True)

    # ── Charts ────────────────────────────────────────────────────────────────
    cv1, cv2 = st.columns(2)

    with cv1:
        st.markdown("<div class='panel'>", unsafe_allow_html=True)
        st.markdown("**Feature Contributions (SHAP)**")
        fig, _ = plt.subplots(figsize=(7, 5))
        _shap.bar_plot(shap_vals, feature_names=feature_names, max_display=10, show=False)
        st.pyplot(fig); plt.close()
        st.markdown("</div>", unsafe_allow_html=True)

    with cv2:
        st.markdown("<div class='panel'>", unsafe_allow_html=True)
        st.markdown("**Risk Gauge**")
        fig, ax = plt.subplots(figsize=(7, 5))
        color = "#ef4444" if p_hybrid >= CHURN_THRESHOLD else "#10b981"
        ax.barh(["Score"], [p_hybrid], color=color, alpha=0.85, height=0.35)
        ax.barh(["Threshold"], [CHURN_THRESHOLD], color="#e2e8f0", height=0.35)
        ax.axvline(CHURN_THRESHOLD, color="#0f172a", linestyle="--", lw=1.5,
                   label=f"Threshold  {CHURN_THRESHOLD:.0%}")
        ax.set_xlim(0, 1); ax.legend(fontsize=8)
        ax.set_title(f"Churn Risk: {p_hybrid:.1%}", fontsize=11, fontweight="bold")
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="x", alpha=0.25)
        st.pyplot(fig); plt.close()
        st.markdown("</div>", unsafe_allow_html=True)
