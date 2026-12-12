import shap
import streamlit as st
import matplotlib.pyplot as plt
import streamlit.components.v1 as components
from lime.lime_tabular import LimeTabularExplainer

from config import CHURN_THRESHOLD
from utils.reasoning import get_detailed_rgcra_explanation


def render_explainability(results, X_matrix, shap_values, xgb_model, feature_names):
    st.markdown("<div class='page-title'>Model Explainability</div>", unsafe_allow_html=True)

    idx  = st.number_input("Customer Index", 0, X_matrix.shape[0]-1, 0, key="ex_idx")
    prob = results.iloc[idx]["Hybrid_Probability"]

    # ── Summary panel + SHAP chart ────────────────────────────────────────────
    col_l, col_r = st.columns([1, 2])

    with col_l:
        st.markdown("<div class='panel'>", unsafe_allow_html=True)
        st.metric("Hybrid Risk Score", f"{prob:.1%}")
        if prob >= CHURN_THRESHOLD:
            st.markdown(f"<div class='callout callout-danger'>"
                        f"<strong>Prediction: CHURN</strong><br>"
                        f"Score exceeds the {CHURN_THRESHOLD:.0%} threshold.</div>",
                        unsafe_allow_html=True)
        else:
            st.markdown(f"<div class='callout callout-success'>"
                        f"<strong>Prediction: STAY</strong><br>"
                        f"Score is below the {CHURN_THRESHOLD:.0%} threshold.</div>",
                        unsafe_allow_html=True)
        reasoning = results.iloc[idx]["RGCRA_Reasoning"]
        st.markdown(f"<div class='callout'><strong>Risk Summary</strong><br>{reasoning}</div>",
                    unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with col_r:
        st.markdown("<div class='panel'>", unsafe_allow_html=True)
        st.markdown("**SHAP Feature Contributions**")
        fig, _ = plt.subplots(figsize=(8, 4))
        shap.bar_plot(shap_values[idx], feature_names=feature_names, max_display=10, show=False)
        st.pyplot(fig); plt.close()
        st.markdown("</div>", unsafe_allow_html=True)

    # ── RGCRA detailed breakdown ──────────────────────────────────────────────
    st.markdown("<div class='panel'>", unsafe_allow_html=True)
    st.markdown("**RGCRA Analysis — Rule-Guided Churn Risk Assessment**")

    exp = get_detailed_rgcra_explanation(X_matrix[idx], shap_values[idx], prob, feature_names)

    risk_badge = {"Low Risk":"callout-success","Medium Risk":"callout-warning","High Risk":"callout-danger"}
    badge_cls  = risk_badge.get(exp["risk_level"], "callout")
    st.markdown(f"<div class='callout {badge_cls}'><strong>{exp['risk_level']}</strong> — "
                f"{exp['narrative']}</div>", unsafe_allow_html=True)

    if exp["primary_factors"]:
        st.markdown("**Primary Risk Drivers**")
        fcols = st.columns(len(exp["primary_factors"]))
        for col, factor in zip(fcols, exp["primary_factors"]):
            with col:
                st.markdown(f"<div class='panel' style='text-align:center'>"
                            f"<div style='font-size:0.75rem;color:#64748b;text-transform:uppercase;letter-spacing:0.4px'>"
                            f"{factor['factor'].split('__')[-1].replace('_',' ').title()}</div>"
                            f"<div style='font-size:1.4rem;font-weight:700;color:#0ea5e9'>{factor['impact']}</div>"
                            f"<div style='font-size:0.8rem;color:#64748b'>impact weight</div>"
                            f"</div>", unsafe_allow_html=True)

    if exp["contributing_factors"]:
        contrib = ", ".join(f['factor'].split('__')[-1].replace('_',' ').title()
                            for f in exp["contributing_factors"])
        st.markdown(f"<div class='callout'>**Contributing Factors:** {contrib}</div>",
                    unsafe_allow_html=True)

    if exp["recommendations"]:
        st.markdown("**Recommended Actions**")
        for i, rec in enumerate(exp["recommendations"], 1):
            st.markdown(f"{i}. {rec}")
    st.markdown("</div>", unsafe_allow_html=True)

    # ── LIME local explanation ────────────────────────────────────────────────
    st.markdown("<div class='panel'>", unsafe_allow_html=True)
    st.markdown("**LIME Local Explanation** — perturbation-based feature attribution")
    lime_exp = LimeTabularExplainer(
        X_matrix, feature_names=feature_names.tolist(),
        class_names=["Stay","Churn"], mode="classification")
    lime_result = lime_exp.explain_instance(
        X_matrix[idx], xgb_model.predict_proba, num_features=8)
    components.html(lime_result.as_html(), height=400, scrolling=True)
    st.markdown("</div>", unsafe_allow_html=True)
