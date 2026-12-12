"""
ChurnX AI Enterprise
=====================
Run:  streamlit run app.py
"""

import pandas as pd
import shap
import streamlit as st

from styles import MAIN_STYLE
from utils.model_loader import load_assets
from utils.data_processor import process_dataset
from components import (
    render_overview,
    render_predictions,
    render_analysis,
    render_explainability,
    render_manual_prediction,
    run_column_mapper,
    render_customer_intelligence,
    render_intervention_report,
)

# ── App config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ChurnX AI Enterprise",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(MAIN_STYLE, unsafe_allow_html=True)

# ── Model loading ─────────────────────────────────────────────────────────────
xgb_model, preprocessor, selected_features, bilstm_model = load_assets()
feature_names = preprocessor.get_feature_names_out()

@st.cache_resource
def get_explainer(_model):
    return shap.TreeExplainer(_model)

explainer = get_explainer(xgb_model)

# ── Sidebar nav ───────────────────────────────────────────────────────────────
NAV_GROUPS = {
    "Core Analytics": [
        "Overview",
        "Predictions",
        "Analysis",
    ],
    "Model Insights": [
        "Explainability",
        "Single Customer",
    ],
    "Advanced": [
        "Customer Intelligence",
        "Intervention Report",
    ],
}

with st.sidebar:
    st.markdown(
        "<div style='padding:1rem 0 0.5rem'>"
        "<span style='font-size:1.2rem;font-weight:700;color:#0f172a'>🛡️ ChurnX</span><br>"
        "<span style='font-size:0.75rem;color:#64748b'>AI Enterprise Platform</span>"
        "</div>",
        unsafe_allow_html=True,
    )
    st.markdown("---")

    for group, items in NAV_GROUPS.items():
        st.markdown(
            f"<div style='font-size:0.7rem;font-weight:600;color:#94a3b8;"
            f"text-transform:uppercase;letter-spacing:0.6px;"
            f"padding:0.6rem 0 0.2rem'>{group}</div>",
            unsafe_allow_html=True,
        )
        for item in items:
            if st.button(item, key=f"nav_{item}", use_container_width=True):
                st.session_state["_section"] = item

    st.markdown("---")
    uploaded_file = st.file_uploader("Upload Dataset (CSV)", type=["csv"])

section = st.session_state.get("_section", "Overview")

# ── Welcome screen ────────────────────────────────────────────────────────────
if not uploaded_file:
    st.markdown(
        "<div style='display:flex;align-items:center;justify-content:center;"
        "height:60vh;flex-direction:column;gap:0.8rem'>"
        "<div style='font-size:2.5rem'>🛡️</div>"
        "<div style='font-size:1.4rem;font-weight:700;color:#0f172a'>ChurnX AI Enterprise</div>"
        "<div style='color:#64748b;font-size:0.95rem'>"
        "Upload a customer dataset from the sidebar to begin.</div>"
        "</div>",
        unsafe_allow_html=True,
    )
    st.stop()

# ── CSV loading ───────────────────────────────────────────────────────────────
@st.cache_data
def load_csv(file):
    return pd.read_csv(file)

raw_csv = load_csv(uploaded_file)

# ── Column mapper gate ────────────────────────────────────────────────────────
if "mapped_raw_data" in st.session_state:
    raw_data = st.session_state["mapped_raw_data"]
else:
    mapped = run_column_mapper(raw_csv)
    if mapped is None:
        st.stop()
    raw_data = mapped

# ── Pipeline (once per file) ──────────────────────────────────────────────────
if "results" not in st.session_state or st.session_state.get("_last_file") != uploaded_file.name:
    for k in list(st.session_state.keys()):
        if k not in ("mapped_raw_data", "column_mapping_confirmed", "_last_file", "_section"):
            del st.session_state[k]
    st.session_state["_last_file"] = uploaded_file.name

if "results" not in st.session_state:
    with st.spinner("Running prediction pipeline…"):
        (
            st.session_state.results,
            st.session_state.X_matrix,
            st.session_state.shap_values,
            st.session_state.p_xgb,
            st.session_state.p_lstm,
            st.session_state.p_hybrid,
        ) = process_dataset(
            raw_data, preprocessor, xgb_model, bilstm_model,
            selected_features, explainer, feature_names,
        )
        st.session_state.raw_data = raw_data

# ── Route ─────────────────────────────────────────────────────────────────────
ss = st.session_state

if section == "Overview":
    render_overview(ss.raw_data, ss.results)

elif section == "Predictions":
    render_predictions(ss.raw_data, ss.results, ss.p_xgb, ss.p_lstm, ss.p_hybrid)

elif section == "Analysis":
    render_analysis(ss.results, ss.shap_values, feature_names)

elif section == "Explainability":
    render_explainability(ss.results, ss.X_matrix, ss.shap_values, xgb_model, feature_names)

elif section == "Single Customer":
    render_manual_prediction(
        preprocessor, xgb_model, bilstm_model, selected_features, feature_names, explainer)

elif section == "Customer Intelligence":
    render_customer_intelligence(
        ss.results, ss.X_matrix, ss.raw_data,
        preprocessor, xgb_model, bilstm_model, selected_features, feature_names)

elif section == "Intervention Report":
    render_intervention_report(
        ss.results, ss.raw_data, ss.X_matrix,
        ss.shap_values, feature_names, ss.p_hybrid)
