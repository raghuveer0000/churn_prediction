import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as stc

from config import CHURN_THRESHOLD
from utils.reasoning import get_detailed_rgcra_explanation
from utils.report_generator import build_report_html


def _collect(indices, raw_data, results, X_matrix, shap_values, feature_names, p_hybrid):
    display_cols = [c for c in raw_data.columns
                    if c not in ["Hybrid_Probability","Risk_Tier","Prediction","RGCRA_Reasoning"]]
    rows, probs, shaps, reasons, recs = [], [], [], [], []
    for idx in indices:
        rows.append(raw_data.iloc[idx][display_cols].to_dict())
        p = float(p_hybrid[idx])
        probs.append(p); shaps.append(shap_values[idx])
        reasons.append(results.iloc[idx]["RGCRA_Reasoning"])
        exp = get_detailed_rgcra_explanation(X_matrix[idx], shap_values[idx], p, feature_names)
        recs.append(exp.get("recommendations", []))
    return rows, probs, shaps, reasons, recs


def render_intervention_report(results, raw_data, X_matrix, shap_values, feature_names, p_hybrid):
    st.markdown("<div class='page-title'>Intervention Report</div>", unsafe_allow_html=True)

    id_col    = "CustomerId" if "CustomerId" in results.columns else results.columns[0]
    churn_df  = results[results["Prediction"] == "Churn"].sort_values(
                    "Hybrid_Probability", ascending=False)

    # ── Configuration ─────────────────────────────────────────────────────────
    st.markdown("<div class='panel'>", unsafe_allow_html=True)
    st.markdown("**Report Scope**")
    mode = st.radio("Include",
                    ["Single Customer","Top N High-Risk","All Churn-Predicted"],
                    horizontal=True, key="rpt_mode")

    if mode == "Single Customer":
        if churn_df.empty:
            st.markdown("<div class='callout'>No churn-predicted customers.</div>",
                        unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True); return
        sel_id  = st.selectbox("Customer", churn_df[id_col].astype(str).tolist(), key="rpt_cust")
        targets = [results[results[id_col].astype(str) == sel_id].index[0]]
        title   = f"Intervention Report — Customer {sel_id}"

    elif mode == "Top N High-Risk":
        n       = st.slider("Number of customers", 1, min(20, len(churn_df)), 5, key="rpt_n")
        targets = churn_df.head(n).index.tolist()
        title   = f"Intervention Report — Top {n} High-Risk Customers"

    else:
        targets = churn_df.index.tolist()
        title   = "Intervention Report — All Churn-Predicted Customers"
        if len(targets) > 50:
            st.markdown(f"<div class='callout callout-warning'>{len(targets)} customers selected. "
                        "Large reports may take a moment to generate.</div>", unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

    # ── Preview ───────────────────────────────────────────────────────────────
    st.markdown("<div class='panel'>", unsafe_allow_html=True)
    st.markdown("**Preview**")
    if targets:
        preview = results.iloc[targets][[id_col,"Hybrid_Probability","Risk_Tier","RGCRA_Reasoning"]]
        st.dataframe(
            preview.style.background_gradient(subset=["Hybrid_Probability"], cmap="Reds"),
            use_container_width=True)
        st.markdown(f"`{len(targets)}` customer(s) will be included in the report.")
    st.markdown("</div>", unsafe_allow_html=True)

    # ── Generate ──────────────────────────────────────────────────────────────
    st.markdown("<div class='panel'>", unsafe_allow_html=True)
    if st.button("Generate Report", key="rpt_gen"):
        with st.spinner("Building report…"):
            rows, probs, shaps, reasons, recs = _collect(
                targets, raw_data, results, X_matrix, shap_values, feature_names, p_hybrid)
            html = build_report_html(rows, probs, shaps, feature_names, reasons, recs, title=title)
        fname = title.replace(" ","_").replace("—","-") + ".html"
        st.download_button("Download Report (HTML)", data=html.encode("utf-8"),
                           file_name=fname, mime="text/html")
        if mode == "Single Customer":
            st.markdown("**Inline Preview**")
            stc.html(html, height=700, scrolling=True)
    st.markdown("</div>", unsafe_allow_html=True)
