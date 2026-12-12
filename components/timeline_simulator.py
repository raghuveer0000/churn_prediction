import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

from config import CHURN_THRESHOLD, TIMELINE_TENURE_MAX
from utils.counterfactual import _hybrid_prob


def _tenure_idx(feature_names):
    for i, n in enumerate(feature_names):
        if "Tenure" in n or "tenure" in n:
            return i
    return None


def _simulate(x_row, t_idx, tenure_vals, xgb_model, bilstm_model, selected_features):
    probs = []
    for tv in tenure_vals:
        x = x_row.copy(); x[t_idx] = tv
        probs.append(_hybrid_prob(x, xgb_model, bilstm_model, selected_features))
    return np.array(probs)


def render_timeline(results, X_matrix, raw_data, preprocessor,
                    xgb_model, bilstm_model, selected_features, feature_names):
    st.markdown("<div class='page-title'>Churn Timeline Simulator</div>", unsafe_allow_html=True)

    t_idx = _tenure_idx(feature_names)
    if t_idx is None:
        st.markdown("<div class='callout callout-warning'>Tenure feature not found. "
                    "Timeline simulation is unavailable.</div>", unsafe_allow_html=True)
        return

    id_col  = "CustomerId" if "CustomerId" in results.columns else results.columns[0]
    cp, cp2 = st.columns([2,1])
    with cp:
        sel_id = st.selectbox("Select customer", results[id_col].astype(str).tolist(), key="tl_id")
    with cp2:
        max_t = st.slider("Simulation horizon (years)", 1, 15, TIMELINE_TENURE_MAX, key="tl_max")

    cust_idx    = results[results[id_col].astype(str) == sel_id].index[0]
    x_base      = X_matrix[cust_idx].copy()
    raw_tenure  = raw_data.iloc[cust_idx].get("Tenure", None)
    tenure_rng  = np.linspace(0, max_t, max_t * 4 + 1)

    base_probs = _simulate(x_base, t_idx, tenure_rng, xgb_model, bilstm_model, selected_features)

    # Optimistic: activate member, increment products
    x_opt = x_base.copy()
    for fi, fn in enumerate(feature_names):
        if "IsActiveMember" in fn:
            x_opt[fi] = 1.0
        if "NumOfProducts" in fn:
            x_opt[fi] = min(float(X_matrix[:, fi].max()), x_opt[fi] + 1)
    opt_probs = _simulate(x_opt, t_idx, tenure_rng, xgb_model, bilstm_model, selected_features)

    # ── Trajectory chart ──────────────────────────────────────────────────────
    st.markdown("<div class='panel'>", unsafe_allow_html=True)
    st.markdown("**Risk Trajectory over Time**")
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(tenure_rng, base_probs, color="#ef4444", lw=2.5, label="Baseline")
    ax.plot(tenure_rng, opt_probs,  color="#10b981", lw=2, linestyle="--",
            label="Improved engagement (+active, +1 product)")
    ax.axhline(CHURN_THRESHOLD, color="#0f172a", linestyle=":", lw=1.4,
               label=f"Threshold {CHURN_THRESHOLD:.0%}")
    ax.fill_between(tenure_rng, CHURN_THRESHOLD, 1,     alpha=0.06, color="#ef4444")
    ax.fill_between(tenure_rng, 0, CHURN_THRESHOLD,     alpha=0.06, color="#10b981")
    if raw_tenure is not None:
        ax.axvline(float(raw_tenure), color="#0ea5e9", linestyle="-.", lw=1.5,
                   label=f"Current tenure ({int(raw_tenure)} yr)")
    ax.set_xlabel("Tenure (years)"); ax.set_ylabel("Churn Probability")
    ax.set_title("Projected Churn Risk", fontsize=11, fontweight="bold")
    ax.set_ylim(0, 1.05); ax.set_xlim(0, max_t)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    ax.legend(fontsize=8); ax.grid(alpha=0.2)
    ax.spines[["top","right"]].set_visible(False)
    st.pyplot(fig); plt.close()
    st.markdown("</div>", unsafe_allow_html=True)

    # ── Year-by-year table ────────────────────────────────────────────────────
    st.markdown("<div class='panel'>", unsafe_allow_html=True)
    st.markdown("**Year-by-Year Risk Summary**")
    yrs  = np.arange(0, max_t+1, 1, dtype=float)
    b_yr = _simulate(x_base, t_idx, yrs, xgb_model, bilstm_model, selected_features)
    o_yr = _simulate(x_opt,  t_idx, yrs, xgb_model, bilstm_model, selected_features)
    table_df = pd.DataFrame({
        "Tenure (yr)":        yrs.astype(int),
        "Baseline Score":     [f"{p:.1%}" for p in b_yr],
        "Improved Score":     [f"{p:.1%}" for p in o_yr],
        "Baseline Verdict":   ["Churn" if p >= CHURN_THRESHOLD else "Stay" for p in b_yr],
        "Improved Verdict":   ["Churn" if p >= CHURN_THRESHOLD else "Stay" for p in o_yr],
    })
    st.dataframe(table_df, use_container_width=True, hide_index=True)
    st.markdown("</div>", unsafe_allow_html=True)

    # ── Insights ──────────────────────────────────────────────────────────────
    b_flip = next((int(y) for y, p in zip(yrs, b_yr) if p < CHURN_THRESHOLD), None)
    o_flip = next((int(y) for y, p in zip(yrs, o_yr) if p < CHURN_THRESHOLD), None)
    st.markdown("<div class='panel'>", unsafe_allow_html=True)
    st.markdown("**Insights**")
    if b_flip is not None:
        st.markdown(f"<div class='callout callout-success'>At baseline, churn risk falls below "
                    f"the threshold at <strong>Year {b_flip}</strong>.</div>", unsafe_allow_html=True)
    else:
        st.markdown("<div class='callout callout-danger'>Churn risk remains above the threshold "
                    "throughout the simulation period at baseline.</div>", unsafe_allow_html=True)
    if o_flip is not None:
        tag = f" ({b_flip - o_flip} year(s) earlier)" if b_flip and o_flip < b_flip else ""
        st.markdown(f"<div class='callout callout-success'>With improved engagement, risk drops "
                    f"below threshold at <strong>Year {o_flip}</strong>{tag}.</div>",
                    unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)
