import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from config import PEER_DEFAULT_N
from utils.peer_finder import find_peers, build_comparison_df


def _normalise(row, col_min, col_max):
    denom = col_max - col_min; denom[denom == 0] = 1
    return (row - col_min) / denom


def render_peer_benchmark(results, X_matrix, raw_data, feature_names):
    st.markdown("<div class='page-title'>Peer Benchmarking</div>", unsafe_allow_html=True)

    churn_df   = results[results["Prediction"] == "Churn"].copy()
    stay_count = (results["Prediction"] == "Stay").sum()

    if churn_df.empty:
        st.markdown("<div class='callout'>No customers predicted to churn.</div>",
                    unsafe_allow_html=True); return
    if stay_count == 0:
        st.markdown("<div class='callout callout-warning'>No retained customers available as peers.</div>",
                    unsafe_allow_html=True); return

    id_col = "CustomerId" if "CustomerId" in results.columns else results.columns[0]
    ca, cb = st.columns([2,1])
    with ca:
        sel_id = st.selectbox("At-risk customer", churn_df[id_col].astype(str).tolist(), key="pb_id")
    with cb:
        n = st.slider("Peers to compare", 1, min(10, stay_count), PEER_DEFAULT_N, key="pb_n")

    cust_idx               = results[results[id_col].astype(str) == sel_id].index[0]
    peer_indices, distances = find_peers(cust_idx, X_matrix, results, n=n)

    # ── Profile comparison ────────────────────────────────────────────────────
    st.markdown("<div class='panel'>", unsafe_allow_html=True)
    st.markdown("**Feature Profile — Target vs Peers**")
    comp_df = build_comparison_df(cust_idx, peer_indices, results, raw_data)
    st.dataframe(comp_df.T, use_container_width=True)
    st.dataframe(
        pd.DataFrame({
            "Peer":     [f"Peer #{i+1}" for i in range(len(peer_indices))],
            "Similarity Distance": np.round(distances, 4),
        }), use_container_width=True, hide_index=True)
    st.markdown("</div>", unsafe_allow_html=True)

    # ── Bar comparison chart ──────────────────────────────────────────────────
    numeric_cols = [c for c in raw_data.columns
                    if raw_data[c].dtype in [np.float64, np.int64, float, int]
                    and c not in ["Hybrid_Probability","HasCrCard","IsActiveMember","NumOfProducts"]][:8]

    if len(numeric_cols) >= 2:
        st.markdown("<div class='panel'>", unsafe_allow_html=True)
        st.markdown("**Normalised Feature Comparison**")
        all_idx = [cust_idx] + peer_indices
        subset  = raw_data.iloc[all_idx][numeric_cols]
        cmin, cmax = subset.min(), subset.max()
        labels  = ["Target"] + [f"Peer #{i+1}" for i in range(len(peer_indices))]
        colors  = ["#ef4444","#10b981","#3b82f6","#f59e0b","#8b5cf6","#ec4899"]
        n_feat, n_labels = len(numeric_cols), len(labels)
        width   = 0.8 / n_labels
        fig, ax = plt.subplots(figsize=(10, max(4, n_feat*0.45)))
        for li, label in enumerate(labels):
            vals = _normalise(raw_data.iloc[all_idx[li]][numeric_cols], cmin, cmax).values
            ax.barh(np.arange(n_feat) + li*width, vals,
                    height=width, label=label, color=colors[li], alpha=0.85)
        ax.set_yticks(np.arange(n_feat) + width*(n_labels-1)/2)
        ax.set_yticklabels(numeric_cols, fontsize=8)
        ax.set_xlabel("Normalised Value (0–1)")
        ax.set_title("Target vs Peers — Feature Comparison", fontsize=11, fontweight="bold")
        ax.legend(fontsize=8); ax.grid(axis="x", alpha=0.25)
        ax.spines[["top","right"]].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig); plt.close()
        st.markdown("</div>", unsafe_allow_html=True)

    # ── Key differences ───────────────────────────────────────────────────────
    if peer_indices and len(numeric_cols) >= 2:
        st.markdown("<div class='panel'>", unsafe_allow_html=True)
        st.markdown("**Key Differences — Target vs Average Peer**")
        t_vals   = raw_data.iloc[cust_idx][numeric_cols]
        p_avg    = raw_data.iloc[peer_indices][numeric_cols].mean()
        diff_abs = (t_vals - p_avg).abs()
        diff_df  = pd.DataFrame({
            "Feature":            numeric_cols,
            "Target":             t_vals.round(2).values,
            "Avg Peer":           p_avg.round(2).values,
            "Difference":         (t_vals - p_avg).round(2).values,
            "Direction":          ["Higher" if d > 0 else "Lower" for d in (t_vals - p_avg)],
        }).sort_values("Difference", key=abs, ascending=False)
        st.dataframe(diff_df, use_container_width=True, hide_index=True)
        top = diff_df.iloc[0]
        st.markdown(
            f"<div class='callout'><strong>Notable gap:</strong> {top['Feature']} is "
            f"{top['Direction'].lower()} for the target customer "
            f"({top['Target']} vs peer average {top['Avg Peer']}). "
            f"Closing this gap may reduce churn risk.</div>",
            unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)
