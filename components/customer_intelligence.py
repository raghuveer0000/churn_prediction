"""
Customer Intelligence  (merged Advanced Tools)
===============================================
Combines What-If Simulator, Timeline Simulator, and Peer Benchmarking
into a single tabbed page.  Charts are arranged 2-per-row throughout.
"""

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

from config import CHURN_THRESHOLD, TIMELINE_TENURE_MAX, PEER_DEFAULT_N
from utils.counterfactual import find_counterfactuals, feature_sensitivity, _hybrid_prob
from utils.peer_finder import find_peers, build_comparison_df


# ══════════════════════════════════════════════════════════════════════════════
#  HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def _top_feat_idx(feature_names, n=10):
    if "shap_values" in st.session_state:
        return np.argsort(np.abs(st.session_state.shap_values).mean(0))[-n:][::-1]
    return np.arange(min(n, len(feature_names)))


def _clean(name):
    return name.split("__")[-1].replace("_", " ").title()


def _tenure_idx(feature_names):
    for i, n in enumerate(feature_names):
        if "Tenure" in n or "tenure" in n:
            return i
    return None


def _simulate_tenure(x_row, t_idx, vals, xgb_model, bilstm_model, selected_features):
    probs = []
    for tv in vals:
        x = x_row.copy(); x[t_idx] = tv
        probs.append(_hybrid_prob(x, xgb_model, bilstm_model, selected_features))
    return np.array(probs)


def _normalise(row, col_min, col_max):
    denom = col_max - col_min; denom[denom == 0] = 1
    return (row - col_min) / denom


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN RENDER
# ══════════════════════════════════════════════════════════════════════════════

def render_customer_intelligence(
    results, X_matrix, raw_data, preprocessor,
    xgb_model, bilstm_model, selected_features, feature_names,
):
    st.markdown("<div class='page-title'>Customer Intelligence</div>", unsafe_allow_html=True)

    tab_wi, tab_tl, tab_pb = st.tabs([
        "  What-If Simulator  ",
        "  Timeline Simulator  ",
        "  Peer Benchmarking  ",
    ])

    with tab_wi:
        _render_whatif(results, X_matrix, raw_data, preprocessor,
                       xgb_model, bilstm_model, selected_features, feature_names)

    with tab_tl:
        _render_timeline(results, X_matrix, raw_data,
                         xgb_model, bilstm_model, selected_features, feature_names)

    with tab_pb:
        _render_peers(results, X_matrix, raw_data, feature_names)


# ══════════════════════════════════════════════════════════════════════════════
#  TAB 1 — WHAT-IF SIMULATOR
# ══════════════════════════════════════════════════════════════════════════════

def _render_whatif(results, X_matrix, raw_data, preprocessor,
                   xgb_model, bilstm_model, selected_features, feature_names):

    churn_df = results[results["Prediction"] == "Churn"].copy()
    if churn_df.empty:
        st.markdown("<div class='callout'>No churn-predicted customers in this dataset.</div>",
                    unsafe_allow_html=True)
        return

    id_col   = "CustomerId" if "CustomerId" in results.columns else results.columns[0]
    sel_id   = st.selectbox("Select customer", churn_df[id_col].astype(str).tolist(), key="wi_id")
    cust_idx = churn_df[churn_df[id_col].astype(str) == sel_id].index[0]
    x_orig   = X_matrix[cust_idx].copy()
    p_orig   = _hybrid_prob(x_orig, xgb_model, bilstm_model, selected_features)
    col_min  = X_matrix.min(axis=0)
    col_max  = X_matrix.max(axis=0)
    top_idx  = _top_feat_idx(feature_names, 8)

    # ── Row 1 : Sliders | Live gauge ─────────────────────────────────────────
    c_sl, c_gauge = st.columns([3, 2])

    with c_sl:
        st.markdown("<div class='panel'>", unsafe_allow_html=True)
        st.markdown("**Adjust Feature Values**")
        x_mod = x_orig.copy()
        for fidx in top_idx:
            fmin   = float(col_min[fidx]); fmax = float(col_max[fidx])
            fval   = float(x_orig[fidx])
            label  = _clean(feature_names[fidx])
            unique = np.unique(X_matrix[:, fidx])
            if len(unique) <= 5:
                opts = sorted(unique.tolist())
                new_val = st.selectbox(
                    label, options=opts,
                    index=opts.index(min(opts, key=lambda v: abs(v - fval))),
                    key=f"wi_sel_{fidx}")
            else:
                step = round((fmax - fmin) / 100, 6) or 0.001
                new_val = st.slider(
                    label, min_value=round(fmin, 4), max_value=round(fmax, 4),
                    value=round(fval, 4), step=step, key=f"wi_sl_{fidx}")
            x_mod[fidx] = new_val
        st.markdown("</div>", unsafe_allow_html=True)

    with c_gauge:
        st.markdown("<div class='panel'>", unsafe_allow_html=True)
        p_new  = _hybrid_prob(x_mod, xgb_model, bilstm_model, selected_features)
        delta  = p_new - p_orig
        m1, m2 = st.columns(2)
        with m1: st.metric("Baseline",  f"{p_orig:.1%}")
        with m2: st.metric("Adjusted",  f"{p_new:.1%}",
                            delta=f"{delta:+.1%}", delta_color="inverse")

        cls     = "callout-danger" if p_new >= CHURN_THRESHOLD else "callout-success"
        verdict = "CHURN" if p_new >= CHURN_THRESHOLD else "STAY"
        st.markdown(f"<div class='callout {cls}' style='text-align:center;font-size:1rem'>"
                    f"<strong>{verdict}</strong></div>", unsafe_allow_html=True)
        if p_new < CHURN_THRESHOLD and p_orig >= CHURN_THRESHOLD:
            st.balloons()

        fig, ax = plt.subplots(figsize=(5, 2.2))
        color = "#ef4444" if p_new >= CHURN_THRESHOLD else "#10b981"
        ax.barh(["Adjusted"], [p_new],  color=color,    alpha=0.85, height=0.28)
        ax.barh(["Baseline"], [p_orig], color="#94a3b8", alpha=0.7,  height=0.28)
        ax.axvline(CHURN_THRESHOLD, color="#0f172a", linestyle="--", lw=1.3,
                   label=f"Threshold {CHURN_THRESHOLD:.0%}")
        ax.set_xlim(0, 1); ax.legend(fontsize=7)
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="x", alpha=0.2)
        st.pyplot(fig); plt.close()
        st.markdown("</div>", unsafe_allow_html=True)

    # ── Row 2 : Sensitivity chart | Counterfactuals ───────────────────────────
    c_sens, c_cf = st.columns(2)

    with c_sens:
        st.markdown("<div class='panel'>", unsafe_allow_html=True)
        st.markdown("**Feature Sensitivity**")
        feat_options = [feature_names[i] for i in top_idx]
        sens_name = st.selectbox("Feature to sweep", feat_options,
                                 format_func=_clean, key="wi_sens")
        fidx  = list(feature_names).index(sens_name)
        sweep = np.linspace(col_min[fidx], col_max[fidx], 60)
        _, sp = feature_sensitivity(x_orig, fidx, sweep, xgb_model, bilstm_model, selected_features)

        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.plot(sweep, sp, color="#0ea5e9", lw=2)
        ax.axhline(CHURN_THRESHOLD, color="#ef4444", linestyle="--", lw=1.4,
                   label=f"Threshold {CHURN_THRESHOLD:.0%}")
        ax.axvline(float(x_orig[fidx]), color="#64748b", linestyle=":", lw=1.4,
                   label=f"Current {float(x_orig[fidx]):.2f}")
        ax.fill_between(sweep, sp, CHURN_THRESHOLD,
                        where=(sp >= CHURN_THRESHOLD), alpha=0.08, color="#ef4444")
        ax.fill_between(sweep, sp, CHURN_THRESHOLD,
                        where=(sp < CHURN_THRESHOLD),  alpha=0.08, color="#10b981")
        ax.set_xlabel(_clean(sens_name)); ax.set_ylabel("Churn Probability")
        ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
        ax.set_title("Risk vs Feature Value", fontsize=10, fontweight="bold")
        ax.legend(fontsize=7); ax.grid(alpha=0.2)
        ax.spines[["top","right"]].set_visible(False)
        st.pyplot(fig); plt.close()
        st.markdown("</div>", unsafe_allow_html=True)

    with c_cf:
        st.markdown("<div class='panel'>", unsafe_allow_html=True)
        st.markdown("**Counterfactual Analysis**")
        st.markdown("<span style='font-size:0.82rem;color:#64748b'>"
                    "Minimum single-feature changes to reverse the prediction.</span>",
                    unsafe_allow_html=True)
        if st.button("Find Minimum Interventions", key="wi_cf"):
            with st.spinner("Searching…"):
                suggestions = find_counterfactuals(
                    x_orig, raw_data, preprocessor,
                    xgb_model, bilstm_model, selected_features, feature_names)
            if not suggestions:
                st.markdown("<div class='callout callout-warning'>No single-feature change "
                            "found that meaningfully reduces risk.</div>",
                            unsafe_allow_html=True)
            else:
                for i, s in enumerate(suggestions, 1):
                    lbl  = _clean(s["feature_name"])
                    flip = " · ✓ Reverses to STAY" if s["flips"] else ""
                    cls  = "callout-success" if s["flips"] else "callout"
                    st.markdown(
                        f"<div class='callout {cls}' style='margin-bottom:0.4rem'>"
                        f"<strong>#{i} {lbl}</strong>{flip}<br>"
                        f"<code>{s['original_value']}</code> → <code>{s['new_value']}</code>"
                        f"&nbsp; New score: <strong>{s['new_prob']:.1%}</strong>"
                        f"&nbsp; ↓ {s['prob_drop']:.1%}</div>",
                        unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  TAB 2 — TIMELINE SIMULATOR
# ══════════════════════════════════════════════════════════════════════════════

def _render_timeline(results, X_matrix, raw_data,
                     xgb_model, bilstm_model, selected_features, feature_names):

    t_idx = _tenure_idx(feature_names)
    if t_idx is None:
        st.markdown("<div class='callout callout-warning'>Tenure feature not detected. "
                    "Timeline simulation is unavailable.</div>", unsafe_allow_html=True)
        return

    id_col = "CustomerId" if "CustomerId" in results.columns else results.columns[0]
    c1, c2 = st.columns([3, 1])
    with c1:
        sel_id = st.selectbox("Select customer",
                              results[id_col].astype(str).tolist(), key="tl_id")
    with c2:
        max_t = st.slider("Horizon (yr)", 1, 15, TIMELINE_TENURE_MAX, key="tl_max")

    cust_idx   = results[results[id_col].astype(str) == sel_id].index[0]
    x_base     = X_matrix[cust_idx].copy()
    raw_tenure = raw_data.iloc[cust_idx].get("Tenure", None)
    t_rng      = np.linspace(0, max_t, max_t * 4 + 1)
    base_p     = _simulate_tenure(x_base, t_idx, t_rng, xgb_model, bilstm_model, selected_features)

    # Optimistic scenario
    x_opt = x_base.copy()
    for fi, fn in enumerate(feature_names):
        if "IsActiveMember" in fn:
            x_opt[fi] = 1.0
        if "NumOfProducts" in fn:
            x_opt[fi] = min(float(X_matrix[:, fi].max()), x_opt[fi] + 1)
    opt_p = _simulate_tenure(x_opt, t_idx, t_rng, xgb_model, bilstm_model, selected_features)

    yrs  = np.arange(0, max_t + 1, dtype=float)
    b_yr = _simulate_tenure(x_base, t_idx, yrs, xgb_model, bilstm_model, selected_features)
    o_yr = _simulate_tenure(x_opt,  t_idx, yrs, xgb_model, bilstm_model, selected_features)

    # ── Row 1 : Trajectory chart | Year-by-year table ────────────────────────
    c_chart, c_table = st.columns([3, 2])

    with c_chart:
        st.markdown("<div class='panel'>", unsafe_allow_html=True)
        st.markdown("**Risk Trajectory**")
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(t_rng, base_p, color="#ef4444", lw=2.2, label="Baseline")
        ax.plot(t_rng, opt_p,  color="#10b981", lw=2, linestyle="--",
                label="Improved engagement")
        ax.axhline(CHURN_THRESHOLD, color="#0f172a", linestyle=":", lw=1.3,
                   label=f"Threshold {CHURN_THRESHOLD:.0%}")
        ax.fill_between(t_rng, CHURN_THRESHOLD, 1, alpha=0.05, color="#ef4444")
        ax.fill_between(t_rng, 0, CHURN_THRESHOLD, alpha=0.05, color="#10b981")
        if raw_tenure is not None:
            ax.axvline(float(raw_tenure), color="#0ea5e9", linestyle="-.", lw=1.4,
                       label=f"Current ({int(raw_tenure)} yr)")
        ax.set_xlabel("Tenure (years)"); ax.set_ylabel("Churn Probability")
        ax.set_title("Projected Churn Risk", fontsize=10, fontweight="bold")
        ax.set_ylim(0, 1.05); ax.set_xlim(0, max_t)
        ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
        ax.legend(fontsize=7); ax.grid(alpha=0.18)
        ax.spines[["top","right"]].set_visible(False)
        st.pyplot(fig); plt.close()
        st.markdown("</div>", unsafe_allow_html=True)

    with c_table:
        st.markdown("<div class='panel'>", unsafe_allow_html=True)
        st.markdown("**Year-by-Year Summary**")
        table_df = pd.DataFrame({
            "Yr":      yrs.astype(int),
            "Baseline": [f"{p:.0%}" for p in b_yr],
            "Improved": [f"{p:.0%}" for p in o_yr],
            "Baseline Verdict": ["Churn" if p >= CHURN_THRESHOLD else "Stay" for p in b_yr],
            "Improved Verdict": ["Churn" if p >= CHURN_THRESHOLD else "Stay" for p in o_yr],
        })
        st.dataframe(table_df, use_container_width=True, hide_index=True, height=320)
        st.markdown("</div>", unsafe_allow_html=True)

    # ── Row 2 : Insights ─────────────────────────────────────────────────────
    b_flip = next((int(y) for y, p in zip(yrs, b_yr) if p < CHURN_THRESHOLD), None)
    o_flip = next((int(y) for y, p in zip(yrs, o_yr) if p < CHURN_THRESHOLD), None)

    i1, i2 = st.columns(2)
    with i1:
        st.markdown("<div class='panel'>", unsafe_allow_html=True)
        st.markdown("**Baseline Outlook**")
        if b_flip is not None:
            st.markdown(f"<div class='callout callout-success'>Risk falls below threshold "
                        f"at <strong>Year {b_flip}</strong>.</div>", unsafe_allow_html=True)
        else:
            st.markdown("<div class='callout callout-danger'>Risk remains above threshold "
                        "throughout the simulation period.</div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with i2:
        st.markdown("<div class='panel'>", unsafe_allow_html=True)
        st.markdown("**With Improved Engagement**")
        if o_flip is not None:
            tag = (f" — {b_flip - o_flip} yr earlier"
                   if b_flip and o_flip < b_flip else "")
            st.markdown(f"<div class='callout callout-success'>Risk drops below threshold "
                        f"at <strong>Year {o_flip}</strong>{tag}.</div>",
                        unsafe_allow_html=True)
        else:
            st.markdown("<div class='callout callout-warning'>Even with improved engagement, "
                        "risk remains elevated throughout the period.</div>",
                        unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  TAB 3 — PEER BENCHMARKING
# ══════════════════════════════════════════════════════════════════════════════

def _render_peers(results, X_matrix, raw_data, feature_names):

    churn_df   = results[results["Prediction"] == "Churn"].copy()
    stay_count = int((results["Prediction"] == "Stay").sum())

    if churn_df.empty:
        st.markdown("<div class='callout'>No churn-predicted customers.</div>",
                    unsafe_allow_html=True); return
    if stay_count == 0:
        st.markdown("<div class='callout callout-warning'>No retained customers available "
                    "to use as peers.</div>", unsafe_allow_html=True); return

    id_col = "CustomerId" if "CustomerId" in results.columns else results.columns[0]
    c1, c2 = st.columns([3, 1])
    with c1:
        sel_id = st.selectbox("At-risk customer",
                              churn_df[id_col].astype(str).tolist(), key="pb_id")
    with c2:
        n = st.slider("Peers", 1, min(6, stay_count), PEER_DEFAULT_N, key="pb_n")

    cust_idx               = results[results[id_col].astype(str) == sel_id].index[0]
    peer_indices, distances = find_peers(cust_idx, X_matrix, results, n=n)

    numeric_cols = [c for c in raw_data.columns
                    if raw_data[c].dtype in [np.float64, np.int64, float, int]
                    and c not in ["Hybrid_Probability","HasCrCard",
                                  "IsActiveMember","NumOfProducts"]][:7]

    # ── Row 1 : Profile table | Similarity scores ────────────────────────────
    c_prof, c_sim = st.columns([3, 2])

    with c_prof:
        st.markdown("<div class='panel'>", unsafe_allow_html=True)
        st.markdown("**Feature Profile — Target vs Peers**")
        comp_df = build_comparison_df(cust_idx, peer_indices, results, raw_data)
        st.dataframe(comp_df.T, use_container_width=True, height=300)
        st.markdown("</div>", unsafe_allow_html=True)

    with c_sim:
        st.markdown("<div class='panel'>", unsafe_allow_html=True)
        st.markdown("**Similarity Scores**")
        sim_df = pd.DataFrame({
            "Peer":      [f"Peer #{i+1}" for i in range(len(peer_indices))],
            "Distance":  np.round(distances, 4),
            "Similarity": [f"{max(0, 1 - d/distances.max()):.0%}"
                           if distances.max() > 0 else "100%"
                           for d in distances],
        })
        st.dataframe(sim_df, use_container_width=True, hide_index=True)

        # Mini bar chart for similarity
        if len(sim_df) > 0:
            fig, ax = plt.subplots(figsize=(4, 2.5))
            sim_vals = [max(0, 1 - d/distances.max()) if distances.max() > 0 else 1
                        for d in distances]
            ax.barh(sim_df["Peer"].tolist(), sim_vals,
                    color="#10b981", height=0.28, alpha=0.85)
            ax.set_xlim(0, 1); ax.set_xlabel("Similarity")
            ax.set_title("Peer Similarity", fontsize=9, fontweight="bold")
            ax.spines[["top","right"]].set_visible(False)
            ax.grid(axis="x", alpha=0.2)
            st.pyplot(fig); plt.close()
        st.markdown("</div>", unsafe_allow_html=True)

    # ── Row 2 : Feature comparison chart | Key differences ───────────────────
    if len(numeric_cols) >= 2:
        c_chart, c_diff = st.columns(2)

        with c_chart:
            st.markdown("<div class='panel'>", unsafe_allow_html=True)
            st.markdown("**Normalised Feature Comparison**")
            all_idx    = [cust_idx] + peer_indices
            subset     = raw_data.iloc[all_idx][numeric_cols]
            cmin, cmax = subset.min(), subset.max()
            labels     = ["Target"] + [f"Peer #{i+1}" for i in range(len(peer_indices))]
            colors     = ["#ef4444","#10b981","#3b82f6","#f59e0b","#8b5cf6","#ec4899","#06b6d4"]
            n_feat     = len(numeric_cols)
            n_lbl      = len(labels)
            width      = 0.7 / n_lbl
            fig, ax    = plt.subplots(figsize=(6, max(3.5, n_feat * 0.42)))
            for li, label in enumerate(labels):
                vals = _normalise(raw_data.iloc[all_idx[li]][numeric_cols],
                                  cmin, cmax).values
                ax.barh(np.arange(n_feat) + li * width, vals,
                        height=width, label=label, color=colors[li % len(colors)], alpha=0.85)
            ax.set_yticks(np.arange(n_feat) + width * (n_lbl - 1) / 2)
            ax.set_yticklabels(numeric_cols, fontsize=8)
            ax.set_xlabel("Normalised (0–1)")
            ax.set_title("Feature Comparison", fontsize=10, fontweight="bold")
            ax.legend(fontsize=7, loc="lower right")
            ax.spines[["top","right"]].set_visible(False)
            ax.grid(axis="x", alpha=0.2)
            plt.tight_layout()
            st.pyplot(fig); plt.close()
            st.markdown("</div>", unsafe_allow_html=True)

        with c_diff:
            st.markdown("<div class='panel'>", unsafe_allow_html=True)
            st.markdown("**Key Differences vs Average Peer**")
            t_vals = raw_data.iloc[cust_idx][numeric_cols]
            p_avg  = raw_data.iloc[peer_indices][numeric_cols].mean()
            diff_df = pd.DataFrame({
                "Feature":   numeric_cols,
                "Target":    t_vals.round(2).values,
                "Avg Peer":  p_avg.round(2).values,
                "Δ":         (t_vals - p_avg).round(2).values,
                "Direction": ["↑ Higher" if d > 0 else "↓ Lower"
                              for d in (t_vals - p_avg)],
            }).sort_values("Δ", key=abs, ascending=False)
            st.dataframe(diff_df, use_container_width=True, hide_index=True, height=280)

            top = diff_df.iloc[0]
            dir_word = top["Direction"].split()[-1].lower()
            st.markdown(
                f"<div class='callout'><strong>Largest gap:</strong> "
                f"{top['Feature']} is {dir_word} for this customer "
                f"({top['Target']} vs peer avg {top['Avg Peer']}). "
                f"Closing this gap is the highest-leverage retention action.</div>",
                unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)
