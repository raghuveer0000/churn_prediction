import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

from config import CHURN_THRESHOLD
from utils.counterfactual import find_counterfactuals, feature_sensitivity, _hybrid_prob


def render_whatif(results, X_matrix, raw_data, preprocessor,
                  xgb_model, bilstm_model, selected_features, feature_names):
    st.markdown("<div class='page-title'>What-If Simulator</div>", unsafe_allow_html=True)

    churn_df = results[results["Prediction"] == "Churn"].copy()
    if churn_df.empty:
        st.markdown("<div class='callout'>No customers are currently predicted to churn. "
                    "Try adjusting the threshold or use the Single Customer Prediction tab.</div>",
                    unsafe_allow_html=True)
        return

    id_col = "CustomerId" if "CustomerId" in results.columns else results.columns[0]
    sel_id = st.selectbox("Select customer", churn_df[id_col].astype(str).tolist(), key="wi_id")
    cust_idx = churn_df[churn_df[id_col].astype(str) == sel_id].index[0]
    x_orig   = X_matrix[cust_idx].copy()
    p_orig   = _hybrid_prob(x_orig, xgb_model, bilstm_model, selected_features)

    col_min = X_matrix.min(axis=0)
    col_max = X_matrix.max(axis=0)

    # ── Sliders | Live result ─────────────────────────────────────────────────
    col_left, col_right = st.columns([2, 1])

    with col_left:
        st.markdown("<div class='panel'>", unsafe_allow_html=True)
        st.markdown("**Adjust Feature Values**")
        if "shap_values" in st.session_state:
            mean_shap    = np.abs(st.session_state.shap_values).mean(axis=0)
            top_feat_idx = np.argsort(mean_shap)[-10:][::-1]
        else:
            top_feat_idx = np.arange(min(10, len(feature_names)))

        x_mod = x_orig.copy()
        for fidx in top_feat_idx:
            fname  = feature_names[fidx]
            fmin   = float(col_min[fidx])
            fmax   = float(col_max[fidx])
            fval   = float(x_orig[fidx])
            label  = fname.split("__")[-1].replace("_"," ").title()
            unique = np.unique(X_matrix[:, fidx])
            if len(unique) <= 5:
                opts    = sorted(unique.tolist())
                def_idx = opts.index(min(opts, key=lambda v: abs(v-fval)))
                new_val = st.selectbox(f"{label}  (current: {fval:.2f})",
                                       options=opts, index=def_idx, key=f"wi_sel_{fidx}")
            else:
                step    = round((fmax-fmin)/100, 6) or 0.001
                new_val = st.slider(f"{label}  (current: {fval:.2f})",
                                    min_value=round(fmin,4), max_value=round(fmax,4),
                                    value=round(fval,4), step=step, key=f"wi_sl_{fidx}")
            x_mod[fidx] = new_val
        st.markdown("</div>", unsafe_allow_html=True)

    with col_right:
        st.markdown("<div class='panel'>", unsafe_allow_html=True)
        p_new   = _hybrid_prob(x_mod, xgb_model, bilstm_model, selected_features)
        delta   = p_new - p_orig
        st.metric("Baseline Score",  f"{p_orig:.1%}")
        st.metric("Adjusted Score",  f"{p_new:.1%}",
                  delta=f"{delta:+.1%}", delta_color="inverse")
        cls = "callout-danger" if p_new >= CHURN_THRESHOLD else "callout-success"
        verdict = "CHURN" if p_new >= CHURN_THRESHOLD else "STAY"
        st.markdown(f"<div class='callout {cls}'><strong>{verdict}</strong></div>",
                    unsafe_allow_html=True)
        if p_new < CHURN_THRESHOLD and p_orig >= CHURN_THRESHOLD:
            st.balloons()
        # Gauge
        fig, ax = plt.subplots(figsize=(4, 2.5))
        color = "#ef4444" if p_new >= CHURN_THRESHOLD else "#10b981"
        ax.barh(["Adjusted"], [p_new],   color=color,    alpha=0.85, height=0.35)
        ax.barh(["Baseline"], [p_orig],  color="#94a3b8", alpha=0.7,  height=0.35)
        ax.axvline(CHURN_THRESHOLD, color="#0f172a", linestyle="--", lw=1.4,
                   label=f"Threshold {CHURN_THRESHOLD:.0%}")
        ax.set_xlim(0,1); ax.legend(fontsize=7)
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="x", alpha=0.25)
        st.pyplot(fig); plt.close()
        st.markdown("</div>", unsafe_allow_html=True)

    # ── Sensitivity analysis ──────────────────────────────────────────────────
    st.markdown("<div class='panel'>", unsafe_allow_html=True)
    st.markdown("**Sensitivity Analysis** — effect of a single feature across its observed range")
    if "shap_values" in st.session_state:
        top_feat_idx = np.argsort(np.abs(st.session_state.shap_values).mean(0))[-10:][::-1]
    else:
        top_feat_idx = np.arange(min(10, len(feature_names)))
    sens_name = st.selectbox("Feature", [feature_names[i] for i in top_feat_idx], key="wi_sens")
    fidx      = list(feature_names).index(sens_name)
    sweep     = np.linspace(col_min[fidx], col_max[fidx], 60)
    _, probs  = feature_sensitivity(x_orig, fidx, sweep, xgb_model, bilstm_model, selected_features)

    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.plot(sweep, probs, color="#0ea5e9", lw=2)
    ax.axhline(CHURN_THRESHOLD, color="#ef4444", linestyle="--", lw=1.5,
               label=f"Threshold {CHURN_THRESHOLD:.0%}")
    ax.axvline(float(x_orig[fidx]), color="#64748b", linestyle=":", lw=1.5,
               label=f"Current  {float(x_orig[fidx]):.2f}")
    ax.fill_between(sweep, probs, CHURN_THRESHOLD, where=(probs >= CHURN_THRESHOLD),
                    alpha=0.1, color="#ef4444")
    ax.fill_between(sweep, probs, CHURN_THRESHOLD, where=(probs < CHURN_THRESHOLD),
                    alpha=0.1, color="#10b981")
    ax.set_xlabel(sens_name.split("__")[-1].replace("_"," ").title())
    ax.set_ylabel("Churn Probability")
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    ax.set_title("Churn Probability vs Feature Value", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8); ax.grid(alpha=0.25)
    ax.spines[["top","right"]].set_visible(False)
    st.pyplot(fig); plt.close()
    st.markdown("</div>", unsafe_allow_html=True)

    # ── Counterfactual suggestions ────────────────────────────────────────────
    st.markdown("<div class='panel'>", unsafe_allow_html=True)
    st.markdown("**Counterfactual Analysis** — minimum changes to reverse the prediction")
    if st.button("Find Minimum Intervention", key="wi_cf"):
        with st.spinner("Searching…"):
            suggestions = find_counterfactuals(
                x_orig, raw_data, preprocessor,
                xgb_model, bilstm_model, selected_features, feature_names)
        if not suggestions:
            st.markdown("<div class='callout callout-warning'>No single-feature change found "
                        "that meaningfully reduces the risk score.</div>", unsafe_allow_html=True)
        else:
            for i, s in enumerate(suggestions, 1):
                label = s["feature_name"].split("__")[-1].replace("_"," ").title()
                flip  = " — ✓ Reverses prediction to STAY" if s["flips"] else ""
                cls   = "callout-success" if s["flips"] else "callout"
                st.markdown(
                    f"<div class='callout {cls}'>"
                    f"<strong>#{i} — {label}</strong>{flip}<br>"
                    f"Change <code>{s['original_value']}</code> → <code>{s['new_value']}</code> "
                    f"| New score: <strong>{s['new_prob']:.1%}</strong> "
                    f"| Reduction: <strong>↓ {s['prob_drop']:.1%}</strong></div>",
                    unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)
