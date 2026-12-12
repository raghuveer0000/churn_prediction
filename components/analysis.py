import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

from config import CHURN_THRESHOLD, AVG_CUSTOMER_VALUE


def render_analysis(res, shap_values, feature_names):
    st.markdown("<div class='page-title'>Churn Analysis</div>", unsafe_allow_html=True)

    # ── KPI strip ─────────────────────────────────────────────────────────────
    total    = len(res)
    churned  = len(res[res["Prediction"] == "Churn"])
    high_risk = len(res[res["Risk_Tier"] == "High"])
    avg_prob = res["Hybrid_Probability"].mean() * 100
    rev_risk = churned * AVG_CUSTOMER_VALUE

    c1, c2, c3, c4 = st.columns(4)
    with c1: st.metric("Predicted Churn Rate",    f"{churned/total*100:.1f}%",
                        delta=f"{churned} customers", delta_color="inverse")
    with c2: st.metric("High-Risk Customers",     f"{high_risk:,}",
                        delta=f"{high_risk/total*100:.1f}% of portfolio", delta_color="inverse")
    with c3: st.metric("Avg Churn Probability",   f"{avg_prob:.1f}%")
    with c4: st.metric("Estimated Revenue at Risk", f"${rev_risk:,}")

    # ── Top 15 at-risk table ───────────────────────────────────────────────────
    st.markdown("<div class='panel'>", unsafe_allow_html=True)
    st.markdown("**High-Risk Customers — Top 15 by Churn Probability**")
    id_col = "CustomerId" if "CustomerId" in res.columns else res.columns[0]
    top15  = res.sort_values("Hybrid_Probability", ascending=False).head(15)
    cols   = [id_col, "Hybrid_Probability", "Risk_Tier", "RGCRA_Reasoning"]
    st.dataframe(
        top15[cols].style.background_gradient(subset=["Hybrid_Probability"], cmap="Reds"),
        use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

    # ── Row 1 : Prediction distribution | Probability histogram ───────────────
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("<div class='panel'>", unsafe_allow_html=True)
        st.markdown("**Prediction Distribution**")
        counts = res["Prediction"].value_counts()
        fig, ax = plt.subplots(figsize=(7, 4))
        colors  = ["#10b981" if l == "Stay" else "#ef4444" for l in counts.index]
        bars    = ax.barh(counts.index, counts.values,
                          color=colors, height=0.28)     # thin bars
        for i, (_, v) in enumerate(zip(bars, counts.values)):
            ax.text(v + max(counts.values) * 0.02, i,
                    f"{v:,}  ({v/total*100:.1f}%)",
                    va="center", fontsize=9, fontweight="600")
        ax.set_xlabel("Customers")
        ax.set_title("Stay vs Churn", fontsize=11, fontweight="bold")
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="x", alpha=0.2)
        st.pyplot(fig); plt.close()
        st.markdown("</div>", unsafe_allow_html=True)

    with col2:
        st.markdown("<div class='panel'>", unsafe_allow_html=True)
        st.markdown("**Churn Score Distribution**")
        fig, ax = plt.subplots(figsize=(7, 4))
        # Thin bars using manual histogram
        data   = res["Hybrid_Probability"].dropna()
        n_bins = 30
        counts_h, edges = np.histogram(data, bins=n_bins)
        bin_w  = (edges[1] - edges[0]) * 0.5
        centers = (edges[:-1] + edges[1:]) / 2
        bar_colors = ["#ef4444" if c >= CHURN_THRESHOLD else "#0ea5e9" for c in centers]
        ax.bar(centers, counts_h, width=bin_w, color=bar_colors, alpha=0.8)
        ax.axvline(CHURN_THRESHOLD, color="#0f172a", linestyle="--", lw=1.6,
                   label=f"Threshold  {CHURN_THRESHOLD:.0%}")
        ax.set_xlabel("Churn Score"); ax.set_ylabel("Count")
        ax.set_title("Score Distribution", fontsize=11, fontweight="bold")
        ax.legend(fontsize=8)
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
        st.pyplot(fig); plt.close()
        st.markdown("</div>", unsafe_allow_html=True)

    # ── Row 2 : Feature importance | Action priorities ─────────────────────────
    col3, col4 = st.columns(2)

    with col3:
        st.markdown("<div class='panel'>", unsafe_allow_html=True)
        st.markdown("**Key Churn Drivers — Mean SHAP Importance**")
        if shap_values is not None:
            mean_shap = np.abs(shap_values).mean(axis=0)
            top_idx   = np.argsort(mean_shap)[-10:][::-1]
            fig, ax   = plt.subplots(figsize=(7, 4.5))
            bars      = ax.barh(range(10), mean_shap[top_idx],
                                color="#0ea5e9", height=0.42)
            ax.set_yticks(range(10))
            ax.set_yticklabels(feature_names[top_idx], fontsize=8)
            ax.set_xlabel("Mean |SHAP Value|")
            ax.set_title("Top 10 Predictive Features", fontsize=11, fontweight="bold")
            ax.spines[["top","right"]].set_visible(False)
            ax.grid(axis="x", alpha=0.2)
            for i, (_, v) in enumerate(zip(bars, mean_shap[top_idx])):
                ax.text(v + mean_shap[top_idx].max()*0.01, i,
                        f"{v:.3f}", va="center", fontsize=7)
            plt.tight_layout()
            st.pyplot(fig); plt.close()
        else:
            st.info("SHAP values not available.")
        st.markdown("</div>", unsafe_allow_html=True)

    with col4:
        st.markdown("<div class='panel'>", unsafe_allow_html=True)
        st.markdown("**Retention Priorities**")
        st.markdown(f"""
        <div class='callout callout-danger' style='margin-bottom:0.8rem'>
        <strong>Immediate Actions</strong><br>
        {churned} customers require urgent outreach (score ≥ {CHURN_THRESHOLD:.0%}).
        Assign relationship managers to the top 15 accounts and deploy personalised
        retention incentives without delay.
        </div>
        <div class='callout callout-warning'>
        <strong>Near-Term Strategy</strong><br>
        Re-engage low-activity segments with targeted campaigns.
        Review product usage patterns for medium-risk customers.
        Strengthen onboarding for newly acquired accounts.
        </div>""", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)
