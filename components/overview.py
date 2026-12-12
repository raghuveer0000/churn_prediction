import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns


def render_overview(raw_data, res):
    st.markdown("<div class='page-title'>Dataset Overview</div>", unsafe_allow_html=True)

    # ── KPI strip ─────────────────────────────────────────────────────────────
    total_attributes = len(raw_data.columns)
    numerical_attrs  = len(raw_data.select_dtypes(include=[np.number]).columns)
    nominal_attrs    = len(raw_data.select_dtypes(include=["object","category"]).columns)
    total_customers  = len(res)

    c1, c2, c3, c4 = st.columns(4)
    with c1: st.metric("Total Records",        f"{total_customers:,}")
    with c2: st.metric("Total Attributes",     total_attributes)
    with c3: st.metric("Numerical Features",   numerical_attrs)
    with c4: st.metric("Categorical Features", nominal_attrs)

    # ── Dataset preview ───────────────────────────────────────────────────────
    st.markdown("<div class='panel'>", unsafe_allow_html=True)
    st.markdown("**Dataset Preview** — first 10 records")
    st.dataframe(res.head(10), use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

    # ── Row 1 : Feature distribution | Missing values ─────────────────────────
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("<div class='panel'>", unsafe_allow_html=True)
        st.markdown("**Feature Distribution**")
        num_cols = [c for c in res.select_dtypes(include=[np.number]).columns
                    if c != "Hybrid_Probability"]
        feat = st.selectbox("Select feature", options=num_cols, key="ov_feat")
        fig, ax = plt.subplots(figsize=(7, 4))
        # Thin bars: use narrow bar width via binwidth
        data = res[feat].dropna()
        n_bins = min(40, max(10, int(len(data)**0.5)))
        counts, edges = np.histogram(data, bins=n_bins)
        bin_w = (edges[1] - edges[0]) * 0.45          # 45% of bin = thin bars
        centers = (edges[:-1] + edges[1:]) / 2
        ax.bar(centers, counts, width=bin_w, color="#0ea5e9", alpha=0.85)
        # Smooth KDE overlay
        from scipy.stats import gaussian_kde
        kde = gaussian_kde(data)
        xs  = np.linspace(data.min(), data.max(), 200)
        ax.plot(xs, kde(xs) * len(data) * (edges[1]-edges[0]),
                color="#0284c7", lw=1.8, linestyle="--")
        ax.set_xlabel(feat); ax.set_ylabel("Count")
        ax.set_title(f"{feat} — Distribution", fontsize=11, fontweight="bold")
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
        st.pyplot(fig); plt.close()
        st.markdown("</div>", unsafe_allow_html=True)

    with col2:
        st.markdown("<div class='panel'>", unsafe_allow_html=True)
        st.markdown("**Data Quality — Missing Values**")
        missing = res.isnull()
        if missing.any().any():
            fig, ax = plt.subplots(figsize=(7, 4))
            sns.heatmap(missing.transpose(), cbar=True,
                        cmap=sns.color_palette(["#dcfce7","#ef4444"]),
                        ax=ax, yticklabels=True, xticklabels=False)
            ax.set_xlabel("Records"); ax.set_ylabel("Features")
            ax.set_title("Missing Value Map", fontsize=11, fontweight="bold")
            st.pyplot(fig); plt.close()
        else:
            st.markdown("""
            <div class='callout callout-success' style='margin-top:3rem'>
            ✓ No missing values detected across all features and records.
            </div>""", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    # ── Row 2 : Correlation | Data types ──────────────────────────────────────
    col3, col4 = st.columns(2)

    with col3:
        st.markdown("<div class='panel'>", unsafe_allow_html=True)
        st.markdown("**Feature Correlation Matrix**")
        numeric_data = res.select_dtypes(include=[np.number])
        if len(numeric_data.columns) > 1:
            corr = numeric_data.corr()
            fig, ax = plt.subplots(figsize=(7, 5))
            mask = np.triu(np.ones_like(corr, dtype=bool))
            sns.heatmap(corr, mask=mask, cmap="RdYlBu_r", center=0, square=True,
                        annot=True, fmt=".2f", ax=ax, annot_kws={"size": 7},
                        linewidths=0.4, linecolor="#e2e8f0")
            ax.set_title("Pairwise Correlations", fontsize=10, fontweight="bold")
            st.pyplot(fig); plt.close()
        else:
            st.info("Insufficient numerical features for correlation analysis.")
        st.markdown("</div>", unsafe_allow_html=True)

    with col4:
        st.markdown("<div class='panel'>", unsafe_allow_html=True)
        st.markdown("**Data Type Composition**")
        dtype_counts = raw_data.dtypes.value_counts()
        fig, ax = plt.subplots(figsize=(7, 5))
        colors = ["#0ea5e9","#10b981","#f59e0b","#8b5cf6","#ef4444"]
        wedges, _, autotexts = ax.pie(
            dtype_counts.values,
            labels=[str(d) for d in dtype_counts.index],
            autopct="%1.0f%%",
            colors=colors[:len(dtype_counts)],
            startangle=90, pctdistance=0.78,
            wedgeprops={"linewidth": 1, "edgecolor": "white"})
        for at in autotexts:
            at.set_color("white"); at.set_fontweight("bold"); at.set_fontsize(9)
        ax.set_title("Column Types", fontsize=11, fontweight="bold")
        st.pyplot(fig); plt.close()
        st.markdown("</div>", unsafe_allow_html=True)

    # ── Record inspector ──────────────────────────────────────────────────────
    st.markdown("<div class='panel'>", unsafe_allow_html=True)
    st.markdown("**Record Inspector**")
    idx    = st.slider("Record index", 0, len(res)-1, 0, key="ov_slider")
    record = res.iloc[idx].to_dict()
    keys   = list(record.keys())
    mid    = len(keys) // 2
    col_a, col_b = st.columns(2)
    with col_a:
        for k in keys[:mid]:
            st.write(f"**{k}:** {record[k]}")
    with col_b:
        for k in keys[mid:]:
            st.write(f"**{k}:** {record[k]}")
    st.markdown("</div>", unsafe_allow_html=True)
