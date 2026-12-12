import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, auc, confusion_matrix, accuracy_score, classification_report

from config import CHURN_THRESHOLD


def render_predictions(raw_data, res, p_xgb, p_lstm, p_hybrid):
    st.markdown("<div class='page-title'>Predictions & Model Performance</div>", unsafe_allow_html=True)

    # ── Prediction results table ──────────────────────────────────────────────
    st.markdown("<div class='panel'>", unsafe_allow_html=True)
    st.markdown(f"**Prediction Results** — Classification threshold: `{CHURN_THRESHOLD:.0%}`")
    report_csv = res.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Report (CSV)",
        data=report_csv,
        file_name="ChurnX_Predictions.csv",
        mime="text/csv",
    )
    st.dataframe(res, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

    # ── Model evaluation (only with ground truth) ─────────────────────────────
    actual_col = "Exited" if "Exited" in raw_data.columns else (
                 "Churn"  if "Churn"  in raw_data.columns else None)

    if actual_col:
        y_true = raw_data[actual_col].values
        y_pred = (p_hybrid >= CHURN_THRESHOLD).astype(int)

        st.markdown("**Model Evaluation**")
        col1, col2, col3 = st.columns(3)
        with col1: _plot_roc(y_true, p_hybrid)
        with col2: _plot_confusion_matrix(y_true, y_pred)
        with col3: _plot_accuracy_bars(y_true, p_xgb, p_lstm, p_hybrid)

        st.markdown("<div class='panel'>", unsafe_allow_html=True)
        st.markdown("**Classification Report**")
        report    = classification_report(y_true, y_pred, target_names=["Stay","Churn"], output_dict=True)
        report_df = pd.DataFrame(report).transpose()
        st.dataframe(report_df.style.background_gradient(cmap="Blues"), use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class='callout'>
        No ground-truth labels found in the dataset. Model evaluation metrics are unavailable.
        Predictions are generated using the configured classification threshold.
        </div>""", unsafe_allow_html=True)


def _plot_roc(y_true, y_proba):
    st.markdown("<div class='panel'>", unsafe_allow_html=True)
    st.markdown("**ROC Curve**")
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    roc_auc     = auc(fpr, tpr)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(fpr, tpr, color="#0ea5e9", lw=2, label=f"Hybrid  AUC = {roc_auc:.3f}")
    ax.plot([0,1],[0,1], color="#cbd5e1", lw=1.2, linestyle="--", label="Random baseline")
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.set_title("Receiver Operating Characteristic", fontsize=10, fontweight="bold")
    ax.legend(fontsize=8, loc="lower right")
    ax.spines[["top","right"]].set_visible(False)
    ax.grid(alpha=0.25)
    st.pyplot(fig); plt.close()
    st.markdown("</div>", unsafe_allow_html=True)


def _plot_confusion_matrix(y_true, y_pred):
    st.markdown("<div class='panel'>", unsafe_allow_html=True)
    st.markdown("**Confusion Matrix**")
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=["Stay","Churn"], yticklabels=["Stay","Churn"],
                linewidths=0.5, linecolor="#e2e8f0")
    ax.set_ylabel("Actual"); ax.set_xlabel("Predicted")
    ax.set_title(f"Threshold = {CHURN_THRESHOLD:.0%}", fontsize=10, fontweight="bold")
    st.pyplot(fig); plt.close()
    st.markdown("</div>", unsafe_allow_html=True)


def _plot_accuracy_bars(y_true, p_xgb, p_lstm, p_hybrid):
    st.markdown("<div class='panel'>", unsafe_allow_html=True)
    st.markdown("**Accuracy by Model**")
    models     = ["XGBoost", "BiLSTM", "Hybrid"]
    accuracies = [accuracy_score(y_true, (p >= CHURN_THRESHOLD).astype(int))
                  for p in [p_xgb, p_lstm, p_hybrid]]
    colors = ["#60a5fa", "#f472b6", "#0ea5e9"]
    fig, ax = plt.subplots(figsize=(5, 5))
    bars = ax.barh(models, accuracies, color=colors, height=0.45)
    ax.set_xlabel("Accuracy"); ax.set_xlim([0, 1])
    ax.set_title("Model Comparison", fontsize=10, fontweight="bold")
    for i, (_, acc) in enumerate(zip(bars, accuracies)):
        ax.text(acc + 0.01, i, f"{acc:.3f}", va="center", fontsize=9)
    ax.spines[["top","right"]].set_visible(False)
    ax.grid(axis="x", alpha=0.25)
    st.pyplot(fig); plt.close()
    st.markdown("</div>", unsafe_allow_html=True)
