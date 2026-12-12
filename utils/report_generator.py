"""
Report Generator
================
Produces a self-contained HTML intervention report for one or many customers.
Charts are embedded as base64 PNGs so the file is fully portable.
"""

import base64
import io
from datetime import datetime

import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import shap as _shap

from config import CHURN_THRESHOLD, REPORT_BRAND_COLOR


# ── Chart → base64 helper ─────────────────────────────────────────────────────

def _fig_to_b64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=110)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode()


# ── Individual chart builders ─────────────────────────────────────────────────

def _shap_chart_b64(shap_row: np.ndarray, feature_names: np.ndarray) -> str:
    fig, ax = plt.subplots(figsize=(7, 4))
    _shap.bar_plot(shap_row, feature_names=feature_names, max_display=8, show=False)
    b64 = _fig_to_b64(fig)
    plt.close(fig)
    return b64


def _gauge_chart_b64(prob: float) -> str:
    fig, ax = plt.subplots(figsize=(4, 3))
    color = "#ef4444" if prob >= CHURN_THRESHOLD else "#10b981"
    ax.barh(["Churn Risk"], [prob], color=color, alpha=0.8)
    ax.axvline(CHURN_THRESHOLD, color="black", linestyle="--", linewidth=1.5,
               label=f"Threshold ({CHURN_THRESHOLD:.0%})")
    ax.set_xlim(0, 1)
    ax.set_xlabel("Probability")
    ax.legend(fontsize=8)
    ax.set_title(f"Risk Score: {prob:.1%}", fontsize=11)
    ax.grid(axis="x", alpha=0.3)
    b64 = _fig_to_b64(fig)
    plt.close(fig)
    return b64


# ── HTML template ─────────────────────────────────────────────────────────────

def _customer_html_block(
    customer_data: dict,
    prob: float,
    shap_row: np.ndarray,
    feature_names: np.ndarray,
    reasoning: str,
    recommendations: list[str],
    rank: int | None = None,
) -> str:
    label = f"Customer #{rank}" if rank else "Customer"
    prediction = "🔴 CHURN" if prob >= CHURN_THRESHOLD else "🟢 STAY"
    gauge_b64 = _gauge_chart_b64(prob)
    shap_b64  = _shap_chart_b64(shap_row, feature_names)

    profile_rows = "".join(
        f"<tr><td><b>{k}</b></td><td>{v}</td></tr>"
        for k, v in customer_data.items()
    )

    rec_items = "".join(f"<li>{r}</li>" for r in recommendations)

    return f"""
    <div class="customer-block">
      <h2>{label} &nbsp; <span class="badge">{prediction}</span>
          &nbsp; <span class="prob">Hybrid Probability: {prob:.1%}</span></h2>

      <div class="two-col">
        <div>
          <h3>📋 Customer Profile</h3>
          <table class="profile-table"><tbody>{profile_rows}</tbody></table>
        </div>
        <div>
          <h3>🎯 Risk Gauge</h3>
          <img src="data:image/png;base64,{gauge_b64}" style="width:100%;max-width:340px"/>
        </div>
      </div>

      <h3>🔍 RGCRA Reasoning</h3>
      <p class="reasoning">{reasoning}</p>

      <h3>📊 Top SHAP Feature Contributions</h3>
      <img src="data:image/png;base64,{shap_b64}" style="width:100%;max-width:620px"/>

      <h3>💡 Recommended Actions</h3>
      <ul class="rec-list">{rec_items}</ul>
      <hr/>
    </div>
    """


def build_report_html(
    customer_rows: list[dict],          # list of dicts with raw feature values
    probs: list[float],
    shap_rows: list[np.ndarray],
    feature_names: np.ndarray,
    reasonings: list[str],
    recommendations_list: list[list[str]],
    title: str = "ChurnX AI — Intervention Report",
) -> str:
    """
    Assemble and return a full HTML string for the intervention report.
    """
    generated = datetime.now().strftime("%Y-%m-%d %H:%M")
    body_blocks = "".join(
        _customer_html_block(
            customer_rows[i], probs[i], shap_rows[i],
            feature_names, reasonings[i], recommendations_list[i],
            rank=i + 1,
        )
        for i in range(len(customer_rows))
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8"/>
  <title>{title}</title>
  <style>
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{ font-family: 'Segoe UI', Arial, sans-serif; background: #f8fafc;
             color: #0f172a; padding: 2rem; }}
    header {{ background: {REPORT_BRAND_COLOR}; color: white; padding: 1.5rem 2rem;
              border-radius: 10px; margin-bottom: 2rem; }}
    header h1 {{ font-size: 1.8rem; }}
    header p  {{ font-size: 0.9rem; opacity: 0.85; margin-top: 0.3rem; }}
    .customer-block {{ background: white; border: 1px solid #e2e8f0; border-radius: 10px;
                       padding: 1.5rem; margin-bottom: 2rem;
                       box-shadow: 0 2px 6px rgba(0,0,0,0.06); }}
    h2 {{ font-size: 1.3rem; margin-bottom: 1rem; border-bottom: 2px solid #e2e8f0;
          padding-bottom: 0.5rem; }}
    h3 {{ font-size: 1rem; margin: 1rem 0 0.5rem; color: {REPORT_BRAND_COLOR}; }}
    .badge {{ background: #fee2e2; color: #991b1b; padding: 2px 10px;
              border-radius: 20px; font-size: 0.85rem; font-weight: 600; }}
    .prob  {{ font-size: 0.9rem; color: #64748b; }}
    .two-col {{ display: grid; grid-template-columns: 1fr 1fr; gap: 1.5rem; margin: 1rem 0; }}
    .profile-table {{ width: 100%; border-collapse: collapse; font-size: 0.85rem; }}
    .profile-table tr:nth-child(even) {{ background: #f8fafc; }}
    .profile-table td {{ padding: 4px 8px; border: 1px solid #e2e8f0; }}
    .reasoning {{ background: #f0f9ff; border-left: 4px solid {REPORT_BRAND_COLOR};
                  padding: 0.75rem 1rem; border-radius: 4px; font-size: 0.9rem;
                  margin: 0.5rem 0; }}
    .rec-list {{ padding-left: 1.2rem; font-size: 0.9rem; }}
    .rec-list li {{ margin: 0.3rem 0; }}
    hr {{ border: none; border-top: 1px solid #e2e8f0; margin: 1rem 0; }}
    footer {{ text-align: center; color: #94a3b8; font-size: 0.8rem; margin-top: 2rem; }}
  </style>
</head>
<body>
  <header>
    <h1>🛡️ {title}</h1>
    <p>Generated: {generated} &nbsp;|&nbsp; Threshold: {CHURN_THRESHOLD:.1%}
       &nbsp;|&nbsp; Total customers in report: {len(customer_rows)}</p>
  </header>
  {body_blocks}
  <footer>ChurnX AI Enterprise &nbsp;•&nbsp; Confidential &nbsp;•&nbsp; {generated}</footer>
</body>
</html>"""
