"""
Counterfactual Engine
======================
Finds the minimum feature changes needed to flip a Churn prediction to Stay.

Strategy:
  1. For each numeric feature, sweep values across the observed dataset range.
  2. For each categorical feature, try all observed values.
  3. Return the smallest set of changes that pushes p_hybrid below CHURN_THRESHOLD.
"""

import numpy as np
import pandas as pd
import torch

from config import CHURN_THRESHOLD, XGB_WEIGHT, LSTM_WEIGHT, WHATIF_PERTURB_STEPS
from utils.data_processor import to_dense


# ── Helpers ───────────────────────────────────────────────────────────────────

def _hybrid_prob(x_row: np.ndarray, xgb_model, bilstm_model, selected_features) -> float:
    x2d = x_row.reshape(1, -1)
    p_xgb = xgb_model.predict_proba(x2d)[:, 1][0]
    Xt = torch.tensor(x2d[:, selected_features], dtype=torch.float32).unsqueeze(1)
    with torch.no_grad():
        p_lstm = bilstm_model(Xt).squeeze().item()
    return float(XGB_WEIGHT * p_xgb + LSTM_WEIGHT * p_lstm)


# ── Single-feature sensitivity ────────────────────────────────────────────────

def feature_sensitivity(
    x_row: np.ndarray,
    feature_idx: int,
    feat_range: np.ndarray,
    xgb_model,
    bilstm_model,
    selected_features,
) -> tuple[np.ndarray, np.ndarray]:
    """Sweep one feature across feat_range; return (values, probabilities)."""
    probs = []
    for val in feat_range:
        x_mod = x_row.copy()
        x_mod[feature_idx] = val
        probs.append(_hybrid_prob(x_mod, xgb_model, bilstm_model, selected_features))
    return feat_range, np.array(probs)


# ── Counterfactual search ─────────────────────────────────────────────────────

def find_counterfactuals(
    x_row: np.ndarray,
    raw_data: pd.DataFrame,
    preprocessor,
    xgb_model,
    bilstm_model,
    selected_features,
    feature_names: np.ndarray,
    threshold: float = CHURN_THRESHOLD,
    top_k: int = 5,
) -> list[dict]:
    """
    For each transformed feature, find the best single-feature change that
    most reduces churn probability.  Returns top_k ranked suggestions.

    Each suggestion dict:
        feature_name  : str
        original_value: float
        new_value     : float
        new_prob      : float
        prob_drop     : float
        flips         : bool   (True if new_prob < threshold)
    """
    original_prob = _hybrid_prob(x_row, xgb_model, bilstm_model, selected_features)
    suggestions = []

    # Build feature value ranges from the transformed dataset
    df_proc = raw_data.copy()
    if "Balance" in df_proc.columns and "EstimatedSalary" in df_proc.columns:
        df_proc["Numeric_Ratio"] = df_proc["Balance"] / (df_proc["EstimatedSalary"] + 1)
    for col in preprocessor.feature_names_in_:
        if col not in df_proc.columns:
            df_proc[col] = 0
    X_all = to_dense(preprocessor.transform(df_proc[preprocessor.feature_names_in_]))

    for feat_idx, feat_name in enumerate(feature_names):
        col_vals = X_all[:, feat_idx]
        unique_vals = np.unique(col_vals)

        # Use a linspace for high-cardinality numerics, otherwise all unique values
        if len(unique_vals) > WHATIF_PERTURB_STEPS:
            sweep = np.linspace(col_vals.min(), col_vals.max(), WHATIF_PERTURB_STEPS)
        else:
            sweep = unique_vals

        best_prob = original_prob
        best_val = x_row[feat_idx]

        for val in sweep:
            if np.isclose(val, x_row[feat_idx]):
                continue
            x_mod = x_row.copy()
            x_mod[feat_idx] = val
            p = _hybrid_prob(x_mod, xgb_model, bilstm_model, selected_features)
            if p < best_prob:
                best_prob = p
                best_val = val

        drop = original_prob - best_prob
        if drop > 0.001:   # only include meaningful improvements
            suggestions.append({
                "feature_name":   feat_name,
                "original_value": round(float(x_row[feat_idx]), 4),
                "new_value":      round(float(best_val), 4),
                "new_prob":       round(best_prob, 4),
                "prob_drop":      round(drop, 4),
                "flips":          best_prob < threshold,
            })

    suggestions.sort(key=lambda d: d["prob_drop"], reverse=True)
    return suggestions[:top_k]
