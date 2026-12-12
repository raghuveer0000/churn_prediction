import numpy as np
import pandas as pd
import torch
from config import CHURN_THRESHOLD, XGB_WEIGHT, LSTM_WEIGHT


# =====================================================
# Helpers
# =====================================================
def to_dense(x):
    """Convert sparse matrix to dense if necessary."""
    return x.toarray() if hasattr(x, "toarray") else np.array(x)


def risk_tier(p):
    """Assign a risk label based on churn probability."""
    if p < 0.3:
        return "Low"
    elif p < 0.6:
        return "Medium"
    return "High"


# =====================================================
# Full Dataset Processing
# =====================================================
def process_dataset(raw_data, preprocessor, xgb_model, bilstm_model, selected_features, explainer, feature_names):
    """
    Run end-to-end prediction pipeline on uploaded dataset.
    Returns results DataFrame and intermediate arrays.
    """
    from utils.reasoning import rule_guided_churn_reasoning

    df_proc = raw_data.copy()

    # Feature engineering
    if "Balance" in df_proc.columns and "EstimatedSalary" in df_proc.columns:
        df_proc["Numeric_Ratio"] = df_proc["Balance"] / (df_proc["EstimatedSalary"] + 1)

    # Align columns with preprocessor expectations
    for col in preprocessor.feature_names_in_:
        if col not in df_proc.columns:
            df_proc[col] = 0

    df_aligned = df_proc[preprocessor.feature_names_in_]
    X_transformed = to_dense(preprocessor.transform(df_aligned))

    # XGBoost predictions
    p_xgb = xgb_model.predict_proba(X_transformed)[:, 1]

    # BiLSTM predictions
    Xt = torch.tensor(X_transformed[:, selected_features], dtype=torch.float32).unsqueeze(1)
    with torch.no_grad():
        p_lstm = bilstm_model(Xt).squeeze().numpy()

    # Hybrid ensemble
    p_hybrid = XGB_WEIGHT * p_xgb + LSTM_WEIGHT * p_lstm

    # SHAP explanations
    shap_values = explainer.shap_values(X_transformed)

    # Assemble results
    res = raw_data.copy()
    res["Hybrid_Probability"] = np.round(p_hybrid, 3)
    res["Risk_Tier"] = [risk_tier(p) for p in p_hybrid]
    res["Prediction"] = np.where(p_hybrid >= CHURN_THRESHOLD, "Churn", "Stay")
    res["RGCRA_Reasoning"] = [
        rule_guided_churn_reasoning(X_transformed[i], shap_values[i], p_hybrid[i], feature_names)
        for i in range(X_transformed.shape[0])
    ]

    return res, X_transformed, shap_values, p_xgb, p_lstm, p_hybrid


# =====================================================
# Single Customer Processing (Manual Prediction)
# =====================================================
def process_single_customer(input_dict, preprocessor, xgb_model, bilstm_model, selected_features):
    """
    Transform a single customer's raw input dict and return prediction scores.
    """
    input_data = pd.DataFrame([input_dict])

    # Feature engineering
    input_data["Numeric_Ratio"] = input_data["Balance"] / (input_data["EstimatedSalary"] + 1)

    # Align columns
    for col in preprocessor.feature_names_in_:
        if col not in input_data.columns:
            input_data[col] = 0

    input_aligned = input_data[preprocessor.feature_names_in_]
    X_manual = to_dense(preprocessor.transform(input_aligned))

    # XGBoost
    p_xgb = xgb_model.predict_proba(X_manual)[:, 1][0]

    # BiLSTM
    Xt = torch.tensor(X_manual[:, selected_features], dtype=torch.float32).unsqueeze(1)
    with torch.no_grad():
        p_lstm = bilstm_model(Xt).squeeze().item()

    # Hybrid
    p_hybrid = XGB_WEIGHT * p_xgb + LSTM_WEIGHT * p_lstm

    return X_manual, p_xgb, p_lstm, p_hybrid
