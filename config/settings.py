# =====================================================
# GLOBAL CONFIGURATION
# =====================================================

# Churn probability threshold — only customers with probability >= this are classified as "Churn"
CHURN_THRESHOLD = 0.89

# Model ensemble weights
XGB_WEIGHT = 0.7
LSTM_WEIGHT = 0.3

# Business assumptions
AVG_CUSTOMER_VALUE = 1000  # USD per customer (used for revenue-at-risk estimate)

# Feature mapping for human-readable SHAP labels
FEATURE_MAPPING = {
    "Age": "Higher churn-prone age group",
    "IsActiveMember": "Inactive customer behavior",
    "NumOfProducts": "Low product engagement",
    "Balance": "High dormant balance",
    "CreditScore": "Credit profile risk",
    "Geography": "Regional market trend",
    "Gender": "Demographic factor",
    "Numeric_Ratio": "Asset-to-Salary disparity",
}

# Risk tier boundaries
RISK_LOW_THRESHOLD = 0.3
RISK_MEDIUM_THRESHOLD = 0.6

# ── Column Mapper ──────────────────────────────────────────────────────────────
# Canonical column names the pipeline expects
EXPECTED_COLUMNS = [
    "CreditScore", "Geography", "Gender", "Age", "Tenure",
    "Balance", "NumOfProducts", "HasCrCard", "IsActiveMember", "EstimatedSalary",
]

# ── Peer Benchmarking ─────────────────────────────────────────────────────────
PEER_DEFAULT_N = 5          # default number of similar peers to show

# ── What-If Simulator ─────────────────────────────────────────────────────────
WHATIF_PERTURB_STEPS = 20   # resolution for slider-based perturbation grid

# ── Timeline Simulator ────────────────────────────────────────────────────────
TIMELINE_TENURE_MAX = 10    # max tenure years to simulate

# ── Report Generator ─────────────────────────────────────────────────────────
REPORT_BRAND_COLOR = "#0ea5e9"
