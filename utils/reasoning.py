import numpy as np
from config import CHURN_THRESHOLD, FEATURE_MAPPING


# =====================================================
# Helpers
# =====================================================
def _clean_feature_name(raw_name):
    """Return a human-readable feature label."""
    return next(
        (v for k, v in FEATURE_MAPPING.items() if k in raw_name),
        raw_name.split("__")[-1].replace("_", " ").title(),
    )


# =====================================================
# Quick RGCRA Summary (used in bulk table)
# =====================================================
def rule_guided_churn_reasoning(x_row, shap_row, churn_prob, feature_names, threshold=CHURN_THRESHOLD):
    """One-liner churn reasoning string for the results table."""
    if churn_prob < threshold:
        return "Customer stable; no critical churn factors detected."

    s = np.array(shap_row)
    pos_idx = np.where(s > 0)[0]

    if len(pos_idx) == 0:
        return "Multiple moderate churn risk factors (100.0%)"

    top_pos_idxs = pos_idx[np.argsort(s[pos_idx])][-3:][::-1]
    total_pos_impact = np.sum(s[top_pos_idxs]) + 1e-9

    reasons = []
    for idx in top_pos_idxs:
        clean_name = _clean_feature_name(feature_names[idx])
        pct = round((s[idx] / total_pos_impact) * 100, 1)
        reasons.append(f"{clean_name} ({pct}%)")

    return "; ".join(reasons)


# =====================================================
# Detailed RGCRA Explanation (used in Explainability & Manual tabs)
# =====================================================
def get_detailed_rgcra_explanation(x_row, shap_row, churn_prob, feature_names, threshold=CHURN_THRESHOLD):
    """
    Return a structured dict with risk level, primary/contributing factors,
    recommendations, and a narrative summary.
    """
    explanation = {
        "risk_level": "",
        "primary_factors": [],
        "contributing_factors": [],
        "recommendations": [],
        "narrative": "",
    }

    # ── Stable customer ──────────────────────────────────────────────────────
    if churn_prob < threshold:
        explanation["risk_level"] = "Low Risk"
        explanation["narrative"] = (
            f"This customer shows stable engagement patterns with churn probability "
            f"({churn_prob:.1%}) below threshold ({threshold:.1%}). "
            "Continue regular engagement and monitor for changes."
        )
        explanation["recommendations"] = [
            "Maintain current service quality",
            "Consider upselling opportunities",
            "Monitor for any behavioral changes",
        ]
        return explanation

    # ── At-risk customer ─────────────────────────────────────────────────────
    explanation["risk_level"] = "High Risk" if churn_prob >= 0.6 else "Medium Risk"

    s = np.array(shap_row)
    pos_idx = np.where(s > 0)[0]

    if len(pos_idx) > 0:
        sorted_idx = pos_idx[np.argsort(s[pos_idx])][::-1]
        total_impact = np.sum(s[sorted_idx[:3]]) + 1e-9

        # Primary factors (top 3)
        for idx in sorted_idx[:3]:
            impact_pct = (s[idx] / total_impact) * 100
            explanation["primary_factors"].append(
                {
                    "factor": feature_names[idx],
                    "impact": f"{impact_pct:.1f}%",
                    "value": x_row[idx],
                }
            )

        # Contributing factors (next 5)
        for idx in sorted_idx[3:8]:
            explanation["contributing_factors"].append(
                {"factor": feature_names[idx], "impact": s[idx]}
            )

    # Recommendations based on top factor
    if explanation["primary_factors"]:
        top_factor = explanation["primary_factors"][0]["factor"]
        recs = _recommendations_for_factor(top_factor)
        explanation["recommendations"].extend(recs)

    # Narrative
    if churn_prob >= 0.9:
        explanation["narrative"] = (
            f"🔴 CRITICAL: This customer has a {churn_prob:.1%} probability of churning "
            f"(exceeds {threshold:.1%} threshold). Immediate intervention required."
        )
    elif churn_prob >= threshold:
        explanation["narrative"] = (
            f"⚡ ELEVATED RISK: This customer shows concerning patterns ({churn_prob:.1%} "
            f"churn probability, above {threshold:.1%} threshold). Proactive engagement recommended."
        )
    else:
        explanation["narrative"] = (
            f"⚠️ MONITOR: This customer shows some risk indicators ({churn_prob:.1%} "
            f"probability, below {threshold:.1%} threshold). Regular monitoring advised."
        )

    return explanation


def _recommendations_for_factor(top_factor):
    """Return action recommendations based on the top SHAP factor."""
    if "Balance" in top_factor:
        return [
            "Review account activity and engagement",
            "Offer personalized financial products",
            "Initiate proactive customer outreach",
        ]
    elif "IsActiveMember" in top_factor:
        return [
            "Launch re-engagement campaign",
            "Offer exclusive benefits for active usage",
            "Schedule personalized check-in call",
        ]
    elif "NumOfProducts" in top_factor:
        return [
            "Cross-sell relevant products",
            "Provide bundled service discounts",
            "Educate on product benefits",
        ]
    elif "Age" in top_factor:
        return [
            "Tailor services to demographic needs",
            "Offer age-appropriate financial products",
            "Enhance digital experience for target group",
        ]
    return [
        "Conduct customer satisfaction survey",
        "Assign dedicated relationship manager",
        "Offer retention incentives",
    ]
