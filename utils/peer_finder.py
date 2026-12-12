"""
Peer Finder
============
Given a target customer's transformed feature vector, find the N most similar
customers in the dataset who did NOT churn (Prediction == 'Stay').
Similarity is measured by normalised Euclidean distance on X_matrix.
"""

import numpy as np
import pandas as pd


def find_peers(
    target_idx: int,
    X_matrix: np.ndarray,
    results: pd.DataFrame,
    n: int = 5,
) -> tuple[list[int], np.ndarray]:
    """
    Returns
    -------
    peer_indices : list[int]   — row indices in results of the closest Stay customers
    distances    : np.ndarray  — corresponding normalised distances (0 = identical)
    """
    stay_mask = results["Prediction"].values == "Stay"
    stay_indices = np.where(stay_mask)[0]

    if len(stay_indices) == 0:
        return [], np.array([])

    target_vec = X_matrix[target_idx]

    # Normalise per-feature (avoid scale dominance)
    col_std = X_matrix[stay_indices].std(axis=0) + 1e-8
    normed_target = target_vec / col_std
    normed_stay   = X_matrix[stay_indices] / col_std

    dists = np.linalg.norm(normed_stay - normed_target, axis=1)
    top_n = min(n, len(stay_indices))
    sorted_local = np.argsort(dists)[:top_n]

    peer_indices = stay_indices[sorted_local].tolist()
    peer_dists   = dists[sorted_local]
    return peer_indices, peer_dists


def build_comparison_df(
    target_idx: int,
    peer_indices: list[int],
    results: pd.DataFrame,
    raw_data: pd.DataFrame,
) -> pd.DataFrame:
    """
    Build a side-by-side DataFrame comparing the target customer
    against each peer across the original (human-readable) columns.
    """
    display_cols = [c for c in raw_data.columns if c not in
                    ["Hybrid_Probability", "Risk_Tier", "Prediction", "RGCRA_Reasoning"]]

    rows = []
    target_row = raw_data.iloc[target_idx][display_cols].to_dict()
    target_row["_label"] = "🔴 Target (Churn)"
    rows.append(target_row)

    for rank, pidx in enumerate(peer_indices, 1):
        peer_row = raw_data.iloc[pidx][display_cols].to_dict()
        peer_row["_label"] = f"🟢 Peer #{rank} (Stay)"
        rows.append(peer_row)

    df = pd.DataFrame(rows).set_index("_label")
    return df
