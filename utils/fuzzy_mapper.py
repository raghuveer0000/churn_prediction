"""
Fuzzy Column Mapper
====================
Detects mismatched column names in an uploaded CSV and maps them to the
canonical names the pipeline expects.  Uses difflib (stdlib — no extra deps).
"""

import difflib
from config import EXPECTED_COLUMNS


# ── Core matching logic ───────────────────────────────────────────────────────

def _similarity(a: str, b: str) -> float:
    """Case-insensitive SequenceMatcher ratio."""
    return difflib.SequenceMatcher(None, a.lower(), b.strip().lower()).ratio()


def auto_detect_mapping(uploaded_columns: list[str], threshold: float = 0.6) -> dict[str, str]:
    """
    For each expected column, find the best-matching uploaded column.

    Returns
    -------
    dict  { expected_col: best_uploaded_col }   — only includes confident matches
          { expected_col: None }                — when no good match found
    """
    mapping: dict[str, str | None] = {}
    for expected in EXPECTED_COLUMNS:
        scores = {col: _similarity(expected, col) for col in uploaded_columns}
        best_col = max(scores, key=scores.get)
        mapping[expected] = best_col if scores[best_col] >= threshold else None
    return mapping


def mapping_is_identity(mapping: dict[str, str | None]) -> bool:
    """Return True when every expected column maps exactly to itself (no rename needed)."""
    return all(v == k for k, v in mapping.items())


def apply_mapping(df, mapping: dict[str, str | None]):
    """
    Rename columns in *df* according to *mapping* and return the renamed copy.
    Missing columns (mapped to None) are left absent so the pipeline can fill them with 0.
    """
    rename = {v: k for k, v in mapping.items() if v and v != k}
    return df.rename(columns=rename)
