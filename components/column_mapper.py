import streamlit as st
import pandas as pd

from config import EXPECTED_COLUMNS
from utils.fuzzy_mapper import auto_detect_mapping, mapping_is_identity, apply_mapping


def run_column_mapper(raw_data: pd.DataFrame):
    uploaded_cols = raw_data.columns.tolist()
    exact_match   = all(c in uploaded_cols for c in EXPECTED_COLUMNS)
    if exact_match:
        return raw_data

    auto_map = auto_detect_mapping(uploaded_cols)
    if mapping_is_identity(auto_map):
        return raw_data

    st.markdown("<div class='page-title'>Column Mapping</div>", unsafe_allow_html=True)
    st.markdown("<div class='panel'>", unsafe_allow_html=True)
    st.markdown(
        "The uploaded dataset uses different column names. "
        "Review the suggested mappings below and confirm before proceeding."
    )

    none_opt = "— not mapped —"
    confirmed: dict = {}
    cols_a, cols_b  = st.columns(2)

    for i, exp_col in enumerate(EXPECTED_COLUMNS):
        guess   = auto_map.get(exp_col)
        options = [none_opt] + uploaded_cols
        default = options.index(guess) if guess in options else 0
        container = cols_a if i % 2 == 0 else cols_b
        with container:
            chosen = st.selectbox(
                f"**{exp_col}**", options=options, index=default, key=f"cm_{exp_col}")
            confirmed[exp_col] = None if chosen == none_opt else chosen

    preview = [{"Expected Column": k, "Mapped from Dataset": v or "⚠️ not mapped"}
               for k, v in confirmed.items()]
    st.markdown("**Mapping Preview**")
    st.dataframe(pd.DataFrame(preview), use_container_width=True, hide_index=True)

    unmapped = [k for k, v in confirmed.items() if v is None]
    if unmapped:
        st.markdown(
            f"<div class='callout callout-warning'>"
            f"{len(unmapped)} column(s) could not be mapped: {', '.join(unmapped)}. "
            f"They will default to zero — accuracy may be reduced.</div>",
            unsafe_allow_html=True)

    if st.button("Confirm Mapping", key="cm_confirm"):
        renamed = apply_mapping(raw_data, confirmed)
        st.session_state["column_mapping_confirmed"] = True
        st.session_state["mapped_raw_data"]          = renamed
        st.rerun()

    st.markdown("</div>", unsafe_allow_html=True)
    return None
