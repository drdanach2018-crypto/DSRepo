"""What AutoDS learned about each column."""

import streamlit as st

from autods.viz import charts
from frontend import state

st.title("Dataset profile")
current = state.require_analysis()
profile = current.profile

cells = st.columns(5)
cells[0].metric("Rows", f"{profile.rows:,}", border=True)
cells[1].metric("Columns", profile.columns, border=True)
cells[2].metric("Missing cells", f"{profile.missing_cells:,}", border=True)
cells[3].metric("Duplicate rows", f"{profile.duplicate_rows:,}", border=True)
cells[4].metric("Memory", f"{profile.memory_mb:.1f} MB", border=True)

st.subheader("Detected column types")
st.write(" ".join(f":blue-badge[{count} {kind}]" for kind, count in profile.kind_counts.items()))
state.table(
    profile.summary,
    column_config={
        "missing_%": st.column_config.ProgressColumn("missing %", min_value=0, max_value=100, format="%.1f%%")
    },
)
st.caption(
    "Types come from the values and the column name. Text such as '$1,645.39' or 'N/A' is recognised as a number or a gap."
)

if profile.warnings:
    st.subheader("Worth knowing")
    for warning in profile.warnings:
        st.markdown(f"- {warning}")
figure = charts.missing_values(profile.summary)
if figure:
    state.chart(figure)
