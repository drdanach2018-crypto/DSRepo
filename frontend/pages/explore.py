"""Interactive exploratory data analysis."""

import streamlit as st

from autods.analysis.eda import ranked_associations
from autods.data import types as t
from autods.viz import charts
from frontend import state

st.title("Explore")
current = state.require_analysis()
data, schema, eda = current.data, current.schema, current.eda
numeric = [c for c in data.columns if schema[c].kind == t.NUMERIC]
groups = [
    c
    for c in data.columns
    if schema[c].kind in (t.CATEGORICAL, t.BOOLEAN) or (c in numeric and data[c].nunique() <= 10)
]

if eda.insights:
    with st.container(border=True):
        st.markdown("**What stands out**")
        for insight in eda.insights:
            st.markdown(f"- {insight}")

summary, distribution, pairs, correlation = st.tabs(["Statistics", "Distributions", "Two columns", "Correlation"])
with summary:
    if len(eda.numeric):
        st.markdown("**Numeric columns**")
        state.table(eda.numeric)
    if len(eda.categorical):
        st.markdown("**Categorical columns**")
        state.table(eda.categorical)
        st.caption("Balance runs from 0 (one category dominates) to 1 (all equally common).")
    if len(eda.dates):
        st.markdown("**Dates**")
        state.table(eda.dates)

with distribution:
    choices = list(dict.fromkeys(numeric + groups))
    if choices:
        left, right = st.columns(2)
        column = left.selectbox("Column", choices)
        split = right.selectbox("Split by", ["Nothing", *[g for g in groups if g != column]])
        if column in numeric:
            state.chart(charts.histogram(data[column], None if split == "Nothing" else data[split]))
            if split != "Nothing":
                state.chart(charts.box_by_group(data[column], data[split]))
        elif split == "Nothing":
            state.chart(charts.category_counts(data[column]))
        else:
            state.chart(charts.category_shares(data[split], data[column]))
    else:
        st.info("There are no numeric or categorical columns to plot.")

with pairs:
    if len(numeric) >= 2:
        first, second, third = st.columns(3)
        x = first.selectbox("Horizontal", numeric)
        y = second.selectbox("Vertical", [c for c in numeric if c != x])
        colour = third.selectbox("Colour", ["Nothing", *groups])
        state.chart(charts.scatter(data, x, y, None if colour == "Nothing" else colour))
    else:
        st.info("A scatter plot needs two numeric columns.")

with correlation:
    if not eda.correlation.empty:
        state.chart(charts.correlation_heatmap(eda.correlation))
    focus = st.selectbox("Strongest relationships with", ["All pairs", *dict.fromkeys(numeric + groups)])
    found = eda.associations if focus == "All pairs" else ranked_associations(data, schema, focus)
    state.table(found.head(25))
    st.caption(
        "Spearman compares two numeric columns, the correlation ratio a number with a category, and Cramér's V two categories. "
        "p-values are corrected for the number of pairs tested. Correlation does not show causation."
    )
