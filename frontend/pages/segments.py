"""Clustering."""

import streamlit as st

from autods.analysis.task_detection import predictor_columns
from autods.backend import pipeline
from autods.data import types as t
from autods.viz import charts
from frontend import state

st.title("Find segments")
current = state.require_analysis()
if not current.tasks.clustering_ok:
    state.verdict("critical", current.tasks.clustering_note)
    st.stop()

usable = [
    c
    for c in predictor_columns(current.data, current.schema)
    if current.schema[c].kind in (t.NUMERIC, t.CATEGORICAL, t.BOOLEAN)
]
default = [c for c in usable if c != current.tasks.target]
features = st.multiselect(
    "Columns that should define similarity", usable, default=default, key=f"cluster_features_{current.name}"
)
left, right = st.columns([1, 2], vertical_alignment="bottom")
choice = left.selectbox("Number of segments", ["Automatic", *range(2, 9)])
if right.button("Find segments", type="primary", icon=":material/scatter_plot:", disabled=len(features) < 2):
    with st.spinner("Comparing algorithms and cluster counts…"):
        try:
            pipeline.run_clustering(current, features, None if choice == "Automatic" else choice)
            st.session_state.pop("report_files", None)
        except ValueError as exc:
            st.error(str(exc), icon=":material/error:")

result = current.clusters
if result is None:
    st.stop()
st.divider()
cells = st.columns(4)
cells[0].metric("Segments", result.k, border=True)
cells[1].metric("Algorithm", result.algorithm, border=True)
cells[2].metric(
    "Silhouette",
    f"{result.silhouette:.2f}",
    border=True,
    help="From -1 to 1; higher means tighter, better separated groups.",
)
cells[3].metric(
    "Stability",
    f"{result.stability:.2f}",
    border=True,
    help="Agreement when the clustering is repeated on 80% samples; 1 is identical.",
)
state.verdict(result.level, result.verdict)
for line in result.descriptions:
    st.markdown(f"- {line}")
left, right = st.columns([3, 2])
with left:
    state.chart(charts.cluster_scatter(result.projection, result.explained_variance))
with right:
    if result.scores["k"].nunique() > 1:
        state.chart(charts.cluster_scores(result.scores))
st.subheader("Averages per segment")
state.table(result.numeric_profile.reset_index().round(2))
if result.category_profile.shape[1]:
    st.subheader("Most common category per segment")
    state.table(result.category_profile.reset_index())
labelled = result.data.assign(cluster=result.labels)
st.download_button(
    "Download rows with their segment (CSV)",
    labelled.to_csv(index=False).encode(),
    "segments.csv",
    "text/csv",
    icon=":material/download:",
)
