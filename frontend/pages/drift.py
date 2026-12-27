"""Compare new data with the training data."""

import streamlit as st

from autods.data import types as t
from autods.ml.drift import detect_drift
from autods.viz import charts
from frontend import state

st.title("Data drift")
st.write(
    "A model is only as good as the match between new data and the data it learned from. This page measures that match."
)
bundle = state.choose_bundle("drift_model")
if bundle is None:
    st.stop()
loaded = state.file_input("New data with the same columns", "drift_upload")
if loaded is None:
    st.stop()
try:
    report = detect_drift(bundle, loaded[0])
except ValueError as exc:
    st.error(str(exc), icon=":material/error:")
    st.stop()
st.session_state["drift"] = report
st.session_state.pop("report_files", None)

state.verdict({"stable": "good", "moderate": "warning", "major": "critical"}[report.level], report.message)
state.chart(charts.drift_scores(report.table))
state.table(report.table.round(4))
st.caption(
    "PSI measures how far a distribution moved: under 0.10 is stable and 0.25 or more is major. "
    "A feature is flagged only if the change is also statistically significant, or if its share of missing values jumped."
)
comparable = [
    f
    for f in report.table["feature"]
    if f in report.reference.columns and bundle.schema[f].kind not in (t.TEXT, t.DATETIME)
]
if comparable:
    feature = st.selectbox("Compare distributions", comparable)
    state.chart(charts.drift_distribution(report.reference[feature], report.current[feature]))
