"""Score a new dataset with the current or a saved model."""

import streamlit as st

from autods.ml.evaluation import METRIC_LABELS
from autods.ml.predict import predict, validate
from frontend import state

st.title("Predict on new data")
bundle = state.choose_bundle("predict_model")
if bundle is None:
    st.stop()
st.caption(
    f"{bundle.algorithm}, trained on {bundle.training_rows:,} rows of {bundle.dataset_name}. It expects: {', '.join(bundle.features)}."
)

loaded = state.file_input("New data with the same columns; the target is not needed", "predict_upload")
if loaded is None:
    st.stop()
data, name = loaded
report = validate(bundle, data)
st.subheader("Column check")
if report.errors:
    state.verdict("critical", " ".join(report.errors))
elif report.warnings:
    state.verdict("warning", "\n".join(f"- {w}" for w in report.warnings))
else:
    state.verdict("good", f"All {len(bundle.features)} expected columns are present and readable.")
with st.expander("Details for each column", expanded=bool(report.errors)):
    state.table(report.checks)

if report.ok and st.button("Generate predictions", type="primary", icon=":material/online_prediction:"):
    st.session_state["prediction"] = predict(bundle, data)
    st.session_state["prediction_source"] = (name, bundle.name, bundle.created_at)
    st.session_state.pop("report_files", None)

result = st.session_state.get("prediction")
if result is None or st.session_state.get("prediction_source") != (name, bundle.name, bundle.created_at):
    st.stop()
st.subheader("Predictions")
added = [c for c in result.table.columns if c not in data.columns]
state.table(result.table[added + [c for c in data.columns if c in result.table.columns]].head(500))
left, right = st.columns([1, 2])
left.metric("Rows scored", f"{len(result.table):,}", border=True)
if result.metrics:
    st.write("The file contains the true answers, so the predictions can be checked:")
    main = [
        m
        for m in dict.fromkeys([bundle.primary_metric, "accuracy", "balanced_accuracy", "rmse", "mae"])
        if m in result.metrics
    ]
    for cell, metric in zip(st.columns(len(main)), main, strict=True):
        cell.metric(METRIC_LABELS[metric], f"{result.metrics[metric]:,.3f}", border=True)
st.download_button(
    "Download predictions (CSV)",
    result.table.to_csv(index=False).encode(),
    "predictions.csv",
    "text/csv",
    type="primary",
    icon=":material/download:",
)
