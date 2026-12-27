"""Data cleaning and the preprocessing plan."""

import pandas as pd
import streamlit as st

from autods.analysis.task_detection import predictor_columns
from autods.backend import pipeline
from autods.data.preprocessing import build_preprocessor, encoded_names, plan_preprocessing
from autods.viz import charts
from frontend import state

st.title("Prepare")
current = state.require_analysis()

st.subheader("Cleaning")
state.table(current.cleaning.log())
if current.profile.duplicate_rows:
    kept = len(current.data) == current.profile.rows
    label = "Remove duplicate rows" if kept else "Keep duplicate rows"
    if st.button(label, help="Repeats the analysis. Trained models are cleared."):
        with st.spinner("Repeating the analysis…"):
            state.set_analysis(pipeline.analyse(current.raw, current.name, drop_duplicates=kept))
        st.rerun()

st.subheader("Preprocessing plan")
target = current.model.target if current.model else current.tasks.target
features = current.model.features if current.model else predictor_columns(current.data, current.schema, target)
if not features:
    st.info("This dataset has no usable feature columns.")
    st.stop()
outliers = st.toggle(
    "Clip extreme outliers", value=st.session_state.get("clip_outliers", True), help="Applies the next time you train."
)
st.session_state["clip_outliers"] = outliers
plan = plan_preprocessing(current.data, current.schema, features, handle_outliers=outliers)
state.table(plan.table())
st.caption(
    "These steps are fitted on training rows only and saved with the model, so test rows never influence them "
    "and new data gets exactly the same treatment."
)

st.subheader("Before and after")
sample = current.data[features].head(2_000)
unsupervised = plan_preprocessing(current.data, current.schema, features, supervised=False, handle_outliers=outliers)
prepared = build_preprocessor(unsupervised, scale=True).fit(sample)
matrix = pd.DataFrame(prepared.transform(sample), columns=encoded_names(prepared))
st.write(f"{len(features)} original columns become {matrix.shape[1]} numeric columns.")
numeric = [c for c in unsupervised.numeric if c in matrix.columns]
if numeric:
    preferred = [c for c in numeric if c in unsupervised.power + unsupervised.clip] or numeric
    column = st.selectbox("Column", numeric, index=numeric.index(preferred[0]))
    left, right = st.columns(2)
    with left:
        state.chart(charts.histogram(sample[column]), key="before")
    with right:
        state.chart(charts.histogram(matrix[column].rename(f"{column} (prepared)")), key="after")
with st.expander("Show the prepared data"):
    state.table(matrix.head(50).round(3))
st.download_button(
    "Download the cleaned dataset (CSV)",
    current.data.to_csv(index=False).encode(),
    "cleaned_data.csv",
    "text/csv",
    icon=":material/download:",
)
