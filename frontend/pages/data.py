"""Load a dataset, preview it, and optionally run everything at once."""

import streamlit as st

from autods.backend import pipeline
from autods.config import PRESETS
from autods.data.loader import load_dataset
from frontend import state

st.title("Load a dataset")
st.write(
    "Upload a table and AutoDS works out what the columns mean, which analysis fits, and whether a model is justified."
)

upload_tab, sample_tab = st.tabs(["Upload a file", "Try a sample"])
with upload_tab:
    loaded = state.file_input("CSV, TSV, TXT, Excel, JSON, JSON Lines or Parquet, up to 200 MB", "dataset_upload")
    if loaded and st.button("Analyse this file", type="primary", icon=":material/play_arrow:"):
        with st.spinner("Profiling, cleaning and exploring…"):
            state.set_analysis(pipeline.analyse(*loaded))
        st.rerun()
with sample_tab:
    available = [f for f in state.SAMPLE_LABELS if (state.SAMPLES / f).exists()]
    sample = st.selectbox("Sample dataset", available, format_func=state.SAMPLE_LABELS.get)
    if st.button("Analyse this sample", icon=":material/play_arrow:"):
        with st.spinner("Profiling, cleaning and exploring…"):
            state.set_analysis(pipeline.analyse(load_dataset(state.SAMPLES / sample), sample))
        st.rerun()

current = state.analysis()
if current is None:
    st.stop()

st.subheader(current.name)
profile = current.profile
cells = st.columns(4)
cells[0].metric("Rows", f"{profile.rows:,}", border=True)
cells[1].metric("Columns", profile.columns, border=True)
cells[2].metric("Missing cells", f"{profile.missing_fraction:.1%}", border=True)
cells[3].metric("Duplicate rows", f"{profile.duplicate_rows:,}", border=True)
state.table(current.raw.head(100), height=280)
st.caption("The first 100 rows, exactly as they were read.")

with st.container(border=True):
    st.markdown(f"**Recommended: {current.tasks.recommended}**")
    st.write(current.tasks.explanation[0])
    left, right = st.columns([1, 2], vertical_alignment="bottom")
    preset = left.selectbox(
        "Effort", list(PRESETS), index=0, help="More effort means more cross-validation folds and more tuning."
    )
    if right.button(
        "Run the full analysis",
        type="primary",
        icon=":material/bolt:",
        disabled=current.tasks.recommended == "exploration",
    ):
        bar = st.progress(0.0, "Starting")
        try:
            result = pipeline.autopilot(
                current.raw, current.name, preset=preset, progress=lambda f, m: bar.progress(min(f, 1.0), m)
            )
        except ValueError as exc:
            st.error(str(exc), icon=":material/error:")
        else:
            state.set_analysis(result)
            st.rerun()

destinations = [
    (current.model, "frontend/pages/evaluate.py", "See how the model performs"),
    (current.clusters, "frontend/pages/segments.py", "See the segments"),
    (current.forecast, "frontend/pages/forecast.py", "See the forecast"),
]
for ready, page, label in destinations:
    if ready:
        st.success("The analysis is finished.", icon=":material/check_circle:")
        st.page_link(page, label=label, icon=":material/arrow_forward:")
