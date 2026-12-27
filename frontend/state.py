"""Session state and small widgets shared by every page."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from autods.backend.pipeline import Analysis, cluster_bundle, model_bundle
from autods.data.loader import SUPPORTED_EXTENSIONS, DataLoadError, list_sheets, load_dataset
from autods.ml.evaluation import METRIC_LABELS
from autods.ml.persistence import ModelBundle, ModelFileError, list_models, load_model

SAMPLES = Path(__file__).resolve().parents[1] / "sample_data"
SAMPLE_LABELS = {
    "customer_churn.csv": "Customer churn: mixed types, two classes",
    "iris.csv": "Iris flowers: numeric, three classes",
    "house_prices.csv": "House prices: regression with outliers",
    "diabetes_study.xlsx": "Diabetes study: small medical regression (Excel)",
    "shopper_segments.csv": "Shoppers: no target, hidden segments",
    "monthly_sales.csv": "Monthly sales: time series",
}


def analysis() -> Analysis | None:
    return st.session_state.get("analysis")


def set_analysis(value: Analysis) -> None:
    """Start on a new dataset and forget results that belonged to the old one."""
    for key in ("prediction", "prediction_source", "drift", "report_files"):
        st.session_state.pop(key, None)
    st.session_state["analysis"] = value


def require_analysis() -> Analysis:
    """The current analysis, or a prompt to load data that also ends the page."""
    current = analysis()
    if current is None:
        st.info("Load a dataset first.", icon=":material/upload_file:")
        st.page_link("frontend/pages/data.py", label="Go to Data", icon=":material/arrow_forward:")
        st.stop()
    return current


def sidebar(version: str) -> None:
    with st.sidebar:
        current = analysis()
        if current:
            st.caption("CURRENT DATASET")
            st.markdown(f"**{current.name}**  \n{current.profile.rows:,} rows · {current.profile.columns} columns")
            if current.model:
                r = current.model
                st.markdown(
                    f"**{r.best.name}** predicts {r.target}  \n{METRIC_LABELS[r.metric]} {r.test_score:.3f} on held-out rows"
                )
        else:
            st.caption("No dataset loaded yet.")
        st.caption(f"AutoDS {version}")


def verdict(level: str, message: str) -> None:
    """A coloured message whose icon repeats the meaning."""
    show = {"good": st.success, "warning": st.warning, "critical": st.error}[level]
    icon = {"good": ":material/check_circle:", "warning": ":material/warning:", "critical": ":material/error:"}[level]
    show(message, icon=icon)


def chart(figure: object, key: str | None = None) -> None:
    st.plotly_chart(
        figure,
        width="stretch",
        theme=None,
        key=key,
        config={"displaylogo": False, "toImageButtonOptions": {"scale": 2}},
    )


def table(frame: pd.DataFrame, column_config: dict | None = None, **kwargs: object) -> None:
    """A full-width table; p-values are written compactly."""
    small = {c: st.column_config.NumberColumn(format="%.1e") for c in ("p-value", "p_value") if c in frame.columns}
    st.dataframe(frame, width="stretch", hide_index=True, column_config={**small, **(column_config or {})}, **kwargs)


def file_input(label: str, key: str) -> tuple[pd.DataFrame, str] | None:
    """An uploader that also handles workbooks with several sheets."""
    upload = st.file_uploader(label, type=list(SUPPORTED_EXTENSIONS), key=key)
    if upload is None:
        return None
    sheet: str | int = 0
    try:
        if upload.name.lower().endswith((".xlsx", ".xlsm")):
            sheets = list_sheets(upload.getvalue())
            sheet = st.selectbox("Sheet", sheets, key=f"{key}_sheet") if len(sheets) > 1 else 0
        return load_dataset(upload.getvalue(), upload.name, sheet), upload.name
    except DataLoadError as exc:
        st.error(str(exc), icon=":material/error:")
        return None


def choose_bundle(key: str) -> ModelBundle | None:
    """Let the user pick the model just trained or one from the library."""
    options: dict[str, object] = {}
    current = analysis()
    if current and current.model:
        options[f"Current: {current.model.best.name} for {current.model.target}"] = lambda: model_bundle(
            current, current.name
        )
    if current and current.clusters:
        options[f"Current: {current.clusters.k} segments"] = lambda: cluster_bundle(current, current.name)
    saved = list_models()
    for row in saved.itertuples() if len(saved) else []:
        options[f"Saved: {row.file}"] = lambda file=row.file: load_model(file)
    if not options:
        st.info("Train a model or load a saved one first.", icon=":material/model_training:")
        return None
    choice = st.selectbox("Model", list(options), key=key)
    try:
        return options[choice]()
    except ModelFileError as exc:
        st.error(str(exc), icon=":material/error:")
        return None
