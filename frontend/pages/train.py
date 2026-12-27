"""Configure and run AutoML."""

import pandas as pd
import streamlit as st

from autods.analysis import task_detection as td
from autods.backend import pipeline
from autods.config import PRESETS
from autods.data import types as t
from autods.ml.evaluation import METRIC_LABELS
from autods.viz import charts
from frontend import state

st.title("Train models")
current = state.require_analysis()
data, schema = current.data, current.schema

targets = [c for c in data.columns if td.target_task(data[c], schema[c])]
if not targets:
    st.info("No column can serve as a prediction target. Try Segments or Forecast.", icon=":material/info:")
    st.stop()
suggested = current.model.target if current.model else current.tasks.target
if suggested not in targets:
    suggested = current.tasks.candidates[0].column if current.tasks.candidates else targets[0]
if current.tasks.recommended in (td.CLUSTERING, td.EXPLORATION, td.FORECASTING) and not current.model:
    st.info(
        f"AutoDS recommends {current.tasks.recommended} for this dataset. You can still train a model if you know what to predict.",
        icon=":material/info:",
    )

left, middle, right = st.columns(3)
target = left.selectbox("Column to predict", targets, index=targets.index(suggested))
automatic = td.target_task(data[target], schema[target])
allowed = [td.CLASSIFICATION, td.REGRESSION] if schema[target].kind == t.NUMERIC else [td.CLASSIFICATION]
task = middle.selectbox(
    "Task", allowed, index=allowed.index(automatic), help="Detected from the target; numeric targets can be switched."
)
preset = right.selectbox(
    "Effort",
    list(PRESETS),
    index=1,
    help="\n".join(f"- {n}: {p.cv_folds} folds, tunes the top {p.tune_top} models" for n, p in PRESETS.items()),
)

check = td.assess_target(data, schema, target, task)
if check.blockers:
    state.verdict("critical", "Modelling is not appropriate. " + " ".join(check.blockers))
    st.stop()
if check.cautions:
    state.verdict("warning", "\n".join(f"- {c}" for c in check.cautions))

with st.expander("Features and validation"):
    predictors = td.predictor_columns(data, schema, target)
    features = st.multiselect(
        "Features", predictors, default=pipeline.default_features(current, target, check), key=f"features_{current.name}_{target}",
        help="Identifiers are never offered. Features suspected of leaking the answer start out unselected.",
    )  # fmt: skip
    dates = [c for c in data.columns if schema[c].kind == t.DATETIME]
    groups = [c for c in data.columns if schema[c].is_group_key and c != target]
    options = [
        "Random rows",
        *[f"Keep each {g} together" for g in groups],
        *[f"Train on the past, test on the future ({d})" for d in dates],
    ]
    split = st.radio(
        "How to hold out test rows", options, index=1 if check.group_column else 0, key=f"split_{current.name}_{target}"
    )
    group_column = groups[options.index(split) - 1] if split.startswith("Keep") else None
    time_column = dates[options.index(split) - 1 - len(groups)] if split.startswith("Train") else None

if st.button("Train models", type="primary", icon=":material/model_training:", disabled=not features):
    bar = st.progress(0.0, "Starting")
    try:
        pipeline.train_supervised(
            current, target, task, features, preset, group_column, time_column,
            handle_outliers=st.session_state.get("clip_outliers", True),
            progress=lambda f, m: bar.progress(min(f, 1.0), m),
        )  # fmt: skip
    except ValueError as exc:
        bar.empty()
        st.error(str(exc), icon=":material/error:")
    else:
        for key in ("prediction", "drift", "report_files"):
            st.session_state.pop(key, None)
        st.rerun()

result = current.model
if result is None:
    st.stop()
st.divider()
label = METRIC_LABELS[result.metric]
st.subheader(f"{result.best.name} is the best model for {result.target}")
cells = st.columns(4)
cells[0].metric(f"{label}, cross-validation", f"{result.best.cv_mean:.3f}", border=True)
cells[1].metric(f"{label}, held-out rows", f"{result.test_score:.3f}", border=True)
cells[2].metric(f"{label}, naive guess", f"{result.baseline_score:.3f}", border=True)
cells[3].metric("Training time", f"{result.seconds:.0f} s", border=True)
state.verdict(result.diagnosis.level, result.diagnosis.message)
state.chart(charts.leaderboard(result.leaderboard(), label))
state.table(result.leaderboard().round(4))
st.caption(f"{result.metric_reason} {result.split_note}")

st.subheader("Why these algorithms")
state.table(
    pd.DataFrame(
        [(d.name, "used" if d.selected else "skipped", d.reason) for d in result.decisions],
        columns=["algorithm", "decision", "reason"],
    )
)
if result.best.params:
    st.markdown(
        "**Tuned settings of the best model:** " + ", ".join(f"`{k} = {v}`" for k, v in result.best.params.items())
    )
for note in result.notes:
    st.caption(note)
left, right = st.columns(2)
left.page_link("frontend/pages/evaluate.py", label="Evaluate the model", icon=":material/arrow_forward:")
right.page_link("frontend/pages/models.py", label="Save the model", icon=":material/save:")
