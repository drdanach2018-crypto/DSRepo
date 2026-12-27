"""Held-out performance in detail."""

import numpy as np
import pandas as pd
import streamlit as st

from autods.analysis.task_detection import CLASSIFICATION
from autods.ml.evaluation import METRIC_LABELS
from autods.viz import charts
from frontend import state

st.title("Evaluate")
current = state.require_analysis()
result = current.model
if result is None:
    st.info("Train a model first.", icon=":material/model_training:")
    st.page_link("frontend/pages/train.py", label="Go to Train", icon=":material/arrow_forward:")
    st.stop()

low, high = result.test_interval
label = METRIC_LABELS[result.metric]
st.write(
    f"**{result.best.name}** predicting **{result.target}**, scored once on {len(result.y_test):,} rows it never saw. "
    f"{label} is **{result.test_score:.3f}**, with a 95% interval from {low:.3f} to {high:.3f}."
)
state.verdict(result.diagnosis.level, result.diagnosis.message)

names = (
    ["accuracy", "precision", "recall", "f1", "roc_auc", "balanced_accuracy", "f1_macro", "mcc"]
    if result.task == CLASSIFICATION
    else ["r2", "rmse", "mae", "median_ae", "mape"]
)
shown = [n for n in names if n in result.test_metrics][:6]
for cell, name in zip(st.columns(len(shown)), shown, strict=True):
    value = result.test_metrics[name]
    cell.metric(
        METRIC_LABELS[name],
        f"{value:.1%}" if name == "mape" else f"{value:,.3f}" if abs(value) < 100 else f"{value:,.0f}",
        border=True,
    )

truth = result.y_test.to_numpy()
if result.task == CLASSIFICATION:
    if result.positive_class is not None:
        st.caption(f"Precision, recall and F1 treat '{result.positive_class}' as the positive class.")
    predicted = result.test_predictions
    if len(result.classes) == 2:
        scores = result.test_probabilities[:, list(result.model.classes_).index(result.positive_class)]
        threshold = st.slider(
            f"Predict '{result.positive_class}' when its probability is at least",
            0.05,
            0.95,
            0.50,
            0.05,
            help="Lower it to catch more cases at the cost of more false alarms.",
        )
        other = next(v for v in result.classes if v != result.positive_class)
        predicted = np.where(scores >= threshold, result.positive_class, other)
        hits = ((predicted == result.positive_class) & (truth == result.positive_class)).sum()
        flagged, actual = (predicted == result.positive_class).sum(), (truth == result.positive_class).sum()
        precision = f"{hits / flagged:.0%} of those flagged are right" if flagged else "nothing is flagged"
        st.write(
            f"At {threshold:.2f}, the model finds {hits / actual:.0%} of true '{result.positive_class}' rows, and {precision}."
        )
    left, right = st.columns([2, 3])
    with left:
        state.chart(charts.confusion(truth, predicted, result.classes))
    if len(result.classes) == 2:
        with right:
            state.chart(charts.roc_and_pr(truth == result.positive_class, scores, result.positive_class))
else:
    left, right = st.columns(2)
    with left:
        state.chart(charts.predicted_vs_actual(truth, result.test_predictions, result.target))
    with right:
        state.chart(charts.residuals(truth, result.test_predictions, result.target))
    st.write(
        f"Nine predictions in ten are expected to fall within ± {result.interval_radius:,.4g} of the true {result.target}, judging by cross-validation errors."
    )

st.subheader("All metrics")
state.table(
    pd.DataFrame([(METRIC_LABELS[k], v) for k, v in result.test_metrics.items()], columns=["metric", "held-out value"])
)
