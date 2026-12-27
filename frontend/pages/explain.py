"""Global and local explanations."""

import streamlit as st

from autods.ml.evaluation import METRIC_LABELS
from autods.viz import charts
from frontend import state

st.title("Explain")
current = state.require_analysis()
result, explanation = current.model, current.explanation
if result is None or explanation is None:
    st.info("Train a model first.", icon=":material/model_training:")
    st.page_link("frontend/pages/train.py", label="Go to Train", icon=":material/arrow_forward:")
    st.stop()

st.write(f"What the {result.best.name.lower()} relies on to predict **{result.target}**. {explanation.note}")
overall, effects, single = st.tabs(["Overall importance", "How features act", "One prediction"])
with overall:
    left, right = st.columns(2)
    with left:
        state.chart(charts.importance(explanation.importance, METRIC_LABELS[result.metric]))
        st.caption(
            "How much the held-out score falls when one column is shuffled. Around zero means the model does not need it."
        )
    with right:
        state.chart(charts.shap_bar(explanation.shap_importance))
        st.caption(f"How far each column typically moves a prediction. Method: {explanation.method}.")
with effects:
    order = explanation.shap_importance["feature"].tolist()
    state.chart(charts.shap_beeswarm(explanation.shap_rows, explanation.shap_data, order, explanation.unit))
    output = (
        result.target
        if result.positive_class is None and not result.classes
        else f"probability of '{explanation.explained_class}'"
    )
    columns = st.columns(2)
    for index, (feature, curve) in enumerate(explanation.dependence.items()):
        with columns[index % 2]:
            state.chart(charts.dependence(curve, output), key=f"dependence_{feature}")
with single:
    rows = explanation.shap_rows
    position = st.number_input("Held-out row", 1, len(rows), 1) - 1
    values = explanation.shap_data.iloc[position]
    state.chart(charts.local_explanation(rows.iloc[position], values, explanation.base_value, explanation.unit))
    actual = result.y_test.loc[rows.index[position]]
    predicted = result.model.predict(explanation.shap_data.iloc[[position]])[0]
    st.write(
        f"Predicted **{predicted if isinstance(predicted, str) else f'{predicted:,.4g}'}**, actually **{actual if isinstance(actual, str) else f'{actual:,.4g}'}**."
    )
    st.caption("Blue bars push the prediction up and red bars push it down, starting from the average prediction.")
