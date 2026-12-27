"""Explain a trained pipeline in terms of the user's original columns."""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
import shap
from sklearn.compose import TransformedTargetRegressor
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline

from autods import config
from autods.analysis.task_detection import CLASSIFICATION
from autods.data import types as t
from autods.data.preprocessing import encoded_names, source_feature
from autods.ml import evaluation as ev
from autods.ml.automl import AutoMLResult

FAST_ROWS, SLOW_ROWS = 300, 40  # rows explained by exact and by model-agnostic SHAP


@dataclass
class Explanation:
    importance: pd.DataFrame  # permutation importance on test rows
    shap_importance: pd.DataFrame  # mean |SHAP| per original column
    shap_rows: pd.DataFrame  # signed SHAP per explained row and original column
    shap_data: pd.DataFrame  # the explained rows, in original units
    base_value: float
    unit: str  # what a SHAP value is measured in
    explained_class: object
    dependence: dict[str, pd.DataFrame]  # feature -> average prediction over its range
    method: str
    note: str


def _inner_model(pipeline: Pipeline) -> object:
    model = pipeline.named_steps["model"]
    # Only the log transform is unwrapped; the support vector machine keeps its internal target scaling.
    logged = isinstance(model, TransformedTargetRegressor) and model.func is not None
    return model.regressor_ if logged else model


def _three_dimensional(values: object) -> np.ndarray:
    """Normalise SHAP output to (rows, features, outputs)."""
    array = np.stack(values, axis=-1) if isinstance(values, list) else np.asarray(values)
    return array[..., None] if array.ndim == 2 else array


def _shap_values(
    pipeline: Pipeline, family: str, background: pd.DataFrame, rows: pd.DataFrame, task: str
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame, str]:
    """SHAP values, base values, the rows explained and the explainer's name."""
    prep, model = pipeline.named_steps["prep"], _inner_model(pipeline)
    reference = np.asarray(prep.transform(background), dtype=float)
    if family == "tree":
        rows = rows.head(FAST_ROWS)
        explainer = shap.TreeExplainer(model)
        values = explainer.shap_values(np.asarray(prep.transform(rows), dtype=float), check_additivity=False)
        return _three_dimensional(values), np.atleast_1d(explainer.expected_value), rows, "Tree SHAP (exact)"
    if family == "linear":
        rows = rows.head(FAST_ROWS)
        explainer = shap.LinearExplainer(model, reference)
        values = explainer.shap_values(np.asarray(prep.transform(rows), dtype=float))
        return _three_dimensional(values), np.atleast_1d(explainer.expected_value), rows, "Linear SHAP (exact)"
    rows = rows.head(SLOW_ROWS)
    function = model.predict_proba if task == CLASSIFICATION else model.predict
    explainer = shap.KernelExplainer(function, shap.sample(reference, 30, random_state=0))
    encoded = np.asarray(prep.transform(rows), dtype=float)
    values = explainer.shap_values(encoded, nsamples=min(200, 2 * encoded.shape[1] + 60), silent=True)
    return _three_dimensional(values), np.atleast_1d(explainer.expected_value), rows, "Kernel SHAP (sampled)"


def _score_output(pipeline: Pipeline, rows: pd.DataFrame, positive: object) -> np.ndarray:
    """The number a dependence curve tracks: P(positive class) or the prediction."""
    if positive is None:
        return np.asarray(pipeline.predict(rows), dtype=float)
    return ev.positive_scores(pipeline, rows, positive)


def dependence_curve(
    pipeline: Pipeline, rows: pd.DataFrame, feature: str, kind: str, output_class: object
) -> pd.DataFrame:
    """Average prediction as one feature is set to each value of a grid."""
    present = rows[feature].dropna()
    if kind == t.NUMERIC:
        grid = np.unique(present.quantile(np.linspace(0.02, 0.98, 20)).to_numpy())
        grid = np.sort(present.unique()) if present.nunique() <= 20 else grid
    else:
        grid = present.value_counts().index[:12].to_numpy()
    points = []
    for value in grid:
        changed = rows.copy()
        changed[feature] = value
        points.append((value, float(_score_output(pipeline, changed, output_class).mean())))
    return pd.DataFrame(points, columns=[feature, "average prediction"])


def explain(result: AutoMLResult, max_dependence: int = 4) -> Explanation:
    """Permutation importance, SHAP values and dependence curves for the best model."""
    pipeline, seed = result.model, config.RANDOM_STATE
    test = result.X_test
    scorer = ev.make_scorer(result.metric, result.positive_class)
    scored = test.sample(min(len(test), 1000), random_state=seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        permuted = permutation_importance(
            pipeline, scored, result.y_test.loc[scored.index], scoring=scorer, n_repeats=5, random_state=seed
        )
        background = result.X_train.sample(min(len(result.X_train), 100), random_state=seed)
        rows = test.sample(min(len(test), FAST_ROWS), random_state=seed)
        values, base, rows, method = _shap_values(pipeline, result.best.family, background, rows, result.task)

    importance = (
        pd.DataFrame(
            {"feature": result.features, "importance": permuted.importances_mean, "std": permuted.importances_std}
        )
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )

    # Add up encoded columns so that SHAP speaks about the user's own columns.
    sources = pd.Series([source_feature(n, result.features) for n in encoded_names(pipeline.named_steps["prep"])])
    grouped = np.stack(
        [values[:, (sources == f).to_numpy(), :].sum(axis=1) for f in result.features], axis=1
    )  # rows x original features x outputs
    overall = np.abs(grouped).mean(axis=(0, 2))
    shap_importance = (
        pd.DataFrame({"feature": result.features, "mean |SHAP|": overall})
        .sort_values("mean |SHAP|", ascending=False)
        .reset_index(drop=True)
    )

    # Signed values need one output: the positive class, or else the most common class.
    output, shown_class = 0, result.positive_class
    sign = 1.0
    if result.task == CLASSIFICATION:
        model_classes = list(pipeline.classes_)
        if shown_class is None:
            shown_class = result.y_train.mode().iloc[0]
        if grouped.shape[2] > 1:
            output = model_classes.index(shown_class)
        elif model_classes.index(shown_class) == 0:  # a single margin describes the second class
            sign = -1.0
        probability_scale = result.best.family == "other" or result.best.name in ("Random forest", "Extra trees")
        unit = f"probability of '{shown_class}'" if probability_scale else f"log-odds of '{shown_class}'"
    else:
        unit = f"log of {result.target}" if result.log_target else result.target
    base_value = sign * float(base[output] if len(base) > output else base[0])
    signed = pd.DataFrame(sign * grouped[:, :, output], columns=result.features, index=rows.index)

    sample = test.sample(min(len(test), 200), random_state=seed)
    curves = {}
    for feature in importance["feature"].head(max_dependence):
        kind = result.plan.schema[feature].kind
        if kind in (t.NUMERIC, t.CATEGORICAL, t.BOOLEAN):
            curves[feature] = dependence_curve(pipeline, sample, feature, kind, shown_class)

    return Explanation(
        importance=importance,
        shap_importance=shap_importance,
        shap_rows=signed,
        shap_data=rows,
        base_value=base_value,
        unit=unit,
        explained_class=shown_class,
        dependence=curves,
        method=method,
        note="These describe what the model relies on, not what causes the outcome. Correlated columns share credit.",
    )
