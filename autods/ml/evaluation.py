"""Metrics, uncertainty and baseline comparison."""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn import metrics as m

from autods import config
from autods.analysis.task_detection import CLASSIFICATION

METRIC_LABELS = {
    "roc_auc": "ROC AUC",
    "average_precision": "Average precision",
    "f1_macro": "Macro F1",
    "accuracy": "Accuracy",
    "balanced_accuracy": "Balanced accuracy",
    "precision": "Precision",
    "recall": "Recall",
    "f1": "F1",
    "precision_macro": "Macro precision",
    "recall_macro": "Macro recall",
    "mcc": "Matthews correlation",
    "log_loss": "Log loss",
    "r2": "R²",
    "rmse": "RMSE",
    "mae": "MAE",
    "median_ae": "Median absolute error",
    "mape": "MAPE",
}
_POSITIVE_WORDS = {"yes", "true", "1", "positive", "churned", "fraud", "default", "bad", "malignant", "survived"}


def choose_positive_class(y: pd.Series) -> object:
    """The class of interest: one named like a 'yes', otherwise the rarer one."""
    counts = y.value_counts()
    named = [c for c in counts.index if str(c).lower() in _POSITIVE_WORDS]
    return named[0] if len(named) == 1 else counts.index[-1]


def choose_metric(y: pd.Series, task: str) -> tuple[str, str]:
    """The metric models compete on, and the reason."""
    if task != CLASSIFICATION:
        return "r2", "R² shows the share of variation explained, whatever the target's units."
    shares = y.value_counts(normalize=True)
    if len(shares) == 2:
        if shares.iloc[-1] < config.IMBALANCE_THRESHOLD:
            return "average_precision", "The classes are imbalanced, and average precision focuses on the rare class."
        return "roc_auc", "Two reasonably balanced classes: ROC AUC measures ranking at every threshold."
    return "f1_macro", "Several classes: macro F1 weighs each class equally, however rare."


def positive_scores(model: object, X: pd.DataFrame, positive: object) -> np.ndarray:
    """Predicted probability of the positive class."""
    return model.predict_proba(X)[:, list(model.classes_).index(positive)]


def make_scorer(metric: str, positive: object = None) -> Callable:
    """A ``scorer(model, X, y)`` that works with text labels."""

    def scorer(model: object, X: pd.DataFrame, y: pd.Series) -> float:
        truth = np.asarray(y)
        if metric == "r2":
            return float(m.r2_score(truth, model.predict(X)))
        if metric == "f1_macro":
            return float(m.f1_score(truth, model.predict(X), average="macro", zero_division=0))
        scores = positive_scores(model, X, positive)
        function = m.roc_auc_score if metric == "roc_auc" else m.average_precision_score
        return float(function(truth == positive, scores))

    return scorer


def classification_metrics(
    y: np.ndarray, predicted: np.ndarray, proba: np.ndarray | None, classes: list, positive: object
) -> dict[str, float]:
    out = {
        "accuracy": m.accuracy_score(y, predicted),
        "balanced_accuracy": m.balanced_accuracy_score(y, predicted),
        "f1_macro": m.f1_score(y, predicted, average="macro", zero_division=0),
        "precision_macro": m.precision_score(y, predicted, average="macro", zero_division=0),
        "recall_macro": m.recall_score(y, predicted, average="macro", zero_division=0),
        "mcc": m.matthews_corrcoef(y, predicted),
    }
    if len(classes) == 2:
        truth, guess = y == positive, predicted == positive
        out["precision"] = m.precision_score(truth, guess, zero_division=0)
        out["recall"] = m.recall_score(truth, guess, zero_division=0)
        out["f1"] = m.f1_score(truth, guess, zero_division=0)
        if proba is not None and 0 < truth.sum() < len(truth):
            scores = proba[:, classes.index(positive)]
            out["roc_auc"] = m.roc_auc_score(truth, scores)
            out["average_precision"] = m.average_precision_score(truth, scores)
    elif proba is not None and set(np.unique(y)) == set(classes):
        out["roc_auc"] = m.roc_auc_score(y, proba, multi_class="ovr", average="macro", labels=classes)
    if proba is not None:
        out["log_loss"] = m.log_loss(y, proba, labels=classes)
    return {k: float(v) for k, v in out.items()}


def regression_metrics(y: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    y, predicted = np.asarray(y, dtype=float), np.asarray(predicted, dtype=float)
    out = {
        "r2": m.r2_score(y, predicted) if len(y) > 1 else float("nan"),
        "rmse": m.root_mean_squared_error(y, predicted),
        "mae": m.mean_absolute_error(y, predicted),
        "median_ae": m.median_absolute_error(y, predicted),
    }
    # Percentage error explodes near zero, so report it only where it is meaningful.
    if np.abs(y).min() > 0.01 * np.abs(y).mean():
        out["mape"] = m.mean_absolute_percentage_error(y, predicted)
    return {k: float(v) for k, v in out.items()}


def bootstrap_interval(
    score: Callable[[np.ndarray], float], n: int, repeats: int = 300, level: float = 0.95
) -> tuple[float, float]:
    """Percentile interval of ``score(row_indices)`` over resampled test rows."""
    rng = np.random.default_rng(config.RANDOM_STATE)
    values = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _ in range(repeats):
            try:
                values.append(score(rng.integers(0, n, n)))
            except ValueError:  # a resample that lost a class
                continue
    values = [v for v in values if np.isfinite(v)]
    if len(values) < repeats / 2:
        return float("nan"), float("nan")
    tail = (1 - level) / 2
    return float(np.quantile(values, tail)), float(np.quantile(values, 1 - tail))


@dataclass
class FitDiagnosis:
    """Plain-language reading of train, cross-validation and test scores."""

    level: str  # "good", "warning" or "critical"
    message: str


def diagnose_fit(train: float, cv: float, cv_std: float, test: float, baseline: float, low: float) -> FitDiagnosis:
    if not np.isfinite(low) or low <= baseline:
        return FitDiagnosis(
            "critical",
            "The model does not reliably beat a naive guess on unseen rows. Do not use it for decisions: "
            "these columns may simply not contain the answer.",
        )
    if cv - test > max(0.10, 3 * cv_std):
        return FitDiagnosis(
            "warning", "The test score is well below cross-validation, a sign of overfitting or of unusual test rows."
        )
    if train - cv > 0.20:
        return FitDiagnosis(
            "warning",
            "The model fits its training rows much better than new ones, so it is partly memorising. "
            "The cross-validation and test scores agree, and those are the numbers to rely on.",
        )
    return FitDiagnosis(
        "good", "Training, cross-validation and test scores are consistent, with no sign of overfitting."
    )
