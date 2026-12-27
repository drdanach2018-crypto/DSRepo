"""Validate a new dataset against a saved model, then score it."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from autods import config
from autods.analysis.task_detection import CLASSIFICATION, CLUSTERING, REGRESSION
from autods.data import types as t
from autods.ml import evaluation as ev
from autods.ml.persistence import ModelBundle
from autods.utils.text import join_names


@dataclass
class ValidationReport:
    checks: pd.DataFrame  # one row per expected feature
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    renamed: dict[str, str] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.errors


@dataclass
class PredictionResult:
    table: pd.DataFrame  # the uploaded rows plus prediction columns
    validation: ValidationReport
    metrics: dict[str, float] | None = None  # when the new data includes the true target


def _normalise(name: str) -> str:
    return "".join(ch for ch in str(name).lower() if ch.isalnum())


def align_columns(df: pd.DataFrame, expected: list[str]) -> tuple[pd.DataFrame, dict[str, str]]:
    """Rename columns that differ from an expected name only in case or punctuation."""
    spare = {_normalise(c): c for c in df.columns if c not in expected}
    renamed = {spare[_normalise(e)]: e for e in expected if e not in df.columns and _normalise(e) in spare}
    return df.rename(columns=renamed), renamed


def validate(bundle: ModelBundle, df: pd.DataFrame) -> ValidationReport:
    """Compare new data with what the model was trained on."""
    data, renamed = align_columns(df, bundle.features)
    rows, errors, warnings = [], [], []
    for feature in bundle.features:
        schema = bundle.schema[feature]
        if feature not in data.columns:
            rows.append((feature, schema.kind, "missing", "Column not found; filled with the training default"))
            continue
        raw = data[feature]
        converted = t.convert_column(raw, schema)
        unreadable = int((converted.isna() & raw.notna()).sum())
        reference = bundle.reference[feature] if feature in bundle.reference else pd.Series(dtype=object)
        if raw.notna().any() and unreadable > 0.5 * raw.notna().sum():
            rows.append((feature, schema.kind, "wrong type", f"{unreadable} values are not {schema.kind}"))
        elif schema.kind in (t.CATEGORICAL, t.BOOLEAN):
            unseen = sorted(set(converted.dropna().astype(str)) - set(reference.dropna().astype(str)))
            detail = f"New categories: {join_names(unseen)}" if unseen else ""
            rows.append((feature, schema.kind, "new categories" if unseen else "ok", detail))
        elif schema.kind == t.NUMERIC and reference.notna().any():
            low, high = reference.min(), reference.max()
            outside = float(((converted < low) | (converted > high)).mean())
            detail = f"{outside:.0%} of rows lie outside the training range" if outside > 0.05 else ""
            rows.append((feature, schema.kind, "out of range" if outside > 0.05 else "ok", detail))
        else:
            rows.append((feature, schema.kind, "ok", ""))
    checks = pd.DataFrame(rows, columns=["feature", "expected type", "status", "detail"])

    bad = checks[checks["status"].isin(["missing", "wrong type"])]["feature"].tolist()
    if len(df) == 0:
        errors.append("The file has no rows.")
    if bad:
        weights = bundle.importance or dict.fromkeys(bundle.features, 1.0)
        total = sum(max(0.0, weights.get(f, 0.0)) for f in bundle.features) or 1.0
        lost = sum(max(0.0, weights.get(f, 0.0)) for f in bad) / total
        message = (
            f"Missing or unreadable features: {join_names(bad)}, which carry {lost:.0%} of the model's importance."
        )
        if lost > 0.5 or len(bad) == len(bundle.features):
            errors.append(message + " Predictions would be meaningless.")
        else:
            warnings.append(message + " They are filled with training defaults, so expect weaker predictions.")
    for status, text in (
        ("new categories", "Categories never seen in training"),
        ("out of range", "Values beyond the training range"),
    ):
        names = checks.loc[checks["status"] == status, "feature"].tolist()
        if names:
            warnings.append(f"{text}: {join_names(names)}.")
    if renamed:
        warnings.append("Matched by similar name: " + join_names([f"{a} → {b}" for a, b in renamed.items()]) + ".")
    return ValidationReport(checks, errors, warnings, renamed)


def _free_name(name: str, taken: pd.Index) -> str:
    while name in taken:
        name += "_"
    return name


def predict(bundle: ModelBundle, df: pd.DataFrame) -> PredictionResult:
    """Score new rows. Raises ``ValueError`` when validation finds a blocking problem."""
    report = validate(bundle, df)
    if not report.ok:
        raise ValueError(" ".join(report.errors))
    data, _ = align_columns(df, bundle.features)
    inputs = data.reindex(columns=bundle.features)
    table = df.copy()

    if bundle.task == CLUSTERING:
        table[_free_name("cluster", table.columns)] = bundle.model.predict(inputs)
        return PredictionResult(table, report)

    predicted = np.asarray(bundle.model.predict(inputs))
    table[_free_name(f"predicted_{bundle.target}", table.columns)] = predicted
    probabilities = None
    if bundle.task == CLASSIFICATION:
        probabilities = bundle.model.predict_proba(inputs)
        table[_free_name("confidence", table.columns)] = probabilities.max(axis=1).round(4)
        if len(bundle.classes) <= 10:
            for i, label in enumerate(bundle.model.classes_):
                table[_free_name(f"probability_{label}", table.columns)] = probabilities[:, i].round(4)
    elif bundle.interval_radius is not None:
        table[_free_name("lower_90", table.columns)] = predicted - bundle.interval_radius
        table[_free_name("upper_90", table.columns)] = predicted + bundle.interval_radius
    return PredictionResult(table, report, _score_if_labelled(bundle, df, predicted, probabilities))


def _score_if_labelled(
    bundle: ModelBundle, df: pd.DataFrame, predicted: np.ndarray, probabilities: np.ndarray | None
) -> dict[str, float] | None:
    """Real metrics when the new file already contains the answers."""
    if bundle.target not in df.columns:
        return None
    truth = t.convert_column(df[bundle.target], bundle.schema[bundle.target])
    known = truth.notna().to_numpy()
    if known.sum() < 10:
        return None
    if bundle.task == REGRESSION:
        return ev.regression_metrics(truth[known].to_numpy(dtype=float), predicted[known])
    classes = list(bundle.model.classes_)
    if isinstance(classes[0], (int, np.integer)):
        truth = truth.where(truth.isna(), truth.round())
    elif bundle.schema[bundle.target].kind == t.NUMERIC:
        truth = truth.map(lambda v: f"{v:g}")
    known = known & truth.isin(classes).to_numpy()
    if known.sum() < 10:
        return None
    labels = truth[known].astype(type(classes[0])).to_numpy()
    return ev.classification_metrics(labels, predicted[known], probabilities[known], classes, bundle.positive_class)


def reference_sample(X: pd.DataFrame) -> pd.DataFrame:
    """The training rows kept inside a bundle for range checks and drift detection."""
    return X.sample(min(len(X), config.DRIFT_REFERENCE_ROWS), random_state=config.RANDOM_STATE).reset_index(drop=True)
