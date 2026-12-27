"""Detect when new data no longer resembles the training data."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from autods import config
from autods.analysis.task_detection import CLUSTERING
from autods.data import types as t
from autods.ml.persistence import ModelBundle
from autods.ml.predict import align_columns

STABLE, MODERATE, MAJOR = "stable", "moderate", "major"


@dataclass
class DriftReport:
    table: pd.DataFrame  # one row per feature, plus the model's predictions
    level: str
    message: str
    reference: pd.DataFrame
    current: pd.DataFrame


def population_stability_index(reference: np.ndarray, current: np.ndarray) -> float:
    """PSI between two count vectors over the same bins."""
    # Half a count per bin avoids infinite terms for empty bins.
    p = (reference + 0.5) / (reference.sum() + 0.5 * len(reference))
    q = (current + 0.5) / (current.sum() + 0.5 * len(current))
    return float(((q - p) * np.log(q / p)).sum())


def _numeric_drift(a: pd.Series, b: pd.Series) -> tuple[float, float, str]:
    edges = np.unique(a.quantile(np.linspace(0, 1, 11)).to_numpy(dtype=float))
    if len(edges) < 3:  # nearly constant in training
        edges = np.unique([a.min(), a.max()])
    inner = edges[1:-1] if len(edges) > 2 else edges
    bins = [-np.inf, *inner, np.inf]
    psi = population_stability_index(np.histogram(a, bins)[0], np.histogram(b, bins)[0])
    return psi, float(stats.ks_2samp(a, b).pvalue), "Kolmogorov-Smirnov"


def _category_drift(a: pd.Series, b: pd.Series) -> tuple[float, float, str]:
    a, b = a.astype(str), b.astype(str)
    common = a.value_counts().index[:20]
    a, b = a.where(a.isin(common), "(other)"), b.where(b.isin(common), "(other)")
    levels = sorted(set(a) | set(b))
    counts = np.array([[(s == level).sum() for level in levels] for s in (a, b)])
    p_value = float(stats.chi2_contingency(counts).pvalue) if len(levels) > 1 else 1.0
    return population_stability_index(counts[0], counts[1]), p_value, "Chi-square"


def _compare(name: str, kind: str, a: pd.Series, b: pd.Series) -> dict[str, object]:
    gap_a, gap_b = a.isna().mean(), b.isna().mean()
    a, b = a.dropna(), b.dropna()
    row = {"feature": name, "type": kind, "psi": np.nan, "p_value": np.nan, "test": "–"}
    if len(a) >= 10 and len(b) >= 10:
        if kind == t.DATETIME:
            a, b = a.astype("int64"), b.astype("int64")
        compare = _numeric_drift if kind in (t.NUMERIC, t.DATETIME) else _category_drift
        row["psi"], row["p_value"], row["test"] = compare(a, b)
    row["missing_before"], row["missing_now"] = round(float(gap_a), 3), round(float(gap_b), 3)
    return row


def detect_drift(bundle: ModelBundle, df: pd.DataFrame) -> DriftReport:
    """Compare each feature, and the predictions, with the training sample.

    A feature is flagged only when the change is both large (PSI) and unlikely to
    be chance (p-value with Holm's correction), so small uploads do not raise
    false alarms.
    """
    if len(df) < config.DRIFT_MIN_ROWS:
        raise ValueError(f"Drift detection needs at least {config.DRIFT_MIN_ROWS} rows; this file has {len(df)}.")
    data, _ = align_columns(df, bundle.features)
    data = data.reindex(columns=bundle.features)
    schema = {f: bundle.schema[f] for f in bundle.features}
    current, reference = t.convert_frame(data, schema), bundle.reference[bundle.features]
    rows = [_compare(f, schema[f].kind, reference[f], current[f]) for f in bundle.features if schema[f].kind != t.TEXT]
    before = pd.Series(bundle.model.predict(reference))
    now = pd.Series(bundle.model.predict(data))
    numeric = pd.api.types.is_float_dtype(before) and bundle.task != CLUSTERING
    rows.append(_compare("(model predictions)", t.NUMERIC if numeric else t.CATEGORICAL, before, now))

    table = pd.DataFrame(rows)
    p_values = table["p_value"].fillna(1.0).to_numpy()
    order = p_values.argsort()
    adjusted = np.minimum(1, np.maximum.accumulate(p_values[order] * np.arange(len(order), 0, -1)))
    table.loc[order, "p_value"] = adjusted
    significant = table["p_value"] < 0.05
    gap = (table["missing_now"] - table["missing_before"]).abs()
    table["drift"] = STABLE
    table.loc[(significant & (table["psi"] >= config.PSI_MODERATE)) | (gap >= 0.10), "drift"] = MODERATE
    table.loc[(significant & (table["psi"] >= config.PSI_MAJOR)) | (gap >= 0.30), "drift"] = MAJOR
    table["importance"] = table["feature"].map(bundle.importance)
    table = table.sort_values("psi", ascending=False, na_position="last").reset_index(drop=True)

    features = table[table["feature"] != "(model predictions)"]
    major, moderate = (features["drift"] == MAJOR).sum(), (features["drift"] == MODERATE).sum()
    if major:
        level, message = (
            MAJOR,
            f"{major} of {len(features)} features changed strongly. Retrain before relying on new predictions.",
        )
    elif moderate:
        level, message = (
            MODERATE,
            f"{moderate} of {len(features)} features changed noticeably. Watch the model's accuracy.",
        )
    else:
        level, message = (
            STABLE,
            "The new data looks like the training data, so the model should behave as it did in testing.",
        )
    return DriftReport(table, level, message, reference, current)
