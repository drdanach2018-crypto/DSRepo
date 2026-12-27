"""Exploratory statistics that adapt to the column types present."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

from autods.data import types as t
from autods.data.types import ColumnSchema
from autods.utils.text import fmt

MAX_ASSOCIATION_COLUMNS = 40
SAMPLE_ROWS = 10_000


@dataclass
class EDAResult:
    numeric: pd.DataFrame
    categorical: pd.DataFrame
    dates: pd.DataFrame
    correlation: pd.DataFrame  # Spearman, numeric columns only
    associations: pd.DataFrame  # ranked pairs across all types
    insights: list[str] = field(default_factory=list)


def _columns(schema: dict[str, ColumnSchema], data: pd.DataFrame, *kinds: str) -> list[str]:
    return [c for c in data.columns if c in schema and schema[c].kind in kinds]


def numeric_summary(data: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Location, spread, shape and a normality verdict for each numeric column."""
    rows = []
    for column in columns:
        values = data[column].dropna()
        if values.empty:
            continue
        normal = "–"
        if len(values) >= 20 and values.nunique() > 10:
            # With thousands of rows any tiny deviation is "significant", so test a sample.
            sample = values.sample(min(len(values), 500), random_state=0)
            normal = "plausible" if stats.normaltest(sample).pvalue > 0.05 else "no"
        q1, median, q3 = values.quantile([0.25, 0.5, 0.75])
        rows.append(
            {
                "column": column,
                "count": len(values),
                "mean": values.mean(),
                "std": values.std(),
                "min": values.min(),
                "25%": q1,
                "median": median,
                "75%": q3,
                "max": values.max(),
                "skew": values.skew() if values.nunique() > 2 else 0.0,
                "kurtosis": values.kurt() if values.nunique() > 2 else 0.0,
                "normal?": normal,
            }
        )
    return pd.DataFrame(rows)


def categorical_summary(data: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Cardinality, dominant level and balance of each categorical column."""
    rows = []
    for column in columns:
        counts = data[column].value_counts()
        if counts.empty:
            continue
        shares = counts / counts.sum()
        entropy = float(-(shares * np.log2(shares)).sum())
        rows.append(
            {
                "column": column,
                "count": int(counts.sum()),
                "categories": len(counts),
                "most common": str(counts.index[0]),
                "share": float(shares.iloc[0]),
                "rarest": str(counts.index[-1]),
                "balance": entropy / np.log2(len(counts)) if len(counts) > 1 else 0.0,
            }
        )
    return pd.DataFrame(rows)


def date_summary(data: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    rows = [
        {
            "column": c,
            "first": data[c].min(),
            "last": data[c].max(),
            "span (days)": (data[c].max() - data[c].min()).days,
            "distinct": data[c].nunique(),
        }
        for c in columns
        if data[c].notna().any()
    ]
    return pd.DataFrame(rows)


def cramers_v(a: pd.Series, b: pd.Series) -> tuple[float, float]:
    """Bias-corrected Cramér's V and the chi-square p-value."""
    table = pd.crosstab(a, b)
    if min(table.shape) < 2:
        return 0.0, 1.0
    chi2, p, _, _ = stats.chi2_contingency(table)
    n, (r, k) = table.to_numpy().sum(), table.shape
    phi2 = max(0.0, chi2 / n - (k - 1) * (r - 1) / (n - 1))
    denominator = min(k - (k - 1) ** 2 / (n - 1), r - (r - 1) ** 2 / (n - 1)) - 1
    return (float(np.sqrt(phi2 / denominator)) if denominator > 0 else 0.0), float(p)


def correlation_ratio(categories: pd.Series, values: pd.Series) -> tuple[float, float]:
    """Correlation ratio (eta) and the Kruskal-Wallis p-value."""
    groups = [g.to_numpy() for _, g in values.groupby(categories.to_numpy()) if len(g) > 1]
    if len(groups) < 2:
        return 0.0, 1.0
    pooled = np.concatenate(groups)
    total = ((pooled - pooled.mean()) ** 2).sum()
    if total == 0:
        return 0.0, 1.0
    between = sum(len(g) * (g.mean() - pooled.mean()) ** 2 for g in groups)
    return float(np.sqrt(between / total)), float(stats.kruskal(*groups).pvalue)


def association(data: pd.DataFrame, a: str, b: str, schema: dict[str, ColumnSchema]) -> tuple[str, float, float]:
    """(method, strength, p-value) using the measure that suits the two column types."""
    pair = data[[a, b]].dropna()
    if len(pair) < 10 or pair[a].nunique() < 2 or pair[b].nunique() < 2:
        return "–", 0.0, 1.0
    a_numeric, b_numeric = schema[a].kind == t.NUMERIC, schema[b].kind == t.NUMERIC
    if a_numeric and b_numeric:
        result = stats.spearmanr(pair[a], pair[b])
        return "Spearman", float(result.statistic), float(result.pvalue)
    if a_numeric or b_numeric:
        category, value = (b, a) if a_numeric else (a, b)
        return "Correlation ratio", *correlation_ratio(pair[category], pair[value])
    return "Cramér's V", *cramers_v(pair[a], pair[b])


def ranked_associations(data: pd.DataFrame, schema: dict[str, ColumnSchema], target: str | None = None) -> pd.DataFrame:
    """All pairs (or only pairs with ``target``), strongest first, with Holm-adjusted p-values."""
    usable = [
        c
        for c in _columns(schema, data, t.NUMERIC, t.CATEGORICAL, t.BOOLEAN)
        if schema[c].kind == t.NUMERIC or data[c].nunique() <= 50
    ]
    if target is None:
        usable = usable[:MAX_ASSOCIATION_COLUMNS]
        pairs = [(a, b) for i, a in enumerate(usable) for b in usable[i + 1 :]]
    else:
        pairs = [(c, target) for c in usable if c != target] if target in usable else []
    sample = data.sample(min(len(data), SAMPLE_ROWS), random_state=0) if len(data) > SAMPLE_ROWS else data
    rows = [(a, b, *association(sample, a, b, schema)) for a, b in pairs]
    table = pd.DataFrame(rows, columns=["feature A", "feature B", "method", "strength", "p-value"])
    if table.empty:
        return table.assign(significant=[])
    order = table["p-value"].fillna(1.0).to_numpy().argsort()
    raw = table["p-value"].fillna(1.0).to_numpy()[order]
    adjusted = np.minimum(1, np.maximum.accumulate(raw * np.arange(len(raw), 0, -1)))
    table.loc[order, "p-value"] = adjusted
    table["significant"] = table["p-value"] < 0.05
    return table.sort_values("strength", key=lambda s: s.abs(), ascending=False).reset_index(drop=True)


def run_eda(data: pd.DataFrame, schema: dict[str, ColumnSchema]) -> EDAResult:
    """Compute every summary that applies to this dataset."""
    numeric_columns = _columns(schema, data, t.NUMERIC)
    category_columns = _columns(schema, data, t.CATEGORICAL, t.BOOLEAN)
    date_columns = _columns(schema, data, t.DATETIME)
    result = EDAResult(
        numeric=numeric_summary(data, numeric_columns),
        categorical=categorical_summary(data, category_columns),
        dates=date_summary(data, date_columns),
        correlation=data[numeric_columns].corr(method="spearman") if len(numeric_columns) > 1 else pd.DataFrame(),
        associations=ranked_associations(data, schema),
    )
    result.insights = _insights(data, result)
    return result


def _insights(data: pd.DataFrame, result: EDAResult) -> list[str]:
    notes: list[str] = []
    strong = result.associations
    if not strong.empty:
        strong = strong[strong["significant"] & (strong["strength"].abs() >= 0.3)]
        for row in strong.head(4).itertuples(index=False):
            direction = ""
            if row.method == "Spearman":
                direction = " (they rise together)" if row.strength > 0 else " (one falls as the other rises)"
            notes.append(f"{row[0]} and {row[1]} are related: {row.method} {row.strength:.2f}{direction}.")
        if strong.empty:
            notes.append("No pair of columns shows a relationship stronger than 0.3.")
        redundant = result.associations[
            (result.associations["method"] == "Spearman") & (result.associations["strength"].abs() > 0.95)
        ]
        if len(redundant):
            row = redundant.iloc[0]
            notes.append(
                f"{row['feature A']} and {row['feature B']} are nearly interchangeable, so one may be redundant."
            )
    if not result.numeric.empty:
        skewed = result.numeric[result.numeric["skew"].abs() > 1]
        for row in skewed.sort_values("skew", key=abs, ascending=False).head(2).itertuples():
            side = "high" if row.skew > 0 else "low"
            notes.append(
                f"{row.column} has a long tail of {side} values (skew {row.skew:.1f}); its median is {fmt(row.median)} and its mean {fmt(row.mean)}."
            )
    if not result.categorical.empty:
        for row in result.categorical[result.categorical["share"] > 0.9].head(2).itertuples():
            notes.append(f"{row.column} is {row.share:.0%} '{row[4]}', so it varies little.")
    gaps = data.isna().mean().sort_values(ascending=False)
    if len(gaps) and gaps.iloc[0] > 0.05:
        notes.append(f"{gaps.index[0]} has the most gaps ({gaps.iloc[0]:.0%} missing).")
    return notes
