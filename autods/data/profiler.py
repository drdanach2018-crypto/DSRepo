"""Automatic dataset profiling."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from autods import config
from autods.data import types as t
from autods.data.types import ColumnSchema
from autods.utils.text import fmt, join_names


@dataclass
class DatasetProfile:
    """Everything known about a dataset before any modelling."""

    rows: int
    columns: int
    memory_mb: float
    duplicate_rows: int
    missing_cells: int
    schema: dict[str, ColumnSchema]
    summary: pd.DataFrame  # one row per column
    warnings: list[str] = field(default_factory=list)

    @property
    def missing_fraction(self) -> float:
        return self.missing_cells / max(1, self.rows * self.columns)

    def columns_of(self, *kinds: str) -> list[str]:
        return [name for name, column in self.schema.items() if column.kind in kinds]

    @property
    def kind_counts(self) -> dict[str, int]:
        return pd.Series([c.kind for c in self.schema.values()]).value_counts().to_dict()


def outlier_bounds(values: pd.Series) -> tuple[float, float]:
    """'Far out' Tukey fences; infinite when the column has no spread to judge by."""
    q1, q3 = values.quantile([0.25, 0.75])
    spread = q3 - q1
    if not np.isfinite(spread) or spread == 0:
        return -np.inf, np.inf
    return q1 - config.OUTLIER_IQR_FACTOR * spread, q3 + config.OUTLIER_IQR_FACTOR * spread


def _summarise_column(raw: pd.Series, converted: pd.Series, schema: ColumnSchema) -> dict[str, object]:
    present = converted.dropna()
    row: dict[str, object] = {
        "column": schema.name,
        "type": schema.kind,
        "missing": int(converted.isna().sum()),
        "missing_%": round(100 * converted.isna().mean(), 2),
        "unique": int(present.astype(str).nunique()),
        "example": str(present.iloc[0])[:60] if len(present) else "",
        "outliers": None,
        "skew": None,
        "note": schema.note,
    }
    if schema.kind == t.NUMERIC and len(present) > 2:
        low, high = outlier_bounds(present)
        row["outliers"] = int(((present < low) | (present > high)).sum())
        row["skew"] = round(float(present.skew()), 2) if present.nunique() > 2 else 0.0
    if schema.merged_spellings:
        row["note"] = f"{schema.merged_spellings} inconsistent spellings merged"
    return row


def profile_dataset(df: pd.DataFrame) -> DatasetProfile:
    """Infer types and summarise size, completeness and quality problems."""
    schema = t.infer_schema(df)
    converted = t.convert_frame(df, schema)
    summary = pd.DataFrame([_summarise_column(df[c], converted[c], schema[c]) for c in df.columns])
    summary["outliers"] = summary["outliers"].astype("Int64")
    duplicates = int(df.astype(str).duplicated().sum())
    # Missing cells are counted after conversion so tokens such as "N/A" are included.
    profile = DatasetProfile(
        rows=len(df),
        columns=df.shape[1],
        memory_mb=float(df.memory_usage(deep=True).sum() / 1024**2),
        duplicate_rows=duplicates,
        missing_cells=int(summary["missing"].sum()),
        schema=schema,
        summary=summary,
    )
    profile.warnings = _quality_warnings(profile)
    return profile


def _quality_warnings(profile: DatasetProfile) -> list[str]:
    summary, found = profile.summary, []
    if profile.rows < config.MIN_ROWS_SUPERVISED:
        found.append(f"Only {profile.rows} rows: too few for trustworthy predictive modelling.")
    elif profile.rows < config.MIN_ROWS_RELIABLE:
        found.append(f"Only {profile.rows} rows: expect wide uncertainty around any model score.")
    if profile.duplicate_rows:
        share = profile.duplicate_rows / profile.rows
        found.append(f"{fmt(profile.duplicate_rows)} duplicate rows ({share:.1%}).")
    sparse = summary.loc[summary["missing_%"] > 100 * config.MAX_MISSING_FRACTION, "column"].tolist()
    if sparse:
        found.append(f"Mostly empty columns: {join_names(sparse)}.")
    constant = profile.columns_of(t.CONSTANT)
    if constant:
        found.append(f"Columns with a single value carry no information: {join_names(constant)}.")
    identifiers = profile.columns_of(t.IDENTIFIER)
    if identifiers:
        found.append(f"Identifier columns are not used as predictors: {join_names(identifiers)}.")
    skewed = summary.loc[summary["skew"].astype(float).abs() > 2, "column"].tolist()
    if skewed:
        found.append(f"Strongly skewed columns: {join_names(skewed)}.")
    if profile.columns > profile.rows:
        found.append("There are more columns than rows, so overfitting is likely.")
    return found
