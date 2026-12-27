"""The model-side preprocessing pipeline.

The pipeline starts from *raw* rows, so the exact object that was fitted in
training can be applied to a brand-new file at prediction time.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, OneToOneFeatureMixin, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PowerTransformer, StandardScaler, TargetEncoder
from sklearn.utils.validation import check_is_fitted

from autods import config
from autods.data import types as t
from autods.data.profiler import outlier_bounds
from autods.data.types import ColumnSchema
from autods.utils.text import join_names

LEVEL_SEPARATOR = " = "
PART_SEPARATOR = " · "
MISSING_SUFFIX = " (was missing)"


class SchemaConverter(TransformerMixin, BaseEstimator):
    """Select the expected columns and convert raw values to their learned types."""

    def __init__(self, schema: dict[str, ColumnSchema]):
        self.schema = schema

    def fit(self, X: pd.DataFrame, y: object = None) -> SchemaConverter:
        self.feature_names_in_ = np.asarray(list(self.schema), dtype=object)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self)
        aligned = X.reindex(columns=list(self.schema))
        return t.convert_frame(aligned, self.schema)

    def get_feature_names_out(self, input_features: object = None) -> np.ndarray:
        return self.feature_names_in_


class OutlierClipper(OneToOneFeatureMixin, TransformerMixin, BaseEstimator):
    """Pull extreme values back to the Tukey fences learned on the training rows."""

    def fit(self, X: pd.DataFrame, y: object = None) -> OutlierClipper:
        frame = pd.DataFrame(X)
        bounds = [outlier_bounds(frame[c].dropna().astype(float)) for c in frame.columns]
        self.lower_ = np.array([b[0] for b in bounds])
        self.upper_ = np.array([b[1] for b in bounds])
        self.n_features_in_ = frame.shape[1]
        self.feature_names_in_ = np.asarray(frame.columns, dtype=object)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self)
        frame = pd.DataFrame(X)
        return pd.DataFrame(
            np.clip(frame.to_numpy(dtype=float), self.lower_, self.upper_), columns=frame.columns, index=frame.index
        )


class DateFeatures(TransformerMixin, BaseEstimator):
    """Expand dates into calendar parts and days elapsed; constant parts are skipped."""

    def fit(self, X: pd.DataFrame, y: object = None) -> DateFeatures:
        frame = pd.DataFrame(X)
        self.feature_names_in_ = np.asarray(frame.columns, dtype=object)
        self.origin_ = {c: frame[c].min() for c in frame.columns}
        self.fill_ = {c: frame[c].dropna().median() for c in frame.columns}
        parts = self._expand(frame)
        self.kept_ = [c for c in parts.columns if parts[c].nunique() > 1]
        return self

    def _expand(self, frame: pd.DataFrame) -> pd.DataFrame:
        columns: dict[str, pd.Series] = {}
        for name in frame.columns:
            dates = frame[name].fillna(self.fill_[name])
            stem = f"{name}{PART_SEPARATOR}"
            columns[f"{stem}days elapsed"] = (dates - self.origin_[name]).dt.total_seconds() / 86400
            columns[f"{stem}year"] = dates.dt.year
            columns[f"{stem}month"] = dates.dt.month
            columns[f"{stem}day"] = dates.dt.day
            columns[f"{stem}weekday"] = dates.dt.dayofweek
            columns[f"{stem}hour"] = dates.dt.hour
        return pd.DataFrame(columns, index=frame.index).astype(float).fillna(0.0)

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self)
        return self._expand(pd.DataFrame(X))[self.kept_]

    def get_feature_names_out(self, input_features: object = None) -> np.ndarray:
        return np.asarray(self.kept_, dtype=object)


class NumericImputer(TransformerMixin, BaseEstimator):
    """Median imputation plus a flag for columns that had gaps in training."""

    def fit(self, X: pd.DataFrame, y: object = None) -> NumericImputer:
        frame = pd.DataFrame(X).astype(float)
        self.feature_names_in_ = np.asarray(frame.columns, dtype=object)
        self.medians_ = frame.median().fillna(0.0)
        self.flagged_ = [c for c in frame.columns if frame[c].isna().mean() > 0.01]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self)
        frame = pd.DataFrame(X).astype(float)
        filled = frame.fillna(self.medians_)
        for column in self.flagged_:
            filled[f"{column}{MISSING_SUFFIX}"] = frame[column].isna().astype(float)
        return filled

    def get_feature_names_out(self, input_features: object = None) -> np.ndarray:
        return np.asarray([*self.feature_names_in_, *(f"{c}{MISSING_SUFFIX}" for c in self.flagged_)], dtype=object)


def _level_name(feature: str, level: object) -> str:
    return f"{feature}{LEVEL_SEPARATOR}{level}"


def _text_column(frame: pd.DataFrame) -> np.ndarray:
    return frame.iloc[:, 0].fillna("").astype(str).to_numpy()


class TextFeatures(TransformerMixin, BaseEstimator):
    """TF-IDF features for one free-text column."""

    def __init__(self, max_features: int = 100):
        self.max_features = max_features

    def fit(self, X: pd.DataFrame, y: object = None) -> TextFeatures:
        self.name_ = str(pd.DataFrame(X).columns[0])
        self.feature_names_in_ = np.asarray([self.name_], dtype=object)
        self.vectorizer_ = TfidfVectorizer(max_features=self.max_features, stop_words="english", min_df=2)
        try:
            self.vectorizer_.fit(_text_column(pd.DataFrame(X)))
            self.words_ = list(self.vectorizer_.get_feature_names_out())
        except ValueError:  # nothing but stop words or unique tokens
            self.words_ = []
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        check_is_fitted(self)
        if not self.words_:
            return np.zeros((len(X), 0))
        return self.vectorizer_.transform(_text_column(pd.DataFrame(X))).toarray()

    def get_feature_names_out(self, input_features: object = None) -> np.ndarray:
        return np.asarray([f"{self.name_}{PART_SEPARATOR}'{w}'" for w in self.words_], dtype=object)


@dataclass
class PreprocessingPlan:
    """Which treatment each feature receives, and why."""

    schema: dict[str, ColumnSchema]
    numeric: list[str] = field(default_factory=list)
    clip: list[str] = field(default_factory=list)
    power: list[str] = field(default_factory=list)
    one_hot: list[str] = field(default_factory=list)
    target_encode: list[str] = field(default_factory=list)
    dates: list[str] = field(default_factory=list)
    text: list[str] = field(default_factory=list)
    decisions: list[tuple[str, str, str]] = field(default_factory=list)

    @property
    def features(self) -> list[str]:
        return list(self.schema)

    def table(self) -> pd.DataFrame:
        return pd.DataFrame(self.decisions, columns=["step", "columns", "why"])


def plan_preprocessing(
    data: pd.DataFrame,
    schema: dict[str, ColumnSchema],
    features: list[str],
    supervised: bool = True,
    handle_outliers: bool = True,
) -> PreprocessingPlan:
    """Choose treatments from each feature's type, skew, outliers and cardinality."""
    plan = PreprocessingPlan(schema={f: schema[f] for f in features})
    for name in features:
        kind = schema[name].kind
        if kind == t.NUMERIC:
            plan.numeric.append(name)
            values = data[name].dropna()
            if values.nunique() <= 10:
                continue  # few distinct values: codes or counts, not a continuous scale
            low, high = outlier_bounds(values)
            extreme = ((values < low) | (values > high)).mean()
            if abs(values.skew()) > config.SKEW_THRESHOLD:
                plan.power.append(name)
            elif handle_outliers and extreme > config.OUTLIER_CLIP_MIN_FRACTION:
                plan.clip.append(name)
        elif kind in (t.CATEGORICAL, t.BOOLEAN):
            wide = data[name].nunique() > config.ONE_HOT_MAX_LEVELS
            (plan.target_encode if wide and supervised else plan.one_hot).append(name)
        elif kind == t.DATETIME:
            plan.dates.append(name)
        elif kind == t.TEXT:
            plan.text.append(name)

    gaps = [f for f in features if data[f].isna().any()]
    notes = [
        (
            "Fill gaps",
            [g for g in gaps if g in plan.numeric],
            "Median, which resists outliers, plus a 'was missing' flag",
        ),
        (
            "Fill gaps",
            [g for g in gaps if g in plan.one_hot + plan.target_encode],
            "'Missing' becomes its own category",
        ),
        ("Clip outliers", plan.clip, f"Values beyond {config.OUTLIER_IQR_FACTOR:g} × IQR are pulled back to the fence"),
        ("Yeo-Johnson transform", plan.power, "Strong skew; the transform also tames outliers"),
        ("Standardise", plan.numeric, "Zero mean and unit variance; skipped for tree models, which ignore scale"),
        ("One-hot encode", plan.one_hot, "Few categories; levels under 1% are grouped as 'infrequent'"),
        (
            "Target encode",
            plan.target_encode,
            f"More than {config.ONE_HOT_MAX_LEVELS} categories; cross-fitted to avoid leakage",
        ),
        ("Extract date parts", plan.dates, "Year, month, day, weekday, hour and days elapsed"),
        ("TF-IDF on text", plan.text, "Up to 100 informative words per column"),
    ]
    plan.decisions = [(step, join_names(columns, 8), why) for step, columns, why in notes if columns]
    return plan


def build_preprocessor(plan: PreprocessingPlan, scale: bool, target_type: str = "auto") -> Pipeline:
    """Build an unfitted transformer from raw rows to a dense numeric matrix.

    ``scale=False`` leaves numbers in their own units for tree models, which
    neither need scaling nor benefit from monotone transforms.
    ``target_type`` is 'binary', 'multiclass' or 'continuous' (for target encoding).
    """
    blocks: list[tuple[str, object, list[str]]] = []

    def numeric(*extra: tuple[str, object]) -> Pipeline:
        steps = [("impute", NumericImputer()), *extra]
        if scale:
            steps.append(("scale", StandardScaler()))
        return Pipeline(steps)

    special = set(plan.clip) | set(plan.power) if scale else set()
    plain = [c for c in plan.numeric if c not in special]
    if plain:
        blocks.append(("numeric", numeric(), plain))
    if scale and plan.clip:
        blocks.append(("clipped", Pipeline([("clip", OutlierClipper()), *numeric().steps]), plan.clip))
    if scale and plan.power:
        blocks.append(("power", numeric(("power", PowerTransformer(standardize=False))), plan.power))
    if plan.one_hot:
        encoder = OneHotEncoder(
            handle_unknown="infrequent_if_exist",
            min_frequency=0.01,
            drop="if_binary",
            sparse_output=False,
            feature_name_combiner=_level_name,
        )
        fill = SimpleImputer(strategy="constant", fill_value="Missing", missing_values=None)
        blocks.append(("one_hot", Pipeline([("fill", fill), ("encode", encoder)]), plan.one_hot))
    if plan.target_encode:
        fill = SimpleImputer(strategy="constant", fill_value="Missing", missing_values=None)
        encoder = TargetEncoder(target_type=target_type, random_state=config.RANDOM_STATE)
        steps = [("fill", fill), ("encode", encoder)]
        if scale:
            steps.append(("scale", StandardScaler()))
        blocks.append(("target_encode", Pipeline(steps), plan.target_encode))
    if plan.dates:
        steps = [("parts", DateFeatures())]
        if scale:
            steps.append(("scale", StandardScaler()))
        blocks.append(("dates", Pipeline(steps), plan.dates))
    for position, column in enumerate(plan.text):
        blocks.append((f"text_{position}", TextFeatures(), [column]))

    columns = ColumnTransformer(blocks, remainder="drop", sparse_threshold=0, verbose_feature_names_out=False)
    return Pipeline([("convert", SchemaConverter(plan.schema)), ("columns", columns)])


def encoded_names(preprocessor: Pipeline) -> list[str]:
    """Names of the columns the fitted preprocessor produces."""
    return [str(n) for n in preprocessor.named_steps["columns"].get_feature_names_out()]


def source_feature(encoded: str, features: list[str]) -> str:
    """Map an encoded column back to the original column it came from."""
    if encoded in features:
        return encoded
    matches = [
        f
        for f in features
        if encoded.startswith((f + LEVEL_SEPARATOR, f + PART_SEPARATOR, f + "_")) or encoded == f + MISSING_SUFFIX
    ]
    return max(matches, key=len) if matches else encoded
