"""Decide which kind of analysis suits a dataset, and refuse when none does."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import cross_val_score
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from autods import config
from autods.data import types as t
from autods.data.types import ColumnSchema
from autods.utils.text import join_names, name_tokens

CLASSIFICATION = "classification"
REGRESSION = "regression"
CLUSTERING = "clustering"
FORECASTING = "forecasting"
EXPLORATION = "exploration"

_GENERIC_TARGET_WORDS = {"target", "label", "class", "outcome", "y", "response", "result", "output"}
_DOMAIN_TARGET_WORDS = {
    "churn", "churned", "default", "defaulted", "survived", "survival", "price", "salary", "wage", "sales", "demand",
    "diagnosis", "disease", "fraud", "species", "quality", "risk", "revenue", "cost", "charges", "income", "profit",
    "approved", "converted", "purchased", "grade", "score", "rating", "attrition", "status", "yield", "value",
    "consumption", "passengers", "exited", "spam", "sentiment",
}  # fmt: skip

_FREQUENCIES = [  # (pandas alias, days, label, seasonal period)
    ("min", 1 / 1440, "minute", 60),
    ("h", 1 / 24, "hourly", 24),
    ("D", 1.0, "daily", 7),
    ("B", 1.4, "business-day", 5),
    ("W", 7.0, "weekly", 52),
    ("MS", 30.44, "monthly", 12),
    ("QS", 91.3, "quarterly", 4),
    ("YS", 365.25, "yearly", 1),
]


@dataclass
class TargetCandidate:
    column: str
    task: str
    score: float
    skill: float | None  # how much better than guessing a quick model does (0 to 1)
    reasons: list[str]
    plausible: bool = False  # its name, or a category in last position, suggests an outcome


@dataclass
class TimeSeriesCandidate:
    date_column: str
    value_columns: list[str]
    frequency: str
    label: str
    season: int
    periods: int
    rows_per_period: float

    @property
    def one_row_per_period(self) -> bool:
        return self.rows_per_period <= 1.05


@dataclass
class TargetAssessment:
    """Whether a target can be modelled, and what to watch for."""

    column: str
    task: str
    blockers: list[str] = field(default_factory=list)
    cautions: list[str] = field(default_factory=list)
    leaking: list[str] = field(default_factory=list)
    group_column: str | None = None

    @property
    def feasible(self) -> bool:
        return not self.blockers


@dataclass
class TaskReport:
    recommended: str
    target: str | None
    explanation: list[str]
    candidates: list[TargetCandidate]
    time_series: TimeSeriesCandidate | None
    clustering_ok: bool
    clustering_note: str

    def candidate_table(self) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "column": c.column,
                    "task": c.task,
                    "score": round(c.score, 2),
                    "quick-model skill": None if c.skill is None else round(c.skill, 2),
                    "why": "; ".join(c.reasons),
                }
                for c in self.candidates
            ]
        )


def target_task(values: pd.Series, schema: ColumnSchema) -> str | None:
    """Classification, regression, or None when the column cannot be a target."""
    if schema.kind in (t.CATEGORICAL, t.BOOLEAN):
        return CLASSIFICATION
    if schema.kind != t.NUMERIC:
        return None
    present = values.dropna()
    levels = present.nunique()
    if levels == 2 or (schema.is_integer and levels <= 10 and len(present) / max(levels, 1) >= 20):
        return CLASSIFICATION
    return REGRESSION


def predictor_columns(data: pd.DataFrame, schema: dict[str, ColumnSchema], target: str | None = None) -> list[str]:
    """Columns that may be used as model inputs."""
    return [c for c in data.columns if c != target and c in schema and schema[c].kind in t.FEATURE_KINDS]


def _quick_matrix(data: pd.DataFrame, schema: dict[str, ColumnSchema], columns: list[str]) -> pd.DataFrame:
    """A crude numeric view, good enough for a fast tree-based probe."""
    out: dict[str, np.ndarray] = {}
    for column in columns:
        kind = schema[column].kind
        if kind == t.NUMERIC:
            out[column] = data[column].fillna(data[column].median()).to_numpy(dtype=float)
        elif kind == t.DATETIME:
            out[column] = data[column].astype("int64").to_numpy(dtype=float)
        elif kind in (t.CATEGORICAL, t.BOOLEAN):
            out[column] = pd.factorize(data[column])[0].astype(float)
    return pd.DataFrame(out).fillna(0.0)


def _probe_sample(
    data: pd.DataFrame, target: str, task: str, rows: int = 1500
) -> tuple[pd.DataFrame, np.ndarray, int] | None:
    frame = data[data[target].notna()]
    if task == CLASSIFICATION:
        counts = frame[target].value_counts()
        frame = frame[frame[target].isin(counts[counts >= 3].index)]
    if len(frame) < 30 or frame[target].nunique() < 2:
        return None
    frame = frame.sample(min(rows, len(frame)), random_state=config.RANDOM_STATE)
    y = pd.factorize(frame[target])[0] if task == CLASSIFICATION else frame[target].to_numpy(dtype=float)
    if task == CLASSIFICATION and np.bincount(y).min() < 3:
        return None
    return frame, y, len(np.unique(y))


def _skill(model: object, X: pd.DataFrame, y: np.ndarray, task: str, levels: int) -> float:
    scoring = "balanced_accuracy" if task == CLASSIFICATION else "r2"
    score = float(np.mean(cross_val_score(model, X, y, cv=3, scoring=scoring)))
    if task == CLASSIFICATION:
        score = (score - 1 / levels) / (1 - 1 / levels)
    return max(0.0, score)


def quick_skill(data: pd.DataFrame, schema: dict[str, ColumnSchema], target: str, task: str) -> float | None:
    """Skill above guessing of a small random forest, or None if it cannot be probed."""
    probe = _probe_sample(data, target, task)
    if probe is None:
        return None
    frame, y, levels = probe
    X = _quick_matrix(frame, schema, predictor_columns(data, schema, target))
    if X.shape[1] == 0:
        return None
    forest = RandomForestClassifier if task == CLASSIFICATION else RandomForestRegressor
    model = forest(n_estimators=40, max_depth=8, random_state=config.RANDOM_STATE, n_jobs=1)
    return _skill(model, X, y, task, levels)


def find_leaks(data: pd.DataFrame, schema: dict[str, ColumnSchema], target: str, task: str) -> list[str]:
    """Features that predict the target almost perfectly on their own."""
    probe = _probe_sample(data, target, task)
    if probe is None:
        return []
    frame, y, levels = probe
    X = _quick_matrix(frame, schema, predictor_columns(data, schema, target))
    tree = DecisionTreeClassifier if task == CLASSIFICATION else DecisionTreeRegressor
    model = tree(min_samples_leaf=2, random_state=config.RANDOM_STATE)
    return [c for c in X.columns if _skill(model, X[[c]], y, task, levels) >= config.LEAKAGE_SCORE]


def _name_score(column: str) -> tuple[float, str | None]:
    tokens = set(name_tokens(column))
    if tokens & _GENERIC_TARGET_WORDS:
        return 3.0, "its name is typical of a target"
    if tokens & _DOMAIN_TARGET_WORDS:
        return 2.0, "its name describes an outcome"
    return 0.0, None


def rank_targets(data: pd.DataFrame, schema: dict[str, ColumnSchema], limit: int = 6) -> list[TargetCandidate]:
    """Score columns as prediction targets from name, position, type and a quick probe."""
    found: list[TargetCandidate] = []
    last_column = next((c for c in reversed(data.columns) if schema[c].kind != t.IDENTIFIER), None)
    for column in data.columns:
        task = target_task(data[column], schema[column])
        if task is None or schema[column].is_year or data[column].nunique() < 2:
            continue
        if task == CLASSIFICATION and data[column].nunique() > config.MAX_CLASSES:
            continue
        score, reason = _name_score(column)
        reasons = [reason] if reason else []
        plausible = bool(reason) or (column == last_column and task == CLASSIFICATION)
        if column == last_column:
            score += 1.5
            reasons.append("it is the last column, where targets are usually placed")
        if data[column].nunique() == 2:
            score += 0.5
            reasons.append("it has two outcomes")
        found.append(TargetCandidate(column, task, score, None, reasons, plausible))
    found = sorted(found, key=lambda c: -c.score)[:limit]
    for candidate in found:
        candidate.skill = quick_skill(data, schema, candidate.column, candidate.task)
        if candidate.skill is not None:
            candidate.score += candidate.skill
            if candidate.skill > 0.1:
                candidate.reasons.append(f"other columns predict it (skill {candidate.skill:.2f})")
            else:
                candidate.reasons.append("other columns barely predict it")
    return sorted(found, key=lambda c: -c.score)


def find_time_series(data: pd.DataFrame, schema: dict[str, ColumnSchema]) -> TimeSeriesCandidate | None:
    """Look for a date column with regular spacing and something numeric to forecast."""
    best: TimeSeriesCandidate | None = None
    for column in data.columns:
        if schema[column].kind == t.DATETIME:
            dates = data[column].dropna()
        elif schema[column].is_year:
            dates = pd.to_datetime(data[column].dropna().astype(int).astype(str), format="%Y")
        else:
            continue
        distinct = pd.Series(np.sort(dates.unique()))
        if len(distinct) < config.MIN_POINTS_FORECAST:
            continue
        gaps = distinct.diff().dropna().dt.total_seconds() / 86400
        typical, average = float(gaps.median()), float(gaps.mean())
        # Business days have a typical gap of 1 but average about 1.4 because of weekends.
        weekdays_only = typical == 1.0 and distinct.dt.dayofweek.max() <= 4
        alias, days, label, season = min(
            _FREQUENCIES, key=lambda f: abs(np.log(f[1] / (1.4 if weekdays_only else typical)))
        )
        if not 0.8 <= (average if weekdays_only else typical) / days <= 1.25:
            continue
        span_periods = (distinct.iloc[-1] - distinct.iloc[0]).total_seconds() / 86400 / days + 1
        if len(distinct) / span_periods < 0.8:
            continue
        values = [c for c in data.columns if c != column and schema[c].kind == t.NUMERIC and data[c].nunique() > 5]
        if not values:
            continue
        values.sort(key=lambda c: -_name_score(c)[0])
        candidate = TimeSeriesCandidate(column, values, alias, label, season, len(distinct), len(dates) / len(distinct))
        if best is None or candidate.rows_per_period < best.rows_per_period:
            best = candidate
    return best


def assess_target(data: pd.DataFrame, schema: dict[str, ColumnSchema], target: str, task: str) -> TargetAssessment:
    """List reasons not to model ``target`` (blockers) and risks to report (cautions)."""
    result = TargetAssessment(target, task)
    values = data[target].dropna()
    predictors = predictor_columns(data, schema, target)
    if len(values) < config.MIN_ROWS_SUPERVISED:
        result.blockers.append(
            f"Only {len(values)} rows have a value for {target}; at least {config.MIN_ROWS_SUPERVISED} are needed."
        )
    if not predictors:
        result.blockers.append("No usable predictor columns remain.")
    if values.nunique() < 2:
        result.blockers.append(f"{target} has a single value, so there is nothing to predict.")
    if task == CLASSIFICATION and not result.blockers:
        counts = values.value_counts()
        kept = counts[counts >= config.MIN_CLASS_SIZE]
        if len(counts) > config.MAX_CLASSES:
            result.blockers.append(f"{target} has {len(counts)} classes, too many to learn reliably.")
        elif len(kept) < 2:
            result.blockers.append(f"Fewer than two classes of {target} have {config.MIN_CLASS_SIZE} or more examples.")
        elif len(kept) < len(counts):
            result.cautions.append(
                f"Classes with under {config.MIN_CLASS_SIZE} examples are left out: "
                f"{join_names([str(c) for c in counts.index.difference(kept.index)])}."
            )
        if counts.min() / counts.sum() < config.IMBALANCE_THRESHOLD and len(counts) == 2:
            result.cautions.append(
                f"Imbalanced classes: '{counts.index[-1]}' is only {counts.iloc[-1] / counts.sum():.1%} of rows, "
                "so accuracy alone would be misleading."
            )
        if schema[target].kind == t.NUMERIC and len(counts) > 2:
            result.cautions.append(
                "The classes are numbers. If their order matters, regression is a reasonable alternative."
            )
    if result.blockers:
        return result

    if len(values) < config.MIN_ROWS_RELIABLE:
        result.cautions.append(f"Only {len(values)} labelled rows, so scores are uncertain.")
    if len(predictors) > len(values) / 5:
        result.cautions.append(f"{len(predictors)} predictors for {len(values)} rows invites overfitting.")
    result.leaking = find_leaks(data, schema, target, task)
    if result.leaking:
        result.cautions.append(
            f"Possible leakage: {join_names(result.leaking)} predicts {target} almost perfectly alone. "
            "Check whether it would really be known at prediction time."
        )
    groups = [c for c in data.columns if schema[c].is_group_key and c != target and data[c].nunique() >= 10]
    if groups:
        result.group_column = groups[0]
        result.cautions.append(
            f"Rows repeat per {groups[0]}, so each {groups[0]} is kept entirely in training or entirely in testing."
        )
    return result


def detect_task(data: pd.DataFrame, schema: dict[str, ColumnSchema]) -> TaskReport:
    """Recommend forecasting, classification, regression, clustering or exploration only."""
    usable = [c for c in predictor_columns(data, schema) if schema[c].kind in (t.NUMERIC, t.CATEGORICAL, t.BOOLEAN)]
    clustering_ok = len(data) >= config.MIN_ROWS_CLUSTERING and len(usable) >= 2
    if clustering_ok:
        clustering_note = f"{len(data):,} rows and {len(usable)} usable columns are enough to look for segments."
    else:
        clustering_note = f"Clustering needs {config.MIN_ROWS_CLUSTERING} rows and two usable columns."

    series = find_time_series(data, schema)
    candidates = rank_targets(data, schema)
    best = next((c for c in candidates if c.plausible), None)
    explanation: list[str] = []

    if series and series.one_row_per_period:
        target = series.value_columns[0]
        explanation.append(
            f"{series.date_column} is a regular {series.label} timeline with one row per period, "
            f"so {target} can be forecast from its own history."
        )
        if len(series.value_columns) > 1:
            explanation.append(f"Other columns that could be forecast: {join_names(series.value_columns[1:])}.")
        return TaskReport(FORECASTING, target, explanation, candidates, series, clustering_ok, clustering_note)

    if len(data) < config.MIN_ROWS_SUPERVISED:
        explanation.append(
            f"{len(data)} rows are too few to train and honestly test a predictive model, so AutoDS recommends exploration only."
        )
        return TaskReport(EXPLORATION, None, explanation, candidates, series, clustering_ok, clustering_note)

    if best and assess_target(data, schema, best.column, best.task).feasible:
        explanation.append(f"{best.column} looks like the target: {'; '.join(best.reasons)}.")
        explanation.append(
            f"{best.column} has {data[best.column].nunique()} distinct values, which makes this a {best.task} problem."
        )
        if best.skill is not None and best.skill < 0.05:
            explanation.append(
                "A quick probe found almost no signal, so a model may do no better than guessing. AutoDS will test this."
            )
        if series:
            explanation.append(f"{series.date_column} also allows forecasting after totals are taken per period.")
        return TaskReport(best.task, best.column, explanation, candidates, series, clustering_ok, clustering_note)

    if clustering_ok:
        explanation.append("No column stands out as an outcome to predict, so looking for natural groups fits better.")
        return TaskReport(CLUSTERING, None, explanation, candidates, series, clustering_ok, clustering_note)

    explanation.append(
        "The columns do not support prediction, clustering or forecasting, so only exploration is offered."
    )
    return TaskReport(EXPLORATION, None, explanation, candidates, series, clustering_ok, clustering_note)
