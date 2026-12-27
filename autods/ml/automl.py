"""Automated training: screen, tune, select on cross-validation, then test once."""

from __future__ import annotations

import os
import time
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.model_selection import (
    GroupKFold,
    GroupShuffleSplit,
    KFold,
    RandomizedSearchCV,
    StratifiedGroupKFold,
    StratifiedKFold,
    TimeSeriesSplit,
    train_test_split,
)
from sklearn.pipeline import Pipeline

from autods import config
from autods.analysis.task_detection import CLASSIFICATION, REGRESSION
from autods.data import types as t
from autods.data.preprocessing import PreprocessingPlan, build_preprocessor, plan_preprocessing
from autods.data.types import ColumnSchema
from autods.ml import evaluation as ev
from autods.ml.registry import DataTraits, Decision, ModelSpec, select_models

Progress = Callable[[float, str], None]


class ModelingError(ValueError):
    """Training is not possible; the message is safe to show to users."""


@dataclass
class ModelResult:
    name: str
    family: str
    cv_scores: list[float]
    train_score: float
    seconds: float
    tuned: bool = False
    params: dict[str, object] = field(default_factory=dict)
    pipeline: Pipeline | None = None  # unfitted, with the chosen parameters
    held_out: tuple[np.ndarray, np.ndarray] | None = None  # (truth, prediction) across folds
    error: str | None = None

    @property
    def cv_mean(self) -> float:
        return float(np.mean(self.cv_scores)) if self.cv_scores else float("-inf")

    @property
    def cv_std(self) -> float:
        return float(np.std(self.cv_scores)) if self.cv_scores else float("nan")


@dataclass
class AutoMLResult:
    task: str
    target: str
    features: list[str]
    metric: str
    metric_reason: str
    positive_class: object
    classes: list
    plan: PreprocessingPlan
    decisions: list[Decision]
    results: list[ModelResult]  # best first
    best: ModelResult
    model: Pipeline  # fitted on the training rows
    baseline_score: float
    test_metrics: dict[str, float]
    test_interval: tuple[float, float]
    diagnosis: ev.FitDiagnosis
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    test_predictions: np.ndarray
    test_probabilities: np.ndarray | None
    interval_radius: float | None  # half-width of a 90% prediction interval (regression)
    log_target: bool
    split_note: str
    notes: list[str]
    seconds: float

    @property
    def test_score(self) -> float:
        return self.test_metrics[self.metric]

    def leaderboard(self) -> pd.DataFrame:
        rows = [
            {
                "model": r.name,
                "cv_score": r.cv_mean,
                "cv_std": r.cv_std,
                "train_score": r.train_score,
                "gap": r.train_score - r.cv_mean,
                "tuned": r.tuned,
                "seconds": round(r.seconds, 1),
                "status": r.error or "ok",
            }
            for r in self.results
        ]
        table = pd.DataFrame(rows)
        return table.replace([np.inf, -np.inf], np.nan)


def prepare_target(data: pd.DataFrame, schema: dict[str, ColumnSchema], target: str, task: str) -> pd.DataFrame:
    """Rows with a usable target; very rare classes are removed."""
    frame = data[data[target].notna()].copy()
    if task == CLASSIFICATION:
        if schema[target].kind == t.NUMERIC and schema[target].is_integer:
            frame[target] = frame[target].astype(int)
        elif schema[target].kind == t.NUMERIC:
            frame[target] = frame[target].map(lambda v: f"{v:g}")
        counts = frame[target].value_counts()
        frame = frame[frame[target].isin(counts[counts >= config.MIN_CLASS_SIZE].index)]
        if frame[target].nunique() < 2:
            raise ModelingError(f"{target} needs at least two classes with {config.MIN_CLASS_SIZE} examples each.")
    elif schema[target].kind != t.NUMERIC:
        raise ModelingError(f"{target} is not numeric, so it cannot be used for regression.")
    if len(frame) < config.MIN_ROWS_SUPERVISED:
        raise ModelingError(f"Only {len(frame)} usable rows; at least {config.MIN_ROWS_SUPERVISED} are needed.")
    return frame


def _split(
    frame: pd.DataFrame, target: str, task: str, group: str | None, time_column: str | None, folds: int
) -> tuple[pd.DataFrame, pd.DataFrame, object, str]:
    """Hold out 20% and choose a cross-validator that respects groups or time."""
    seed = config.RANDOM_STATE
    y = frame[target]
    if group and time_column is None:
        if task == CLASSIFICATION:
            splitter = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
            train, test = next(splitter.split(frame, y, frame[group]))
            cv: object = StratifiedGroupKFold(folds, shuffle=True, random_state=seed)
        else:
            splitter = GroupShuffleSplit(1, test_size=0.2, random_state=seed)
            train, test = next(splitter.split(frame, y, frame[group]))
            cv = GroupKFold(folds)
        return frame.iloc[train], frame.iloc[test], cv, f"20% held out, keeping each {group} on one side."
    if time_column:
        ordered = frame.sort_values(time_column, kind="stable")
        cut = int(len(ordered) * 0.8)
        note = f"The latest 20% by {time_column} is held out, so the model is always tested on the future."
        return ordered.iloc[:cut], ordered.iloc[cut:], TimeSeriesSplit(folds), note
    if task == CLASSIFICATION:
        train_frame, test_frame = train_test_split(frame, test_size=0.2, stratify=y, random_state=seed)
        smallest = int(train_frame[target].value_counts().min())
        cv = StratifiedKFold(max(2, min(folds, smallest)), shuffle=True, random_state=seed)
        return train_frame, test_frame, cv, "20% held out at random with class proportions preserved."
    train_frame, test_frame = train_test_split(frame, test_size=0.2, random_state=seed)
    return train_frame, test_frame, KFold(folds, shuffle=True, random_state=seed), "20% held out at random."


def _make_pipeline(spec: ModelSpec, plan: PreprocessingPlan, target_type: str, log_target: bool) -> Pipeline:
    model = spec.build()
    if log_target:
        model = TransformedTargetRegressor(regressor=model, func=np.log1p, inverse_func=np.expm1)
    return Pipeline([("prep", build_preprocessor(plan, spec.scale, target_type)), ("model", model)])


def _fit_fold(pipeline: Pipeline, X: pd.DataFrame, y: pd.Series, train: np.ndarray, test: np.ndarray, scorer: Callable):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = clone(pipeline).fit(X.iloc[train], y.iloc[train])
        return (
            scorer(model, X.iloc[test], y.iloc[test]),
            scorer(model, X.iloc[train], y.iloc[train]),
            y.iloc[test].to_numpy(),
            model.predict(X.iloc[test]),
        )


def _cross_validate(
    name: str, family: str, pipeline: Pipeline, X: pd.DataFrame, y: pd.Series, splits: list, scorer: Callable, jobs: int
) -> ModelResult:
    started = time.perf_counter()
    folds = Parallel(n_jobs=jobs)(delayed(_fit_fold)(pipeline, X, y, tr, te, scorer) for tr, te in splits)
    scores, train_scores, truth, predicted = zip(*folds, strict=True)
    return ModelResult(
        name=name,
        family=family,
        cv_scores=[float(s) for s in scores],
        train_score=float(np.mean(train_scores)),
        seconds=time.perf_counter() - started,
        pipeline=pipeline,
        held_out=(np.concatenate(truth), np.concatenate(predicted)),
    )


def _tidy_params(params: dict[str, object]) -> dict[str, object]:
    out = {}
    for key, value in params.items():
        short = key.replace("model__", "").replace("regressor__", "").replace("estimator__", "")
        out[short] = float(f"{value:.4g}") if isinstance(value, (float, np.floating)) else value
    return out


def default_jobs() -> int:
    """Worker processes for cross-validation (override with AUTODS_JOBS)."""
    return int(os.environ.get("AUTODS_JOBS", "0")) or min(4, os.cpu_count() or 1)


def train(
    data: pd.DataFrame,
    schema: dict[str, ColumnSchema],
    target: str,
    task: str,
    features: list[str],
    preset: str = "Balanced",
    group_column: str | None = None,
    time_column: str | None = None,
    handle_outliers: bool = True,
    progress: Progress | None = None,
) -> AutoMLResult:
    """Run the full supervised workflow on cleaned data.

    The winner is chosen on cross-validation only. The held-out rows are scored
    once, for the winner, so the reported test score is not a best-of-many.
    """
    if task not in (CLASSIFICATION, REGRESSION):
        raise ModelingError(f"'{task}' is not a supervised task.")
    features = [f for f in features if f != target]
    if not features:
        raise ModelingError("Choose at least one feature.")
    report = progress or (lambda fraction, message: None)
    settings, started, jobs, notes = config.PRESETS[preset], time.perf_counter(), default_jobs(), []

    report(0.02, "Preparing the target and splitting the data")
    frame = prepare_target(data, schema, target, task)
    if time_column:
        frame = frame[frame[time_column].notna()]
    if group_column:
        frame = frame[frame[group_column].notna()]
        if frame[group_column].nunique() < 2 * settings.cv_folds:
            notes.append(f"Too few distinct values of {group_column} to split by group.")
            group_column = None
    if len(frame) > config.MAX_TRAINING_ROWS:
        notes.append(f"Trained on a random sample of {config.MAX_TRAINING_ROWS:,} of {len(frame):,} rows.")
        frame = frame.sample(config.MAX_TRAINING_ROWS, random_state=config.RANDOM_STATE)
    train_frame, test_frame, cv, split_note = _split(frame, target, task, group_column, time_column, settings.cv_folds)
    X_train, y_train = train_frame[features], train_frame[target]
    X_test, y_test = test_frame[features], test_frame[target]
    if task == CLASSIFICATION and (y_train.nunique() < 2 or y_test.nunique() < 2):
        raise ModelingError(
            "After splitting by time or group, one side has a single class. Use a random split instead."
        )

    plan = plan_preprocessing(X_train, schema, features, handle_outliers=handle_outliers)
    classes = sorted(y_train.unique().tolist()) if task == CLASSIFICATION else []
    metric, metric_reason = ev.choose_metric(y_train, task)
    positive = ev.choose_positive_class(y_train) if len(classes) == 2 else None
    scorer = ev.make_scorer(metric, positive)
    target_type = "continuous" if task == REGRESSION else "binary" if len(classes) == 2 else "multiclass"
    log_target = task == REGRESSION and float(y_train.min()) >= 0 and float(y_train.skew()) > config.SKEW_THRESHOLD
    if log_target:
        notes.append(f"{target} is strongly skewed, so models learn its logarithm; predictions are converted back.")

    minority = y_train.value_counts(normalize=True).min() if task == CLASSIFICATION else 1.0
    traits = DataTraits(len(X_train), len(features), task, imbalanced=minority < config.IMBALANCE_THRESHOLD)
    if traits.imbalanced:
        notes.append("Class weights compensate for imbalance, so predicted probabilities lean towards the rare class.")
    specs, decisions = select_models(traits)
    groups = train_frame[group_column] if group_column else None
    try:
        splits = list(cv.split(X_train, y_train, groups))
    except ValueError as exc:
        raise ModelingError(f"The data could not be split for cross-validation: {exc}") from exc

    # Stage 1: every suitable algorithm with sensible defaults.
    results: list[ModelResult] = []
    for i, spec in enumerate(specs):
        report(0.05 + 0.45 * i / len(specs), f"Cross-validating {spec.name}")
        pipeline = _make_pipeline(spec, plan, target_type, log_target)
        try:
            results.append(_cross_validate(spec.name, spec.family, pipeline, X_train, y_train, splits, scorer, jobs))
        except Exception as exc:  # one failing algorithm must not end the run
            results.append(ModelResult(spec.name, spec.family, [], float("nan"), 0.0, error=f"failed: {exc}"[:200]))
    ranked = sorted((r for r in results if np.isfinite(r.cv_mean)), key=lambda r: -r.cv_mean)
    if not ranked:
        raise ModelingError(f"No algorithm could be trained. First error: {results[0].error}")

    # Stage 2: tune the leaders on the same folds, within the time budget.
    spec_by_name = {s.name: s for s in specs}
    for i, result in enumerate(ranked[: settings.tune_top]):
        elapsed = time.perf_counter() - started
        # Expected cost of this search, from the time its default version took.
        if elapsed + result.seconds * settings.search_iterations > settings.time_budget_seconds:
            notes.append(
                f"{result.name} was not tuned, to stay within the {settings.time_budget_seconds}s time budget."
            )
            continue
        report(0.5 + 0.35 * i / settings.tune_top, f"Tuning {result.name}")
        prefix = "model__regressor__" if log_target else "model__"
        space = {prefix + k: v for k, v in spec_by_name[result.name].space.items()}
        tuning_started = time.perf_counter()
        search = RandomizedSearchCV(
            result.pipeline,
            space,
            n_iter=settings.search_iterations,
            scoring=scorer,
            cv=splits,
            n_jobs=jobs,
            refit=False,
            random_state=config.RANDOM_STATE,
            error_score=float("-inf"),
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            search.fit(X_train, y_train)
        result.tuned = True
        if search.best_score_ > result.cv_mean:
            better = clone(result.pipeline).set_params(**search.best_params_)
            improved = _cross_validate(result.name, result.family, better, X_train, y_train, splits, scorer, jobs)
            result.pipeline, result.held_out = better, improved.held_out
            result.cv_scores, result.train_score = improved.cv_scores, improved.train_score
            result.params = _tidy_params(search.best_params_)
        result.seconds += time.perf_counter() - tuning_started

    results.sort(key=lambda r: -r.cv_mean)
    best = results[0]

    # Stage 3: fit the winner and look at the test rows for the first time.
    report(0.88, f"Fitting {best.name} and scoring the held-out rows")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = clone(best.pipeline).fit(X_train, y_train)
        dummy = DummyClassifier(strategy="prior") if task == CLASSIFICATION else DummyRegressor()
        dummy.fit(np.zeros((len(y_train), 1)), y_train)
        baseline_score = scorer(dummy, np.zeros((len(y_test), 1)), y_test)
    predicted, truth = np.asarray(model.predict(X_test)), y_test.to_numpy()
    probabilities, radius = None, None
    if task == CLASSIFICATION:
        probabilities = model.predict_proba(X_test)
        test_metrics = ev.classification_metrics(truth, predicted, probabilities, list(model.classes_), positive)

        def resampled(rows: np.ndarray) -> float:
            if metric != "f1_macro" and len(np.unique(truth[rows])) < 2:
                return float("nan")
            sample = ev.classification_metrics(
                truth[rows], predicted[rows], probabilities[rows], list(model.classes_), positive
            )
            return sample.get(metric, float("nan"))
    else:
        test_metrics = ev.regression_metrics(truth, predicted)
        radius = float(np.quantile(np.abs(best.held_out[0] - best.held_out[1]), 0.9))

        def resampled(rows: np.ndarray) -> float:
            return ev.regression_metrics(truth[rows], predicted[rows])["r2"]

    interval = ev.bootstrap_interval(resampled, len(truth))
    diagnosis = ev.diagnose_fit(
        best.train_score, best.cv_mean, best.cv_std, test_metrics[metric], baseline_score, interval[0]
    )
    report(1.0, "Training finished")
    return AutoMLResult(
        task=task,
        target=target,
        features=features,
        metric=metric,
        metric_reason=metric_reason,
        positive_class=positive,
        classes=classes,
        plan=plan,
        decisions=decisions,
        results=results,
        best=best,
        model=model,
        baseline_score=float(baseline_score),
        test_metrics=test_metrics,
        test_interval=interval,
        diagnosis=diagnosis,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        test_predictions=predicted,
        test_probabilities=probabilities,
        interval_radius=radius,
        log_target=log_target,
        split_note=split_note,
        notes=notes,
        seconds=time.perf_counter() - started,
    )
