"""The end-to-end workflow shared by the web app, the command line and the tests."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import pandas as pd

from autods.analysis import task_detection as td
from autods.analysis.eda import EDAResult, run_eda
from autods.data.cleaning import CleaningResult, clean_dataset
from autods.data.profiler import DatasetProfile, profile_dataset
from autods.data.types import ColumnSchema
from autods.ml import automl
from autods.ml.clustering import ClusteringResult, cluster
from autods.ml.explain import Explanation, explain
from autods.ml.forecasting import ForecastResult, forecast
from autods.ml.persistence import ModelBundle
from autods.ml.predict import reference_sample

Progress = Callable[[float, str], None]


@dataclass
class Analysis:
    """Everything AutoDS has worked out about one dataset."""

    name: str
    raw: pd.DataFrame
    profile: DatasetProfile
    cleaning: CleaningResult
    eda: EDAResult
    tasks: td.TaskReport
    assessment: td.TargetAssessment | None = None
    model: automl.AutoMLResult | None = None
    explanation: Explanation | None = None
    clusters: ClusteringResult | None = None
    forecast: ForecastResult | None = None

    @property
    def data(self) -> pd.DataFrame:
        return self.cleaning.data

    @property
    def schema(self) -> dict[str, ColumnSchema]:
        return self.profile.schema


def analyse(df: pd.DataFrame, name: str = "dataset", drop_duplicates: bool | None = None) -> Analysis:
    """Profile, clean, explore and detect the task. No model is trained."""
    profile = profile_dataset(df)
    cleaning = clean_dataset(df, profile, drop_duplicates=drop_duplicates)
    eda = run_eda(cleaning.data, profile.schema)
    tasks = td.detect_task(cleaning.data, profile.schema)
    return Analysis(name, df, profile, cleaning, eda, tasks)


def default_features(analysis: Analysis, target: str, assessment: td.TargetAssessment | None = None) -> list[str]:
    """All usable predictors except those suspected of leaking the target."""
    leaking = set(assessment.leaking) if assessment else set()
    return [f for f in td.predictor_columns(analysis.data, analysis.schema, target) if f not in leaking]


def train_supervised(
    analysis: Analysis,
    target: str,
    task: str,
    features: list[str] | None = None,
    preset: str = "Balanced",
    group_column: str | None = None,
    time_column: str | None = None,
    handle_outliers: bool = True,
    progress: Progress | None = None,
) -> None:
    """Assess the target, train, explain, and store the results on ``analysis``."""
    analysis.assessment = td.assess_target(analysis.data, analysis.schema, target, task)
    if not analysis.assessment.feasible:
        raise automl.ModelingError(" ".join(analysis.assessment.blockers))
    if features is None:
        features = default_features(analysis, target, analysis.assessment)
    analysis.model = analysis.explanation = None
    result = automl.train(
        analysis.data,
        analysis.schema,
        target,
        task,
        features,
        preset=preset,
        group_column=group_column,
        time_column=time_column,
        handle_outliers=handle_outliers,
        progress=progress,
    )
    analysis.explanation = explain(result)
    analysis.model = result


def run_clustering(analysis: Analysis, features: list[str] | None = None, k: int | None = None) -> None:
    features = features or td.predictor_columns(analysis.data, analysis.schema)
    analysis.clusters = cluster(analysis.data, analysis.schema, features, k)


def run_forecast(
    analysis: Analysis,
    value: str | None = None,
    horizon: int | None = None,
    how: str = "mean",
    candidate: td.TimeSeriesCandidate | None = None,
) -> None:
    candidate = candidate or analysis.tasks.time_series
    if candidate is None:
        raise ValueError("No regular timeline was found, so forecasting does not apply to this dataset.")
    analysis.forecast = forecast(analysis.data, candidate, value or candidate.value_columns[0], horizon, how)


def autopilot(
    df: pd.DataFrame,
    name: str = "dataset",
    target: str | None = None,
    task: str | None = None,
    preset: str = "Balanced",
    progress: Progress | None = None,
) -> Analysis:
    """Run the recommended workflow from raw data to results without any questions."""
    report = progress or (lambda fraction, message: None)
    report(0.01, "Profiling, cleaning and exploring")
    analysis = analyse(df, name)
    if target is not None:
        if target not in analysis.data.columns:
            raise ValueError(f"'{target}' is not a usable column of this dataset.")
        task = task or td.target_task(analysis.data[target], analysis.schema[target])
        if task is None:
            raise ValueError(f"'{target}' is a {analysis.schema[target].kind} column and cannot be a target.")
    else:
        task = task or analysis.tasks.recommended
        target = analysis.tasks.target
    if task in (td.CLASSIFICATION, td.REGRESSION) and target:
        assessment = td.assess_target(analysis.data, analysis.schema, target, task)
        train_supervised(analysis, target, task, preset=preset, group_column=assessment.group_column, progress=progress)
    elif task == td.CLUSTERING:
        report(0.3, "Searching for groups")
        run_clustering(analysis)
    elif task == td.FORECASTING:
        report(0.3, "Backtesting forecasting methods")
        run_forecast(analysis, value=target)
    report(1.0, "Finished")
    return analysis


def model_bundle(analysis: Analysis, name: str) -> ModelBundle:
    """Package the trained model for saving, prediction and drift checks."""
    result = analysis.model
    if result is None:
        raise ValueError("Train a model first.")
    schema = {c: analysis.schema[c] for c in [*result.features, result.target]}
    return ModelBundle(
        name=name,
        task=result.task,
        target=result.target,
        features=result.features,
        schema=schema,
        model=result.model,
        algorithm=result.best.name,
        metrics=result.test_metrics,
        primary_metric=result.metric,
        reference=reference_sample(result.X_train),
        classes=result.classes,
        positive_class=result.positive_class,
        interval_radius=result.interval_radius,
        diagnosis=result.diagnosis.message,
        importance=dict(
            zip(analysis.explanation.importance["feature"], analysis.explanation.importance["importance"], strict=True)
        )
        if analysis.explanation
        else {},
        dataset_name=analysis.name,
        training_rows=len(result.X_train),
    )


def cluster_bundle(analysis: Analysis, name: str) -> ModelBundle:
    """Package a clustering so that new rows can be assigned to its groups."""
    result = analysis.clusters
    if result is None:
        raise ValueError("Run clustering first.")
    return ModelBundle(
        name=name,
        task=td.CLUSTERING,
        target=None,
        features=result.features,
        schema={c: analysis.schema[c] for c in result.features},
        model=result.model,
        algorithm=f"{result.algorithm}, k={result.k}",
        metrics={"silhouette": result.silhouette},
        primary_metric="silhouette",
        reference=reference_sample(result.data),
        diagnosis=result.verdict,
        dataset_name=analysis.name,
        training_rows=len(result.data),
    )
