"""Choosing the analysis, and refusing when nothing fits."""

import numpy as np
import pandas as pd
import pytest
from conftest import sample

from autods.analysis import task_detection as td
from autods.backend import pipeline


@pytest.mark.parametrize(
    ("name", "task", "target"),
    [
        ("customer_churn.csv", td.CLASSIFICATION, "churn"),
        ("iris.csv", td.CLASSIFICATION, "species"),
        ("house_prices.csv", td.REGRESSION, "price"),
        ("diabetes_study.xlsx", td.REGRESSION, "disease_progression"),
        ("shopper_segments.csv", td.CLUSTERING, None),
        ("monthly_sales.csv", td.FORECASTING, "sales"),
    ],
)
def test_recommended_task(name, task, target):
    tasks = pipeline.analyse(sample(name), name).tasks
    assert (tasks.recommended, tasks.target) == (task, target)


def test_small_data_is_exploration_only():
    analysis = pipeline.analyse(sample("iris.csv").sample(30, random_state=0))
    assert analysis.tasks.recommended == td.EXPLORATION
    with pytest.raises(ValueError, match="Only 30 rows"):
        pipeline.train_supervised(analysis, "species", td.CLASSIFICATION)


def test_identifiers_only_offers_exploration():
    df = pd.DataFrame({"user_id": [f"u{i}" for i in range(200)], "email": [f"u{i}@example.com" for i in range(200)]})
    assert pipeline.analyse(df).tasks.recommended == td.EXPLORATION


def test_leaking_feature_is_found_and_left_out(rng):
    x = rng.normal(size=400)
    target = np.where(x + rng.normal(size=400) > 0, "yes", "no")
    df = pd.DataFrame(
        {"x": x, "copy": np.where(target == "yes", 7.0, 3.0) + rng.normal(0, 0.1, 400), "outcome": target}
    )
    analysis = pipeline.analyse(df)
    check = td.assess_target(analysis.data, analysis.schema, "outcome", td.CLASSIFICATION)
    assert check.leaking == ["copy"]
    assert pipeline.default_features(analysis, "outcome", check) == ["x"]


def test_irregular_dates_are_not_a_time_series(rng):
    days = np.sort(rng.choice(5000, 200, replace=False))
    df = pd.DataFrame(
        {"date": pd.Timestamp("2010-01-01") + pd.to_timedelta(days, unit="D"), "value": rng.normal(size=200)}
    )
    assert pipeline.analyse(df).tasks.time_series is None


@pytest.mark.parametrize(
    ("freq", "label"),
    [
        ("D", "daily"),
        ("B", "business-day"),
        ("W", "weekly"),
        ("MS", "monthly"),
        ("ME", "monthly"),
        ("QS", "quarterly"),
        ("h", "hourly"),
    ],
)
def test_frequency_detection(freq, label, rng):
    df = pd.DataFrame({"when": pd.date_range("2020-01-01", periods=120, freq=freq), "value": rng.normal(size=120)})
    series = pipeline.analyse(df).tasks.time_series
    assert series is not None and series.label == label
