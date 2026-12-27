"""Clustering and forecasting."""

import numpy as np
import pandas as pd
import pytest
from conftest import sample

from autods.backend import pipeline
from autods.ml.forecasting import build_series
from autods.ml.predict import predict


def test_hidden_segments_are_recovered(segment_analysis):
    result = segment_analysis.clusters
    assert result.k == 4 and result.level == "good" and result.stability > 0.9
    assert len(result.labels) == len(segment_analysis.data) and len(result.descriptions) == 4


def test_structureless_data_is_called_out(rng):
    analysis = pipeline.analyse(pd.DataFrame(rng.uniform(size=(400, 4)), columns=list("abcd")))
    pipeline.run_clustering(analysis)
    assert analysis.clusters.level == "critical"


def test_mixed_type_clustering_and_assignment():
    analysis = pipeline.analyse(sample("customer_churn.csv"))
    pipeline.run_clustering(analysis, ["age", "tenure_months", "contract", "internet_service"], k=3)
    assert set(analysis.clusters.category_profile.columns) == {"contract", "internet_service"}
    scored = predict(pipeline.cluster_bundle(analysis, "s"), sample("customer_churn_new.csv")).table
    assert scored["cluster"].isin(range(3)).all()


def test_forecast_beats_the_naive_method(sales_analysis):
    result = sales_analysis.forecast
    assert result.level == "good" and result.season == 12
    assert result.backtest.loc[0, "mase"] < 0.8 and result.seasonal_strength > 0.6
    assert result.forecast.index[0] == pd.Timestamp("2025-01-01") and len(result.forecast) == 12
    assert (result.forecast["lower"] <= result.forecast["forecast"]).all()


def test_transactions_are_added_up_and_gaps_are_not_zero(rng):
    dates = pd.date_range("2024-01-01", periods=90).delete([40, 41])
    df = pd.DataFrame({"date": np.repeat(dates, 3), "amount": 10.0 + rng.normal(0, 0.1, 264)})
    analysis = pipeline.analyse(df)
    series, gaps = build_series(analysis.data, analysis.tasks.time_series, "amount", "sum")
    assert gaps == 2 and series.between(28, 32).all()


def test_yearly_integer_column_is_a_timeline(rng):
    df = pd.DataFrame({"year": range(1970, 2020), "value": np.arange(50) * 2 + rng.normal(size=50)})
    analysis = pipeline.autopilot(df)
    assert analysis.forecast.forecast.index[0].year == 2020


def test_forecast_needs_a_timeline(segment_analysis):
    with pytest.raises(ValueError, match="No regular timeline"):
        pipeline.run_forecast(segment_analysis)
