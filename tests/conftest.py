from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from autods.backend import pipeline
from autods.data.loader import load_dataset

SAMPLES = Path(__file__).resolve().parents[1] / "sample_data"


@pytest.fixture(autouse=True)
def model_library(tmp_path, monkeypatch):
    """Keep every test's saved models and signing key in its own directory."""
    monkeypatch.setenv("AUTODS_MODEL_DIR", str(tmp_path / "models"))
    monkeypatch.delenv("AUTODS_SIGNING_KEY", raising=False)
    return tmp_path / "models"


def sample(name: str) -> pd.DataFrame:
    return load_dataset(SAMPLES / name)


@pytest.fixture(scope="session")
def churn_analysis():
    return pipeline.autopilot(sample("customer_churn.csv"), "customer_churn.csv", preset="Fast")


@pytest.fixture(scope="session")
def housing_analysis():
    return pipeline.autopilot(sample("house_prices.csv"), "house_prices.csv", preset="Fast")


@pytest.fixture(scope="session")
def segment_analysis():
    return pipeline.autopilot(sample("shopper_segments.csv"), "shopper_segments.csv")


@pytest.fixture(scope="session")
def sales_analysis():
    return pipeline.autopilot(sample("monthly_sales.csv"), "monthly_sales.csv")


@pytest.fixture
def rng():
    return np.random.default_rng(0)
