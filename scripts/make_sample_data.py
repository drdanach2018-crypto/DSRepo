"""Create the demo datasets in sample_data/.

The customer, housing, sales and segment files are synthetic, with realistic
defects added on purpose. Iris and the diabetes study are real public datasets
that ship with scikit-learn.

    python scripts/make_sample_data.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import load_diabetes, load_iris

OUT = Path(__file__).resolve().parents[1] / "sample_data"


def churn(rows: int, seed: int, shifted: bool = False) -> pd.DataFrame:
    """Mixed-type customer data: numbers, categories, dates, gaps and dirty text."""
    rng = np.random.default_rng(seed)
    tenure = rng.gamma(2.0, 14, rows).clip(1, 72).round()
    contract = rng.choice(
        ["Month-to-month", "One year", "Two year"], rows, p=[0.8, 0.1, 0.1] if shifted else [0.55, 0.25, 0.2]
    )
    internet = rng.choice(["Fiber", "DSL", "No internet"], rows, p=[0.45, 0.35, 0.2])
    monthly = (20 + 45 * (internet == "Fiber") + 25 * (internet == "DSL") + rng.normal(0, 8, rows) + 18 * shifted).clip(
        15
    )
    calls = rng.poisson(1.2 + 0.8 * (internet == "Fiber"), rows)
    region = rng.choice([f"Region {i:02d}" for i in range(1, 19)], rows)
    logit = (
        -1.5 - 0.045 * tenure + 1.6 * (contract == "Month-to-month") - 0.9 * (contract == "Two year")
        + 0.018 * (monthly - 50) + 0.42 * calls + 0.5 * np.isin(region, ["Region 03", "Region 11"])
    )  # fmt: skip
    churned = rng.random(rows) < 1 / (1 + np.exp(-logit))
    frame = pd.DataFrame(
        {
            "customer_id": [f"C{seed}{i:05d}" for i in range(rows)],
            "signup_date": pd.Timestamp("2024-12-31")
            - pd.to_timedelta(tenure * 30.4 + rng.integers(0, 30, rows), unit="D"),
            "age": rng.normal(46, 15, rows).clip(18, 90).round(),
            "region": region,
            "contract": contract,
            "internet_service": internet,
            "paperless_billing": rng.choice(["Yes", "No"], rows, p=[0.6, 0.4]),
            "tenure_months": tenure,
            "support_calls": calls,
            "monthly_charges": monthly.round(2),
            "total_charges": (monthly * tenure * rng.normal(1, 0.05, rows)).round(2),
            "churn": np.where(churned, "Yes", "No"),
        }
    )
    frame["signup_date"] = frame["signup_date"].dt.strftime("%Y-%m-%d")
    frame.loc[rng.random(rows) < 0.08, "age"] = np.nan
    frame["total_charges"] = frame["total_charges"].map(lambda v: f"${v:,.2f}")
    frame.loc[rng.random(rows) < 0.04, "total_charges"] = "N/A"
    messy = rng.random(rows) < 0.03
    frame.loc[messy, "contract"] = frame.loc[messy, "contract"].str.lower()
    return frame


def housing(rows: int = 1200, seed: int = 7) -> pd.DataFrame:
    """Regression data with a skewed price, outliers and gaps."""
    rng = np.random.default_rng(seed)
    area = rng.lognormal(4.8, 0.4, rows).round()
    age = rng.integers(0, 80, rows)
    quality = rng.integers(1, 6, rows)
    district = rng.choice(["Old Town", "Harbour", "Hillside", "Riverside", "Suburb"], rows)
    premium = pd.Series(district).map(
        {"Old Town": 0.25, "Harbour": 0.35, "Hillside": 0.15, "Riverside": 0.05, "Suburb": -0.1}
    )
    log_price = 8.1 + 0.85 * np.log(area) + 0.09 * quality - 0.004 * age + premium + rng.normal(0, 0.13, rows)
    frame = pd.DataFrame(
        {
            "area_m2": area,
            "bedrooms": (area / 38 + rng.normal(0, 0.7, rows)).round().clip(1, 8),
            "building_age": age,
            "quality_grade": quality,
            "district": district,
            "garage": rng.choice([True, False], rows),
            "distance_centre_km": rng.gamma(2, 3, rows).round(1),
            "price": np.exp(log_price).round(-2),
        }
    )
    frame.loc[rng.choice(rows, 6, replace=False), "distance_centre_km"] *= 20
    frame.loc[rng.random(rows) < 0.06, "distance_centre_km"] = np.nan
    return pd.concat([frame, frame.sample(15, random_state=seed)], ignore_index=True)


def sales(seed: int = 3) -> pd.DataFrame:
    """Eight years of monthly sales with a trend and yearly seasonality."""
    rng = np.random.default_rng(seed)
    month = pd.date_range("2017-01-01", periods=96, freq="MS")
    step = np.arange(96)
    level = (200 + 2.1 * step) * (1 + 0.18 * np.sin(2 * np.pi * (step - 3) / 12) + 0.12 * (month.month == 12))
    return pd.DataFrame({"month": month.strftime("%d/%m/%Y"), "sales": (level * rng.normal(1, 0.025, 96)).round(1)})


def segments(seed: int = 11) -> pd.DataFrame:
    """Shoppers from four hidden groups and no outcome column."""
    rng = np.random.default_rng(seed)
    groups = [(260, 25, 82, 4, 21), (300, 85, 78, 14, 38), (240, 88, 18, 6, 47), (200, 27, 20, 2, 52)]
    parts = [
        pd.DataFrame(
            {
                "annual_spend_k": rng.normal(spend, 7, n).round(1),
                "engagement_index": rng.normal(engagement, 7, n).round(1),
                "visits_per_month": rng.normal(visits, 1.3, n).clip(0).round(1),
                "shopper_age": rng.normal(age, 6, n).clip(18).round(),
            }
        )
        for n, spend, engagement, visits, age in groups
    ]
    return pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    churn(2400, 1).to_csv(OUT / "customer_churn.csv", index=False)
    churn(400, 2).drop(columns="churn").to_csv(OUT / "customer_churn_new.csv", index=False)
    churn(400, 3).to_csv(OUT / "customer_churn_new_labelled.csv", index=False)
    churn(400, 4, shifted=True).drop(columns="churn").to_csv(OUT / "customer_churn_drifted.csv", index=False)
    housing().to_csv(OUT / "house_prices.csv", index=False)
    sales().to_csv(OUT / "monthly_sales.csv", index=False)
    segments().to_csv(OUT / "shopper_segments.csv", index=False)
    iris = load_iris(as_frame=True)
    frame = iris.frame.drop(columns="target")
    frame.columns = [c.replace(" (cm)", "").replace(" ", "_") for c in frame.columns]
    frame.assign(species=[iris.target_names[i] for i in iris.target]).to_csv(OUT / "iris.csv", index=False)
    diabetes = load_diabetes(as_frame=True, scaled=False).frame.rename(columns={"target": "disease_progression"})
    diabetes.to_excel(OUT / "diabetes_study.xlsx", index=False)


if __name__ == "__main__":
    main()
