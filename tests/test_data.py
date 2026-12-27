"""Loading, type detection, profiling, cleaning and encoding."""

import io
import json

import numpy as np
import pandas as pd
import pytest
from conftest import sample

from autods.data import types as t
from autods.data.cleaning import clean_dataset
from autods.data.loader import DataLoadError, load_dataset
from autods.data.preprocessing import build_preprocessor, encoded_names, plan_preprocessing, source_feature
from autods.data.profiler import profile_dataset


@pytest.mark.parametrize(
    ("name", "content"),
    [
        ("a.csv", b"x,y\n1,a\n2,b\n"),
        ("a.csv", "x;y\n1;é\n2;b\n".encode("cp1252")),
        ("a.tsv", b"x\ty\n1\ta\n2\tb\n"),
        ("a.txt", b"x|y\n1|a\n2|b\n"),
        ("a.json", json.dumps([{"x": 1, "y": "a"}, {"x": 2, "y": "b"}]).encode()),
        ("a.json", json.dumps({"data": [{"x": 1, "y": "a"}, {"x": 2, "y": "b"}]}).encode()),
        ("a.jsonl", b'{"x": 1, "y": "a"}\n{"x": 2, "y": "b"}\n'),
    ],
)
def test_text_formats(name, content):
    df = load_dataset(content, name)
    assert list(df.columns) == ["x", "y"]
    assert df["x"].tolist() == [1, 2]


@pytest.mark.parametrize("extension", ["xlsx", "parquet"])
def test_binary_formats(extension):
    df, buffer = pd.DataFrame({"x": [1, 2], "y": ["a", "b"]}), io.BytesIO()
    df.to_excel(buffer, index=False) if extension == "xlsx" else df.to_parquet(buffer)
    assert load_dataset(buffer.getvalue(), f"a.{extension}")["x"].tolist() == [1, 2]


def test_decimal_commas_and_duplicate_names():
    df = load_dataset(b"p;p;\n1.234,5;2;3\n10,25;4;5\n", "a.csv")
    assert df.iloc[:, 0].tolist() == [1234.5, 10.25]
    assert df.columns.is_unique


@pytest.mark.parametrize(
    ("name", "content"), [("a.csv", b""), ("a.exe", b"x"), ("a.xlsx", b"no"), ("a.json", b"{bad"), ("a.csv", b"x,y\n")]
)
def test_bad_files_raise_a_readable_error(name, content):
    with pytest.raises(DataLoadError):
        load_dataset(content, name)


def test_type_detection(rng):
    n = 200
    df = pd.DataFrame(
        {
            "customer_id": [f"C{i}" for i in range(n)],
            "row": range(1, n + 1),
            "patientId": rng.integers(0, 40, n),
            "amount": [f"${v:,.2f}" for v in rng.uniform(1000, 9000, n)],
            "share": [f"{v}%" for v in rng.integers(0, 100, n)],
            "when": pd.date_range("2024-01-01", periods=n).strftime("%d/%m/%Y"),
            "flag": rng.choice(["yes", "No"], n),
            "city": rng.choice(["Beirut", "beirut ", "Tyre"], n),
            "comment": [f"the order number {i} arrived late and was damaged" for i in range(n)],
            "same": 1,
            "empty": None,
            "humidity": rng.uniform(0, 1, n),
        }
    )
    schema = t.infer_schema(df)
    assert {c: s.kind for c, s in schema.items()} == {
        "customer_id": t.IDENTIFIER, "row": t.IDENTIFIER, "patientId": t.IDENTIFIER, "amount": t.NUMERIC, "share": t.NUMERIC,
        "when": t.DATETIME, "flag": t.BOOLEAN, "city": t.CATEGORICAL, "comment": t.TEXT, "same": t.CONSTANT, "empty": t.EMPTY, "humidity": t.NUMERIC,
    }  # fmt: skip
    assert schema["patientId"].is_group_key and not schema["customer_id"].is_group_key
    converted = t.convert_frame(df, schema)
    assert converted["when"].iloc[-1] == pd.Timestamp("2024-07-18")
    assert converted["city"].nunique() == 2


def test_ambiguous_dates_use_the_regular_reading():
    # Every value is valid as day/month and month/day; only day/month is monthly.
    months = pd.Series(pd.date_range("2020-01-01", periods=36, freq="MS").strftime("%d/%m/%Y"))
    schema = t.infer_column(months, "month")
    assert schema.dayfirst
    assert t.convert_column(months, schema).iloc[1] == pd.Timestamp("2020-02-01")


def test_profile_and_cleaning_of_messy_data():
    df = sample("customer_churn.csv")
    df = pd.concat([df, df.head(20)], ignore_index=True).assign(blank=np.nan, constant="x")
    profile = profile_dataset(df)
    assert profile.duplicate_rows == 20
    assert profile.schema["total_charges"].kind == t.NUMERIC
    result = clean_dataset(df, profile)
    assert len(result.data) == len(df) - 20
    assert set(result.dropped_columns) == {"blank", "constant"}
    assert result.data["contract"].nunique() == 3  # lower-case variants merged
    assert result.data["total_charges"].isna().sum() > 0  # "N/A" became missing


def test_frequent_duplicates_are_kept():
    df = pd.DataFrame({"a": ["x", "y"] * 50, "b": ["p", "q"] * 50})
    assert len(clean_dataset(df, profile_dataset(df)).data) == 100


def test_preprocessor_learns_from_training_rows_only(rng):
    n = 300
    df = pd.DataFrame(
        {
            "skewed": rng.lognormal(0, 1.2, n),
            "gappy": np.where(rng.random(n) < 0.2, np.nan, rng.normal(10, 2, n)),
            "few": rng.choice(["a", "b", None], n),
            "many": rng.choice([f"level {i}" for i in range(30)], n),
            "when": pd.Timestamp("2024-01-01") + pd.to_timedelta(rng.integers(0, 500, n), unit="D"),
        }
    )
    schema = t.infer_schema(df)
    data = t.convert_frame(df, schema)
    plan = plan_preprocessing(data, schema, list(df.columns))
    assert (plan.power, plan.one_hot, plan.target_encode, plan.dates) == (["skewed"], ["few"], ["many"], ["when"])
    prep = build_preprocessor(plan, scale=True, target_type="continuous")
    matrix = prep.fit_transform(df, rng.normal(size=n))
    assert np.isfinite(matrix).all()
    before = prep.transform(df.head(5))
    extreme = df.head(5).assign(gappy=1e9, few="unseen", many=None, when=None)
    assert np.isfinite(prep.transform(extreme)).all()
    np.testing.assert_allclose(prep.transform(df.head(5)), before)
    sources = {source_feature(name, list(df.columns)) for name in encoded_names(prep)}
    assert sources == set(df.columns)
