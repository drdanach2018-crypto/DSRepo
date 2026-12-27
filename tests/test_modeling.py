"""AutoML, explanations, persistence, prediction and drift."""

import numpy as np
import pandas as pd
import pytest
from conftest import sample

from autods.analysis import task_detection as td
from autods.backend import pipeline
from autods.ml import persistence
from autods.ml.drift import MAJOR, STABLE, detect_drift
from autods.ml.predict import predict, validate


def test_classification_beats_guessing(churn_analysis):
    result = churn_analysis.model
    assert result.metric == "roc_auc" and result.positive_class == "Yes"
    assert result.test_score > 0.72 and result.test_interval[0] > result.baseline_score
    assert result.best is max(result.results, key=lambda r: r.cv_mean)
    assert not set(result.X_train.index) & set(result.X_test.index)
    assert "customer_id" not in result.features


def test_regression_beats_guessing(housing_analysis):
    result = housing_analysis.model
    assert result.test_metrics["r2"] > 0.8 and result.log_target
    covered = np.abs(result.y_test - result.test_predictions) <= result.interval_radius
    assert 0.8 <= covered.mean() <= 1.0


def test_explanations_name_original_columns(churn_analysis, housing_analysis):
    for analysis, driver in ((churn_analysis, "contract"), (housing_analysis, "area_m2")):
        e = analysis.explanation
        assert set(e.importance["feature"]) == set(e.shap_importance["feature"]) == set(analysis.model.features)
        assert e.importance.loc[0, "feature"] == driver


@pytest.mark.parametrize("name", ["iris.csv", "diabetes_study.xlsx"])
def test_shap_adds_up_for_every_algorithm(name):
    """Base value plus SHAP values must reproduce the model's own output."""
    from sklearn.base import clone

    from autods.ml.explain import explain

    analysis = pipeline.autopilot(sample(name), name, preset="Fast")
    result = analysis.model
    for candidate in result.results:
        assert candidate.error is None
        result.best, result.model = candidate, clone(candidate.pipeline).fit(result.X_train, result.y_train)
        e = explain(result, max_dependence=1)
        total = e.base_value + e.shap_rows.sum(axis=1)
        if result.task == td.REGRESSION:
            expected = result.model.predict(e.shap_data)
        else:
            position = list(result.model.classes_).index(e.explained_class)
            if e.unit.startswith("probability"):
                expected = result.model.predict_proba(e.shap_data)[:, position]
            else:
                expected = result.model.decision_function(e.shap_data)[:, position]
        tolerance = 0.05 * np.ptp(expected) + 1e-6
        np.testing.assert_allclose(total, expected, atol=tolerance, err_msg=candidate.name)


def test_noise_is_reported_as_unpredictable(rng):
    df = pd.DataFrame(rng.normal(size=(400, 5)), columns=list("abcde")).assign(target=rng.choice(["x", "y"], 400))
    analysis = pipeline.autopilot(df, preset="Fast")
    assert analysis.model.diagnosis.level == "critical"


def test_imbalanced_multiclass_and_rare_classes(rng):
    y = np.array(["common"] * 400 + ["medium"] * 150 + ["scarce"] * 40 + ["tiny"] * 3)
    x = pd.Series(y).map({"common": 0, "medium": 2, "scarce": 4, "tiny": 9}).to_numpy() + rng.normal(size=len(y))
    analysis = pipeline.autopilot(pd.DataFrame({"x": x, "z": rng.normal(size=len(y)), "class": y}), preset="Fast")
    assert analysis.model.metric == "f1_macro" and "tiny" not in analysis.model.classes
    assert any("tiny" in c for c in analysis.assessment.cautions)
    assert analysis.model.test_score > 0.6


def test_rare_positive_uses_average_precision(rng):
    x = rng.normal(size=1500)
    fraud = (x + rng.normal(0, 0.5, 1500) > 2).astype(int)
    analysis = pipeline.autopilot(pd.DataFrame({"x": x, "z": rng.normal(size=1500), "fraud": fraud}), preset="Fast")
    assert analysis.model.metric == "average_precision" and analysis.model.positive_class == 1


def test_grouped_rows_stay_on_one_side(rng):
    patient = np.repeat(np.arange(80), 5)
    level = rng.normal(size=80)[patient]
    df = pd.DataFrame(
        {
            "patient_id": patient,
            "x": level + rng.normal(0, 0.1, 400),
            "z": rng.normal(size=400),
            "target": 3 * level + rng.normal(size=400),
        }
    )
    analysis = pipeline.autopilot(df, preset="Fast")
    result = analysis.model
    train = set(analysis.data.loc[result.X_train.index, "patient_id"])
    assert not train & set(analysis.data.loc[result.X_test.index, "patient_id"])


def test_time_split_tests_on_the_future():
    analysis = pipeline.analyse(sample("customer_churn.csv"))
    pipeline.train_supervised(analysis, "churn", td.CLASSIFICATION, preset="Fast", time_column="signup_date")
    result = analysis.model
    assert result.X_train["signup_date"].max() <= result.X_test["signup_date"].min()


def test_save_reload_and_predict_unseen_data(churn_analysis):
    bundle = pipeline.model_bundle(churn_analysis, "Churn / model")
    path = persistence.save_model(bundle)
    assert persistence.list_models()["file"].tolist() == [path.stem]
    reloaded = persistence.load_model(path.stem)
    unseen = sample("customer_churn_new.csv")
    before, after = predict(bundle, unseen).table, predict(reloaded, unseen).table
    pd.testing.assert_frame_equal(before, after)
    assert after["predicted_churn"].isin(["Yes", "No"]).all() and after["probability_Yes"].between(0, 1).all()
    assert persistence.save_model(bundle) != path  # never overwrites
    persistence.delete_model(path.stem)
    assert path.stem not in persistence.list_models()["file"].tolist()


def test_labelled_new_data_is_scored(churn_analysis):
    result = predict(pipeline.model_bundle(churn_analysis, "m"), sample("customer_churn_new_labelled.csv"))
    assert result.metrics["roc_auc"] > 0.7


def test_model_survives_a_new_process(housing_analysis, tmp_path):
    """The saved file must work without anything from the training session."""
    import subprocess
    import sys

    from conftest import SAMPLES

    model, out = tmp_path / "house.autods", tmp_path / "out.csv"
    model.write_bytes(persistence.to_bytes(pipeline.model_bundle(housing_analysis, "house")))
    command = [
        sys.executable,
        "-m",
        "autods",
        "predict",
        str(model),
        str(SAMPLES / "house_prices.csv"),
        "--out",
        str(out),
    ]
    done = subprocess.run(command, capture_output=True, text=True, cwd=SAMPLES.parent)
    assert done.returncode == 0, done.stderr
    expected = predict(pipeline.model_bundle(housing_analysis, "house"), sample("house_prices.csv")).table
    np.testing.assert_allclose(pd.read_csv(out)["predicted_price"], expected["predicted_price"])


def test_tampered_or_foreign_model_is_refused(churn_analysis, monkeypatch):
    raw = persistence.to_bytes(pipeline.model_bundle(churn_analysis, "m"))
    with pytest.raises(persistence.UntrustedModelError):
        persistence.from_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
    monkeypatch.setenv("AUTODS_SIGNING_KEY", "another installation")
    with pytest.raises(persistence.UntrustedModelError):
        persistence.from_bytes(raw)
    with pytest.raises(persistence.ModelFileError):
        persistence.from_bytes(b"not a model")


def test_validation_of_new_columns(churn_analysis):
    bundle, new = pipeline.model_bundle(churn_analysis, "m"), sample("customer_churn_new.csv")
    renamed = new.rename(columns={"monthly_charges": "Monthly Charges"})
    report = validate(bundle, renamed)
    assert report.ok and report.renamed == {"Monthly Charges": "monthly_charges"}
    partial = validate(bundle, new.drop(columns="age").assign(region="Atlantis"))
    status = partial.checks.set_index("feature")["status"]
    assert partial.ok and status["age"] == "missing" and status["region"] == "new categories"
    assert len(predict(bundle, new.drop(columns="age")).table) == len(new)
    with pytest.raises(ValueError, match="meaningless"):
        predict(bundle, new[["age"]])


def test_drift(churn_analysis):
    bundle = pipeline.model_bundle(churn_analysis, "m")
    assert detect_drift(bundle, sample("customer_churn_new.csv")).level == STABLE
    drifted = detect_drift(bundle, sample("customer_churn_drifted.csv"))
    levels = drifted.table.set_index("feature")["drift"]
    assert drifted.level == MAJOR and levels["contract"] == MAJOR and levels["monthly_charges"] == MAJOR
    assert levels["age"] == STABLE
    with pytest.raises(ValueError, match="at least 30"):
        detect_drift(bundle, sample("customer_churn_new.csv").head(10))
