"""Run the demo workflow and write the numbers the user guide quotes to docs/guide_facts.json."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from autods.backend import pipeline  # noqa: E402
from autods.data.loader import load_dataset  # noqa: E402
from autods.ml.drift import detect_drift  # noqa: E402
from autods.ml.predict import predict  # noqa: E402


def main() -> None:
    samples = ROOT / "sample_data"
    analysis = pipeline.autopilot(load_dataset(samples / "customer_churn.csv"), "customer_churn.csv")
    result, bundle = analysis.model, pipeline.model_bundle(analysis, "churn")
    new = predict(bundle, load_dataset(samples / "customer_churn_new.csv"))
    labelled = predict(bundle, load_dataset(samples / "customer_churn_new_labelled.csv"))
    drift = detect_drift(bundle, load_dataset(samples / "customer_churn_drifted.csv"))
    facts = {
        "rows": analysis.profile.rows,
        "columns": analysis.profile.columns,
        "best": result.best.name,
        "cv": result.best.cv_mean,
        "test": result.test_score,
        "interval": result.test_interval,
        "baseline": result.baseline_score,
        "metrics": result.test_metrics,
        "test_rows": len(result.y_test),
        "leaderboard": result.leaderboard()[["model", "cv_score", "train_score"]].to_dict("records"),
        "importance": analysis.explanation.importance.head(3)["feature"].tolist(),
        "new_rows": len(new.table),
        "new_yes": int((new.table["predicted_churn"] == "Yes").sum()),
        "labelled_auc": labelled.metrics["roc_auc"],
        "labelled_accuracy": labelled.metrics["accuracy"],
        "drift_message": drift.message,
        "drift_top": drift.table.head(3)[["feature", "psi", "drift"]].to_dict("records"),
    }
    (ROOT / "docs" / "guide_facts.json").write_text(json.dumps(facts, indent=2) + "\n")


if __name__ == "__main__":
    main()
