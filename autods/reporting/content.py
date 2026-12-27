"""Turn an analysis into report sections, independent of the output format."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from autods.analysis import task_detection as td
from autods.backend.pipeline import Analysis
from autods.ml.drift import DriftReport
from autods.ml.evaluation import METRIC_LABELS
from autods.ml.predict import PredictionResult
from autods.utils.text import fmt
from autods.viz import static


@dataclass
class Section:
    title: str
    paragraphs: list[str] = field(default_factory=list)
    bullets: list[str] = field(default_factory=list)
    tables: list[tuple[str, pd.DataFrame]] = field(default_factory=list)
    figures: list[tuple[str, bytes]] = field(default_factory=list)


def _metrics_table(metrics: dict[str, float]) -> pd.DataFrame:
    return pd.DataFrame([(METRIC_LABELS.get(k, k), v) for k, v in metrics.items()], columns=["metric", "value"])


def executive_summary(analysis: Analysis) -> list[str]:
    """The findings a reader needs if they read nothing else."""
    p, points = analysis.profile, []
    points.append(
        f"{analysis.name} has {fmt(p.rows)} rows and {p.columns} columns, with {p.missing_fraction:.1%} of cells missing."
    )
    if analysis.model:
        r, (low, high) = analysis.model, analysis.model.test_interval
        points.append(
            f"The best model for {r.target} is {r.best.name.lower()}, scoring {METRIC_LABELS[r.metric]} {r.test_score:.3f} on held-out rows "
            f"(95% interval {low:.3f} to {high:.3f}); a naive guess scores {r.baseline_score:.3f}."
        )
        points.append(r.diagnosis.message)
        if analysis.explanation:
            top = analysis.explanation.importance.head(3)["feature"].tolist()
            points.append(f"It relies most on {', '.join(top)}.")
    if analysis.clusters:
        points.append(f"{analysis.clusters.algorithm} found {analysis.clusters.k} groups. {analysis.clusters.verdict}")
    if analysis.forecast:
        points.append(
            f"{analysis.forecast.value_column} was forecast {len(analysis.forecast.forecast)} periods ahead. {analysis.forecast.verdict}"
        )
    if not (analysis.model or analysis.clusters or analysis.forecast):
        points.extend(analysis.tasks.explanation)
    return points


def build_sections(
    analysis: Analysis, prediction: PredictionResult | None = None, drift: DriftReport | None = None
) -> list[Section]:
    """Report sections for whichever steps have been run."""
    p, eda = analysis.profile, analysis.eda
    sections = [Section("Summary", bullets=executive_summary(analysis))]

    data = Section("Data and quality", bullets=list(p.warnings))
    data.tables.append(("Columns", p.summary[["column", "type", "missing_%", "unique", "outliers", "skew", "note"]]))
    data.tables.append(("Cleaning log", analysis.cleaning.log()))
    gaps = p.summary[p.summary["missing"] > 0].sort_values("missing_%", ascending=False).head(12)
    if len(gaps):
        data.figures.append(
            (
                "Missing values",
                static.bars(
                    gaps["column"].tolist(), gaps["missing_%"].tolist(), "Missing values by column", "% of rows"
                ),
            )
        )
    sections.append(data)

    explore = Section("Exploration", bullets=list(eda.insights))
    if len(eda.numeric):
        explore.tables.append(
            ("Numeric columns", eda.numeric[["column", "mean", "std", "min", "median", "max", "skew", "normal?"]])
        )
    if len(eda.categorical):
        explore.tables.append(("Categorical columns", eda.categorical))
    if len(eda.associations):
        explore.tables.append(("Strongest relationships (Holm-adjusted p-values)", eda.associations.head(10)))
    if not eda.correlation.empty:
        explore.figures.append(("Correlation", static.correlation(eda.correlation)))
    sections.append(explore)

    sections.append(
        Section(
            "Recommended analysis",
            paragraphs=[f"Recommendation: {analysis.tasks.recommended}."],
            bullets=list(analysis.tasks.explanation),
        )
    )

    if analysis.model:
        sections.append(_model_section(analysis))
    if analysis.explanation:
        e = analysis.explanation
        part = Section(
            "What drives the predictions", paragraphs=[e.note, f"SHAP values are in units of {e.unit} ({e.method})."]
        )
        top = e.importance.head(10)
        part.figures.append(
            (
                "Permutation importance",
                static.bars(
                    top["feature"].tolist(),
                    top["importance"].tolist(),
                    "Permutation importance",
                    f"Drop in {METRIC_LABELS[analysis.model.metric]} when shuffled",
                ),
            )
        )
        shapes = e.shap_importance.head(10)
        part.figures.append(
            (
                "SHAP importance",
                static.bars(
                    shapes["feature"].tolist(),
                    shapes["mean |SHAP|"].tolist(),
                    "Average size of each feature's effect",
                    "mean |SHAP value|",
                ),
            )
        )
        sections.append(part)
    if analysis.clusters:
        k = analysis.clusters
        part = Section("Segments", paragraphs=[k.verdict], bullets=list(k.descriptions))
        part.tables.append(("Average values per cluster", k.numeric_profile.reset_index()))
        if k.category_profile.shape[1]:
            part.tables.append(("Most common category per cluster", k.category_profile.reset_index()))
        part.figures.append(("Clusters", static.clusters(k.projection)))
        sections.append(part)
    if analysis.forecast:
        f = analysis.forecast
        part = Section("Forecast", paragraphs=[f.verdict], bullets=list(f.notes))
        part.tables.append(("Backtest", f.backtest))
        part.tables.append(("Forecast", f.forecast.reset_index(names="period")))
        part.figures.append(("Forecast", static.forecast(f)))
        sections.append(part)
    if prediction:
        part = Section(
            "Predictions on new data",
            paragraphs=[f"{fmt(len(prediction.table))} new rows were scored."],
            bullets=list(prediction.validation.warnings),
        )
        if prediction.metrics:
            part.tables.append(
                ("Accuracy on the new data, which included the answers", _metrics_table(prediction.metrics))
            )
        sections.append(part)
    if drift:
        part = Section("Data drift", paragraphs=[drift.message])
        part.tables.append(
            ("Drift by feature", drift.table[["feature", "psi", "p_value", "missing_before", "missing_now", "drift"]])
        )
        sections.append(part)
    sections.append(Section("Limits of this analysis", bullets=_limits(analysis)))
    return sections


def _model_section(analysis: Analysis) -> Section:
    r = analysis.model
    part = Section(f"Predicting {r.target}")
    part.paragraphs = [
        f"Task: {r.task}. {r.metric_reason} {r.split_note}",
        f"{r.best.name} won on cross-validation and was then scored once on {fmt(len(r.y_test))} held-out rows. {r.diagnosis.message}",
    ]
    part.bullets = [*(analysis.assessment.cautions if analysis.assessment else []), *r.notes]
    part.tables = [
        ("Held-out performance", _metrics_table(r.test_metrics)),
        ("Models compared", r.leaderboard()[["model", "cv_score", "cv_std", "train_score", "tuned", "status"]]),
        (
            "Why each algorithm was or was not used",
            pd.DataFrame(
                [(d.name, "used" if d.selected else "skipped", d.reason) for d in r.decisions],
                columns=["algorithm", "decision", "reason"],
            ),
        ),
        ("Preprocessing inside the model", r.plan.table()),
    ]
    part.figures = [
        ("Target", static.distribution(analysis.data[r.target])),
        ("Comparison", static.leaderboard(r.leaderboard(), METRIC_LABELS[r.metric])),
    ]
    truth = r.y_test.to_numpy()
    if r.task == td.CLASSIFICATION:
        part.figures.append(("Confusion matrix", static.confusion(truth, r.test_predictions, r.classes)))
    else:
        part.figures.append(
            ("Predicted against actual", static.predicted_vs_actual(truth, r.test_predictions, r.target))
        )
    return part


def _limits(analysis: Analysis) -> list[str]:
    limits = ["Relationships here are associations. They do not show that one thing causes another."]
    if analysis.model:
        limits.append("Scores hold only for data like the training data. Check drift before each new batch.")
    if analysis.clusters:
        limits.append(
            "Cluster numbers are labels without order, and another choice of columns would give other groups."
        )
    if analysis.forecast:
        limits.append(
            "The forecast assumes past patterns continue and knows nothing about planned changes or one-off events."
        )
    return limits
