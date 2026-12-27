"""Candidate algorithms and the rules for when each one is worth trying."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from scipy.stats import loguniform, randint, uniform
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import ElasticNet, LogisticRegression, Ridge
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR

from autods import config
from autods.analysis.task_detection import CLASSIFICATION

SEED = config.RANDOM_STATE


@dataclass(frozen=True)
class DataTraits:
    """The facts algorithm selection depends on."""

    rows: int
    features: int
    task: str
    imbalanced: bool = False


@dataclass(frozen=True)
class ModelSpec:
    name: str
    family: str  # "linear", "tree" or "other"; decides which SHAP explainer applies
    build: Callable[[], object]
    scale: bool
    space: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class Decision:
    name: str
    selected: bool
    reason: str


def _rules(traits: DataTraits) -> list[tuple[str, bool, str]]:
    n, p = traits.rows, traits.features
    classification = traits.task == CLASSIFICATION
    rules = [
        (
            "Logistic regression" if classification else "Ridge regression",
            True,
            "Simple, interpretable reference that more complex models must beat",
        )
    ]
    if not classification:
        wide = p >= 8
        rules.append(
            (
                "Elastic net",
                wide,
                "Drops unhelpful inputs among many" if wide else f"Only {p} features, so ridge already covers it",
            )
        )
    rules.append(("Random forest", True, "Robust default for mixed data and interactions"))
    rules.append(
        (
            "Extra trees",
            n < 20_000,
            "Lower variance than a random forest on small and medium data"
            if n < 20_000
            else "Redundant with random forest at this size",
        )
    )
    rules.append(
        (
            "Gradient boosting",
            n >= 200,
            "Usually strongest on tabular data of this size"
            if n >= 200
            else f"{n} rows are too few; boosting would overfit",
        )
    )
    svm = 60 <= n <= 5_000
    rules.append(
        (
            "Support vector machine",
            svm,
            "Smooth non-linear boundary; affordable at this size"
            if svm
            else "Training time grows too fast beyond 5,000 rows",
        )
    )
    knn = n <= 20_000 and p <= 20
    rules.append(
        (
            "K-nearest neighbours",
            knn,
            "Few features, so distances stay meaningful"
            if knn
            else "Distances lose meaning with many features or rows",
        )
    )
    if classification:
        nb = n < 1_000
        rules.append(
            (
                "Naive Bayes",
                nb,
                "Needs very little data" if nb else "Its independence assumption is outperformed at this size",
            )
        )
    return rules


def _specs(traits: DataTraits) -> dict[str, ModelSpec]:
    weight = "balanced" if traits.imbalanced else None
    leaf = {"min_samples_leaf": randint(1, 12), "max_features": uniform(0.2, 0.8), "max_depth": [None, 6, 12, 20]}
    neighbours = {"n_neighbors": randint(3, 40), "weights": ["uniform", "distance"], "p": [1, 2]}
    small_leaf = 5 if traits.rows < 500 else 20
    boosting = {
        "learning_rate": loguniform(0.02, 0.3),
        "max_leaf_nodes": randint(7, 63),
        "min_samples_leaf": randint(5, 50),
        "l2_regularization": loguniform(1e-3, 10),
        "max_iter": randint(80, 400),
    }
    if traits.task == CLASSIFICATION:
        specs = [
            ModelSpec(
                "Logistic regression",
                "linear",
                lambda: LogisticRegression(max_iter=2000, class_weight=weight),
                True,
                {"C": loguniform(1e-3, 100)},
            ),
            ModelSpec(
                "Random forest",
                "tree",
                lambda: RandomForestClassifier(200, min_samples_leaf=2, class_weight=weight, random_state=SEED),
                False,
                leaf,
            ),
            ModelSpec(
                "Extra trees",
                "tree",
                lambda: ExtraTreesClassifier(200, min_samples_leaf=2, class_weight=weight, random_state=SEED),
                False,
                leaf,
            ),
            ModelSpec(
                "Gradient boosting",
                "tree",
                lambda: HistGradientBoostingClassifier(
                    min_samples_leaf=small_leaf, learning_rate=0.08, class_weight=weight, random_state=SEED
                ),
                False,
                boosting,
            ),
            ModelSpec(
                "Support vector machine",
                "other",
                lambda: CalibratedClassifierCV(SVC(class_weight=weight, random_state=SEED), cv=3, ensemble=False),
                True,
                {"estimator__C": loguniform(0.1, 100), "estimator__gamma": loguniform(1e-3, 1)},
            ),
            ModelSpec("K-nearest neighbours", "other", lambda: KNeighborsClassifier(15), True, neighbours),
            ModelSpec("Naive Bayes", "other", lambda: GaussianNB(), True, {"var_smoothing": loguniform(1e-10, 1e-1)}),
        ]
    else:
        specs = [
            ModelSpec("Ridge regression", "linear", lambda: Ridge(), True, {"alpha": loguniform(1e-3, 1e3)}),
            ModelSpec(
                "Elastic net",
                "linear",
                lambda: ElasticNet(alpha=0.01, max_iter=5000),
                True,
                {"alpha": loguniform(1e-4, 10), "l1_ratio": uniform(0.05, 0.95)},
            ),
            ModelSpec(
                "Random forest",
                "tree",
                lambda: RandomForestRegressor(200, min_samples_leaf=2, random_state=SEED),
                False,
                leaf,
            ),
            ModelSpec(
                "Extra trees",
                "tree",
                lambda: ExtraTreesRegressor(200, min_samples_leaf=2, random_state=SEED),
                False,
                leaf,
            ),
            ModelSpec(
                "Gradient boosting",
                "tree",
                lambda: HistGradientBoostingRegressor(
                    min_samples_leaf=small_leaf, learning_rate=0.08, random_state=SEED
                ),
                False,
                boosting,
            ),
            ModelSpec(
                "Support vector machine",
                "other",
                lambda: TransformedTargetRegressor(SVR(), transformer=StandardScaler()),
                True,
                {
                    "regressor__C": loguniform(0.1, 100),
                    "regressor__gamma": loguniform(1e-3, 1),
                    "regressor__epsilon": loguniform(0.01, 0.5),
                },
            ),
            ModelSpec("K-nearest neighbours", "other", lambda: KNeighborsRegressor(15), True, neighbours),
        ]
    return {s.name: s for s in specs}


def select_models(traits: DataTraits) -> tuple[list[ModelSpec], list[Decision]]:
    """Algorithms suited to this dataset, with a reason for every inclusion and exclusion."""
    decisions = [Decision(name, chosen, reason) for name, chosen, reason in _rules(traits)]
    specs = _specs(traits)
    return [specs[d.name] for d in decisions if d.selected], decisions
