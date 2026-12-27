"""Find natural groups, choose how many there are, and check that they are real."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestCentroid
from sklearn.pipeline import Pipeline

from autods import config
from autods.data import types as t
from autods.data.preprocessing import build_preprocessor, plan_preprocessing
from autods.data.types import ColumnSchema

SEED = config.RANDOM_STATE
MAX_ROWS = 5_000


class CentroidAssigner(BaseEstimator):
    """Give hierarchical clustering a ``predict`` for new rows via nearest centroid."""

    def __init__(self, n_clusters: int = 3):
        self.n_clusters = n_clusters

    def fit(self, X: np.ndarray, y: object = None) -> CentroidAssigner:
        self.labels_ = AgglomerativeClustering(self.n_clusters).fit_predict(X)
        self.assigner_ = NearestCentroid().fit(X, self.labels_)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.assigner_.predict(X)


@dataclass
class ClusteringResult:
    features: list[str]
    algorithm: str
    k: int
    scores: pd.DataFrame  # every algorithm and k tried
    silhouette: float
    null_silhouette: float  # same method on shuffled data without structure
    stability: float  # agreement between clusterings of resampled rows
    verdict: str
    level: str
    model: Pipeline
    labels: np.ndarray
    data: pd.DataFrame
    projection: pd.DataFrame  # two principal components, for plotting
    explained_variance: float
    numeric_profile: pd.DataFrame
    category_profile: pd.DataFrame
    descriptions: list[str] = field(default_factory=list)


def _algorithms(rows: int) -> dict[str, object]:
    found: dict[str, object] = {
        "K-means": lambda k: KMeans(k, n_init=10, random_state=SEED),
        "Gaussian mixture": lambda k: GaussianMixture(k, random_state=SEED, reg_covar=1e-4, n_init=2),
    }
    if rows <= 3_000:  # hierarchical clustering needs memory quadratic in rows
        found["Hierarchical (Ward)"] = lambda k: CentroidAssigner(k)
    return found


def _labels(model: object, X: np.ndarray) -> np.ndarray:
    fitted = clone(model).fit(X)
    return fitted.predict(X)


def _silhouette(X: np.ndarray, labels: np.ndarray) -> float:
    sizes = np.bincount(labels)
    if len(sizes[sizes > 0]) < 2 or sizes[sizes > 0].min() < max(2, 0.01 * len(X)):
        return float("nan")  # slivers are outliers, not segments
    return float(silhouette_score(X, labels, sample_size=min(len(X), 2_000), random_state=SEED))


def _stability(model: object, X: np.ndarray, repeats: int = 5) -> float:
    """Mean adjusted Rand index between the full clustering and ones from 80% of rows."""
    rng, full, scores = np.random.default_rng(SEED), _labels(model, X), []
    for _ in range(repeats):
        rows = rng.choice(len(X), int(0.8 * len(X)), replace=False)
        scores.append(adjusted_rand_score(full, clone(model).fit(X[rows]).predict(X)))
    return float(np.mean(scores))


def cluster(
    data: pd.DataFrame, schema: dict[str, ColumnSchema], features: list[str], k: int | None = None
) -> ClusteringResult:
    """Compare algorithms and cluster counts by silhouette, then profile the winner."""
    usable = [f for f in features if schema[f].kind in (t.NUMERIC, t.CATEGORICAL, t.BOOLEAN)]
    if len(data) < config.MIN_ROWS_CLUSTERING or len(usable) < 2:
        raise ValueError(f"Clustering needs {config.MIN_ROWS_CLUSTERING} rows and two numeric or categorical columns.")
    frame = data[usable]
    fit_rows = frame.sample(min(len(frame), MAX_ROWS), random_state=SEED)
    plan = plan_preprocessing(fit_rows, schema, usable, supervised=False)
    prep = build_preprocessor(plan, scale=True)
    X = np.asarray(prep.fit_transform(fit_rows), dtype=float)

    rows = []
    options = [k] if k else range(2, min(8, len(X) // 10) + 1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name, build in _algorithms(len(X)).items():
            for count in options:
                labels = _labels(build(count), X)
                valid = len(np.unique(labels)) > 1
                rows.append(
                    {
                        "algorithm": name,
                        "k": count,
                        "silhouette": _silhouette(X, labels),
                        "davies_bouldin": davies_bouldin_score(X, labels) if valid else np.nan,
                    }
                )
        scores = pd.DataFrame(rows)
        if scores["silhouette"].notna().sum() == 0:
            raise ValueError("No clustering produced groups of a meaningful size.")
        best = scores.loc[scores["silhouette"].idxmax()]
        algorithm, chosen_k = str(best["algorithm"]), int(best["k"])
        model = _algorithms(len(X))[algorithm](chosen_k)

        # Shuffling each column keeps its distribution but destroys any grouping.
        rng = np.random.default_rng(SEED)
        shuffled = np.column_stack([rng.permutation(X[:, j]) for j in range(X.shape[1])])
        null = _silhouette(shuffled, _labels(KMeans(chosen_k, n_init=5, random_state=SEED), shuffled))
        stability = _stability(model, X)
        fitted = clone(model).fit(X)

    silhouette, null = float(best["silhouette"]), 0.0 if np.isnan(null) else null
    pipeline = Pipeline([("prep", prep), ("model", fitted)])
    labels = np.asarray(pipeline.predict(frame))
    level, verdict = _verdict(silhouette, null, stability)
    components = PCA(2, random_state=SEED).fit(X)
    points = components.transform(np.asarray(prep.transform(frame), dtype=float))
    numeric, categories, descriptions = _profile(frame, labels, schema)
    return ClusteringResult(
        features=usable,
        algorithm=algorithm,
        k=chosen_k,
        scores=scores,
        silhouette=silhouette,
        null_silhouette=null,
        stability=stability,
        verdict=verdict,
        level=level,
        model=pipeline,
        labels=labels,
        data=frame,
        projection=pd.DataFrame({"component 1": points[:, 0], "component 2": points[:, 1], "cluster": labels}),
        explained_variance=float(components.explained_variance_ratio_.sum()),
        numeric_profile=numeric,
        category_profile=categories,
        descriptions=descriptions,
    )


def _verdict(silhouette: float, null: float, stability: float) -> tuple[str, str]:
    facts = f"silhouette {silhouette:.2f} against {null:.2f} for shuffled data, stability {stability:.2f}"
    if silhouette - null < 0.05 or silhouette < 0.15:
        return "critical", f"No convincing groups ({facts}). The split below is arbitrary; do not act on it."
    if silhouette < 0.35 or stability < 0.75:
        return "warning", f"Groups exist but overlap or shift between samples ({facts}). Use them as a rough guide."
    return "good", f"The groups are well separated and reproducible ({facts})."


def _profile(
    frame: pd.DataFrame, labels: np.ndarray, schema: dict[str, ColumnSchema]
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Averages per cluster and a sentence on what sets each cluster apart."""
    numeric = [c for c in frame.columns if schema[c].kind == t.NUMERIC]
    other = [c for c in frame.columns if c not in numeric]
    grouped = frame.groupby(labels)
    sizes = grouped.size()
    means = grouped[numeric].mean() if numeric else pd.DataFrame(index=sizes.index)
    means.insert(0, "rows", sizes)
    modes = pd.DataFrame(
        {c: grouped[c].agg(lambda s: s.mode().iloc[0] if s.notna().any() else "–") for c in other}, index=sizes.index
    )
    means.index.name = modes.index.name = "cluster"
    descriptions = []
    spread = frame[numeric].std().replace(0, np.nan) if numeric else pd.Series(dtype=float)
    for label in sizes.index:
        parts = []
        if numeric:
            distance = ((means.loc[label, numeric] - frame[numeric].mean()) / spread).dropna().astype(float)
            for column in distance.abs().sort_values(ascending=False).index[:3]:
                if abs(distance[column]) >= 0.4:
                    parts.append(f"{'high' if distance[column] > 0 else 'low'} {column}")
        members = frame[labels == label]
        for column in other:
            share = (members[column] == modes.loc[label, column]).mean()
            if share - (frame[column] == modes.loc[label, column]).mean() > 0.2:
                parts.append(f"mostly {column} '{modes.loc[label, column]}'")
        summary = ", ".join(parts[:4]) if parts else "close to the overall average"
        descriptions.append(f"Cluster {label} ({sizes[label] / len(frame):.0%} of rows): {summary}.")
    return means, modes, descriptions
