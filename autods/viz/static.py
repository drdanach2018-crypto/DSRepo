"""Static Matplotlib charts for reports. Every function returns PNG bytes."""

from __future__ import annotations

import io

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from sklearn.metrics import confusion_matrix

from autods.viz import theme as c

_DIVERGING = LinearSegmentedColormap.from_list("diverging", c.DIVERGING)
_SEQUENTIAL = LinearSegmentedColormap.from_list("sequential", c.SEQUENTIAL)


def _canvas(width: float = 7.0, height: float = 3.6) -> tuple[Figure, object]:
    # Figure objects are used directly because pyplot's global state is not thread-safe.
    figure = Figure(figsize=(width, height), dpi=160, layout="constrained", facecolor=c.SURFACE)
    axes = figure.add_subplot()
    axes.spines[["top", "right"]].set_visible(False)
    axes.spines[["left", "bottom"]].set_color(c.AXIS)
    axes.tick_params(colors=c.INK_SOFT, labelsize=8, length=0)
    axes.grid(color=c.GRID, linewidth=0.8)
    axes.set_axisbelow(True)
    return figure, axes


def _finish(figure: Figure, axes: object, title: str, x: str = "", y: str = "") -> bytes:
    axes.set_title(title, loc="left", fontsize=10.5, color=c.INK, fontweight="bold")
    axes.set_xlabel(x, fontsize=8.5, color=c.INK_SOFT)
    axes.set_ylabel(y, fontsize=8.5, color=c.INK_SOFT)
    buffer = io.BytesIO()
    FigureCanvasAgg(figure).print_png(buffer)
    return buffer.getvalue()


def _short(label: object, length: int = 28) -> str:
    text = str(label)
    return text if len(text) <= length else text[: length - 1] + "…"


def bars(labels: list, values: list, title: str, axis: str, digits: str = ".3g") -> bytes:
    figure, axes = _canvas(height=1.2 + 0.3 * len(labels))
    names = [_short(v) for v in labels]
    drawn = axes.barh(range(len(names)), values, height=0.6, color=c.PRIMARY)
    axes.set_yticks(range(len(names)), names)
    axes.bar_label(drawn, fmt=lambda v: format(v, digits), padding=3, fontsize=8, color=c.INK_SOFT)
    axes.invert_yaxis()
    axes.margins(x=0.12)
    axes.grid(axis="y", visible=False)
    return _finish(figure, axes, title, axis)


def distribution(values: pd.Series) -> bytes:
    """Histogram for numbers, bars for categories."""
    present = values.dropna()
    if not pd.api.types.is_numeric_dtype(present) or present.nunique() <= 10:
        counts = present.value_counts().head(15)
        return bars(list(counts.index), counts.tolist(), f"Distribution of {values.name}", "Rows", ",.0f")
    figure, axes = _canvas()
    axes.hist(present, bins=min(40, max(10, int(np.sqrt(len(present))))), color=c.PRIMARY, edgecolor=c.SURFACE)
    axes.axvline(present.median(), color=c.INK_SOFT, linestyle="--", linewidth=1.5)
    axes.annotate(
        f"median {present.median():,.4g}",
        (present.median(), 1),
        xycoords=("data", "axes fraction"),
        xytext=(5, -10),
        textcoords="offset points",
        fontsize=8,
        color=c.INK_SOFT,
    )
    return _finish(figure, axes, f"Distribution of {values.name}", str(values.name), "Rows")


def correlation(matrix: pd.DataFrame, limit: int = 14) -> bytes:
    keep = set((matrix.abs().sum() - 1).sort_values(ascending=False).index[:limit])
    shown = matrix.loc[[m for m in matrix.index if m in keep], [m for m in matrix.columns if m in keep]]
    size = max(3.6, 1.6 + 0.42 * len(shown))
    figure, axes = _canvas(min(7.0, size + 1.6), size)
    image = axes.imshow(shown, cmap=_DIVERGING, vmin=-1, vmax=1)
    names = [_short(v, 20) for v in shown.columns]
    axes.set_xticks(range(len(names)), names, rotation=40, ha="right")
    axes.set_yticks(range(len(names)), names)
    axes.grid(visible=False)
    for i, j in np.ndindex(shown.shape):
        value = shown.iat[i, j]
        axes.text(
            j, i, f"{value:.2f}", ha="center", va="center", fontsize=6.5, color="white" if abs(value) > 0.55 else c.INK
        )
    figure.colorbar(image, ax=axes, shrink=0.7).ax.tick_params(labelsize=7, colors=c.INK_SOFT, length=0)
    return _finish(figure, axes, "Spearman correlation")


def leaderboard(table: pd.DataFrame, metric: str) -> bytes:
    ok = table[table["cv_score"].notna()].reset_index(drop=True)
    figure, axes = _canvas(height=1.4 + 0.36 * len(ok))
    rows = np.arange(len(ok))
    axes.hlines(rows, ok["cv_score"], ok["train_score"], color=c.GRID, linewidth=3)
    axes.scatter(ok["train_score"], rows, s=45, color=c.SECONDARY, label="Training rows", zorder=3)
    axes.errorbar(
        ok["cv_score"],
        rows,
        xerr=ok["cv_std"],
        fmt="o",
        markersize=6.5,
        color=c.PRIMARY,
        label="Cross-validation (± 1 sd)",
        zorder=4,
    )
    axes.set_yticks(rows, ok["model"])
    axes.invert_yaxis()
    axes.grid(axis="y", visible=False)
    figure.legend(loc="outside lower center", ncols=2, frameon=False, fontsize=8, labelcolor=c.INK_SOFT)
    return _finish(figure, axes, "Model comparison: a long gap means overfitting", metric)


def confusion(y: np.ndarray, predicted: np.ndarray, classes: list) -> bytes:
    counts = confusion_matrix(y, predicted, labels=classes)
    share = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)
    size = min(6.5, 2.6 + 0.4 * len(classes))
    figure, axes = _canvas(size + 1, size)
    axes.imshow(share, cmap=_SEQUENTIAL, vmin=0, vmax=1)
    axes.grid(visible=False)
    names = [_short(v, 14) for v in classes]
    axes.set_xticks(range(len(names)), names, rotation=0 if len(names) <= 4 else 40)
    axes.set_yticks(range(len(names)), names)
    for i, j in np.ndindex(counts.shape):
        axes.text(
            j,
            i,
            f"{counts[i, j]}\n{share[i, j]:.0%}",
            ha="center",
            va="center",
            fontsize=8 if len(names) <= 8 else 5.5,
            color="white" if share[i, j] > 0.45 else c.INK,
        )
    return _finish(figure, axes, "Confusion matrix (held-out rows)", "Predicted", "True")


def predicted_vs_actual(y: np.ndarray, predicted: np.ndarray, target: str) -> bytes:
    figure, axes = _canvas(5.4, 4.0)
    low, high = min(y.min(), predicted.min()), max(y.max(), predicted.max())
    axes.plot([low, high], [low, high], color=c.INK_SOFT, linestyle="--", linewidth=1.5)
    axes.scatter(y, predicted, s=18, alpha=0.6, color=c.PRIMARY, edgecolors=c.SURFACE, linewidths=0.4)
    return _finish(
        figure, axes, "Predicted against actual (dashed: perfect)", f"Actual {target}", f"Predicted {target}"
    )


def clusters(points: pd.DataFrame) -> bytes:
    figure, axes = _canvas(6.4, 4.0)
    for i, label in enumerate(sorted(points["cluster"].unique())):
        part = points[points["cluster"] == label]
        axes.scatter(
            part["component 1"],
            part["component 2"],
            s=16,
            alpha=0.6,
            color=c.CATEGORICAL[i % 8],
            edgecolors=c.SURFACE,
            linewidths=0.3,
        )
        axes.annotate(
            str(label),
            (part["component 1"].median(), part["component 2"].median()),
            fontsize=12,
            fontweight="bold",
            color=c.INK,
            ha="center",
            bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "none", "pad": 2},
        )
    return _finish(figure, axes, "Clusters on two principal components", "Component 1", "Component 2")


def forecast(result: object) -> bytes:
    figure, axes = _canvas(7.0, 3.4)
    history, future = result.history, result.forecast
    axes.fill_between(
        future.index, future["lower"], future["upper"], color=c.SECONDARY, alpha=0.15, linewidth=0, label="90% range"
    )
    axes.plot(history.index, history, color=c.PRIMARY, linewidth=1.8, label="History")
    axes.plot(
        [history.index[-1], *future.index],
        [history.iloc[-1], *future["forecast"]],
        color=c.SECONDARY,
        linewidth=1.8,
        label="Forecast",
    )
    figure.legend(loc="outside lower center", ncols=3, frameon=False, fontsize=8, labelcolor=c.INK_SOFT)
    return _finish(figure, axes, f"{result.value_column}: history and forecast")
