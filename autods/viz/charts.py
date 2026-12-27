"""Interactive Plotly charts for the web app. Every function returns a Figure."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve

from autods.viz import theme as c

FONT = "Inter, system-ui, -apple-system, 'Segoe UI', sans-serif"
MAX_POINTS = 3_000


def _scale(colours: list[str]) -> list[list]:
    return [[i / (len(colours) - 1), colour] for i, colour in enumerate(colours)]


def _style(figure: go.Figure, title: str, height: int = 380, x: str = "", y: str = "") -> go.Figure:
    figure.update_layout(
        title={"text": title, "font": {"size": 15, "color": c.INK}, "x": 0, "xref": "paper"},
        height=height,
        paper_bgcolor=c.SURFACE,
        plot_bgcolor=c.SURFACE,
        font={"family": FONT, "size": 12, "color": c.INK_SOFT},
        margin={"l": 10, "r": 20, "t": 60, "b": 10},
        legend={"orientation": "h", "y": 1.0, "yanchor": "bottom", "x": 1, "xanchor": "right"},
        hoverlabel={"bgcolor": c.SURFACE, "font": {"color": c.INK}},
        colorway=c.CATEGORICAL,
        bargap=0.25,
    )
    figure.update_xaxes(gridcolor=c.GRID, linecolor=c.AXIS, zeroline=False, automargin=True)
    figure.update_yaxes(gridcolor=c.GRID, linecolor=c.AXIS, zeroline=False, automargin=True)
    if x:
        figure.update_xaxes(title_text=x)
    if y:
        figure.update_yaxes(title_text=y)
    return figure


def _bars(
    labels: list, values: list, title: str, axis: str, text: list[str] | None = None, errors: list | None = None
) -> go.Figure:
    """Horizontal bars, largest at the top."""
    figure = go.Figure(
        go.Bar(
            x=list(values)[::-1],
            y=[str(v) for v in labels][::-1],
            orientation="h",
            marker={"color": c.PRIMARY, "cornerradius": 4},
            text=text[::-1] if text else None,
            textposition="outside",
            textfont={"color": c.INK_SOFT},
            cliponaxis=False,
            error_x={"array": list(errors)[::-1], "color": c.INK_SOFT, "thickness": 1} if errors is not None else None,
            hovertemplate="%{y}: %{x:.4g}<extra></extra>",
        )
    )
    _style(figure, title, height=max(220, 110 + 30 * len(labels)), x=axis)
    figure.update_yaxes(showgrid=False)
    return figure


def missing_values(summary: pd.DataFrame) -> go.Figure | None:
    gaps = summary[summary["missing"] > 0].sort_values("missing_%", ascending=False).head(25)
    if gaps.empty:
        return None
    return _bars(
        gaps["column"],
        gaps["missing_%"],
        "Missing values by column",
        "% of rows",
        [f"{v:.1f}%" for v in gaps["missing_%"]],
    )


def histogram(values: pd.Series, by: pd.Series | None = None) -> go.Figure:
    """Distribution of a numeric column, optionally split by a category of up to four levels."""
    figure = go.Figure()
    present = values.dropna()
    count = min(40, max(10, int(np.sqrt(len(present)))))
    low, width = float(present.min()), float(np.ptp(present)) / count or 1.0
    if (present == present.round()).all():
        # Whole-number bins, or some bars would cover more integers than others.
        low, width = low - 0.5, float(np.ceil(width))
    bins = {"start": low, "end": float(present.max()) + width, "size": width}
    if by is None:
        figure.add_histogram(
            x=present, xbins=bins, marker={"color": c.PRIMARY}, hovertemplate="%{x}: %{y} rows<extra></extra>"
        )
        figure.add_vline(
            x=present.median(),
            line={"color": c.INK_SOFT, "dash": "dash", "width": 1.5},
            annotation_text=f"median {present.median():.4g}",
        )
        _style(figure, f"Distribution of {values.name}", x=str(values.name), y="Rows")
        figure.update_layout(bargap=0.04)
        return figure
    for i, level in enumerate(by.value_counts().index[:4]):
        figure.add_histogram(
            x=values[by == level],
            xbins=bins,
            name=str(level),
            histnorm="percent",
            opacity=0.6,
            marker={"color": c.CATEGORICAL[i]},
        )
    _style(figure, f"{values.name} by {by.name}", x=str(values.name), y="% of group")
    figure.update_layout(barmode="overlay", bargap=0.04)
    return figure


def box_by_group(values: pd.Series, by: pd.Series) -> go.Figure:
    figure = go.Figure()
    for level in by.value_counts().index[:12]:
        figure.add_box(
            y=values[by == level], name=str(level), marker={"color": c.PRIMARY}, line={"width": 1.5}, showlegend=False
        )
    return _style(figure, f"{values.name} by {by.name}", x=str(by.name), y=str(values.name))


def category_counts(values: pd.Series, limit: int = 15) -> go.Figure:
    counts = values.value_counts()
    shown = counts.head(limit)
    title = f"Categories of {values.name}" + (f" (top {limit} of {len(counts)})" if len(counts) > limit else "")
    return _bars(shown.index, shown.to_numpy(), title, "Rows", [f"{v:,} ({v / counts.sum():.0%})" for v in shown])


def category_shares(a: pd.Series, b: pd.Series) -> go.Figure:
    """Share of each level of ``b`` inside each level of ``a``."""
    top = b.value_counts().index[:7]
    grouped = b.where(b.isin(top) | b.isna(), "Other")
    table = pd.crosstab(a, grouped, normalize="index").loc[a.value_counts().index[:12]] * 100
    figure = go.Figure()
    for i, level in enumerate([v for v in [*top, "Other"] if v in table.columns]):
        figure.add_bar(
            x=[str(v) for v in table.index],
            y=table[level],
            name=str(level),
            marker={"color": ([*c.CATEGORICAL[:7], c.NEUTRAL])[i], "line": {"color": c.SURFACE, "width": 2}},
        )
    _style(figure, f"{b.name} within each {a.name}", x=str(a.name), y="% of rows")
    figure.update_layout(barmode="stack")
    return figure


def scatter(data: pd.DataFrame, x: str, y: str, by: str | None = None) -> go.Figure:
    sample = data.sample(min(len(data), MAX_POINTS), random_state=0)
    figure = go.Figure()
    marker = {"size": 7, "opacity": 0.65, "line": {"color": c.SURFACE, "width": 0.5}}
    if by is None:
        figure.add_scatter(x=sample[x], y=sample[y], mode="markers", marker={**marker, "color": c.PRIMARY})
    else:
        levels = data[by].value_counts().index
        for i, level in enumerate(levels[:3]):  # more colours than three are hard to tell apart in a scatter
            part = sample[sample[by] == level]
            figure.add_scatter(
                x=part[x], y=part[y], mode="markers", name=str(level), marker={**marker, "color": c.CATEGORICAL[i]}
            )
        if len(levels) > 3:
            part = sample[~sample[by].isin(levels[:3])]
            figure.add_scatter(
                x=part[x], y=part[y], mode="markers", name="Other", marker={**marker, "color": c.NEUTRAL}
            )
    note = f" (sample of {MAX_POINTS:,})" if len(data) > MAX_POINTS else ""
    return _style(figure, f"{y} against {x}{note}", x=x, y=y)


def correlation_heatmap(matrix: pd.DataFrame, limit: int = 20) -> go.Figure:
    strongest = (matrix.abs().sum() - 1).sort_values(ascending=False).index[:limit]
    shown = matrix.loc[[m for m in matrix.index if m in strongest], [m for m in matrix.columns if m in strongest]]
    figure = go.Figure(
        go.Heatmap(
            z=shown, x=shown.columns, y=shown.index, zmin=-1, zmax=1, colorscale=_scale(c.DIVERGING), xgap=2, ygap=2,
            text=shown.round(2) if len(shown) <= 12 else None, texttemplate="%{text}" if len(shown) <= 12 else None,
            colorbar={"title": "ρ", "thickness": 12}, hovertemplate="%{y} and %{x}: %{z:.2f}<extra></extra>",
        )
    )  # fmt: skip
    _style(figure, "Spearman correlation between numeric columns", height=max(360, 140 + 32 * len(shown)))
    figure.update_yaxes(autorange="reversed", showgrid=False)
    figure.update_xaxes(showgrid=False)
    return figure


def leaderboard(table: pd.DataFrame, metric: str) -> go.Figure:
    """Cross-validation score with spread, and the training score for comparison."""
    ok = table[table["cv_score"].notna()].iloc[::-1]
    figure = go.Figure()
    for row in ok.itertuples():
        figure.add_scatter(
            x=[row.cv_score, row.train_score],
            y=[row.model] * 2,
            mode="lines",
            line={"color": c.GRID, "width": 3},
            showlegend=False,
            hoverinfo="skip",
        )
    figure.add_scatter(
        x=ok["train_score"],
        y=ok["model"],
        mode="markers",
        name="Training rows",
        marker={"size": 11, "color": c.SECONDARY},
        hovertemplate="%{y}, training: %{x:.3f}<extra></extra>",
    )
    figure.add_scatter(
        x=ok["cv_score"],
        y=ok["model"],
        mode="markers",
        name="Cross-validation (± 1 sd)",
        marker={"size": 11, "color": c.PRIMARY},
        error_x={"array": ok["cv_std"], "color": c.PRIMARY, "thickness": 1.5},
        hovertemplate="%{y}, cross-validation: %{x:.3f}<extra></extra>",
    )
    _style(figure, "Model comparison: a long gap means overfitting", height=140 + 42 * len(ok), x=metric)
    figure.update_yaxes(showgrid=False)
    return figure


def confusion(y: np.ndarray, predicted: np.ndarray, classes: list) -> go.Figure:
    counts = confusion_matrix(y, predicted, labels=classes)
    share = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)
    names = [str(v) for v in classes]
    figure = go.Figure(
        go.Heatmap(
            z=share, x=names, y=names, zmin=0, zmax=1, colorscale=_scale(c.SEQUENTIAL), xgap=2, ygap=2,
            text=[[f"{n}<br>{s:.0%}" for n, s in zip(*row, strict=True)] for row in zip(counts, share, strict=True)],
            texttemplate="%{text}" if len(classes) <= 12 else None, colorbar={"title": "Share of<br>true class", "thickness": 12, "tickformat": ".0%"},
            hovertemplate="true %{y}, predicted %{x}: %{z:.0%}<extra></extra>",
        )
    )  # fmt: skip
    _style(figure, "Confusion matrix on held-out rows", x="Predicted", y="True")
    figure.update_xaxes(type="category", showgrid=False)
    figure.update_yaxes(type="category", autorange="reversed", showgrid=False)
    return figure


def roc_and_pr(truth: np.ndarray, scores: np.ndarray, positive: object) -> go.Figure:
    figure = make_subplots(1, 2, subplot_titles=("ROC curve", "Precision-recall curve"), horizontal_spacing=0.12)
    fpr, tpr, _ = roc_curve(truth, scores)
    precision, recall, _ = precision_recall_curve(truth, scores)
    line = {"color": c.PRIMARY, "width": 2}
    guess = {"color": c.INK_SOFT, "width": 1.5, "dash": "dash"}
    figure.add_scatter(x=fpr, y=tpr, mode="lines", line=line, name="Model", row=1, col=1)
    figure.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=guess, name="Guessing", row=1, col=1)
    figure.add_scatter(x=recall, y=precision, mode="lines", line=line, showlegend=False, row=1, col=2)
    figure.add_scatter(x=[0, 1], y=[truth.mean()] * 2, mode="lines", line=guess, showlegend=False, row=1, col=2)
    _style(figure, f"Ranking quality for '{positive}'")
    figure.update_layout(legend={"y": -0.15, "yanchor": "top", "x": 0, "xanchor": "left"})
    figure.update_xaxes(title_text="False positive rate", row=1, col=1)
    figure.update_yaxes(title_text="True positive rate", row=1, col=1)
    figure.update_xaxes(title_text="Recall", row=1, col=2)
    figure.update_yaxes(title_text="Precision", range=[0, 1.02], row=1, col=2)
    return figure


def predicted_vs_actual(y: np.ndarray, predicted: np.ndarray, target: str) -> go.Figure:
    low, high = float(min(y.min(), predicted.min())), float(max(y.max(), predicted.max()))
    figure = go.Figure()
    figure.add_scatter(
        x=[low, high],
        y=[low, high],
        mode="lines",
        name="Perfect prediction",
        line={"color": c.INK_SOFT, "dash": "dash", "width": 1.5},
    )
    figure.add_scatter(
        x=y[:MAX_POINTS],
        y=predicted[:MAX_POINTS],
        mode="markers",
        name="Held-out rows",
        marker={"size": 7, "opacity": 0.6, "color": c.PRIMARY},
    )
    return _style(figure, f"Predicted against actual {target}", x=f"Actual {target}", y=f"Predicted {target}")


def residuals(y: np.ndarray, predicted: np.ndarray, target: str) -> go.Figure:
    figure = go.Figure()
    figure.add_hline(y=0, line={"color": c.INK_SOFT, "dash": "dash", "width": 1.5})
    figure.add_scatter(
        x=predicted[:MAX_POINTS],
        y=(y - predicted)[:MAX_POINTS],
        mode="markers",
        marker={"size": 7, "opacity": 0.6, "color": c.PRIMARY},
    )
    return _style(figure, "Residuals: look for curves or widening", x=f"Predicted {target}", y="Actual minus predicted")


def importance(table: pd.DataFrame, metric: str, limit: int = 12) -> go.Figure:
    top = table.head(limit)
    return _bars(
        top["feature"],
        top["importance"],
        "Permutation importance",
        f"Drop in {metric} when the column is shuffled",
        errors=top["std"],
    )


def shap_bar(table: pd.DataFrame, limit: int = 12) -> go.Figure:
    top = table.head(limit)
    return _bars(top["feature"], top["mean |SHAP|"], "Average size of each feature's effect", "mean |SHAP value|")


def shap_beeswarm(values: pd.DataFrame, data: pd.DataFrame, order: list[str], unit: str, limit: int = 10) -> go.Figure:
    """One dot per row and feature: position is the effect, colour is the feature's value."""
    figure, rng = go.Figure(), np.random.default_rng(0)
    features = order[:limit][::-1]
    for i, feature in enumerate(features):
        column = data[feature]
        numbers = column if pd.api.types.is_numeric_dtype(column) else pd.to_numeric(column, errors="coerce")
        colour = (
            numbers.rank(pct=True).fillna(0.5)
            if numbers.notna().mean() > 0.5
            else pd.Series(np.nan, index=column.index)
        )
        x = values[feature].to_numpy()
        # Jitter is wider where many dots share the same effect.
        density = np.histogram(x, 30)
        crowd = density[0][np.clip(np.digitize(x, density[1][1:-1]), 0, 29)] / max(1, density[0].max())
        figure.add_scatter(
            x=x, y=i + rng.uniform(-0.38, 0.38, len(x)) * crowd, mode="markers", showlegend=False,
            marker={"size": 6, "opacity": 0.8, "color": colour if colour.notna().any() else c.NEUTRAL, "colorscale": [[0, "#9dc8f7"], [1, "#0e3d7e"]], "cmin": 0, "cmax": 1},
            text=column.astype(str), hovertemplate=f"{feature} = %{{text}}<br>effect %{{x:.3g}}<extra></extra>",
        )  # fmt: skip
    # An empty trace carries the one shared colour bar.
    bar = {"title": "Feature<br>value", "tickvals": [0, 1], "ticktext": ["low", "high"], "thickness": 10}
    figure.add_scatter(
        x=[None],
        y=[None],
        mode="markers",
        showlegend=False,
        marker={
            "color": [0],
            "colorscale": [[0, "#9dc8f7"], [1, "#0e3d7e"]],
            "cmin": 0,
            "cmax": 1,
            "showscale": True,
            "colorbar": bar,
        },
    )
    figure.add_vline(x=0, line={"color": c.INK_SOFT, "width": 1})
    _style(
        figure,
        "How each feature pushes predictions (grey: categories)",
        height=130 + 38 * len(features),
        x=f"SHAP value ({unit})",
    )
    figure.update_yaxes(tickvals=list(range(len(features))), ticktext=features, showgrid=False)
    return figure


def _show(value: object) -> str:
    if isinstance(value, pd.Timestamp):
        return f"{value:%Y-%m-%d}"
    return f"{value:.4g}" if isinstance(value, (float, int, np.number)) else str(value)


def local_explanation(effects: pd.Series, values: pd.Series, base: float, unit: str, limit: int = 8) -> go.Figure:
    """Contributions of each feature to a single prediction."""
    order = effects.abs().sort_values(ascending=False).index
    shown = effects[order[:limit]]
    labels = [f"{f} = {_show(values[f])}" for f in shown.index]
    amounts = shown.tolist()
    if len(order) > limit:
        labels.append(f"{len(order) - limit} other features")
        amounts.append(float(effects[order[limit:]].sum()))
    figure = go.Figure(
        go.Bar(
            x=amounts[::-1], y=labels[::-1], orientation="h", text=[f"{v:+.3g}" for v in amounts[::-1]], textposition="outside", cliponaxis=False,
            marker={"color": [c.PRIMARY if v >= 0 else c.CATEGORICAL[7] for v in amounts[::-1]], "cornerradius": 4},
        )
    )  # fmt: skip
    _style(
        figure,
        f"Starts at {base:.3g} (average), ends at {base + effects.sum():.3g}",
        height=120 + 34 * len(labels),
        x=f"Effect on the {unit}",
    )
    # Room for the value labels beyond the longest bars.
    reach = max(abs(v) for v in amounts) * 0.25
    figure.update_xaxes(range=[min(0, *amounts) - reach, max(0, *amounts) + reach])
    figure.update_yaxes(showgrid=False)
    return figure


def dependence(curve: pd.DataFrame, output: str) -> go.Figure:
    feature = str(curve.columns[0])
    if pd.api.types.is_numeric_dtype(curve[feature]):
        figure = go.Figure(
            go.Scatter(
                x=curve[feature],
                y=curve["average prediction"],
                mode="lines+markers",
                line={"color": c.PRIMARY, "width": 2},
                marker={"size": 6},
            )
        )
    else:
        figure = go.Figure(
            go.Bar(
                x=curve[feature].astype(str),
                y=curve["average prediction"],
                marker={"color": c.PRIMARY, "cornerradius": 4},
            )
        )
    return _style(figure, f"Effect of {feature}", height=300, x=feature, y=f"Average {output}")


def cluster_scatter(points: pd.DataFrame, variance: float) -> go.Figure:
    sample = points.sample(min(len(points), MAX_POINTS), random_state=0)
    figure = go.Figure()
    for i, label in enumerate(sorted(points["cluster"].unique())):
        part = sample[sample["cluster"] == label]
        figure.add_scatter(
            x=part["component 1"],
            y=part["component 2"],
            mode="markers",
            name=f"Cluster {label}",
            marker={"size": 7, "opacity": 0.65, "color": c.CATEGORICAL[i % 8]},
        )
        centre = points.loc[points["cluster"] == label, ["component 1", "component 2"]].median()
        figure.add_annotation(
            x=centre.iloc[0],
            y=centre.iloc[1],
            text=f"<b>{label}</b>",
            showarrow=False,
            bgcolor="rgba(255,255,255,0.85)",
            font={"color": c.INK, "size": 14},
        )
    return _style(
        figure, f"Clusters on two principal components ({variance:.0%} of variation)", 440, "Component 1", "Component 2"
    )


def cluster_scores(scores: pd.DataFrame) -> go.Figure:
    figure = go.Figure()
    for i, (name, part) in enumerate(scores.groupby("algorithm", sort=False)):
        figure.add_scatter(
            x=part["k"],
            y=part["silhouette"],
            mode="lines+markers",
            name=str(name),
            line={"color": c.CATEGORICAL[i], "width": 2},
            marker={"size": 8},
        )
    _style(figure, "Silhouette (higher is better)", 440, x="Clusters", y="Silhouette")
    figure.update_layout(legend={"y": -0.2, "yanchor": "top", "x": 0, "xanchor": "left"})
    figure.update_xaxes(dtick=1)
    return figure


def forecast(result: object) -> go.Figure:
    history, future = result.history, result.forecast
    figure = go.Figure()
    figure.add_scatter(
        x=[*future.index, *future.index[::-1]],
        y=[*future["upper"], *future["lower"][::-1]],
        fill="toself",
        fillcolor="rgba(244,114,48,0.15)",
        line={"width": 0},
        name="90% range",
        hoverinfo="skip",
    )
    figure.add_scatter(x=history.index, y=history, mode="lines", name="History", line={"color": c.PRIMARY, "width": 2})
    figure.add_scatter(
        x=[history.index[-1], *future.index],
        y=[history.iloc[-1], *future["forecast"]],
        mode="lines",
        name="Forecast",
        line={"color": c.SECONDARY, "width": 2},
    )
    _style(figure, f"{result.value_column}: history and forecast", 420, y=result.value_column)
    figure.update_layout(hovermode="x unified")
    return figure


def backtest(path: pd.DataFrame, value: str) -> go.Figure:
    figure = go.Figure()
    figure.add_scatter(
        x=path.index, y=path["actual"], mode="lines", name="Actual", line={"color": c.PRIMARY, "width": 2}
    )
    for window, part in path.groupby("window"):
        figure.add_scatter(
            x=part.index,
            y=part["predicted"],
            mode="lines",
            name="Predicted beforehand",
            legendgroup="p",
            showlegend=bool(window == 1),
            line={"color": c.SECONDARY, "width": 2},
        )
    return _style(figure, "Backtest: forecasts made without seeing these periods", y=value)


def components(table: pd.DataFrame) -> go.Figure:
    figure = make_subplots(
        3, 1, shared_xaxes=True, vertical_spacing=0.06, subplot_titles=("Trend", "Seasonal pattern", "Remainder")
    )
    for i, column in enumerate(("trend", "seasonal", "remainder"), start=1):
        figure.add_scatter(
            x=table.index,
            y=table[column],
            mode="lines",
            line={"color": c.PRIMARY, "width": 2},
            showlegend=False,
            row=i,
            col=1,
        )
    return _style(figure, "Decomposition", 480)


def drift_scores(table: pd.DataFrame) -> go.Figure:
    shown = table[table["psi"].notna()].head(20)
    figure = _bars(
        shown["feature"],
        shown["psi"],
        "Population stability index by feature",
        "PSI (dashed lines: moderate from 0.10, major from 0.25)",
        [f"{v:.2f}" for v in shown["psi"]],
    )
    for threshold in (0.10, 0.25):
        figure.add_vline(x=threshold, line={"color": c.INK_SOFT, "dash": "dash", "width": 1.5})
    return figure


def drift_distribution(before: pd.Series, now: pd.Series) -> go.Figure:
    """Training data against new data for one feature."""
    names = ("Training data", "New data")
    figure = go.Figure()
    if pd.api.types.is_numeric_dtype(before):
        edges = np.histogram_bin_edges(pd.concat([before, now]).dropna().astype(float), bins=25)
        bins = {"start": edges[0], "end": edges[-1] + edges[1] - edges[0], "size": edges[1] - edges[0]}
        for i, values in enumerate((before, now)):
            figure.add_histogram(
                x=values, name=names[i], histnorm="percent", xbins=bins, opacity=0.6, marker={"color": c.CATEGORICAL[i]}
            )
        figure.update_layout(barmode="overlay")
    else:
        levels = before.astype(str).value_counts().index.union(now.astype(str).value_counts().index)[:15]
        for i, values in enumerate((before, now)):
            share = values.astype(str).value_counts(normalize=True).reindex(levels).fillna(0) * 100
            figure.add_bar(x=levels, y=share, name=names[i], marker={"color": c.CATEGORICAL[i]})
        figure.update_layout(barmode="group")
    return _style(figure, f"{before.name}: training against new data", x=str(before.name), y="% of rows")
