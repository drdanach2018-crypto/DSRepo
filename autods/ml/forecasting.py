"""Time-series analysis and forecasting with rolling-origin backtests."""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller

from autods import config
from autods.analysis.task_detection import TimeSeriesCandidate

BASELINE = "Seasonal naive"


@dataclass
class ForecastResult:
    date_column: str
    value_column: str
    label: str
    season: int
    history: pd.Series
    filled_periods: int
    backtest: pd.DataFrame  # one row per method
    best: str
    backtest_path: pd.DataFrame  # actual and predicted values in the backtest windows
    forecast: pd.DataFrame  # forecast, lower, upper
    components: pd.DataFrame | None  # trend, seasonal, remainder
    trend_strength: float
    seasonal_strength: float
    stationary: bool
    verdict: str
    level: str
    notes: list[str] = field(default_factory=list)


def build_series(
    data: pd.DataFrame, candidate: TimeSeriesCandidate, value: str, how: str = "mean"
) -> tuple[pd.Series, int]:
    """One value per period; short gaps are interpolated. Returns the series and the gap count."""
    dates = data[candidate.date_column]
    if not pd.api.types.is_datetime64_any_dtype(dates):
        dates = pd.to_datetime(dates.astype("Int64").astype(str), format="%Y", errors="coerce")
    frame = pd.DataFrame({"date": dates, "value": data[value]}).dropna()
    grouped = frame.groupby("date")["value"].agg(how).sort_index()
    rule = candidate.frequency
    if rule == "W":  # keep the weekday the data uses
        rule = "W-" + grouped.index[0].strftime("%a").upper()
    resampler = grouped.resample(rule)
    # An empty bin must stay empty: sum() would otherwise turn a gap into a zero.
    series = resampler.sum(min_count=1) if how == "sum" else resampler.mean()
    gaps = int(series.isna().sum())
    series = series.interpolate(limit_direction="both")
    series.name = value
    return series.astype(float), gaps


def _seasonal_naive(y: np.ndarray, horizon: int, season: int) -> np.ndarray:
    season = season if len(y) >= season else 1
    return np.resize(y[-season:], horizon)


def _drift(y: np.ndarray, horizon: int, season: int) -> np.ndarray:
    slope = (y[-1] - y[0]) / max(1, len(y) - 1)
    return y[-1] + slope * np.arange(1, horizon + 1)


def _exponential_smoothing(y: np.ndarray, horizon: int, season: int) -> np.ndarray:
    seasonal = "add" if season > 1 and len(y) >= 2 * season + 5 else None
    # Multiplicative seasonality suits swings that grow with the level.
    if seasonal and y.min() > 0:
        half = len(y) // 2
        first, second = y[:half], y[half:]
        if second.mean() > 1.3 * first.mean() and second.std() > 1.3 * first.std():
            seasonal = "mul"
    model = ExponentialSmoothing(
        y, trend="add", damped_trend=True, seasonal=seasonal, seasonal_periods=season if seasonal else None
    )
    return np.asarray(model.fit().forecast(horizon))


def _sarima(y: np.ndarray, horizon: int, season: int) -> np.ndarray:
    logged = y.min() > 0
    values = np.log(y) if logged else y
    seasonal = (0, 1, 1, season) if 1 < season <= 24 and len(y) >= 3 * season else (0, 0, 0, 0)
    fitted = SARIMAX(
        values, order=(1, 1, 1), seasonal_order=seasonal, enforce_stationarity=False, enforce_invertibility=False
    ).fit(disp=False, maxiter=60)
    out = np.asarray(fitted.forecast(horizon))
    return np.exp(out) if logged else out


def _lag_forest(y: np.ndarray, horizon: int, season: int) -> np.ndarray:
    """A random forest on recent changes and seasonal lags, applied recursively."""
    lags = sorted({1, 2, 3, *([season, season + 1] if season > 1 else [])})
    lags = [lag for lag in lags if lag < len(y) // 3]
    changes = np.diff(y)  # trees cannot extrapolate a trend, so model the change
    start = max(lags)
    X = np.array([[changes[i - lag] for lag in lags] for i in range(start, len(changes))])
    model = RandomForestRegressor(150, min_samples_leaf=2, random_state=config.RANDOM_STATE).fit(X, changes[start:])
    path, level, out = list(changes), y[-1], []
    for _ in range(horizon):
        step = float(model.predict([[path[-lag] for lag in lags]])[0])
        path.append(step)
        level += step
        out.append(level)
    return np.array(out)


METHODS: dict[str, Callable[[np.ndarray, int, int], np.ndarray]] = {
    BASELINE: _seasonal_naive,
    "Drift": _drift,
    "Exponential smoothing": _exponential_smoothing,
    "SARIMA": _sarima,
    "Lag random forest": _lag_forest,
}


def _run(method: str, y: np.ndarray, horizon: int, season: int) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = METHODS[method](y, horizon, season)
    if not np.isfinite(out).all():
        raise ValueError("the forecast diverged")
    return out


def _strengths(series: pd.Series, season: int) -> tuple[pd.DataFrame | None, float, float]:
    if season < 2 or len(series) < 2 * season + 1:
        return None, float("nan"), 0.0
    parts = STL(series.to_numpy(), period=season, robust=True).fit()
    noise = parts.resid.var()

    def strength(component: np.ndarray) -> float:
        total = (component + parts.resid).var()
        return float(max(0.0, 1 - noise / total)) if total > 0 else 0.0

    table = pd.DataFrame(
        {"trend": parts.trend, "seasonal": parts.seasonal, "remainder": parts.resid}, index=series.index
    )
    return table, strength(parts.trend), strength(parts.seasonal)


def forecast(
    data: pd.DataFrame,
    candidate: TimeSeriesCandidate,
    value: str,
    horizon: int | None = None,
    how: str = "mean",
) -> ForecastResult:
    """Backtest several methods on past windows and forecast with the most accurate."""
    series, gaps = build_series(data, candidate, value, how)
    if len(series) < config.MIN_POINTS_FORECAST:
        raise ValueError(f"Forecasting needs {config.MIN_POINTS_FORECAST} periods; {value} has {len(series)}.")
    if series.nunique() < 3:
        raise ValueError(f"{value} barely changes over time, so there is nothing to forecast.")
    season = candidate.season if len(series) >= 2 * candidate.season + 5 else 1
    horizon = horizon or max(3, min(candidate.season if candidate.season > 1 else 5, len(series) // 5))
    horizon = min(horizon, len(series) // 3)
    y = series.to_numpy()

    # Rolling origin: each method always forecasts periods it has not seen.
    windows = max(1, min(4, (len(y) - max(2 * season + 5, 12)) // horizon))
    origins = [len(y) - horizon * w for w in range(windows, 0, -1)]
    scale = np.abs(y[season:] - y[:-season]).mean() or 1.0
    rows, paths = [], {}
    for method in METHODS:
        try:
            predictions = [_run(method, y[:o], horizon, season) for o in origins]
        except Exception as exc:  # a method may not suit a series
            rows.append({"method": method, "mae": np.nan, "mase": np.nan, "status": str(exc)[:80]})
            continue
        paths[method] = predictions
        errors = np.concatenate([y[o : o + horizon] - p for o, p in zip(origins, predictions, strict=True)])
        rows.append(
            {
                "method": method,
                "mae": np.abs(errors).mean(),
                "rmse": np.sqrt((errors**2).mean()),
                "mape_%": 100 * np.abs(errors / np.concatenate([y[o : o + horizon] for o in origins])).mean()
                if np.abs(y).min() > 0
                else np.nan,
                "mase": np.abs(errors).mean() / scale,
                "status": "ok",
            }
        )
    backtest = pd.DataFrame(rows).sort_values("mae", na_position="last").reset_index(drop=True)
    best = str(backtest.loc[0, "method"])

    # Interval width per step comes from the backtest errors and never shrinks with distance.
    residuals = np.abs([y[o : o + horizon] - p for o, p in zip(origins, paths[best], strict=True)])
    pooled = np.quantile(residuals, 0.9)
    growth = np.sqrt(np.arange(1, horizon + 1) / ((horizon + 1) / 2))
    width = pooled * np.maximum(growth, 0.5)
    future = pd.date_range(series.index[-1], periods=horizon + 1, freq=series.index.freq)[1:]
    values = _run(best, y, horizon, season)
    lower, upper = values - width, values + width
    if y.min() >= 0:
        values, lower = np.maximum(values, 0), np.maximum(lower, 0)

    path = pd.concat(
        [
            pd.DataFrame(
                {"actual": y[o : o + horizon], "predicted": p, "window": w + 1}, index=series.index[o : o + horizon]
            )
            for w, (o, p) in enumerate(zip(origins, paths[best], strict=True))
        ]
    )
    components, trend, seasonal = _strengths(series, season)
    try:
        stationary = bool(adfuller(y, result_object=True).pvalue < 0.05)
    except ValueError:
        stationary = False

    baseline_mae = float(backtest.loc[backtest["method"] == BASELINE, "mae"].iloc[0])
    gain = 1 - float(backtest.loc[0, "mae"]) / baseline_mae if baseline_mae else 0.0
    if best == BASELINE:
        level, verdict = "warning", "Nothing beat simply repeating the last season, so that is what the forecast does."
    elif gain < 0.05:
        level, verdict = "warning", f"{best} is only {gain:.0%} more accurate than repeating the last season."
    else:
        level, verdict = (
            "good",
            f"{best} is {gain:.0%} more accurate than repeating the last season, over {windows} backtest window(s).",
        )
    notes = []
    if gaps:
        notes.append(f"{gaps} missing periods were filled by interpolation.")
    if windows < 2:
        notes.append("Only one backtest window fits this history, so the ranking of methods is uncertain.")
    if season == 1 and candidate.season > 1:
        notes.append(f"Fewer than two full cycles of {candidate.label} data, so seasonality was not modelled.")
    notes.append("The shaded range covers about 90% of past backtest errors; real uncertainty can be larger.")
    return ForecastResult(
        date_column=candidate.date_column,
        value_column=value,
        label=candidate.label,
        season=season,
        history=series,
        filled_periods=gaps,
        backtest=backtest,
        best=best,
        backtest_path=path,
        forecast=pd.DataFrame({"forecast": values, "lower": lower, "upper": upper}, index=future),
        components=components,
        trend_strength=trend,
        seasonal_strength=seasonal,
        stationary=stationary,
        verdict=verdict,
        level=level,
        notes=notes,
    )
