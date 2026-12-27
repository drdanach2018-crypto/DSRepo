"""Time-series analysis and forecasting."""

import streamlit as st

from autods.backend import pipeline
from autods.viz import charts
from frontend import state

st.title("Forecast")
current = state.require_analysis()
candidate = current.tasks.time_series
if candidate is None:
    state.verdict(
        "critical",
        "Forecasting does not suit this dataset. It needs a date column with at least 24 regularly spaced periods and a numeric column to forecast.",
    )
    st.stop()

st.write(f"**{candidate.date_column}** holds {candidate.periods} {candidate.label} periods.")
left, middle, right = st.columns(3)
value = left.selectbox("Forecast", candidate.value_columns)
longest = max(3, candidate.periods // 3)
horizon = middle.number_input(
    "Periods ahead", 1, longest, min(longest, max(3, min(candidate.season, candidate.periods // 5)))
)
how = "mean"
if not candidate.one_row_per_period:
    how = right.selectbox("Combine rows of the same period by", ["sum", "mean"])
if st.button("Forecast", type="primary", icon=":material/timeline:"):
    with st.spinner("Backtesting five methods…"):
        try:
            pipeline.run_forecast(current, value, int(horizon), how)
            st.session_state.pop("report_files", None)
        except ValueError as exc:
            st.error(str(exc), icon=":material/error:")

result = current.forecast
if result is None:
    st.stop()
st.divider()
state.verdict(result.level, result.verdict)
cells = st.columns(4)
cells[0].metric("Best method", result.best, border=True)
cells[1].metric("Typical error (MAE)", f"{result.backtest.loc[0, 'mae']:,.3g}", border=True)
cells[2].metric(
    "Trend strength",
    "–" if result.trend_strength != result.trend_strength else f"{result.trend_strength:.2f}",
    border=True,
)
cells[3].metric("Seasonal strength", f"{result.seasonal_strength:.2f}", border=True)
state.chart(charts.forecast(result))
backtest, decomposition, numbers = st.tabs(["Backtest", "Decomposition", "Numbers"])
with backtest:
    state.chart(charts.backtest(result.backtest_path, result.value_column))
    state.table(result.backtest)
    st.caption(
        "MASE compares the error with the series' own seasonal changes: below 1 is better than repeating the last season."
    )
with decomposition:
    if result.components is not None:
        state.chart(charts.components(result.components))
    else:
        st.info("The history is too short, or has no season, to decompose.")
    st.write(
        "The series is stationary (its level is stable)."
        if result.stationary
        else "The series is not stationary: its level changes over time."
    )
with numbers:
    out = result.forecast.reset_index(names="period")
    state.table(out)
    st.download_button(
        "Download the forecast (CSV)",
        out.to_csv(index=False).encode(),
        "forecast.csv",
        "text/csv",
        icon=":material/download:",
    )
for note in result.notes:
    st.caption(note)
