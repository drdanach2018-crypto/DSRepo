"""Which analysis suits this dataset, and why."""

import streamlit as st

from autods.analysis import task_detection as td
from frontend import state

st.title("Recommended analysis")
current = state.require_analysis()
tasks = current.tasks

with st.container(border=True):
    st.markdown(f"### {tasks.recommended.capitalize()}" + (f" of `{tasks.target}`" if tasks.target else ""))
    for line in tasks.explanation:
        st.markdown(f"- {line}")

st.subheader("What this dataset can support")
supervised = (
    [c for c in tasks.candidates if td.assess_target(current.data, current.schema, c.column, c.task).feasible]
    if tasks.candidates
    else []
)
rows = [
    ("Classification", any(c.task == td.CLASSIFICATION for c in supervised), "Predict a category"),
    ("Regression", any(c.task == td.REGRESSION for c in supervised), "Predict a number"),
    ("Clustering", tasks.clustering_ok, tasks.clustering_note),
    (
        "Forecasting",
        tasks.time_series is not None,
        f"Regular {tasks.time_series.label} timeline in {tasks.time_series.date_column}"
        if tasks.time_series
        else "No regular timeline of 24 or more periods",
    ),
]
for column, (name, possible, note) in zip(st.columns(4), rows, strict=True):
    with column.container(border=True, height="stretch"):
        st.markdown(f"**{name}**")
        st.markdown(
            ":green-badge[:material/check: possible]" if possible else ":gray-badge[:material/close: not suitable]"
        )
        st.caption(note)

if tasks.candidates:
    st.subheader("Possible targets")
    state.table(tasks.candidate_table())
    st.caption(
        "The score combines the column's name, position and type with the skill of a quick model: 0 means no better than guessing, 1 means perfect."
    )
    best = (
        tasks.candidates[0]
        if tasks.target is None
        else next((c for c in tasks.candidates if c.column == tasks.target), tasks.candidates[0])
    )
    names = [c.column for c in tasks.candidates]
    chosen = st.selectbox("Check a target in detail", names, index=names.index(best.column))
    task = next(c.task for c in tasks.candidates if c.column == chosen)
    check = td.assess_target(current.data, current.schema, chosen, task)
    if check.blockers:
        state.verdict("critical", "Modelling is not appropriate. " + " ".join(check.blockers))
    elif check.cautions:
        state.verdict(
            "warning", f"A {task} model is possible, with cautions:\n\n" + "\n".join(f"- {c}" for c in check.cautions)
        )
    else:
        state.verdict("good", f"{chosen} is suitable for {task}, and no problems were found.")
