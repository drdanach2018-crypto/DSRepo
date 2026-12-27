"""Export everything found so far."""

from pathlib import Path

import streamlit as st

from autods.reporting import export
from autods.reporting.content import build_sections, executive_summary
from frontend import state

st.title("Report")
current = state.require_analysis()
prediction, drift = st.session_state.get("prediction"), st.session_state.get("drift")

with st.container(border=True):
    st.markdown("**Summary**")
    for line in executive_summary(current):
        st.markdown(f"- {line}")
done = {
    "Profile and exploration": True,
    "Predictive model": current.model,
    "Segments": current.clusters,
    "Forecast": current.forecast,
    "Predictions on new data": prediction,
    "Drift": drift,
}
st.write(
    " ".join(f":green-badge[:material/check: {n}]" if ok else f":gray-badge[{n}: not run]" for n, ok in done.items())
)

title = st.text_input("Report title", f"Analysis of {current.name}")
if st.button("Create report files", type="primary", icon=":material/description:"):
    with st.spinner("Writing HTML, PDF, Excel and CSV…"):
        sections = build_sections(current, prediction, drift)
        tables = export.result_tables(current, prediction, drift)
        st.session_state["report_files"] = {
            "HTML report": (export.to_html(title, sections), "html", "text/html"),
            "PDF report": (export.to_pdf(title, sections), "pdf", "application/pdf"),
            "Excel workbook": (
                export.to_excel(tables),
                "xlsx",
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            ),
            "CSV tables (ZIP)": (export.to_csv_zip(tables), "csv.zip", "application/zip"),
            "Charts (ZIP of PNGs)": (export.to_chart_zip(sections), "charts.zip", "application/zip"),
        }

files = st.session_state.get("report_files")
if files:
    stem = f"autods_{Path(current.name).stem}"
    for column, (label, (content, extension, mime)) in zip(st.columns(len(files)), files.items(), strict=True):
        column.download_button(label, content, f"{stem}.{extension}", mime, icon=":material/download:", width="stretch")
