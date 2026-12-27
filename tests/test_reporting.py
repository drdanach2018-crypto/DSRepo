"""HTML, PDF, Excel, CSV and the command line."""

import io
import zipfile

import pandas as pd
import pytest
from conftest import SAMPLES, sample

from autods.__main__ import main
from autods.backend import pipeline
from autods.ml.drift import detect_drift
from autods.ml.predict import predict
from autods.reporting import export
from autods.reporting.content import build_sections


@pytest.mark.parametrize("fixture", ["churn_analysis", "housing_analysis", "segment_analysis", "sales_analysis"])
def test_every_format_for_every_task(fixture, request):
    analysis = request.getfixturevalue(fixture)
    sections, tables = build_sections(analysis), export.result_tables(analysis)
    html = export.to_html("Report", sections).decode()
    assert all(s.title in html for s in sections) and "data:image/png;base64," in html
    assert export.to_pdf("Report", sections).startswith(b"%PDF")
    book = pd.read_excel(io.BytesIO(export.to_excel(tables)), sheet_name=None)
    assert set(book) == set(tables) and len(book["Cleaned data"]) == len(analysis.data)
    with zipfile.ZipFile(io.BytesIO(export.to_csv_zip(tables))) as archive:
        assert len(archive.namelist()) == len(tables)
    with zipfile.ZipFile(io.BytesIO(export.to_chart_zip(sections))) as archive:
        assert archive.namelist() and all(n.endswith(".png") for n in archive.namelist())


def test_report_includes_predictions_and_drift(churn_analysis):
    bundle = pipeline.model_bundle(churn_analysis, "m")
    prediction = predict(bundle, sample("customer_churn_new_labelled.csv"))
    drift = detect_drift(bundle, sample("customer_churn_drifted.csv"))
    titles = [s.title for s in build_sections(churn_analysis, prediction, drift)]
    assert "Predictions on new data" in titles and "Data drift" in titles


def test_hostile_text_is_neutralised():
    df = pd.DataFrame({"<script>alert(1)</script>": ["=1+1", "<b>x</b>"] * 30, "value": range(60)})
    analysis = pipeline.analyse(df, "<img src=x>")
    sections = build_sections(analysis)
    html = export.to_html(analysis.name, sections).decode()
    assert "<script>" not in html and "<img src=x>" not in html
    assert export.to_pdf(analysis.name, sections).startswith(b"%PDF")
    from openpyxl import load_workbook

    book = load_workbook(io.BytesIO(export.to_excel(export.result_tables(analysis))))
    assert not [c for sheet in book for row in sheet.iter_rows() for c in row if c.data_type == "f"]


def test_command_line(tmp_path, capsys):
    assert main(["run", str(SAMPLES / "iris.csv"), "--preset", "Fast", "--out", str(tmp_path)]) == 0
    assert {p.name for p in tmp_path.iterdir()} >= {"report.html", "report.pdf", "results.xlsx", "model.autods"}
    out = tmp_path / "scored.csv"
    assert main(["predict", str(tmp_path / "model.autods"), str(SAMPLES / "iris.csv"), "--out", str(out)]) == 0
    assert len(pd.read_csv(out)) == 150
    assert main(["run", str(tmp_path / "missing.csv")]) == 1
    assert "Error" in capsys.readouterr().err
