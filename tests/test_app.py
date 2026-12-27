"""The Streamlit entry point and every page, run without a browser."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
PAGES = sorted(p.stem for p in (ROOT / "frontend" / "pages").glob("*.py"))


def run_page(page: str, analysis: object = None) -> AppTest:
    # A page runs through the real entry point so that navigation and links resolve.
    source = (ROOT / "app.py").read_text()
    assert f"frontend/pages/{page}.py" in source, f"{page} is missing from the navigation"
    test = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120)
    if analysis is not None:
        test.session_state["analysis"] = analysis
    test.run()
    test.switch_page(f"frontend/pages/{page}.py")
    return test.run()


@pytest.mark.parametrize("page", PAGES)
def test_pages_without_data(page):
    test = run_page(page)
    assert not test.exception and test.title


@pytest.mark.parametrize("page", PAGES)
@pytest.mark.parametrize("fixture", ["churn_analysis", "housing_analysis", "segment_analysis", "sales_analysis"])
def test_pages_with_results(page, fixture, request):
    assert not run_page(page, request.getfixturevalue(fixture)).exception


def test_navigation_reaches_the_requested_page(housing_analysis):
    assert run_page("evaluate", housing_analysis).title[0].value == "Evaluate"
    assert run_page("drift", housing_analysis).title[0].value == "Data drift"


def test_load_a_sample_and_run_everything():
    test = AppTest.from_file(str(ROOT / "app.py"), default_timeout=300).run()
    test.selectbox[0].select("iris.csv").run()
    next(b for b in test.button if b.label == "Analyse this sample").click().run()
    assert not test.exception and test.session_state["analysis"].tasks.target == "species"
    next(b for b in test.button if b.label == "Run the full analysis").click().run()
    assert not test.exception and test.session_state["analysis"].model.test_score > 0.8
