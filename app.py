"""AutoDS web app entry point: ``streamlit run app.py``."""

import streamlit as st

from autods import __version__
from frontend import state

st.set_page_config(page_title="AutoDS", page_icon=":material/query_stats:", layout="wide")
st.html("<style>[data-testid='stMainBlockContainer']{padding-top:3rem;max-width:1200px}</style>")

PAGES = {
    "Understand": [
        st.Page("frontend/pages/data.py", title="Data", icon=":material/upload_file:", default=True),
        st.Page("frontend/pages/profile.py", title="Profile", icon=":material/fact_check:"),
        st.Page("frontend/pages/explore.py", title="Explore", icon=":material/bar_chart:"),
        st.Page("frontend/pages/prepare.py", title="Prepare", icon=":material/cleaning_services:"),
    ],
    "Model": [
        st.Page("frontend/pages/task.py", title="Task", icon=":material/target:"),
        st.Page("frontend/pages/train.py", title="Train", icon=":material/model_training:"),
        st.Page("frontend/pages/evaluate.py", title="Evaluate", icon=":material/leaderboard:"),
        st.Page("frontend/pages/explain.py", title="Explain", icon=":material/lightbulb:"),
        st.Page("frontend/pages/segments.py", title="Segments", icon=":material/scatter_plot:"),
        st.Page("frontend/pages/forecast.py", title="Forecast", icon=":material/timeline:"),
    ],
    "Use": [
        st.Page("frontend/pages/models.py", title="Saved models", icon=":material/save:"),
        st.Page("frontend/pages/predict.py", title="Predict", icon=":material/online_prediction:"),
        st.Page("frontend/pages/drift.py", title="Drift", icon=":material/difference:"),
        st.Page("frontend/pages/report.py", title="Report", icon=":material/description:"),
    ],
}

page = st.navigation(PAGES, expanded=True)
state.sidebar(__version__)
page.run()
