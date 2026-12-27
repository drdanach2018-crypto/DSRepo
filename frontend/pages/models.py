"""Save, download, upload and delete models."""

from pathlib import Path

import streamlit as st

from autods.backend.pipeline import cluster_bundle, model_bundle
from autods.ml import persistence
from frontend import state

st.title("Saved models")
st.write(
    "A saved model includes its preprocessing, expected columns, test metrics and a sample of training rows for drift checks."
)

current = state.analysis()
choices = {}
if current and current.model:
    choices[f"{current.model.best.name} for {current.model.target}"] = (
        model_bundle,
        f"{Path(current.name).stem} {current.model.target}",
    )
if current and current.clusters:
    choices[f"{current.clusters.k} segments"] = (cluster_bundle, f"{Path(current.name).stem} segments")
if choices:
    with st.container(border=True):
        st.markdown("**Save the current model**")
        picked = st.selectbox("Which model", list(choices)) if len(choices) > 1 else next(iter(choices))
        build, suggested = choices[picked]
        name = st.text_input("Name", suggested, max_chars=60)
        left, right = st.columns([1, 3])
        if left.button("Save to library", type="primary", icon=":material/save:", disabled=not name.strip()):
            path = persistence.save_model(build(current, name.strip()))
            st.success(f"Saved as {path.stem}.", icon=":material/check_circle:")
        right.download_button(
            "Download file",
            persistence.to_bytes(build(current, name.strip() or "model")),
            f"{persistence.slugify(name)}.autods",
            icon=":material/download:",
        )
else:
    st.info("Train a model or find segments to save something here.", icon=":material/info:")

st.subheader("Library")
library = persistence.list_models()
if library.empty:
    st.caption("Nothing has been saved yet.")
else:
    wanted = [
        "file",
        "task",
        "target",
        "algorithm",
        "primary_metric",
        "score",
        "features",
        "training_rows",
        "created_at",
    ]
    state.table(library[[c for c in wanted if c in library]])
    left, middle, right = st.columns([2, 1, 1], vertical_alignment="bottom")
    chosen = left.selectbox("Model file", library["file"].tolist())
    if middle.button("Load and check", icon=":material/folder_open:"):
        try:
            bundle = persistence.load_model(chosen)
        except persistence.ModelFileError as exc:
            st.error(str(exc), icon=":material/error:")
        else:
            st.success(
                f"{bundle.algorithm} loaded. It expects: {', '.join(bundle.features)}.", icon=":material/check_circle:"
            )
            warning = persistence.version_warning(bundle)
            if warning:
                st.warning(warning, icon=":material/warning:")
    with right.popover("Delete", icon=":material/delete:"):
        st.write(f"Delete {chosen}? This cannot be undone.")
        if st.button("Delete it", type="primary"):
            persistence.delete_model(chosen)
            st.rerun()

st.subheader("Add a model file")
upload = st.file_uploader("AutoDS model (.autods)", type=["autods"])
if upload and st.button("Add to library", icon=":material/add:"):
    try:
        path = persistence.save_model(persistence.from_bytes(upload.getvalue()))
    except persistence.ModelFileError as exc:
        st.error(str(exc), icon=":material/error:")
    else:
        st.success(f"Added as {path.stem}.", icon=":material/check_circle:")
