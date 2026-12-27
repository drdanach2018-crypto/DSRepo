"""Save and reload everything needed to use a model later.

Model files are Python pickles, and unpickling a hostile file runs its code. Each
file is therefore signed with a secret key, and the signature is checked *before*
anything is unpickled.
"""

from __future__ import annotations

import hashlib
import hmac
import io
import json
import os
import secrets
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import joblib
import pandas as pd
import sklearn

from autods import __version__, config
from autods.data.types import ColumnSchema
from autods.utils.text import slugify

_MAGIC = b"AUTODS1\n"
_SUFFIX = ".autods"


class ModelFileError(ValueError):
    """The file is not a usable AutoDS model."""


class UntrustedModelError(ModelFileError):
    """The file's signature does not match this installation's key."""


@dataclass
class ModelBundle:
    """A fitted model with its preprocessing, schema, metrics and drift reference."""

    name: str
    task: str
    target: str | None
    features: list[str]
    schema: dict[str, ColumnSchema]
    model: object
    algorithm: str
    metrics: dict[str, float]
    primary_metric: str
    reference: pd.DataFrame  # training sample, used for range checks and drift
    classes: list = field(default_factory=list)
    positive_class: object = None
    interval_radius: float | None = None
    diagnosis: str = ""
    importance: dict[str, float] = field(default_factory=dict)
    dataset_name: str = ""
    training_rows: int = 0
    created_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat(timespec="seconds"))
    autods_version: str = __version__
    sklearn_version: str = sklearn.__version__

    def metadata(self) -> dict[str, object]:
        return {
            "name": self.name,
            "task": self.task,
            "target": self.target,
            "algorithm": self.algorithm,
            "primary_metric": self.primary_metric,
            "score": self.metrics.get(self.primary_metric),
            "features": len(self.features),
            "training_rows": self.training_rows,
            "dataset": self.dataset_name,
            "created_at": self.created_at,
            "autods_version": self.autods_version,
            "sklearn_version": self.sklearn_version,
        }


def _signing_key() -> bytes:
    """AUTODS_SIGNING_KEY, or a random key created once per installation."""
    configured = os.environ.get("AUTODS_SIGNING_KEY")
    if configured:
        return configured.encode()
    path = config.model_directory() / ".signing_key"
    if not path.exists():
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, "w") as handle:
            handle.write(secrets.token_hex(32))
    return path.read_text().strip().encode()


def to_bytes(bundle: ModelBundle) -> bytes:
    """Serialise and sign a bundle."""
    buffer = io.BytesIO()
    joblib.dump(bundle, buffer, compress=3)
    payload = buffer.getvalue()
    signature = hmac.new(_signing_key(), payload, hashlib.sha256).hexdigest().encode()
    return _MAGIC + signature + b"\n" + payload


def from_bytes(raw: bytes, trust: bool = False) -> ModelBundle:
    """Verify and load a bundle. ``trust=True`` skips the signature: only for files you made."""
    if not raw.startswith(_MAGIC):
        raise ModelFileError("This is not an AutoDS model file.")
    signature, _, payload = raw[len(_MAGIC) :].partition(b"\n")
    expected = hmac.new(_signing_key(), payload, hashlib.sha256).hexdigest().encode()
    if not trust and not hmac.compare_digest(signature, expected):
        raise UntrustedModelError(
            "This model was saved by a different AutoDS installation, or was changed after saving. It was not opened, "
            "because model files can run code. To share models, set the same AUTODS_SIGNING_KEY on both installations."
        )
    try:
        bundle = joblib.load(io.BytesIO(payload))
    except Exception as exc:
        raise ModelFileError(f"The model could not be loaded with the installed library versions: {exc}") from exc
    if not isinstance(bundle, ModelBundle):
        raise ModelFileError("The file does not contain an AutoDS model.")
    return bundle


def version_warning(bundle: ModelBundle) -> str | None:
    if bundle.sklearn_version != sklearn.__version__:
        return (
            f"This model was trained with scikit-learn {bundle.sklearn_version} and {sklearn.__version__} is installed. "
            "Check its predictions, or retrain it."
        )
    return None


def save_model(bundle: ModelBundle) -> Path:
    """Write the bundle to the model library without overwriting an earlier one."""
    directory, stem = config.model_directory(), slugify(bundle.name)
    path, suffix = directory / f"{stem}{_SUFFIX}", 2
    while path.exists():
        path = directory / f"{stem}-{suffix}{_SUFFIX}"
        suffix += 1
    path.write_bytes(to_bytes(bundle))
    path.with_suffix(".json").write_text(json.dumps(bundle.metadata(), indent=2, default=str))
    return path


def list_models() -> pd.DataFrame:
    """Metadata of every saved model, newest first."""
    rows = []
    for path in config.model_directory().glob(f"*{_SUFFIX}"):
        try:
            details = json.loads(path.with_suffix(".json").read_text())
        except (OSError, json.JSONDecodeError):
            details = {"name": path.stem}
        rows.append({"file": path.stem, **details})
    table = pd.DataFrame(rows)
    return table.sort_values("created_at", ascending=False).reset_index(drop=True) if "created_at" in table else table


def _library_path(file: str) -> Path:
    path = config.model_directory() / f"{slugify(file)}{_SUFFIX}"
    if not path.exists():
        raise ModelFileError(f"No saved model is called '{file}'.")
    return path


def load_model(file: str) -> ModelBundle:
    """Load a model from the library by its file name."""
    return from_bytes(_library_path(file).read_bytes())


def delete_model(file: str) -> None:
    path = _library_path(file)
    path.unlink()
    path.with_suffix(".json").unlink(missing_ok=True)
