"""Central settings and thresholds.

Every rule of thumb the platform relies on lives here, so its judgement can be
reviewed and changed in one place.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

RANDOM_STATE = 42

# --- Data quality ---------------------------------------------------------
MISSING_TOKENS = {"", "na", "n/a", "nan", "null", "none", "?", "-", "--", "missing", "#n/a", "nil"}
MAX_MISSING_FRACTION = 0.60  # columns emptier than this are dropped
HIGH_DUPLICATE_FRACTION = 0.20  # above this, duplicates look legitimate and are kept
OUTLIER_IQR_FACTOR = 3.0  # "far out" fences, so ordinary skew is not clipped
OUTLIER_CLIP_MIN_FRACTION = 0.001
SKEW_THRESHOLD = 1.0

# --- Variable typing ------------------------------------------------------
PARSE_SUCCESS_FRACTION = 0.95  # share of values that must parse to change a column's type
MAX_CATEGORY_LEVELS = 50
ONE_HOT_MAX_LEVELS = 12  # more levels than this use target encoding instead

# --- Modelling ------------------------------------------------------------
MIN_ROWS_SUPERVISED = 50
MIN_ROWS_RELIABLE = 200
MIN_ROWS_CLUSTERING = 30
MIN_CLASS_SIZE = 10
MAX_CLASSES = 30
MIN_POINTS_FORECAST = 24
IMBALANCE_THRESHOLD = 0.20
LEAKAGE_SCORE = 0.995  # a single feature this predictive is suspicious
MAX_TRAINING_ROWS = 50_000

# --- Drift ----------------------------------------------------------------
PSI_MODERATE = 0.10
PSI_MAJOR = 0.25
DRIFT_REFERENCE_ROWS = 5_000
DRIFT_MIN_ROWS = 30


@dataclass(frozen=True)
class Preset:
    """How much effort AutoML spends."""

    cv_folds: int
    tune_top: int
    search_iterations: int
    time_budget_seconds: int


PRESETS = {
    "Fast": Preset(cv_folds=3, tune_top=2, search_iterations=5, time_budget_seconds=90),
    "Balanced": Preset(cv_folds=5, tune_top=3, search_iterations=12, time_budget_seconds=300),
    "Thorough": Preset(cv_folds=5, tune_top=4, search_iterations=30, time_budget_seconds=1200),
}


def model_directory() -> Path:
    """Directory that holds saved models (override with AUTODS_MODEL_DIR)."""
    path = Path(os.environ.get("AUTODS_MODEL_DIR", Path.home() / ".autods" / "models"))
    path.mkdir(parents=True, exist_ok=True)
    return path
