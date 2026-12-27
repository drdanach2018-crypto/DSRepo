"""Dataset-level cleaning.

Only steps that learn nothing from the data distribution happen here (type
conversion, removing duplicates and unusable columns). Imputation, clipping,
scaling and encoding are fitted inside the model pipeline on training rows only,
so no information leaks from the test set.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from autods import config
from autods.data import types as t
from autods.data.profiler import DatasetProfile
from autods.utils.text import fmt, join_names


@dataclass
class CleaningStep:
    action: str
    reason: str
    affected: str


@dataclass
class CleaningResult:
    data: pd.DataFrame
    dropped_columns: list[str]
    steps: list[CleaningStep] = field(default_factory=list)

    def log(self) -> pd.DataFrame:
        return pd.DataFrame(
            [(s.action, s.affected, s.reason) for s in self.steps], columns=["action", "affected", "reason"]
        )


def clean_dataset(
    df: pd.DataFrame,
    profile: DatasetProfile,
    drop_duplicates: bool | None = None,
    max_missing: float = config.MAX_MISSING_FRACTION,
) -> CleaningResult:
    """Convert types and remove rows and columns that cannot help.

    ``drop_duplicates=None`` lets AutoDS decide: when a large share of rows repeat,
    repetition is probably a property of the data and the rows are kept.
    """
    steps: list[CleaningStep] = []
    data = t.convert_frame(df, profile.schema)

    before = int(df.isna().sum().sum())
    hidden = int(data.isna().sum().sum()) - before
    if hidden > 0:
        steps.append(
            CleaningStep(
                "Marked as missing", "Tokens such as 'N/A' or '?' and unparseable values", f"{fmt(hidden)} cells"
            )
        )
    merged = [c for c, s in profile.schema.items() if s.merged_spellings]
    if merged:
        steps.append(
            CleaningStep("Merged category spellings", "Labels differed only in case or spacing", join_names(merged))
        )
    retyped = [
        c
        for c, s in profile.schema.items()
        if s.kind in (t.NUMERIC, t.DATETIME)
        and not pd.api.types.is_numeric_dtype(df[c])
        and not pd.api.types.is_datetime64_any_dtype(df[c])
    ]
    if retyped:
        steps.append(
            CleaningStep("Converted text to numbers or dates", "At least 95% of values parsed", join_names(retyped))
        )

    if profile.duplicate_rows:
        share = profile.duplicate_rows / profile.rows
        decide = share <= config.HIGH_DUPLICATE_FRACTION if drop_duplicates is None else drop_duplicates
        if decide:
            data = data.loc[~df.astype(str).duplicated()]
            steps.append(
                CleaningStep(
                    "Removed duplicate rows",
                    "Copies would leak between training and test data",
                    f"{fmt(profile.duplicate_rows)} rows",
                )
            )
        else:
            steps.append(
                CleaningStep(
                    "Kept duplicate rows",
                    f"{share:.0%} of rows repeat, which looks like a property of the data",
                    f"{fmt(profile.duplicate_rows)} rows",
                )
            )

    unusable = profile.columns_of(t.EMPTY, t.CONSTANT)
    if unusable:
        steps.append(CleaningStep("Dropped columns", "Empty or constant", join_names(unusable)))
    share_missing = data.isna().mean()
    sparse = [c for c in data.columns if share_missing[c] > max_missing and c not in unusable]
    if sparse:
        steps.append(CleaningStep("Dropped columns", f"More than {max_missing:.0%} missing", join_names(sparse)))
    dropped = unusable + sparse
    if not steps:
        steps.append(CleaningStep("No changes needed", "The data was already clean", "–"))
    return CleaningResult(data.drop(columns=dropped).reset_index(drop=True), dropped, steps)
