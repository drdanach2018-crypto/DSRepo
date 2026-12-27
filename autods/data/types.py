"""Detect what each column means, and convert raw values to that type.

A ``ColumnSchema`` is learned once from the training data and then travels with
the model, so new files are interpreted exactly like the original one.
"""

from __future__ import annotations

import re
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from pandas.api import types as pdt

from autods import config
from autods.utils.text import name_tokens

NUMERIC = "numeric"
CATEGORICAL = "categorical"
BOOLEAN = "boolean"
DATETIME = "datetime"
TEXT = "text"
IDENTIFIER = "identifier"
CONSTANT = "constant"
EMPTY = "empty"

FEATURE_KINDS = (NUMERIC, CATEGORICAL, BOOLEAN, DATETIME, TEXT)

_ID_WORDS = {
    "id",
    "ids",
    "uuid",
    "guid",
    "key",
    "code",
    "number",
    "no",
    "nr",
    "index",
    "idx",
    "rownum",
    "serial",
    "ref",
}
_STRONG_ID_WORDS = {"id", "ids", "uuid", "guid"}
_TRUE = {"true", "yes", "y", "t"}
_FALSE = {"false", "no", "n", "f"}
_NUMBER_NOISE = re.compile(r"[\s,$€£¥%]")


@dataclass
class ColumnSchema:
    """How one column is interpreted."""

    name: str
    kind: str
    dayfirst: bool = False
    is_year: bool = False
    is_group_key: bool = False  # an identifier that repeats, e.g. several visits per patient
    is_integer: bool = False
    levels: list[str] = field(default_factory=list)  # one spelling per category
    merged_spellings: int = 0  # variants that differed only in case or spacing
    note: str = ""


def _map_text(series: pd.Series, function: Callable[[str], str | None]) -> pd.Series:
    """Apply ``function`` to non-missing values, always returning objects with None for gaps.

    ``Series.map`` may re-infer a string dtype and turn None into NaN; this does not.
    """
    values = [None if v is None or pd.isna(v) else function(v) for v in series.astype(object)]
    out = np.empty(len(values), dtype=object)
    out[:] = values
    return pd.Series(out, index=series.index, name=series.name, dtype=object)


def _as_text(series: pd.Series) -> pd.Series:
    """Trimmed text with recognised missing-value tokens turned into None."""

    def clean(value: object) -> str | None:
        text = str(value).strip()
        return None if text.lower() in config.MISSING_TOKENS else text

    return _map_text(series, clean)


def parse_numbers(series: pd.Series) -> pd.Series:
    """Parse numbers, tolerating thousands separators, currency signs and '%'."""
    if pdt.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce").astype(float).replace([np.inf, -np.inf], np.nan)
    text = _as_text(series)

    def clean(value: str) -> str:
        value = _NUMBER_NOISE.sub("", value)
        # Accounting style: (1,200) means -1200.
        return f"-{value[1:-1]}" if value.startswith("(") and value.endswith(")") else value

    numbers = pd.to_numeric(_map_text(text, clean), errors="coerce").astype(float)
    return numbers.replace([np.inf, -np.inf], np.nan)


def parse_dates(series: pd.Series, dayfirst: bool = False) -> pd.Series:
    """Parse dates; unparseable values become NaT and time zones are dropped."""
    if not pdt.is_datetime64_any_dtype(series):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            text = _as_text(series)
            parsed = pd.to_datetime(text, errors="coerce", dayfirst=dayfirst, utc=True)
            if parsed.notna().sum() < text.notna().sum():
                mixed = pd.to_datetime(text, errors="coerce", dayfirst=dayfirst, format="mixed", utc=True)
                parsed = mixed if mixed.notna().sum() > parsed.notna().sum() else parsed
        series = parsed
    if series.dt.tz is not None:
        series = series.dt.tz_convert("UTC").dt.tz_localize(None)
    return series.astype("datetime64[ns]")


def _looks_like_dates(text: pd.Series) -> bool:
    # A date has digits and at least one separator or month name; plain codes do not.
    pattern = r"^(?=.*\d)(?:\d{1,4}[-/.]\d{1,2}(?:[-/.]\d{1,4})?|.*\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\b.*\d)"
    return text.str.lower().str.contains(pattern, regex=True).mean() >= config.PARSE_SUCCESS_FRACTION


def _prefer_day_first(month_first: pd.Series, day_first: pd.Series) -> bool:
    """Settle 03/04/2024: prefer the reading that parses more values, then the more regular one."""
    parsed = month_first.notna().sum(), day_first.notna().sum()
    if parsed[0] != parsed[1]:
        return bool(parsed[1] > parsed[0])
    if month_first.equals(day_first):
        return False

    def irregularity(dates: pd.Series) -> float:
        gaps = pd.Series(np.sort(dates.dropna().unique())).diff().dropna().dt.total_seconds()
        return float(gaps.std() / gaps.mean()) if len(gaps) > 1 and gaps.mean() > 0 else np.inf

    return irregularity(day_first) < irregularity(month_first)


def _level_key(value: str) -> str:
    return " ".join(value.lower().split())


def _canonical_levels(values: pd.Series) -> tuple[list[str], int]:
    """The most common spelling of each category, and how many variants were merged."""
    chosen: dict[str, str] = {}
    spellings = values.value_counts().index
    for level in spellings:
        chosen.setdefault(_level_key(level), level)
    return list(chosen.values()), len(spellings) - len(chosen)


def _is_sequence(numbers: pd.Series) -> bool:
    steps = numbers.diff().dropna()
    return len(steps) > 0 and bool((steps == 1).all())


def infer_column(series: pd.Series, name: str) -> ColumnSchema:
    """Work out the meaning of one column from its values and its name."""
    tokens = name_tokens(name)
    named_id = (bool(tokens) and tokens[-1] in _ID_WORDS) or (bool(tokens) and tokens[0] in _STRONG_ID_WORDS)
    strong_id = bool(tokens) and (tokens[-1] in _STRONG_ID_WORDS or tokens[0] in _STRONG_ID_WORDS)

    if pdt.is_bool_dtype(series):
        kind = CONSTANT if series.nunique() < 2 else BOOLEAN
        return ColumnSchema(name, kind)
    if pdt.is_datetime64_any_dtype(series):
        distinct = series.nunique()
        kind = EMPTY if distinct == 0 else CONSTANT if distinct == 1 else DATETIME
        return ColumnSchema(name, kind)

    text = _as_text(series)
    present = text.dropna().astype(str)
    if present.empty:
        return ColumnSchema(name, EMPTY)
    distinct = present.nunique()
    if distinct == 1:
        return ColumnSchema(name, CONSTANT)
    unique_share = distinct / len(present)

    numbers = parse_numbers(series)
    if numbers.notna().sum() >= config.PARSE_SUCCESS_FRACTION * len(present):
        values = numbers.dropna()
        integer = bool((values == values.round()).all())
        if integer and unique_share > 0.98 and len(present) >= 20 and (named_id or _is_sequence(values)):
            is_year = values.between(1800, 2200).all() and "year" in tokens
            if not is_year:
                return ColumnSchema(name, IDENTIFIER, is_integer=True, note="unique value per row")
        if strong_id and integer and distinct > 10:
            return ColumnSchema(name, IDENTIFIER, is_group_key=True, is_integer=True, note="repeating identifier")
        is_year = integer and values.between(1800, 2200).all() and bool({"year", "yr"} & set(tokens))
        return ColumnSchema(name, NUMERIC, is_year=is_year, is_integer=integer)

    lowered = set(present.str.lower().unique())
    if len(lowered) == 2 and lowered & _TRUE and lowered & _FALSE and lowered <= (_TRUE | _FALSE):
        return ColumnSchema(name, BOOLEAN)

    if _looks_like_dates(present.sample(min(len(present), 500), random_state=0)):
        month_first, day_first = parse_dates(present), parse_dates(present, dayfirst=True)
        if max(month_first.notna().sum(), day_first.notna().sum()) >= config.PARSE_SUCCESS_FRACTION * len(present):
            dayfirst = _prefer_day_first(month_first, day_first)
            return ColumnSchema(name, DATETIME, dayfirst=dayfirst, note="read as day/month" if dayfirst else "")

    words = present.str.split().str.len().mean()
    if words >= 5 and unique_share > 0.3:
        return ColumnSchema(name, TEXT)
    if strong_id and distinct > 10:
        return ColumnSchema(
            name,
            IDENTIFIER,
            is_group_key=unique_share < 0.98,
            note="unique value per row" if unique_share >= 0.98 else "repeating identifier",
        )
    if len(present) >= 20 and unique_share > 0.9 and distinct > config.MAX_CATEGORY_LEVELS:
        return ColumnSchema(name, IDENTIFIER, note="almost every value is different")
    levels, merged = _canonical_levels(present)
    return ColumnSchema(name, CATEGORICAL, levels=levels, merged_spellings=merged)


def infer_schema(df: pd.DataFrame) -> dict[str, ColumnSchema]:
    """Infer a schema for every column."""
    return {column: infer_column(df[column], column) for column in df.columns}


def convert_column(series: pd.Series, schema: ColumnSchema) -> pd.Series:
    """Convert raw values to the type recorded in ``schema``."""
    if schema.kind == NUMERIC:
        return parse_numbers(series)
    if schema.kind == DATETIME:
        return parse_dates(series, schema.dayfirst)
    if schema.kind == BOOLEAN:

        def as_yes_no(value: str) -> str | None:
            value = value.lower()
            return "Yes" if value in _TRUE else "No" if value in _FALSE else None

        return _map_text(_as_text(series), as_yes_no)
    if schema.kind == TEXT:
        return _as_text(series)
    if schema.kind == CATEGORICAL:
        canonical = {_level_key(v): v for v in schema.levels}
        return _map_text(_as_text(series), lambda v: canonical.get(_level_key(v), v))
    return series


def convert_frame(df: pd.DataFrame, schema: dict[str, ColumnSchema]) -> pd.DataFrame:
    """Apply ``convert_column`` to every known column of ``df``."""
    return pd.DataFrame(
        {c: convert_column(df[c], schema[c]) if c in schema else df[c] for c in df.columns}, index=df.index
    )
