"""Turn an uploaded file into a tidy-enough DataFrame."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import BinaryIO

import pandas as pd

SUPPORTED_EXTENSIONS = ("csv", "tsv", "txt", "xlsx", "xlsm", "json", "jsonl", "parquet")


class DataLoadError(ValueError):
    """The file could not be read as a table; the message is safe to show to users."""


def _read_bytes(source: str | Path | bytes | BinaryIO) -> bytes:
    if isinstance(source, bytes):
        return source
    if isinstance(source, (str, Path)):
        return Path(source).read_bytes()
    source.seek(0)
    return source.read()


def _decode(raw: bytes) -> str:
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16")
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("latin-1")


def _sniff_delimiter(text: str) -> str:
    sample = "\n".join(text.splitlines()[:50])
    try:
        return csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
    except csv.Error:
        header = sample.split("\n", 1)[0]
        return max(",;\t|", key=header.count)


def _fix_decimal_commas(df: pd.DataFrame) -> pd.DataFrame:
    """Semicolon-separated files often write 1.234,5 for 1234.5."""
    pattern = r"-?(\d{1,3}(\.\d{3})+|\d+)(,\d+)?"
    for column in df.columns:
        values = df[column].dropna()
        if values.empty or pd.api.types.is_numeric_dtype(values):
            continue
        text = values.astype(str).str.strip()
        if text.str.contains(",").any() and text.str.fullmatch(pattern).mean() >= 0.95:
            plain = text.str.replace(".", "", regex=False).str.replace(",", ".", regex=False)
            df[column] = pd.to_numeric(plain, errors="coerce").reindex(df.index)
    return df


def _read_json(text: str) -> pd.DataFrame:
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:  # one JSON object per line
        payload = [json.loads(line) for line in text.splitlines() if line.strip()]
    if isinstance(payload, dict):
        # Either {"data": [records]} or a column-oriented mapping.
        records = next(
            (v for v in payload.values() if isinstance(v, list) and v and isinstance(v[0], dict)),
            None,
        )
        payload = records if records is not None else pd.DataFrame(payload).to_dict("records")
    return pd.json_normalize(payload)


def tidy_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Give every column a unique, non-empty text name."""
    names: list[str] = []
    for position, column in enumerate(df.columns, start=1):
        name = " ".join(str(column).split())
        if not name or name.lower().startswith("unnamed:"):
            name = f"column_{position}"
        base, suffix = name, 2
        while name in names:
            name = f"{base}_{suffix}"
            suffix += 1
        names.append(name)
    out = df.copy()
    out.columns = names
    return out


def list_sheets(source: str | Path | bytes | BinaryIO) -> list[str]:
    """Sheet names of an Excel workbook."""
    try:
        with pd.ExcelFile(io.BytesIO(_read_bytes(source))) as book:
            return [str(s) for s in book.sheet_names]
    except Exception as exc:
        raise DataLoadError(f"This Excel file could not be opened: {exc}") from exc


def load_dataset(
    source: str | Path | bytes | BinaryIO,
    filename: str | None = None,
    sheet: str | int = 0,
) -> pd.DataFrame:
    """Read CSV, TSV, Excel, JSON, JSON Lines or Parquet data.

    Delimiter and encoding are detected automatically. Raises ``DataLoadError``
    with a readable message when the file is not a usable table.
    """
    if filename is None:
        filename = str(source) if isinstance(source, (str, Path)) else getattr(source, "name", "")
    extension = Path(filename).suffix.lower().lstrip(".")
    if extension not in SUPPORTED_EXTENSIONS:
        raise DataLoadError(f"'.{extension}' files are not supported. Use one of: {', '.join(SUPPORTED_EXTENSIONS)}.")

    raw = _read_bytes(source)
    if not raw.strip():
        raise DataLoadError("The file is empty.")
    try:
        if extension in ("csv", "tsv", "txt"):
            text = _decode(raw)
            delimiter = "\t" if extension == "tsv" else _sniff_delimiter(text)
            df = pd.read_csv(io.StringIO(text), sep=delimiter, skipinitialspace=True, low_memory=False)
            if delimiter == ";":
                df = _fix_decimal_commas(df)
        elif extension in ("xlsx", "xlsm"):
            df = pd.read_excel(io.BytesIO(raw), sheet_name=sheet)
        elif extension in ("json", "jsonl"):
            df = _read_json(_decode(raw))
        else:
            df = pd.read_parquet(io.BytesIO(raw))
    except DataLoadError:
        raise
    except Exception as exc:
        raise DataLoadError(f"The file could not be read as a table: {exc}") from exc

    df = tidy_columns(df)
    if df.shape[1] == 0 or df.shape[0] == 0:
        raise DataLoadError("The file contains no data rows.")
    # Nested JSON values are unhashable and would break grouping and counting.
    for column in df.columns:
        if df[column].map(lambda v: isinstance(v, (list, dict, set))).any():
            df[column] = df[column].map(lambda v: str(v) if isinstance(v, (list, dict, set)) else v)
    return df.reset_index(drop=True)
