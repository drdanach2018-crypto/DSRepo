"""Name handling and value formatting."""

from __future__ import annotations

import math
import re


def name_tokens(name: str) -> list[str]:
    """Split a column name into lower-case words (handles snake_case and camelCase)."""
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", str(name))
    return [t for t in re.split(r"[^A-Za-z0-9]+", spaced.lower()) if t]


def slugify(name: str, fallback: str = "model") -> str:
    """A safe file-name stem."""
    slug = re.sub(r"[^A-Za-z0-9]+", "-", str(name)).strip("-").lower()
    return slug[:60] or fallback


def fmt(value: object, digits: int = 3) -> str:
    """Format a number for people; pass anything else through as text."""
    if value is None:
        return "–"
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, (int,)) or (hasattr(value, "dtype") and value.dtype.kind in "iu"):
        return f"{int(value):,}"
    if isinstance(value, float) or (hasattr(value, "dtype") and value.dtype.kind == "f"):
        number = float(value)
        if math.isnan(number):
            return "–"
        if math.isinf(number):
            return "∞" if number > 0 else "-∞"
        if number != 0 and (abs(number) >= 1e7 or abs(number) < 10**-digits):
            return f"{number:.{digits}g}"
        if abs(number) >= 1000:
            return f"{number:,.1f}"
        return f"{number:.{digits}f}"
    return str(value)


def join_names(names: list[str], limit: int = 5) -> str:
    """'a, b, c and 4 more'."""
    names = [str(n) for n in names]
    if len(names) <= limit:
        return ", ".join(names)
    return f"{', '.join(names[:limit])} and {len(names) - limit} more"
