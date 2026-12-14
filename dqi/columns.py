"""Shared helpers that describe a dataset's columns and load its rules file.

These only CLASSIFY columns (which are numeric, IDs or categories) and read
rules.json. They never run a quality check, so the tools and the independent
verifier can both use them without sharing any checking logic.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

MAX_TEXT = 60  # longest text value ever shown to the model


def id_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c.lower() == "id" or c.lower().endswith("_id")]


def present_values(series: pd.Series) -> pd.Series:
    """Non-missing, non-blank values."""
    s = series.dropna()
    return s[s.astype(str).str.strip() != ""]


def numeric_columns(df: pd.DataFrame) -> list[str]:
    """Columns where at least 80% of the present values are numbers.

    A column with a few typos such as "twenty" is still a numeric column.
    """
    ids = set(id_columns(df))
    out = []
    for col in df.columns:
        if col in ids:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            out.append(col)
            continue
        present = present_values(df[col])
        if len(present) and pd.to_numeric(present, errors="coerce").notna().mean() >= 0.8:
            out.append(col)
    return out


def normalize_text(value) -> str:
    """'  Data  science ' -> 'data science' (case and spacing ignored)."""
    return " ".join(str(value).lower().split())


def categorical_columns(df: pd.DataFrame) -> list[str]:
    """Text columns with few distinct values (e.g. major), not free text (e.g. name)."""
    skip = set(id_columns(df)) | set(numeric_columns(df))
    out = []
    for col in df.columns:
        if col in skip:
            continue
        present = present_values(df[col])
        if len(present) >= 4 and present.map(normalize_text).nunique() <= 0.5 * len(present):
            out.append(col)
    return out


def short(value):
    """Plain JSON value; long text is cut to MAX_TEXT characters."""
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return None
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str) and len(value) > MAX_TEXT:
        return value[:MAX_TEXT] + "..."
    return value


# ---------------------------------------------------------------- rules file
def find_rules_file(csv_path: str) -> Path | None:
    """<name>.rules.json next to the CSV, else rules.json in the same folder."""
    p = Path(csv_path)
    for candidate in (p.with_suffix(".rules.json"), p.parent / "rules.json"):
        if candidate.exists():
            return candidate
    return None


def load_rules(csv_path: str) -> dict | None:
    """The dataset's rules, or None when it has no rules file.

    Format:
      {"ranges": {"gpa": [0, 4]},
       "allowed_values": {"major": ["Data Science", ...]},
       "comparisons": [["expected_graduation", ">=", "enrollment_year"]]}
    """
    path = find_rules_file(csv_path)
    if path is None:
        return None
    rules = json.loads(path.read_text())
    rules["_file"] = path.name
    return rules
