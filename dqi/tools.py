"""Read-only data-quality tools.

Every tool receives a pandas DataFrame that was freshly loaded from the CSV
file, inspects it, and returns a JSON-friendly dict. No tool ever writes to
disk, so the investigating agent can only REPORT problems.

Rows are identified by `row_index`: the 0-based pandas index.
(row_index 0 is the first data row, which is line 2 of the CSV file.)
"""

from __future__ import annotations

import json
import operator

import pandas as pd

from .columns import (categorical_columns, id_columns, load_rules, normalize_text,
                      numeric_columns, present_values, short)

MAX_ITEMS = 25  # cap long lists so tool results stay small for the model

COMPARE = {">=": operator.ge, "<=": operator.le, ">": operator.gt, "<": operator.lt}


class ToolError(Exception):
    """A problem the model should read and react to (e.g. unknown column)."""


# ---------------------------------------------------------------- helpers
def load_csv(path: str) -> pd.DataFrame:
    """Load a fresh, read-only copy of the dataset."""
    return pd.read_csv(path)


def _row_list(index) -> list[int]:
    return [int(i) for i in index]


def _require_columns(df: pd.DataFrame, columns: list[str]) -> None:
    unknown = [c for c in columns if c not in df.columns]
    if unknown:
        raise ToolError(
            f"Unknown column(s): {unknown}. Available columns: {list(df.columns)}"
        )


def _short_records(df: pd.DataFrame) -> list[dict]:
    return [{k: short(v) for k, v in row.items()} for row in json.loads(df.to_json(orient="records"))]


# ---------------------------------------------------------------- tools
def get_dataset_overview(df: pd.DataFrame, rules: dict | None = None) -> dict:
    """Shape, column roles, whether a rules file exists, and a small preview."""
    return {
        "rows": int(len(df)),
        "columns": list(df.columns),
        "numeric_columns": numeric_columns(df),
        "id_columns": id_columns(df),
        "categorical_columns": categorical_columns(df),
        "rules_file": rules["_file"] if rules else None,
        "first_rows": _short_records(df.head(2)),
    }


def check_missing_values(df: pd.DataFrame, columns: list[str] | None = None) -> dict:
    """Find empty cells (NaN or blank text) in the given columns (default: all)."""
    cols = columns or list(df.columns)
    _require_columns(df, cols)

    per_column = {}
    for col in cols:
        blank_text = df[col].astype(str).str.strip() == ""
        mask = df[col].isna() | blank_text
        if mask.any():
            rows = _row_list(df.index[mask])
            per_column[col] = {"count": len(rows), "row_index": rows[:MAX_ITEMS]}

    return {
        "check": "missing_values",
        "columns_checked": cols,
        "total_missing_cells": sum(v["count"] for v in per_column.values()),
        "columns_with_missing": per_column,
    }


def _unusual_in_column(df: pd.DataFrame, column: str) -> dict:
    series = df[column]
    values = pd.to_numeric(series, errors="coerce")
    present = present_values(series)
    not_number = series.index.isin(present.index) & values.isna()

    numbers = values.dropna()
    if len(numbers) < 4:
        raise ToolError(f"Column '{column}' has fewer than 4 numeric values.")
    q1, q3 = numbers.quantile(0.25), numbers.quantile(0.75)
    iqr = q3 - q1
    low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    outside = (values < low) | (values > high)

    unusual = [{"row_index": int(i), "value": short(values[i])} for i in df.index[outside]]
    unusual += [{"row_index": int(i), "value": short(series[i]), "note": "not a number"}
                for i in df.index[not_number]]
    unusual.sort(key=lambda u: u["row_index"])
    return {"lower_bound": round(float(low), 3), "upper_bound": round(float(high), 3),
            "unusual": unusual[:MAX_ITEMS]}


def check_unusual_values(df: pd.DataFrame, column: str | None = None) -> dict:
    """IQR outliers (value < Q1-1.5*IQR or > Q3+1.5*IQR) plus text in numeric columns.

    No column = every numeric column.
    """
    numeric = numeric_columns(df)
    if column is not None:
        _require_columns(df, [column])
        if column not in numeric:
            raise ToolError(f"Column '{column}' contains text, so the unusual-values check "
                            f"cannot run on it. Numeric columns: {numeric}")
    cols = [column] if column else numeric
    per_column = {c: _unusual_in_column(df, c) for c in cols}
    return {
        "check": "unusual_values",
        "method": "IQR rule (1.5 x IQR); text in a numeric column also counts",
        "columns": per_column,
        "unusual_count": sum(len(v["unusual"]) for v in per_column.values()),
    }


def _groups(df: pd.DataFrame, key_cols: list[str]) -> list[list[int]]:
    mask = df.duplicated(subset=key_cols, keep=False)
    return [_row_list(g.index)
            for _, g in df[mask].groupby(key_cols, dropna=False, sort=False)]


def check_duplicates(df: pd.DataFrame, columns: list[str] | None = None) -> dict:
    """Find duplicate records.

    No arguments: identical rows AND repeated values in every ID column.
    With `columns`: repeated values in just those columns.
    Exact copies are counted once as identical rows, so an ID shared only by
    two identical rows is not reported a second time as a repeated ID.
    """
    if columns:
        _require_columns(df, columns)
    distinct = df[~df.duplicated(keep="first")]   # exact copies removed, original index kept

    if columns:
        groups = _groups(distinct, columns)
        return {"check": "duplicates", "compared_columns": columns,
                "duplicate_group_count": len(groups), "duplicate_groups": groups[:MAX_ITEMS]}

    identical = _groups(df, list(df.columns))
    return {
        "check": "duplicates",
        "identical_rows": {"duplicate_groups": identical[:MAX_ITEMS],
                           "extra_copies": int(df.duplicated(keep="first").sum())},
        "repeated_ids": {c: _groups(distinct, [c])[:MAX_ITEMS] for c in id_columns(df)},
        "how_to_report": "identical rows: column null; repeated IDs: column = the ID column name",
    }


def canonical_spelling(df: pd.DataFrame, column: str, rules: dict | None) -> dict:
    """For each normalized value, the spelling to keep: the allowed one, else the most common."""
    present = present_values(df[column]).astype(str)
    allowed = {normalize_text(v): v for v in (rules or {}).get("allowed_values", {}).get(column, [])}
    canon = {}
    for norm, group in present.groupby(present.map(normalize_text)):
        counts = group.value_counts()
        best = counts[counts == counts.max()].index.min()  # ties -> alphabetical, repeatable
        canon[norm] = allowed.get(norm, best)
    return canon


def check_categories(df: pd.DataFrame, column: str | None = None,
                     rules: dict | None = None) -> dict:
    """The same category written in different ways ('Data Science' vs 'data science ').

    No column = every categorical column.
    """
    cats = categorical_columns(df)
    if column is not None:
        _require_columns(df, [column])
        if column not in cats:
            raise ToolError(f"'{column}' is not a categorical text column. "
                            f"Categorical columns: {cats}")
    cols = [column] if column else cats
    out = {}
    for col in cols:
        canon = canonical_spelling(df, col, rules)
        present = present_values(df[col]).astype(str)
        items = []
        for spelling, group in present.groupby(present):
            keep = canon[normalize_text(spelling)]
            if spelling != keep:
                items.append({"variant": short(spelling), "canonical": short(keep),
                              "row_index": _row_list(group.index)})
        if items:
            out[col] = items[:MAX_ITEMS]
    return {
        "check": "categories",
        "columns_checked": cols,
        "problem_count": sum(len(i["row_index"]) for v in out.values() for i in v),
        "inconsistent": out,
        "how_to_report": "column = the category column; rows = the variant rows",
    }


def check_rules(df: pd.DataFrame, rules: dict | None = None) -> dict:
    """Values that break the dataset's rules file: ranges, allowed values, cross-column rules."""
    if not rules:
        raise ToolError("This dataset has no rules file (rules.json next to the CSV), so "
                        "check_rules cannot run. Use the other checks instead.")
    violations, skipped = [], []

    for col, (low, high) in rules.get("ranges", {}).items():
        if col not in df.columns:
            skipped.append(f"range on {col} (no such column)")
            continue
        present = present_values(df[col])
        values = pd.to_numeric(present, errors="coerce")
        for i, v in values.items():
            if pd.isna(v):
                violations.append({"rule": "must be a number", "column": col,
                                   "row_index": int(i), "value": short(df[col][i])})
            elif v < low or v > high:
                violations.append({"rule": f"must be between {low} and {high}", "column": col,
                                   "row_index": int(i), "value": short(df[col][i])})

    for col, allowed in rules.get("allowed_values", {}).items():
        if col not in df.columns:
            skipped.append(f"allowed values on {col} (no such column)")
            continue
        present = present_values(df[col]).astype(str)
        for i, v in present[~present.isin(allowed)].items():
            violations.append({"rule": "not an allowed value", "column": col,
                               "row_index": int(i), "value": short(v)})

    for left, op, right in rules.get("comparisons", []):
        if left not in df.columns or right not in df.columns:
            skipped.append(f"{left} {op} {right} (missing column)")
            continue
        a = pd.to_numeric(df[left], errors="coerce")
        b = pd.to_numeric(df[right], errors="coerce")
        bad = a.notna() & b.notna() & ~COMPARE[op](a, b)
        for i in df.index[bad]:
            violations.append({"rule": f"{left} {op} {right}", "column": left,
                               "row_index": int(i), "value": short(df[left][i])})

    violations.sort(key=lambda v: (v["row_index"], v["column"]))
    return {
        "check": "rules",
        "rules_file": rules.get("_file"),
        "violation_count": len(violations),
        "violations": violations[:MAX_ITEMS],
        "skipped_rules": skipped,
        "how_to_report": "column = the column named in each violation",
    }


# ---------------------------------------------------------------- registry
TOOL_FUNCTIONS = {
    "get_dataset_overview": get_dataset_overview,
    "check_missing_values": check_missing_values,
    "check_unusual_values": check_unusual_values,
    "check_duplicates": check_duplicates,
    "check_categories": check_categories,
    "check_rules": check_rules,
}
NEEDS_RULES = {"get_dataset_overview", "check_categories", "check_rules"}

# Allowed arguments per tool: name -> (type, required)
TOOL_ARGS = {
    "get_dataset_overview": {},
    "check_missing_values": {"columns": (list, False)},
    "check_unusual_values": {"column": (str, False), "columns": (list, False)},
    "check_duplicates": {"columns": (list, False)},
    "check_categories": {"column": (str, False)},
    "check_rules": {},
}


def _schema(name: str, description: str, properties: dict | None = None) -> dict:
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties or {}, "required": []}}}


_COLUMN = {"type": "string", "description": "One column (optional)."}
_COLUMNS = {"type": "array", "items": {"type": "string"}, "description": "Columns (optional)."}

# Tool descriptions the language model sees (Ollama / OpenAI function format)
TOOL_SCHEMAS = [
    _schema("get_dataset_overview",
            "Row count, columns (numeric, ID and categorical), whether a rules file exists, "
            "and the first rows. Call this first."),
    _schema("check_missing_values", "Find empty cells. No arguments = every column.",
            {"columns": _COLUMNS}),
    _schema("check_unusual_values",
            "Find outliers (IQR rule) and text in numeric columns. No arguments = every "
            "numeric column.", {"column": _COLUMN}),
    _schema("check_duplicates",
            "Find identical rows AND repeated IDs. Call with no arguments.",
            {"columns": _COLUMNS}),
    _schema("check_categories",
            "Find one category written in different ways, e.g. 'Data Science' vs "
            "'data science '. No arguments = every categorical column.", {"column": _COLUMN}),
    _schema("check_rules",
            "Find values that break the dataset's rules file: allowed ranges, allowed "
            "values and cross-column rules. Only when the overview shows a rules_file."),
]


def validate_args(name: str, args) -> dict:
    """Check a tool call from the model before running it. Raises ToolError."""
    if name not in TOOL_FUNCTIONS:
        raise ToolError(f"Unknown tool '{name}'. Available tools: {list(TOOL_FUNCTIONS)}")
    if args is None:
        args = {}
    if isinstance(args, str):  # some models send arguments as a JSON string
        try:
            args = json.loads(args) if args.strip() else {}
        except json.JSONDecodeError as exc:
            raise ToolError(f"Arguments for '{name}' are not valid JSON: {exc}") from exc
    if not isinstance(args, dict):
        raise ToolError(f"Arguments for '{name}' must be an object.")

    allowed = TOOL_ARGS[name]
    clean = {}
    for key, value in args.items():
        if key not in allowed:
            raise ToolError(f"'{name}' does not accept '{key}'. Allowed: {list(allowed) or 'none'}")
        expected, _ = allowed[key]
        if value is None or value == [] or value == "":
            continue
        if expected is list and isinstance(value, str):
            value = [value]  # forgive "age" instead of ["age"]
        if not isinstance(value, expected):
            raise ToolError(f"'{key}' for '{name}' must be a {expected.__name__}.")
        if expected is list and not all(isinstance(v, str) for v in value):
            raise ToolError(f"'{key}' for '{name}' must be a list of column names.")
        clean[key] = value
    if name == "check_unusual_values" and "columns" in clean:
        cols = clean.pop("columns")
        if len(cols) == 1 and "column" not in clean:
            clean["column"] = cols[0]
        elif len(cols) > 1:
            raise ToolError("check_unusual_values takes ONE column, or no arguments to "
                            "check every numeric column.")
    for key, (_, required) in allowed.items():
        if required and key not in clean:
            raise ToolError(f"'{name}' needs the argument '{key}'.")
    return clean


def normalized_args(name: str, args) -> dict:
    """The arguments a call actually ran with (for traces and the verifier)."""
    try:
        return validate_args(name, args)
    except ToolError:
        return args if isinstance(args, dict) else {}


def run_tool(name: str, args, csv_path: str) -> dict:
    """Validate, run one tool on a fresh copy of the CSV, and wrap the result."""
    try:
        clean_args = validate_args(name, args)
        df = load_csv(csv_path)
        if name in NEEDS_RULES:
            clean_args["rules"] = load_rules(csv_path)
        return {"ok": True, "result": TOOL_FUNCTIONS[name](df, **clean_args)}
    except ToolError as exc:
        return {"ok": False, "error": str(exc)}
    except Exception as exc:  # unexpected failure: report it, don't crash the agent
        return {"ok": False, "error": f"Tool '{name}' failed: {type(exc).__name__}: {exc}"}
