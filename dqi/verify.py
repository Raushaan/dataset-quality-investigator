"""Check the agent's answer against evidence computed directly in Python.

This module does NOT reuse the agent's tools. It recomputes each check with
plain pandas, so a bug or a hallucination in the agent shows up as a
mismatch instead of being trusted because the model "said so".

Every problem is reduced to a (check, column, row_index) triple:
  ("missing_values", "age", 2)
  ("unusual_values", "gpa", 13)
  ("duplicates", "*", 20)            "*" = whole-row duplicates
  ("duplicates", "student_id", 21)
  ("categories", "major", 7)
  ("rules", "gpa", 13)
"""

from __future__ import annotations

import hashlib

import pandas as pd

from .columns import (categorical_columns, id_columns, load_rules, normalize_text,
                      numeric_columns)

ALL_ROWS = "*"
CHECKS = ("missing_values", "unusual_values", "duplicates", "categories", "rules")


def file_fingerprint(path: str) -> str:
    """SHA-256 of the file, used to prove the dataset was not modified."""
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def _dup_key(columns) -> str:
    if not columns or columns in (ALL_ROWS, "all", "all columns", "null", "whole row"):
        return ALL_ROWS
    if isinstance(columns, str):
        columns = [c.strip() for c in columns.split(",")]
    return ",".join(sorted(columns))


def _blank(series: pd.Series) -> pd.Series:
    return series.isna() | (series.astype(str).str.strip() == "")


# ------------------------------------------------ direct Python ground truth
def direct_missing(df: pd.DataFrame, columns=None) -> set:
    triples = set()
    for col in columns or df.columns:
        triples |= {("missing_values", col, int(i)) for i in df.index[_blank(df[col])]}
    return triples


def direct_unusual(df: pd.DataFrame, column: str) -> set:
    values = pd.to_numeric(df[column], errors="coerce")
    q1, q3 = values.quantile(0.25), values.quantile(0.75)
    iqr = q3 - q1
    outside = (values < q1 - 1.5 * iqr) | (values > q3 + 1.5 * iqr)
    text_in_numbers = values.isna() & ~_blank(df[column])
    return {("unusual_values", column, int(i)) for i in df.index[outside | text_in_numbers]}


def direct_duplicates(df: pd.DataFrame, columns=None) -> set:
    """No columns: identical rows. Columns: repeated values among distinct rows."""
    if not columns:
        repeated = df.duplicated(keep=False)
        return {("duplicates", ALL_ROWS, int(i)) for i in df.index[repeated]}
    distinct = df.drop_duplicates(keep="first")
    repeated = distinct.duplicated(subset=list(columns), keep=False)
    return {("duplicates", _dup_key(columns), int(i)) for i in distinct.index[repeated]}


def direct_categories(df: pd.DataFrame, column: str, rules: dict | None) -> set:
    """Rows whose spelling differs from the spelling kept for that category."""
    text = df[column].where(~_blank(df[column])).dropna().astype(str)
    norm = text.map(normalize_text)
    allowed = {normalize_text(v): v for v in (rules or {}).get("allowed_values", {}).get(column, [])}
    counts = (pd.DataFrame({"norm": norm, "spelling": text})
              .groupby(["norm", "spelling"]).size().reset_index(name="n"))
    counts = counts.sort_values(["norm", "n", "spelling"], ascending=[True, False, True])
    keep = counts.drop_duplicates("norm").set_index("norm")["spelling"].to_dict()
    keep.update({k: v for k, v in allowed.items() if k in keep})
    bad = text != norm.map(keep)
    return {("categories", column, int(i)) for i in text.index[bad]}


def direct_rules(df: pd.DataFrame, rules: dict | None) -> set:
    triples = set()
    if not rules:
        return triples
    for col, (low, high) in rules.get("ranges", {}).items():
        if col in df.columns:
            v = pd.to_numeric(df[col], errors="coerce")
            bad = (~_blank(df[col])) & (v.isna() | (v < low) | (v > high))
            triples |= {("rules", col, int(i)) for i in df.index[bad]}
    for col, allowed in rules.get("allowed_values", {}).items():
        if col in df.columns:
            bad = (~_blank(df[col])) & ~df[col].astype(str).isin(allowed)
            triples |= {("rules", col, int(i)) for i in df.index[bad]}
    ops = {">=": lambda a, b: a >= b, "<=": lambda a, b: a <= b,
           ">": lambda a, b: a > b, "<": lambda a, b: a < b}
    for left, op, right in rules.get("comparisons", []):
        if left in df.columns and right in df.columns:
            a = pd.to_numeric(df[left], errors="coerce")
            b = pd.to_numeric(df[right], errors="coerce")
            bad = a.notna() & b.notna() & ~ops[op](a, b)
            triples |= {("rules", left, int(i)) for i in df.index[bad]}
    return triples


# ------------------------------------------------ coverage for full scans
def full_scan_checks(df: pd.DataFrame, rules: dict | None = None) -> list[tuple]:
    """Every (check, column) a complete answer to "is this dataset clean?" needs."""
    return ([("missing_values", ALL_ROWS)]
            + [("unusual_values", c) for c in numeric_columns(df)]
            + [("duplicates", ALL_ROWS)]
            + [("duplicates", c) for c in id_columns(df)]
            + [("categories", c) for c in categorical_columns(df)]
            + ([("rules", ALL_ROWS)] if rules else []))


def performed_checks(df: pd.DataFrame, tool_calls: list[dict]) -> set:
    """The (check, column) keys the agent actually ran successfully."""
    done = set()
    for call in tool_calls:
        if not call["result"].get("ok"):
            continue
        args = call.get("args") or {}
        name = call["name"]
        if name == "check_missing_values":
            cols = args.get("columns")
            if not cols or set(cols) >= set(df.columns):
                done.add(("missing_values", ALL_ROWS))
        elif name == "check_unusual_values":
            cols = [args["column"]] if args.get("column") else numeric_columns(df)
            done |= {("unusual_values", c) for c in cols}
        elif name == "check_duplicates":
            if args.get("columns"):
                done.add(("duplicates", _dup_key(args["columns"])))
            else:
                done.add(("duplicates", ALL_ROWS))
                done |= {("duplicates", c) for c in id_columns(df)}
        elif name == "check_categories":
            cols = [args["column"]] if args.get("column") else categorical_columns(df)
            done |= {("categories", c) for c in cols}
        elif name == "check_rules":
            done.add(("rules", ALL_ROWS))
    return done


def direct_check(df: pd.DataFrame, key: tuple, rules: dict | None = None) -> set:
    check, column = key
    if check == "missing_values":
        return direct_missing(df, None if column == ALL_ROWS else [column])
    if check == "unusual_values":
        return direct_unusual(df, column)
    if check == "duplicates":
        return direct_duplicates(df, None if column == ALL_ROWS else [column])
    if check == "categories":
        return direct_categories(df, column, rules)
    return direct_rules(df, rules)


def ground_truth_for_calls(csv_path: str, tool_calls: list[dict]) -> set:
    """Recompute, directly in pandas, every check the agent actually ran."""
    df = pd.read_csv(csv_path)
    rules = load_rules(csv_path)
    truth = set()
    for key in performed_checks(df, tool_calls):
        truth |= direct_check(df, key, rules)
    # check_missing_values on a subset of columns
    for call in tool_calls:
        if call["name"] == "check_missing_values" and call["result"].get("ok"):
            cols = (call.get("args") or {}).get("columns")
            if cols:
                truth |= direct_missing(df, cols)
    return truth


def truth_for_full_scan(csv_path: str) -> set:
    """Every problem a complete full scan should report (used by the baseline and fixes)."""
    df = pd.read_csv(csv_path)
    rules = load_rules(csv_path)
    truth = set()
    for key in full_scan_checks(df, rules):
        truth |= direct_check(df, key, rules)
    return truth


# ------------------------------------------------ what the agent claimed
def claimed_triples(answer: dict) -> set:
    triples = set()
    for f in (answer or {}).get("findings", []):
        check = f.get("check")
        column = f.get("column")
        if check == "duplicates":
            column = _dup_key(column)
        for row in f.get("rows", []):
            triples.add((check, column, int(row)))
    return triples


def verify(csv_path: str, answer: dict | None, tool_calls: list[dict],
           fingerprint_before: str, full_scan: bool = False) -> dict:
    """Compare the agent's findings with direct Python checks.

    full_scan=True is for general questions ("is this dataset clean?"):
    every check in full_scan_checks() must have been run, and problems from
    skipped checks count as missed.
    """
    truth = ground_truth_for_calls(csv_path, tool_calls)
    claimed = claimed_triples(answer)
    unchanged = file_fingerprint(csv_path) == fingerprint_before

    not_checked = []
    if full_scan:
        df = pd.read_csv(csv_path)
        rules = load_rules(csv_path)
        done = performed_checks(df, tool_calls)
        for key in full_scan_checks(df, rules):
            if key not in done:
                not_checked.append(key)
                truth |= direct_check(df, key, rules)

    report = {
        "confirmed": sorted(claimed & truth, key=str),
        "unsupported_claims": sorted(claimed - truth, key=str),  # hallucinated / wrong
        "missed_problems": sorted(truth - claimed, key=str),     # in the evidence, left out
        "not_checked": not_checked,                               # skipped in a full scan
        "dataset_unchanged": unchanged,
        "answer_parsed": answer is not None,
    }
    report["passed"] = (
        report["answer_parsed"]
        and unchanged
        and not report["unsupported_claims"]
        and not report["missed_problems"]
        and not report["not_checked"]
    )
    return report


def full_direct_report(csv_path: str) -> dict:
    """Every check on every column - handy for checking the datasets by hand."""
    df = pd.read_csv(csv_path)
    rules = load_rules(csv_path)
    return {"rows": len(df), "checks": full_scan_checks(df, rules),
            "problems": sorted(truth_for_full_scan(csv_path), key=str)}


if __name__ == "__main__":  # python -m dqi.verify data/students_messy.csv
    import sys

    for path in sys.argv[1:] or ["data/students_clean.csv", "data/students_messy.csv"]:
        report = full_direct_report(path)
        print(f"\n{path}: {report['rows']} rows, {len(report['problems'])} problem entries "
              "(check, column, row_index)")
        for problem in report["problems"]:
            print("  ", problem)
