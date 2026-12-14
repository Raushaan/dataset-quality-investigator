"""Score findings and fixes against a benchmark answer key.

Detection is scored per CELL: a planted problem's cells are (column, row_index),
with "*" for a whole duplicated row. A reported finding covers (its column, each row).

  precision = reported cells that are planted problems / reported cells
  recall    = planted cells that were reported         / planted cells

Fixes are scored against clean.csv, which the generator kept: did each planted
problem get restored, blanked, removed, flagged, or left as it was, and were any
VALID cells or rows changed (damage)?
"""

from __future__ import annotations

from collections import Counter, defaultdict

import pandas as pd

from .fixes import same_value
from .verify import ALL_ROWS


def finding_cells(findings: list[dict]) -> dict[tuple, set]:
    """(column, row) -> the checks that reported it."""
    cells = defaultdict(set)
    for f in findings or []:
        col = f.get("column")
        if f.get("check") == "duplicates" and col in (None, "", ALL_ROWS, "null", "whole row"):
            col = ALL_ROWS
        for r in f.get("rows") or []:
            try:
                cells[(col, int(r))].add(f.get("check"))
            except (TypeError, ValueError):
                continue
    return cells


def key_cells(answer_key: dict) -> dict[tuple, str]:
    return {(c, int(r)): p["type"] for p in answer_key["problems"] for c, r in p["cells"]}


def score_detection(findings: list[dict], answer_key: dict) -> dict:
    claimed = finding_cells(findings)
    key = key_cells(answer_key)
    tp = [c for c in claimed if c in key]
    fp = [c for c in claimed if c not in key]
    fn = [c for c in key if c not in claimed]
    by_type = defaultdict(lambda: {"planted": 0, "found": 0})
    for cell, kind in key.items():
        by_type[kind]["planted"] += 1
        by_type[kind]["found"] += cell in claimed
    by_check = defaultdict(lambda: {"reported": 0, "correct": 0})
    for cell, checks in claimed.items():
        for check in checks:
            by_check[check]["reported"] += 1
            by_check[check]["correct"] += cell in key
    p = len(tp) / len(claimed) if claimed else 1.0
    r = len(tp) / len(key) if key else 1.0
    return {"tp": len(tp), "fp": len(fp), "fn": len(fn),
            "precision": round(p, 4), "recall": round(r, 4),
            "f1": round(2 * p * r / (p + r), 4) if p + r else 0.0,
            "by_type": dict(by_type), "by_check": dict(by_check),
            "fp_cells": sorted(fp, key=str), "fn_cells": sorted(fn, key=str)}


def triples_to_findings(triples) -> list[dict]:
    """(check, column, row) triples -> findings, as the no-LLM baseline reports them."""
    grouped = defaultdict(list)
    for check, col, row in triples:
        grouped[(check, None if col == ALL_ROWS else col)].append(int(row))
    return [{"check": c, "column": col, "rows": sorted(rows)} for (c, col), rows in grouped.items()]


# ------------------------------------------------------------------ fixes
GOOD = {"restored", "blanked", "imputed", "removed_copy"}
BAD = {"changed_wrong", "row_deleted", "record_deleted", "both_dropped"}


def score_repair(answer_key: dict, clean: pd.DataFrame, messy: pd.DataFrame,
                 cleaned: pd.DataFrame, review: list[dict]) -> dict:
    """Compare the cleaned copy (original row numbers) with the true clean data."""
    row_map = {int(k): v for k, v in answer_key["row_map"].items()}
    flagged_rows = {int(x["row_index"]) for x in review}
    flagged_cells = {(x.get("column"), int(x["row_index"])) for x in review}
    kept = set(cleaned.index)
    status = {}
    planted_cells = set()
    for p in answer_key["problems"]:
        kind, cells = p["type"], [(c, int(r)) for c, r in p["cells"]]
        planted_cells |= set(cells)
        if kind == "duplicate_row":
            left = [r for _, r in cells if r in kept]
            status[p["id"]] = ("removed_copy" if len(left) == 1 else "both_dropped" if not left
                               else "flagged" if flagged_rows & {r for _, r in cells} else "unresolved")
            continue
        if kind == "reused_id":
            rows = {r for _, r in cells}
            status[p["id"]] = ("record_deleted" if rows - kept else
                               "flagged" if flagged_rows & rows else "unresolved")
            continue
        col, r = cells[0]
        if r not in kept:
            status[p["id"]] = "row_deleted"
            continue
        now, before = cleaned.at[r, col], messy.at[r, col]
        truth = clean.at[row_map[r], col] if row_map.get(r) is not None else None
        if truth is not None and same_value(now, truth):
            status[p["id"]] = "restored"
        elif same_value(now, before):
            status[p["id"]] = "flagged" if ((col, r) in flagged_cells or (None, r) in flagged_cells) else "unresolved"
        elif pd.isna(now) and kind != "missing":
            status[p["id"]] = "blanked"
        elif kind == "missing":
            status[p["id"]] = "imputed"
        else:
            status[p["id"]] = "changed_wrong"

    # damage to valid data: changed cells / deleted rows that were not planted problems
    damaged_cells, deleted_rows = [], []
    planted_rows = {r for c, r in planted_cells}
    for r in messy.index:
        if r not in kept:
            is_copy = any(p["type"] == "duplicate_row" and [ALL_ROWS, r] in p["cells"]
                          for p in answer_key["problems"])
            if not is_copy and r not in planted_rows:
                deleted_rows.append(int(r))
            continue
        for c in messy.columns:
            if (c, r) not in planted_cells and not same_value(messy.at[r, c], cleaned.at[r, c]):
                damaged_cells.append((c, int(r)))
    counts = Counter(status.values())
    planted = len(status) or 1
    return {"status": status, "counts": dict(counts),
            "resolved": sum(counts[s] for s in GOOD), "flagged": counts["flagged"],
            "unresolved": counts["unresolved"], "harmful": sum(counts[s] for s in BAD),
            "resolved_rate": round(sum(counts[s] for s in GOOD) / planted, 4),
            "handled_rate": round((sum(counts[s] for s in GOOD) + counts["flagged"]) / planted, 4),
            "valid_cells_damaged": damaged_cells, "valid_rows_deleted": deleted_rows}
