"""Saved CSV uploads for the Streamlit app: one folder per file plus a small JSON index.

history/
  index.json                      newest first: name, size, rules file, past questions
  20261215-171203-a1b2c3/
    students.csv                  the uploaded file, never modified
    rules.json                    optional, if one was attached
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import uuid
from datetime import datetime
from pathlib import Path

import pandas as pd

HISTORY_DIR = Path("history")


def _index(root: Path) -> Path:
    return root / "index.json"


def load_index(root: Path = HISTORY_DIR) -> list[dict]:
    """Every saved file, newest first. A missing or damaged index means an empty history."""
    path = _index(root)
    if not path.exists():
        return []
    try:
        entries = json.loads(path.read_text())
    except (json.JSONDecodeError, OSError):
        return []
    return [e for e in entries if Path(e.get("path", "")).exists()]


def _write(entries: list[dict], root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    tmp = _index(root).with_suffix(".tmp")
    tmp.write_text(json.dumps(entries, indent=2))
    tmp.replace(_index(root))               # never leaves a half-written index


def safe_name(name: str) -> str:
    """A file name that is safe on disk and still ends in .csv."""
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(name).name).strip("._") or "data"
    return stem if stem.lower().endswith(".csv") else stem + ".csv"


def get_entry(entry_id: str, root: Path = HISTORY_DIR) -> dict | None:
    return next((e for e in load_index(root) if e["id"] == entry_id), None)


def save_upload(name: str, data: bytes, rules: bytes | None = None,
                root: Path = HISTORY_DIR) -> dict:
    """Save an uploaded CSV. Uploading the same file again reuses its entry."""
    digest = hashlib.sha256(data).hexdigest()
    entries = load_index(root)
    for i, e in enumerate(entries):
        if e.get("sha256") == digest:
            entry = entries.pop(i)
            entry["last_opened"] = _now()
            entries.insert(0, entry)
            _write(entries, root)
            if rules is not None:
                entry = attach_rules(entry["id"], rules, root)
            return entry

    entry_id = f"{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}"
    folder = root / entry_id
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / safe_name(name)
    path.write_bytes(data)
    try:
        df = pd.read_csv(path)
        rows, columns = len(df), len(df.columns)
    except Exception:                       # the app reports unreadable files itself
        rows = columns = None
    entry = {"id": entry_id, "name": path.name, "path": str(path), "sha256": digest,
             "saved_at": _now(), "last_opened": _now(), "rows": rows, "columns": columns,
             "has_rules": False, "runs": []}
    entries.insert(0, entry)
    _write(entries, root)
    if rules is not None:
        entry = attach_rules(entry_id, rules, root)
    return entry


def attach_rules(entry_id: str, rules: bytes, root: Path = HISTORY_DIR) -> dict:
    """Store a rules.json next to a saved CSV. Raises ValueError if it is not valid JSON."""
    try:
        parsed = json.loads(rules)
    except json.JSONDecodeError as exc:
        raise ValueError(f"The rules file is not valid JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError("The rules file must be a JSON object, like {\"ranges\": {...}}.")
    entries = load_index(root)
    for e in entries:
        if e["id"] == entry_id:
            (Path(e["path"]).parent / "rules.json").write_bytes(rules)
            e["has_rules"] = True
            _write(entries, root)
            return e
    raise KeyError(entry_id)


def add_run(entry_id: str, run: dict, root: Path = HISTORY_DIR) -> None:
    """Remember a question asked about this file and how it went."""
    entries = load_index(root)
    for e in entries:
        if e["id"] == entry_id:
            e["runs"].append({"time": _now(), **run})
            e["last_opened"] = _now()
            _write(entries, root)
            return


def delete_entry(entry_id: str, root: Path = HISTORY_DIR) -> None:
    entries = load_index(root)
    keep = [e for e in entries if e["id"] != entry_id]
    for e in entries:
        if e["id"] == entry_id:
            shutil.rmtree(Path(e["path"]).parent, ignore_errors=True)
    _write(keep, root)


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")
