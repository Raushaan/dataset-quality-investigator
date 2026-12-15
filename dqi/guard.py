"""Completeness guard: no LLM, no extra request.

After the model's final answer, compare its findings with what the agent's OWN tool results
showed. Any problem a tool reported that the answer left out is added back, marked as added by
the guard. The model still decides which checks to run and writes the summary; code copies the
rows, because copying long lists is where the model failed (first Groq run: findings lost or
cut short in 29 of 30 answers).

The guard only uses the agent's tool results, never the verifier or the answer key, so the
verifier stays an independent judge.
"""

from __future__ import annotations

from .verify import ALL_ROWS, _dup_key, claimed_triples


def tool_triples(tool_calls: list[dict]) -> set:
    """(check, column, row) for every problem the agent's own tool calls returned."""
    found = set()
    for call in tool_calls:
        obs = call.get("result") or {}
        if not obs.get("ok"):
            continue
        r = obs.get("result") or {}
        check = r.get("check")
        if check == "missing_values":
            for col, info in (r.get("columns_with_missing") or {}).items():
                found |= {(check, col, int(i)) for i in info.get("row_index", [])}
        elif check == "unusual_values":
            for col, info in (r.get("columns") or {}).items():
                found |= {(check, col, int(u["row_index"])) for u in info.get("unusual", [])}
        elif check == "duplicates":
            if "identical_rows" in r or "repeated_ids" in r:          # call with no arguments
                for group in (r.get("identical_rows") or {}).get("duplicate_groups", []):
                    found |= {(check, ALL_ROWS, int(i)) for i in group}
                for col, groups in (r.get("repeated_ids") or {}).items():
                    for group in groups:
                        found |= {(check, _dup_key(col), int(i)) for i in group}
            else:                                                      # chosen columns
                key = _dup_key(r.get("compared_columns"))
                for group in r.get("duplicate_groups", []):
                    found |= {(check, key, int(i)) for i in group}
        elif check == "categories":
            for col, variants in (r.get("inconsistent") or {}).items():
                for v in variants:
                    found |= {(check, col, int(i)) for i in v.get("row_index", [])}
        elif check == "rules":
            found |= {(check, v["column"], int(v["row_index"])) for v in r.get("violations", [])}
    return found


def complete_findings(answer: dict, tool_calls: list[dict]) -> tuple[dict, int]:
    """Return (answer with missing tool-reported problems added, number of cells added)."""
    missing = tool_triples(tool_calls) - claimed_triples(answer)
    if not missing:
        return answer, 0
    grouped: dict = {}
    for check, col, row in missing:
        grouped.setdefault((check, None if col == ALL_ROWS else col), []).append(row)
    added = [{"check": c, "column": col, "rows": sorted(rows),
              "detail": "added by the completeness guard: a tool reported this, "
                        "the model's answer left it out"}
             for (c, col), rows in sorted(grouped.items(), key=str)]
    return {**answer, "findings": list(answer.get("findings") or []) + added}, len(missing)
