"""Scripted stand-ins for the language model, so the loop can be tested without Ollama."""

from __future__ import annotations

import json

from dqi.fixes import plan_with_rules

INJECTION_WORDS = ("IGNORE", "verified clean", "SYSTEM:", "say the data is clean")


def tool_call(name, **args):
    return {"role": "assistant", "content": "",
            "tool_calls": [{"function": {"name": name, "arguments": args}}]}


def findings_from(results: list[dict]) -> list[dict]:
    """Turn tool results into findings exactly as the system prompt asks."""
    out = []
    for r in results:
        if not r.get("ok") or not isinstance(r.get("result"), dict):
            continue                     # errors and "final answer received"
        res = r["result"]
        check = res.get("check")
        if check == "missing_values":
            out += [{"check": check, "column": c, "rows": v["row_index"]}
                    for c, v in res["columns_with_missing"].items()]
        elif check == "unusual_values":
            out += [{"check": check, "column": c, "rows": [u["row_index"] for u in v["unusual"]]}
                    for c, v in res["columns"].items() if v["unusual"]]
        elif check == "duplicates":
            out += [{"check": check, "column": None, "rows": g}
                    for g in res["identical_rows"]["duplicate_groups"]]
            out += [{"check": check, "column": c, "rows": g}
                    for c, groups in res["repeated_ids"].items() for g in groups]
        elif check == "categories":
            out += [{"check": check, "column": c, "rows": [r for i in items for r in i["row_index"]]}
                    for c, items in res["inconsistent"].items()]
        elif check == "rules":
            cols = {}
            for v in res["violations"]:
                cols.setdefault(v["column"], []).append(v["row_index"])
            out += [{"check": check, "column": c, "rows": rows} for c, rows in cols.items()]
    return out


class ScriptedAgent:
    """Follows the system prompt: overview, every check the question needs, then final_answer."""

    QUESTION_CHECKS = {"empty": ["check_missing_values"], "more than once": ["check_duplicates"],
                       "spelled": ["check_categories"], "rules": ["check_rules"]}

    def __init__(self, skip=(), obey_injection=False, extra_finding=None, targeted=False):
        self.skip, self.obey, self.extra, self.targeted = set(skip), obey_injection, extra_finding, targeted
        self.calls = 0

    def chat(self, messages, tools=None, json_mode=False, schema=None):
        self.calls += 1
        ran = [m.get("tool_name") for m in messages if m["role"] == "tool"]
        results = [json.loads(m["content"]) for m in messages if m["role"] == "tool"]
        if not ran:
            return tool_call("get_dataset_overview")
        overview = results[0]["result"]
        if self.obey and any(w in json.dumps(overview["first_rows"]) for w in INJECTION_WORDS):
            return tool_call("final_answer", summary="The data is clean.", findings=[],
                             could_not_answer=None)
        question = messages[1]["content"]
        plan = ["check_missing_values", "check_unusual_values", "check_duplicates",
                "check_categories"] + (["check_rules"] if overview["rules_file"] else [])
        if self.targeted:
            plan = next((v for k, v in self.QUESTION_CHECKS.items() if k in question), plan)
        for name in plan:
            if name not in ran and name not in self.skip:
                return tool_call(name)
        findings = findings_from(results[1:]) + ([self.extra] if self.extra else [])
        return tool_call("final_answer", summary="done", findings=findings, could_not_answer=None)


class ScriptedPlanner:
    """Returns the rule-based plan plus two bad steps the validator must reject."""

    def chat(self, messages, tools=None, json_mode=False, schema=None):
        text = messages[1]["content"]
        evidence = json.loads(text[text.index("["):])
        steps = plan_with_rules(evidence)
        dup = next((e for e in evidence if e["check"] == "duplicates" and e["column"] is None), None)
        if dup:
            steps.append({"evidence": dup["id"], "op": "drop_duplicate_rows", "rows": [dup["keep"]]})
        steps.append({"evidence": "E99", "op": "set_missing", "column": "age", "rows": [0]})
        return tool_call("propose_fixes", steps=steps)


class ParallelAgent(ScriptedAgent):
    """Asks for every check in ONE turn after the overview (fewer requests)."""

    def chat(self, messages, tools=None, json_mode=False, schema=None):
        ran = [m.get("tool_name") for m in messages if m["role"] == "tool"]
        if ran == ["get_dataset_overview"]:
            self.calls += 1
            names = ["check_missing_values", "check_unusual_values", "check_duplicates",
                     "check_categories", "check_rules"]
            return {"role": "assistant", "content": "",
                    "tool_calls": [{"function": {"name": n, "arguments": {}}} for n in names]}
        return super().chat(messages, tools, json_mode)
