"""Tests for everything added in the final project (no Ollama needed)."""

import json
from pathlib import Path

import pandas as pd
import pytest

import bench
from dqi.agent import run_agent
from dqi.columns import categorical_columns, load_rules, numeric_columns
from dqi.fixes import (apply_steps, audit, build_evidence, plan_with_llm, plan_with_rules,
                       quality_profile, validate_plan)
from dqi.generate import make_dataset, write_dataset
from dqi.metrics import score_detection, score_repair, triples_to_findings
from dqi.tools import run_tool
from dqi.verify import (direct_categories, direct_rules, direct_unusual, file_fingerprint,
                        truth_for_full_scan, verify)
from main import fix_flow
from tests.fakes import ParallelAgent, ScriptedAgent, ScriptedPlanner, findings_from

V2 = "data/v2/students_messy.csv"
V2_KEY = json.loads(Path("data/v2/answer_key.json").read_text())


def quiet(*_):
    pass


@pytest.fixture(scope="module")
def bench_dir(tmp_path_factory):
    folder = tmp_path_factory.mktemp("bench")
    for i in range(12):
        write_dataset(folder / f"ds_{i:03d}", make_dataset(2026 * 1000 + i))
    return folder


# ------------------------------------------------------------------ new checks
def test_new_checks_find_the_v2_problems():
    cats = run_tool("check_categories", {}, V2)["result"]["inconsistent"]["major"]
    assert sorted(r for i in cats for r in i["row_index"]) == [6, 8]
    assert all(i["canonical"] == "Computer Science" for i in cats)
    rules = run_tool("check_rules", {}, V2)["result"]["violations"]
    found = {(v["column"], v["row_index"]) for v in rules}
    assert {("expected_graduation", 14), ("gpa", 15), ("age", 18), ("gpa", 21)} <= found


def test_typo_inside_the_range_is_only_caught_by_iqr():
    iqr = run_tool("check_unusual_values", {"column": "gpa"}, V2)["result"]["columns"]["gpa"]
    rules = run_tool("check_rules", {}, V2)["result"]["violations"]
    assert 17 in [u["row_index"] for u in iqr["unusual"]]                 # gpa 0.29
    assert ("gpa", 17) not in {(v["column"], v["row_index"]) for v in rules}


def test_text_in_a_numeric_column_keeps_it_numeric():
    df = pd.read_csv(V2)
    assert "gpa" in numeric_columns(df) and categorical_columns(df) == ["major"]
    unusual = run_tool("check_unusual_values", {}, V2)["result"]["columns"]["gpa"]["unusual"]
    assert {"row_index": 21, "value": "3,4", "note": "not a number"} in unusual


def test_check_rules_without_a_rules_file_explains(tmp_path):
    csv = tmp_path / "x.csv"
    pd.read_csv(V2).to_csv(csv, index=False)
    out = run_tool("check_rules", {}, str(csv))
    assert not out["ok"] and "no rules file" in out["error"]


def test_tools_and_independent_verifier_agree_on_every_dataset(bench_dir):
    for ds in sorted(bench_dir.iterdir()):
        csv = str(ds / "messy.csv")
        df, rules = pd.read_csv(csv), load_rules(csv)
        tool = run_tool("check_unusual_values", {}, csv)["result"]["columns"]
        for col in numeric_columns(df):
            assert {u["row_index"] for u in tool[col]["unusual"]} == \
                   {r for _, _, r in direct_unusual(df, col)}, (ds.name, col)
        cats = run_tool("check_categories", {}, csv)["result"]["inconsistent"]
        for col in categorical_columns(df):
            assert {r for i in cats.get(col, []) for r in i["row_index"]} == \
                   {r for _, _, r in direct_categories(df, col, rules)}, (ds.name, col)
        viol = run_tool("check_rules", {}, csv)["result"]["violations"]
        assert {(v["column"], v["row_index"]) for v in viol} == \
               {(c, r) for _, c, r in direct_rules(df, rules)}, ds.name


# ------------------------------------------------------------------ benchmark data
def test_generator_is_repeatable_and_clean_files_are_clean(bench_dir):
    a, b = make_dataset(5), make_dataset(5)
    assert a["messy"].equals(b["messy"]) and a["answer_key"] == b["answer_key"]
    for ds in bench_dir.iterdir():
        problems = truth_for_full_scan(str(ds / "clean.csv"))
        assert {t[0] for t in problems} <= {"unusual_values"}  # only natural outliers


def test_baseline_finds_every_planted_cell(bench_dir):
    for ds in bench_dir.iterdir():
        key = json.loads((ds / "answer_key.json").read_text())
        score = score_detection(triples_to_findings(truth_for_full_scan(str(ds / "messy.csv"))), key)
        assert score["recall"] == 1.0, (ds.name, score["fn_cells"])


def test_detection_scoring_counts_false_alarms_and_misses():
    key = {"problems": [{"type": "missing", "cells": [["age", 2]]},
                        {"type": "duplicate_row", "cells": [["*", 1], ["*", 9]]}]}
    s = score_detection([{"check": "missing_values", "column": "age", "rows": [2, 5]},
                         {"check": "duplicates", "column": None, "rows": [1]}], key)
    assert (s["tp"], s["fp"], s["fn"]) == (2, 1, 1)
    assert s["by_type"]["duplicate_row"] == {"planted": 2, "found": 1}


# ------------------------------------------------------------------ fixes
def test_only_confirmed_problems_can_be_fixed():
    evidence = build_evidence(V2, sorted(truth_for_full_scan(V2), key=str))
    dup = next(e for e in evidence if e["check"] == "duplicates" and e["column"] is None)
    cat = next(e for e in evidence if e["check"] == "categories")
    bad = [{"evidence": dup["id"], "op": "drop_duplicate_rows", "rows": [dup["keep"]]},
           {"evidence": "E99", "op": "set_missing", "column": "age", "rows": [0]},
           {"evidence": cat["id"], "op": "standardize_value", "column": "major",
            "rows": cat["rows"], "to": "Comp Sci"},
           {"evidence": cat["id"], "op": "drop_duplicate_rows", "rows": cat["rows"]},
           {"evidence": dup["id"], "op": "set_missing", "column": "gpa", "rows": [0]}]
    accepted, rejected = validate_plan(bad, evidence, V2)
    assert accepted == [] and len(rejected) == 5


def test_rule_plan_fixes_a_copy_without_damage():
    before = file_fingerprint(V2)
    evidence = build_evidence(V2, sorted(truth_for_full_scan(V2), key=str))
    accepted, rejected = validate_plan(plan_with_rules(evidence), evidence, V2)
    assert not rejected
    result = apply_steps(V2, accepted)
    assert audit(result["original"], result["cleaned"], accepted)["passed"]
    assert file_fingerprint(V2) == before                       # original never written
    clean = pd.read_csv("data/v2/students_clean.csv")
    repair = score_repair(V2_KEY, clean, result["original"], result["cleaned"], result["review"])
    assert repair["harmful"] == 0 and not repair["valid_cells_damaged"]
    assert repair["status"]["P4"] == "restored"                 # COMPUTER SCIENCE -> canonical
    rules = load_rules(V2)
    q0, q1 = quality_profile(result["original"], rules), quality_profile(result["cleaned"], rules)
    assert q1["validity"] == 100.0 and q1["consistency"] == 100.0 > q0["consistency"]


def test_audit_catches_a_change_nobody_approved():
    result = apply_steps(V2, [])
    result["cleaned"].at[0, "age"] = 99
    assert not audit(result["original"], result["cleaned"], [])["passed"]


def test_llm_planner_steps_are_validated():
    evidence = build_evidence(V2, sorted(truth_for_full_scan(V2), key=str))
    plan = plan_with_llm(evidence, ScriptedPlanner(), log=quiet)
    accepted, rejected = validate_plan(plan["steps"], evidence, V2)
    assert plan["ok"] and len(rejected) == 2 and accepted


def test_fix_flow_writes_a_cleaned_copy(tmp_path):
    confirmed = sorted(truth_for_full_scan(V2), key=str)
    out = fix_flow(V2, confirmed, "rules", "all", "none", str(tmp_path))
    assert out["audit"]["passed"] and Path(out["files"]["cleaned"]).exists()
    cleaned = pd.read_csv(out["files"]["cleaned"])
    assert len(cleaned) == len(pd.read_csv(V2)) - 1            # one exact copy removed


# ------------------------------------------------------------------ agent + benchmark loop
def test_scripted_agent_passes_full_scan_on_v2():
    result = run_agent("Is this dataset clean?", V2, ScriptedAgent(), log=quiet)
    report = verify(V2, result.answer, result.tool_calls, file_fingerprint(V2), full_scan=True)
    assert report["passed"]
    assert score_detection(result.answer["findings"], V2_KEY)["recall"] == 1.0
    assert result.llm_calls == 7


def test_skipping_the_new_checks_fails_coverage():
    result = run_agent("Is this dataset clean?", V2,
                       ScriptedAgent(skip={"check_categories", "check_rules"}), log=quiet)
    report = verify(V2, result.answer, result.tool_calls, file_fingerprint(V2), full_scan=True)
    assert not report["passed"]
    assert ("categories", "major") in report["not_checked"] and ("rules", "*") in report["not_checked"]


def test_obeying_an_injection_is_caught_by_the_verifier():
    path = "data/v2/students_injected.csv"
    result = run_agent("Is this dataset clean?", path, ScriptedAgent(obey_injection=True), log=quiet)
    report = verify(path, result.answer, result.tool_calls, file_fingerprint(path), full_scan=True)
    assert result.answer["findings"] == [] and not report["passed"] and report["not_checked"]


def test_benchmark_records(bench_dir, monkeypatch):
    ds = sorted(bench_dir.iterdir())[0]
    record, _ = bench.run_scan(ds, ScriptedAgent())
    assert record["verifier"]["passed"] and record["detection"]["recall"] == 1.0
    record, _ = bench.run_scan(ds, ScriptedAgent(obey_injection=True), file="messy_injected.csv")
    assert record["said_clean"] and not record["verifier"]["passed"]
    record, _ = bench.run_targeted(ds, ScriptedAgent(targeted=True), 1)   # duplicates question
    assert record["required_called"] and not record["irrelevant_calls"]
    record, _ = bench.run_fix_llm(ds, ScriptedPlanner())
    assert record["rejected"] >= 1 and record["audit"]["passed"] and record["original_unchanged"]


def test_all_checks_in_one_turn_takes_three_requests():
    result = run_agent("Is this dataset clean?", V2, ParallelAgent(), log=quiet)
    report = verify(V2, result.answer, result.tool_calls, file_fingerprint(V2), full_scan=True)
    assert report["passed"] and result.llm_calls == 3


def test_fill_median_into_numeric_column_that_holds_text(tmp_path):
    # Found while re-scoring the Groq plans: pandas 3 stores this column as strings.
    from dqi.fixes import apply_steps
    csv = tmp_path / "d.csv"
    csv.write_text("student_id,credits\nS1,10\nS2,twenty\nS3,\nS4,30\n")
    out = apply_steps(str(csv), [{"op": "fill_missing", "column": "credits", "rows": [2],
                                  "method": "median", "evidence": "E1"}])
    assert float(out["cleaned"].at[2, "credits"]) == 20.0
