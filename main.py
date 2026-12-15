"""Run the Dataset Quality Investigator from the command line.

Investigate (read-only):
    python main.py --data data/students_messy.csv --question "Is this dataset clean?" --full-scan

Investigate, then propose fixes, approve them one by one, and write a cleaned COPY:
    python main.py --data data/v2/students_messy.csv --full-scan --fix
    python main.py --data data/v2/students_messy.csv --full-scan --fix --approve all
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

from dqi.agent import run_agent
from dqi.columns import load_rules
from dqi.fixes import (apply_steps, audit, build_evidence, choose_steps, describe,
                       plan_with_llm, plan_with_rules, quality_profile, save_outputs,
                       validate_plan)
from dqi.llm import DEFAULT_MODEL, PROVIDER, LLMError, make_client
from dqi.verify import file_fingerprint, verify

LINE = "-" * 72


def check_input_file(path: str) -> str | None:
    """Return an error message if the CSV can't be used, else None."""
    p = Path(path)
    if not p.exists():
        return f"File not found: {path}"
    if p.suffix.lower() != ".csv":
        return f"Expected a .csv file, got: {p.name}"
    try:
        df = pd.read_csv(p)
    except Exception as exc:
        return f"Could not read {p.name} as CSV: {exc}"
    if df.empty:
        return f"{p.name} has no data rows."
    return None


def print_answer(result) -> None:
    print(f"\n{LINE}\nFINAL ANSWER ({result.stopped_reason})\n{LINE}")
    if result.answer is None:
        print("No usable answer. Last model output:\n" + (result.raw_answer or "(none)"))
        return
    print(result.answer.get("summary", ""))
    findings = result.answer.get("findings", [])
    if findings:
        print("\nFindings:")
        for f in findings:
            column = f.get("column") or "whole row"
            print(f"  - {f['check']:<15} column={column:<18} rows={f['rows']}  {f.get('detail', '')}")
    else:
        print("\nFindings: none")
    if result.answer.get("could_not_answer"):
        print(f"\nCould not answer: {result.answer['could_not_answer']}")
    if result.strict_retry:
        print("\n  note: the first final answer could not be read; it was asked again in strict JSON")
    if result.guard_added:
        print(f"\n  COMPLETENESS GUARD: the model listed {len(result.model_findings or [])} finding(s); "
              f"{result.guard_added} problem cell(s) its own tools reported were added back")
    for w in result.warnings:
        print(f"  warning: {w}")


def print_verification(report: dict) -> None:
    print(f"\n{LINE}\nVERIFICATION (direct pandas checks, not the model's word)\n{LINE}")
    print(f"  dataset unchanged (SHA-256): {'YES' if report['dataset_unchanged'] else 'NO'}")
    print(f"  confirmed findings:          {len(report['confirmed'])}")
    for t in report["unsupported_claims"]:
        print(f"  UNSUPPORTED claim (not in evidence): {t}")
    for t in report["missed_problems"]:
        print(f"  MISSED (in the evidence, left out of the answer): {t}")
    for check, column in report.get("not_checked", []):
        target = "identical rows" if column == "*" and check == "duplicates" else (
            "all columns" if column == "*" else f"column '{column}'")
        print(f"  NOT CHECKED (needed for a full scan): {check} on {target}")
    print(f"  verdict: {'PASS' if report['passed'] else 'FAIL'}")


def investigate(data: str, question: str, model: str | None = None,
                max_steps: int = 20, save_dir: str = "runs",
                full_scan: bool = False, fix: bool = False, planner: str = "llm",
                approve: str = "ask", provider: str | None = None) -> dict:
    """Run one investigation end to end and save the trace. Returns the record."""
    model = model or DEFAULT_MODEL
    print(f"{LINE}\nDataset:  {data}\nQuestion: {question}\nModel:    {model} "
          f"({provider or PROVIDER})"
          f"{'   (full scan: every check required)' if full_scan else ''}\n{LINE}")

    problem = check_input_file(data)
    if problem:
        print(f"ERROR: {problem}\nThe agent was not started.")
        record = {"data": data, "question": question, "error": problem}
    else:
        before = file_fingerprint(data)
        try:
            result = run_agent(question, data, make_client(model, provider=provider),
                               max_steps=max_steps, require_all_checks=full_scan)
        except LLMError as exc:
            print(f"ERROR: {exc}")
            record = {"data": data, "question": question, "error": str(exc)}
        else:
            print_answer(result)
            report = verify(data, result.answer, result.tool_calls, before, full_scan=full_scan)
            print_verification(report)
            model_report = report
            if result.guard_added:
                # judge the model's own answer too, so the guard never hides a model failure
                model_answer = {**result.answer, "findings": result.model_findings or []}
                model_report = verify(data, model_answer, result.tool_calls, before,
                                      full_scan=full_scan)
                print(f"  verdict on the model's own answer (before the guard): "
                      f"{'PASS' if model_report['passed'] else 'FAIL'} "
                      f"({len(model_report['missed_problems'])} missed)")
            record = {
                "data": data, "question": question, "model": model, "full_scan": full_scan,
                "stopped_reason": result.stopped_reason, "answer": result.answer,
                "tool_calls": result.tool_calls, "trace": result.trace,
                "verification": report, "warnings": result.warnings,
                "llm_calls": result.llm_calls, "llm_seconds": round(result.llm_seconds, 1),
                "model_findings": result.model_findings, "guard_added": result.guard_added,
                "strict_retry": result.strict_retry,
                "model_verdict": model_report["passed"],
            }
            if fix:
                try:
                    record["fix"] = fix_flow(data, report["confirmed"], planner, approve,
                                             model, save_dir, provider)
                except LLMError as exc:
                    print(f"ERROR during planning: {exc}")
                    record["fix"] = {"error": str(exc)}

    Path(save_dir).mkdir(exist_ok=True)
    out = Path(save_dir) / f"run_{datetime.now():%Y%m%d_%H%M%S_%f}.json"
    out.write_text(json.dumps(record, indent=2, default=str))
    print(f"\nTrace saved to {out}")
    return record


def fix_flow(data: str, confirmed: list, planner: str, approve: str, model: str,
             save_dir: str, provider: str | None = None) -> dict:
    """Propose -> validate -> approve -> apply to a copy -> audit -> compare."""
    print(f"\n{LINE}\nFIX PLAN (only problems confirmed by the verifier can be fixed)\n{LINE}")
    if not confirmed:
        print("Nothing confirmed, so there is nothing to fix.")
        return {"evidence": [], "proposed": [], "approved": []}
    evidence = build_evidence(data, confirmed)
    for e in evidence:
        print(f"  {e['id']:<4} {e['check']:<15} column={str(e['column'] or 'whole row'):<18} rows={e['rows']}")

    if planner == "llm":
        plan = plan_with_llm(evidence, make_client(model, provider=provider))
        steps = plan["steps"]
        print(f"\nPlanner: {model} ({plan['llm_calls']} call(s), {plan['llm_seconds']:.0f}s)")
    else:
        steps = plan_with_rules(evidence)
        print("\nPlanner: rule-based (no LLM)")
    accepted, rejected = validate_plan(steps, evidence, data)
    print("\nProposed steps that passed validation:")
    for n, step in enumerate(accepted, start=1):
        print(f"  {n}. {describe(step)}")
    for step in rejected:
        print(f"  REJECTED {step.get('op')} rows {step.get('rows')}: {step['rejected_because']}")

    print()
    chosen = choose_steps(accepted, approve)
    print(f"Approved {len(chosen)} of {len(accepted)} step(s).")

    before = file_fingerprint(data)
    result = apply_steps(data, chosen)
    check = audit(result["original"], result["cleaned"], chosen)
    paths = save_outputs(result, data, save_dir,
                         f"{Path(data).stem}_{datetime.now():%Y%m%d_%H%M%S}")
    rules = load_rules(data)
    q_before = quality_profile(result["original"], rules)
    q_after = quality_profile(result["cleaned"], rules)

    print(f"\n{LINE}\nRESULT (written to a copy; the original is never changed)\n{LINE}")
    print(f"  original unchanged (SHA-256): {'YES' if file_fingerprint(data) == before else 'NO'}")
    print(f"  cells changed: {check['cells_changed']}   rows dropped: {check['rows_dropped']}"
          f"   flagged for review: {len(result['review'])}")
    print(f"  audit (every change belongs to an approved step): "
          f"{'PASS' if check['passed'] else 'FAIL ' + str(check)}")
    print(f"\n  {'quality':<14}{'before':>8}{'after':>8}")
    for k in ("completeness", "validity", "uniqueness", "consistency"):
        if q_before[k] is not None:
            print(f"  {k:<14}{q_before[k]:>7}%{q_after[k]:>7}%")
    print(f"\n  {'problems':<14}{'before':>8}{'after':>8}")
    for k, v in q_before["counts"].items():
        print(f"  {k:<14}{v:>8}{q_after['counts'][k]:>8}")
    print(f"\n  cleaned copy: {paths['cleaned']}\n  change log:   {paths['changes']}"
          f"\n  review list:  {paths['review']}")
    return {"evidence": evidence, "proposed": steps, "accepted": accepted, "rejected": rejected,
            "approved": chosen, "changes": result["changes"], "review": result["review"],
            "audit": check, "quality_before": q_before, "quality_after": q_after, "files": paths}


def main() -> int:
    parser = argparse.ArgumentParser(description="Dataset Quality Investigator agent")
    parser.add_argument("--data", required=True, help="path to a CSV file")
    parser.add_argument("--question", default="Is this dataset clean? Check for any problems.")
    parser.add_argument("--model", default=None, help=f"model name (default {DEFAULT_MODEL})")
    parser.add_argument("--provider", choices=["groq", "ollama", "openai"], default=None,
                        help=f"where the model runs (default {PROVIDER})")
    parser.add_argument("--max-steps", type=int, default=20)
    parser.add_argument("--full-scan", action="store_true",
                        help="general question: verification also requires every check to be run")
    parser.add_argument("--fix", action="store_true",
                        help="after verifying, propose fixes and write a cleaned copy")
    parser.add_argument("--planner", choices=["llm", "rules"], default="llm",
                        help="who proposes fixes: the model (default) or simple rules")
    parser.add_argument("--approve", default="ask",
                        help="'ask' (default, one by one), 'all', 'none', or step numbers like 1,3")
    args = parser.parse_args()
    record = investigate(args.data, args.question, args.model, args.max_steps,
                         full_scan=args.full_scan, fix=args.fix, planner=args.planner,
                         approve=args.approve, provider=args.provider)
    return 1 if "error" in record else 0


if __name__ == "__main__":
    sys.exit(main())
