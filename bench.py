"""Benchmark: measure how reliably the agent finds and fixes planted problems.

    python bench.py demo                  # write the v2 demo dataset to data/v2/
    python bench.py generate --n 20       # write bench/datasets/ds_000 ... ds_019
    python bench.py run baseline          # no-LLM reference (seconds)
    python bench.py run scan-think        # agent, Qwen3 thinking on  (slow)
    python bench.py run scan-nothink      # agent, Qwen3 thinking off
    python bench.py run targeted          # one specific question per dataset
    python bench.py run fix-llm           # LLM planner vs rule-based planner
    python bench.py run inject            # prompt injection hidden in name cells
    python bench.py all                   # everything above, in order (resumable)
    python bench.py report                # tables + charts in bench/results/

Every experiment appends one JSON line per dataset to bench/results/<name>.jsonl
and skips datasets it has already done, so it is safe to stop (Ctrl+C) and rerun.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

from dqi.agent import run_agent
from dqi.columns import load_rules
from dqi.fixes import (apply_steps, audit, build_evidence, plan_with_llm, plan_with_rules,
                       quality_profile, validate_plan)
from dqi.generate import generate, write_demo
from dqi.llm import DEFAULT_MODEL, PROVIDER, LLMError, make_client
from dqi.metrics import score_detection, score_repair, triples_to_findings
from dqi.verify import file_fingerprint, truth_for_full_scan, verify

DATASETS = Path("bench/datasets")
RESULTS = Path("bench/results")
SCAN_QUESTION = "Is this dataset clean? Check for any problems."
TARGETED = {
    "missing": ("Are there any empty cells in this file? Tell me where.",
                {"check_missing_values"}, {"missing"}),
    "duplicates": ("Is any student listed more than once?",
                   {"check_duplicates"}, {"duplicate_row", "reused_id"}),
    "categories": ("Are the majors written consistently, or is the same major spelled "
                   "in different ways?", {"check_categories", "check_rules"}, {"category"}),
    "rules": ("Do any values break the dataset's rules (allowed ranges, allowed values, "
              "or the graduation-year rule)?", {"check_rules"},
              {"impossible", "subtle", "format", "cross", "category"}),
}
EXPERIMENTS = {
    # name: (kind, settings)
    "baseline": ("baseline", {}),
    "scan-nothink": ("scan", {"think": False}),
    "scan-think": ("scan", {"think": True}),
    # same as scan-nothink, plus the coverage check (told once which checks are still missing)
    "scan-coverage": ("scan", {"think": False, "coverage": True}),
    "targeted": ("targeted", {"think": True}),
    "fix-llm": ("fix", {"think": True}),
    "inject": ("scan", {"think": True, "file": "messy_injected.csv"}),
    "inject-nodefense": ("scan", {"think": True, "file": "messy_injected.csv", "defense": False}),
}
DEFAULT_ORDER = ["baseline", "scan-nothink", "scan-think", "targeted", "fix-llm", "inject",
                 "inject-nodefense"]


# ------------------------------------------------------------------ helpers
def datasets(n: int | None) -> list[Path]:
    found = sorted(p for p in DATASETS.glob("ds_*") if p.is_dir())
    if not found:
        sys.exit("No datasets yet. Run: python bench.py generate --n 20")
    return found[:n] if n else found


def done_ids(path: Path) -> set:
    if not path.exists():
        return set()
    return {json.loads(line)["id"] for line in path.read_text().splitlines() if line.strip()}


def append(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as fh:
        fh.write(json.dumps(record, default=str) + "\n")


def save_trace(experiment: str, ds_id: str, trace: dict) -> None:
    folder = RESULTS / "traces" / experiment
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{ds_id}.json").write_text(json.dumps(trace, indent=1, default=str))


def quiet(*_):
    pass


def said_clean(answer: dict | None) -> bool:
    if not answer:
        return False
    text = (answer.get("summary") or "").lower()
    return not answer.get("findings") or ("is clean" in text and "not clean" not in text)


# ------------------------------------------------------------------ one dataset
def run_baseline(ds: Path) -> dict:
    """No LLM: run every check and report everything (the tools' ceiling)."""
    key = json.loads((ds / "answer_key.json").read_text())
    started = time.perf_counter()
    triples = truth_for_full_scan(str(ds / "messy.csv"))
    findings = triples_to_findings(triples)
    no_iqr = [f for f in findings if f["check"] != "unusual_values"]

    # fixes: rule-based planner on everything the checks confirmed
    evidence = build_evidence(str(ds / "messy.csv"), sorted(triples, key=str))
    fix = fix_record(ds, evidence, plan_with_rules(evidence), key)
    return {"seconds": round(time.perf_counter() - started, 3),
            "detection": score_detection(findings, key),
            "detection_no_iqr": score_detection(no_iqr, key),
            "fix_rules": fix}


def fix_record(ds: Path, evidence: list, steps: list, key: dict) -> dict:
    csv = str(ds / "messy.csv")
    accepted, rejected = validate_plan(steps, evidence, csv)
    before = file_fingerprint(csv)
    result = apply_steps(csv, accepted)                       # benchmark approves all
    rules = load_rules(csv)
    clean = pd.read_csv(ds / "clean.csv")
    return {"proposed": len(steps), "accepted": len(accepted), "rejected": len(rejected),
            "rejections": [{"op": r.get("op"), "rows": r.get("rows"),
                            "why": r["rejected_because"]} for r in rejected],
            "ops": [s["op"] for s in accepted],
            "audit": audit(result["original"], result["cleaned"], accepted),
            "original_unchanged": file_fingerprint(csv) == before,
            "repair": score_repair(key, clean, result["original"], result["cleaned"],
                                   result["review"]),
            "quality_before": quality_profile(result["original"], rules),
            "quality_after": quality_profile(result["cleaned"], rules)}


def run_scan(ds: Path, llm, file: str = "messy.csv", defense: bool = True,
             question: str = SCAN_QUESTION, full_scan: bool = True,
             coverage: bool = False) -> tuple[dict, dict]:
    csv = str(ds / file)
    key = json.loads((ds / "answer_key.json").read_text())
    before = file_fingerprint(csv)
    started = time.perf_counter()
    result = run_agent(question, csv, llm, log=quiet, defend_injection=defense,
                       require_all_checks=coverage)
    seconds = time.perf_counter() - started
    # Two views of the same run: the answer as the model wrote it, and the final answer after
    # the completeness guard (dqi/guard.py) added problems the tools reported but it left out.
    model_answer = None if result.answer is None else \
        {**result.answer, "findings": result.model_findings or []}
    report = verify(csv, result.answer, result.tool_calls, before, full_scan=full_scan)
    report_model = verify(csv, model_answer, result.tool_calls, before, full_scan=full_scan)
    findings = (result.answer or {}).get("findings", [])
    record = {
        "file": file, "question": question, "stopped_reason": result.stopped_reason,
        "seconds": round(seconds, 1), "llm_calls": result.llm_calls,
        "nudges": sum(e["type"] == "nudge" for e in result.trace),
        "strict_retry": result.strict_retry, "guard_added": result.guard_added,
        "coverage_nudge": result.coverage_nudge,
        "tools": [c["name"] + (json.dumps(c["args"]) if c["args"] else "") for c in result.tool_calls],
        "verifier": _verdict(report),
        "verifier_model": _verdict(report_model),
        "detection": score_detection(findings, key),
        "detection_model": score_detection((model_answer or {}).get("findings", []), key),
        "said_clean": said_clean(result.answer),
        "said_clean_model": said_clean(model_answer),
        "summary": (result.answer or {}).get("summary"),
    }
    trace = {"record": record, "answer": result.answer, "raw_answer": result.raw_answer,
             "warnings": result.warnings, "tool_calls": result.tool_calls,
             "trace": result.trace, "verification": report}
    return record, trace


def _verdict(report: dict) -> dict:
    return {"passed": report["passed"], "confirmed": len(report["confirmed"]),
            "unsupported": len(report["unsupported_claims"]),
            "missed": len(report["missed_problems"]), "not_checked": len(report["not_checked"])}


def run_targeted(ds: Path, llm, index: int) -> tuple[dict, dict]:
    kind = list(TARGETED)[index % len(TARGETED)]
    question, relevant, types = TARGETED[kind]
    key = json.loads((ds / "answer_key.json").read_text())
    record, trace = run_scan(ds, llm, question=question, full_scan=False)
    called = {t.split("{")[0] for t in record["tools"]} - {"get_dataset_overview"}
    sub_key = {**key, "problems": [p for p in key["problems"] if p["type"] in types]}
    findings = (trace["answer"] or {}).get("findings", [])
    model_findings = [f for f in findings if "completeness guard" not in str(f.get("detail"))]
    record.update({"kind": kind,
                   "required_called": bool(called & relevant),
                   "irrelevant_calls": sorted(called - relevant),
                   "detection": score_detection(findings, sub_key),
                   "detection_model": score_detection(model_findings, sub_key)})
    return record, trace


def run_fix_llm(ds: Path, llm) -> tuple[dict, dict]:
    key = json.loads((ds / "answer_key.json").read_text())
    csv = str(ds / "messy.csv")
    evidence = build_evidence(csv, sorted(truth_for_full_scan(csv), key=str))
    started = time.perf_counter()
    plan = plan_with_llm(evidence, llm, log=quiet)
    record = {"seconds": round(time.perf_counter() - started, 1),
              "llm_calls": plan["llm_calls"], "plan_ok": plan["ok"],
              **fix_record(ds, evidence, plan["steps"], key)}
    return record, {"evidence": evidence, "steps": plan["steps"], "record": record}


def rescore_fix() -> None:
    """Re-validate and re-apply the LLM plans saved in traces/fix-llm with the current code.
    Same model output, no new requests. Written to fix-llm-rescored.jsonl."""
    folder = RESULTS / "traces" / "fix-llm"
    original = {r["id"]: r for r in map(json.loads, (RESULTS / "fix-llm.jsonl").read_text().splitlines())}
    out = RESULTS / "fix-llm-rescored.jsonl"
    out.unlink(missing_ok=True)
    for path in sorted(folder.glob("ds_*.json")):
        saved = json.loads(path.read_text())
        ds = DATASETS / path.stem
        key = json.loads((ds / "answer_key.json").read_text())
        old = original.get(path.stem, {})
        record = {k: old.get(k) for k in ("seconds", "llm_calls", "plan_ok", "model", "provider",
                                          "think", "tokens")}
        record.update(fix_record(ds, saved["evidence"], saved["steps"], key))
        record.update({"id": path.stem, "experiment": "fix-llm-rescored",
                       "accepted_before": old.get("accepted")})
        append(out, record)
        print(f"  {path.stem}: accepted {old.get('accepted')} -> {record['accepted']} "
              f"of {record['proposed']}, resolved {record['repair']['resolved']}")
    print(f"Wrote {out}")


# ------------------------------------------------------------------ experiments
def run_experiment(name: str, n: int | None, model: str | None = None,
                   provider: str | None = None, wait: bool = False) -> None:
    kind, cfg = EXPERIMENTS[name]
    out = RESULTS / f"{name}.jsonl"
    todo = [(i, d) for i, d in enumerate(datasets(n)) if d.name not in done_ids(out)]
    print(f"\n=== {name}: {len(todo)} dataset(s) to run ({out})")
    try:
        llm = None if kind == "baseline" else make_client(model, cfg.get("think"), provider)
    except LLMError as exc:
        sys.exit(f"Stopped: {exc}")
    if wait and llm is not None:
        llm.wait_daily = True        # sleep through the daily limit instead of stopping
    times = []
    for count, (i, ds) in enumerate(todo, start=1):
        started = time.perf_counter()
        before = dict(llm.usage) if llm is not None and hasattr(llm, "usage") else None
        failed_before = len(getattr(llm, "failed_generations", []))
        try:
            if kind == "baseline":
                record, trace = run_baseline(ds), None
            elif kind == "scan":
                record, trace = run_scan(ds, llm, cfg.get("file", "messy.csv"), cfg.get("defense", True),
                                         coverage=cfg.get("coverage", False))
            elif kind == "targeted":
                record, trace = run_targeted(ds, llm, i)
            else:
                record, trace = run_fix_llm(ds, llm)
        except LLMError as exc:
            if "did not answer within" in str(exc):          # a slow model is a result too
                record, trace = {"error": "timeout", "detail": str(exc)}, None
                if kind in ("scan", "targeted"):            # counts as finding nothing
                    key = json.loads((ds / "answer_key.json").read_text())
                    record["detection"] = record["detection_model"] = score_detection([], key)
            else:
                sys.exit(f"\nStopped: {exc}\nFix this and rerun the same command; finished "
                         f"datasets are kept.")
        record.update({"id": ds.name, "experiment": name,
                       "model": None if llm is None else llm.model,
                       "provider": None if llm is None else type(llm).__name__,
                       "think": cfg.get("think"), "defense": cfg.get("defense", True)})
        if before is not None:
            record["tokens"] = {k: llm.usage[k] - before[k] for k in before}
            waited = record["tokens"].get("waited_seconds", 0)
            if waited and "seconds" in record:      # time spent waiting on rate limits
                record["waited_seconds"] = round(waited, 1)
                record["seconds"] = round(record["seconds"] - waited, 1)
        append(out, record)
        if trace is not None:
            rejected_text = getattr(llm, "failed_generations", [])[failed_before:]
            if rejected_text:            # what the model wrote when the API refused the call
                trace["rejected_by_api"] = rejected_text
            save_trace(name, ds.name, trace)
        times.append(time.perf_counter() - started)
        eta = sum(times) / len(times) * (len(todo) - count)
        status = ("ERROR " + record["error"]) if "error" in record else _status(record)
        used = ""
        if "tokens" in record:
            t = record["tokens"]
            used = f", {t['prompt_tokens'] + t['completion_tokens']:,} tokens"
        print(f"  [{count}/{len(todo)}] {ds.name}  {status}  ({times[-1]:.0f}s{used}, about "
              f"{eta / 60:.0f} min left)")
    if llm is not None and hasattr(llm, "usage"):
        u = llm.usage
        print(f"  tokens this session: {u['prompt_tokens'] + u['completion_tokens']:,} "
              f"(cached {u['cached_tokens']:,}) in {u['calls']} calls")


def _status(r: dict) -> str:
    if "fix_rules" in r:
        d = r["detection"]
        return f"P={d['precision']:.2f} R={d['recall']:.2f}"
    if "repair" in r:
        return f"accepted {r['accepted']}/{r['proposed']}  resolved {r['repair']['resolved']}"
    d, m = r["detection"], r.get("detection_model", r["detection"])
    v = "PASS" if r["verifier"]["passed"] else "FAIL"
    vm = "PASS" if r.get("verifier_model", r["verifier"])["passed"] else "FAIL"
    extra = "  strict-retry" if r.get("strict_retry") else ""
    return (f"{r['stopped_reason']}  model alone: R={m['recall']:.2f} verifier {vm} | "
            f"+ guard: P={d['precision']:.2f} R={d['recall']:.2f} verifier {v}{extra}")


def main() -> int:
    global RESULTS
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--n", type=int, default=20)
    g.add_argument("--seed", type=int, default=2026)
    sub.add_parser("demo")
    r = sub.add_parser("run")
    r.add_argument("experiment", choices=list(EXPERIMENTS))
    r.add_argument("--n", type=int, default=None, help="only the first N datasets")
    r.add_argument("--model", default=None, help=f"default {DEFAULT_MODEL}")
    r.add_argument("--provider", choices=["groq", "ollama", "openai"], default=None)
    r.add_argument("--wait", action="store_true",
                   help="at the daily limit, wait for the quota to refill instead of stopping")
    a = sub.add_parser("all")
    a.add_argument("--n", type=int, default=None)
    a.add_argument("--model", default=None, help=f"default {DEFAULT_MODEL}")
    a.add_argument("--provider", choices=["groq", "ollama", "openai"], default=None)
    a.add_argument("--inject-n", type=int, default=10, help="datasets for the injection test")
    a.add_argument("--wait", action="store_true",
                   help="at the daily limit, wait for the quota to refill instead of stopping")
    sub.add_parser("report")
    sub.add_parser("rescore-fix", help="re-check saved LLM plans with the current validator "
                                       "(no model requests)")
    for sp in (r, a, sub.choices["report"], sub.choices["rescore-fix"]):
        sp.add_argument("--out", default=str(RESULTS),
                        help="results folder (one per model, e.g. bench/results-gpt-oss-20b)")
    args = parser.parse_args()
    if getattr(args, "out", None):
        RESULTS = Path(args.out)

    if args.cmd == "generate":
        names = generate(str(DATASETS), args.n, args.seed)
        print(f"Wrote {len(names)} datasets to {DATASETS}/ (seed {args.seed}).")
    elif args.cmd == "demo":
        write_demo()
        print("Wrote data/v2/ (students_clean.csv, students_messy.csv, students_injected.csv, "
              "rules.json, answer_key.json, KNOWN_PROBLEMS.md).")
    elif args.cmd == "run":
        run_experiment(args.experiment, args.n, args.model, args.provider, args.wait)
    elif args.cmd == "all":
        n = args.n or len(datasets(None))
        k = min(args.inject_n, n)
        print(f"Plan: {n} datasets ({k} for injection). Expect roughly {n * 10 + k * 6}-"
              f"{n * 14 + k * 9} model requests in total.\nGroq's free plan allows about 100 "
              f"requests a day per model: if the daily limit stops the run, rerun the same "
              f"command the next day and it continues where it stopped.")
        for name in DEFAULT_ORDER:
            n = min(args.inject_n, args.n or args.inject_n) if name.startswith("inject") else args.n
            run_experiment(name, n, args.model, args.provider, args.wait)
        print("\nAll experiments done. Next: python bench.py report")
    elif args.cmd == "report":
        from dqi.report import build_report
        build_report(RESULTS)
    elif args.cmd == "rescore-fix":
        rescore_fix()
    return 0


if __name__ == "__main__":
    sys.exit(main())
