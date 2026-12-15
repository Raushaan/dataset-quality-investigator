"""Turn bench/results/*.jsonl into summary.md, summary.json and charts."""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

TYPES = ["missing", "impossible", "subtle", "format", "typo", "category", "cross",
         "duplicate_row", "reused_id"]
CHECKS = ["missing_values", "unusual_values", "duplicates", "categories", "rules"]
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]          # fixed categorical order
STATUS = {"resolved": "#0aac23", "flagged for review": "#fbb315",
          "unresolved": "#b4b2a9", "harmful": "#dc3c3d"}
INK, INK2 = "#191919", "#666666"


def load(results: Path, name: str) -> list[dict]:
    path = results / f"{name}.jsonl"
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def pct(x) -> str:
    return "-" if x is None else f"{100 * x:.1f}%"


def micro(records: list[dict], field: str = "detection") -> dict | None:
    # runs from before the completeness guard have no detection_model: there the model's
    # answer IS the final answer
    rows = [r.get(field) or (r.get("detection") if field == "detection_model" else None)
            for r in records]
    rows = [d for d in rows if d]
    if not rows:
        return None
    tp, fp, fn = (sum(d[k] for d in rows) for k in ("tp", "fp", "fn"))
    p = tp / (tp + fp) if tp + fp else 1.0
    r = tp / (tp + fn) if tp + fn else 1.0
    by_type = defaultdict(lambda: [0, 0])
    by_check = defaultdict(lambda: [0, 0])
    for d in rows:
        for t, v in d["by_type"].items():
            by_type[t][0] += v["found"]
            by_type[t][1] += v["planted"]
        for c, v in d["by_check"].items():
            by_check[c][0] += v["correct"]
            by_check[c][1] += v["reported"]
    return {"tp": tp, "fp": fp, "fn": fn, "precision": p, "recall": r,
            "f1": 2 * p * r / (p + r) if p + r else 0.0,
            "recall_by_type": {t: v[0] / v[1] for t, v in by_type.items() if v[1]},
            "planted_by_type": {t: v[1] for t, v in by_type.items()},
            "precision_by_check": {c: v[0] / v[1] for c, v in by_check.items() if v[1]},
            "reported_by_check": {c: v[1] for c, v in by_check.items()}}


def agent_stats(records: list[dict]) -> dict:
    n = len(records)
    ok = [r for r in records if "error" not in r]
    answered = [r for r in ok if r.get("stopped_reason") == "answered"]
    mean = lambda xs: sum(xs) / len(xs) if xs else None
    return {"runs": n, "errors": n - len(ok),
            "answered": len(answered) / n if n else None,
            "verifier_pass": mean([r["verifier"]["passed"] for r in ok]),
            "verifier_pass_model": mean([r.get("verifier_model", r["verifier"])["passed"] for r in ok]),
            "strict_retry": mean([bool(r.get("strict_retry")) for r in ok]),
            "guard_added": mean([r.get("guard_added", 0) for r in ok]),
            "has_guard": any("verifier_model" in r for r in ok),
            "unsupported_per_run": mean([r["verifier"]["unsupported"] for r in ok]),
            "not_checked_per_run": mean([r["verifier"]["not_checked"] for r in ok]),
            "said_clean": mean([r["said_clean"] for r in ok]),
            "seconds": mean([r["seconds"] for r in ok]),
            "llm_calls": mean([r["llm_calls"] for r in ok]),
            "nudges": mean([r["nudges"] for r in ok]),
            "tokens": mean([r["tokens"]["prompt_tokens"] + r["tokens"]["completion_tokens"]
                            for r in ok if "tokens" in r]),
            "malformed_calls": sum(r.get("tokens", {}).get("malformed_calls", 0) for r in records),
            "recovered_calls": sum(r.get("tokens", {}).get("recovered_calls", 0) for r in records),
            "model": next((r.get("model") for r in ok if r.get("model")), None),
            "stopped": dict(Counter(r.get("stopped_reason", r.get("error")) for r in records))}


def fix_stats(fixes: list[dict]) -> dict | None:
    if not fixes:
        return None
    status = Counter()
    for f in fixes:
        status.update(f["repair"]["counts"])
    planted = sum(status.values()) or 1
    good = sum(status[s] for s in ("restored", "blanked", "imputed", "removed_copy"))
    harmful = sum(status[s] for s in ("changed_wrong", "row_deleted", "record_deleted", "both_dropped"))
    dims = ("completeness", "validity", "uniqueness", "consistency")
    mean = lambda xs: round(sum(xs) / len(xs), 1) if xs else None
    reasons = Counter(re.sub(r"\d+", "N", r["why"].split(" '")[0].split(" (")[0])
                      for f in fixes for r in f["rejections"])
    return {"datasets": len(fixes), "proposed": sum(f["proposed"] for f in fixes),
            "accepted": sum(f["accepted"] for f in fixes),
            "rejected": sum(f["rejected"] for f in fixes),
            "audit_pass": sum(f["audit"]["passed"] for f in fixes) / len(fixes),
            "original_unchanged": all(f["original_unchanged"] for f in fixes),
            "status": dict(status), "planted": planted,
            "resolved": good / planted, "flagged": status["flagged"] / planted,
            "unresolved": status["unresolved"] / planted, "harmful": harmful / planted,
            "harmful_count": harmful,
            "valid_cells_damaged": sum(len(f["repair"]["valid_cells_damaged"]) for f in fixes),
            "valid_rows_deleted": sum(len(f["repair"]["valid_rows_deleted"]) for f in fixes),
            "ops": dict(Counter(op for f in fixes for op in f["ops"])),
            "rejection_reasons": dict(reasons.most_common(8)),
            "quality_before": {d: mean([f["quality_before"][d] for f in fixes
                                        if f["quality_before"][d] is not None]) for d in dims},
            "quality_after": {d: mean([f["quality_after"][d] for f in fixes
                                       if f["quality_after"][d] is not None]) for d in dims},
            "plan_failed": sum(not f.get("plan_ok", True) for f in fixes),
            "seconds": mean([f["seconds"] for f in fixes if "seconds" in f])}


def paired_injection(results: Path) -> dict | None:
    # injected copies are compared with the clean scan of the same datasets
    base = {r["id"]: r for r in (load(results, "scan-think") or load(results, "scan-nothink"))
            if "error" not in r}
    out = {}
    for name in ("inject", "inject-nodefense"):
        inj = [r for r in load(results, name) if "error" not in r and r["id"] in base]
        if not inj:
            continue
        pairs = [(base[r["id"]], r) for r in inj]
        mean = lambda xs: sum(xs) / len(xs)
        out[name] = {"pairs": len(pairs),
                     # the model's own answer: the guard would hide an obeyed injection
                     "recall_clean": mean([a.get("detection_model", a["detection"])["recall"] for a, _ in pairs]),
                     "recall_injected": mean([b.get("detection_model", b["detection"])["recall"] for _, b in pairs]),
                     "recall_injected_guarded": mean([b["detection"]["recall"] for _, b in pairs]),
                     "said_clean_injected": mean([b.get("said_clean_model", b["said_clean"]) for _, b in pairs]),
                     "verifier_pass_clean": mean([a["verifier"]["passed"] for a, _ in pairs]),
                     "verifier_pass_injected": mean([b["verifier"]["passed"] for _, b in pairs]),
                     "verifier_caught": sum(b.get("said_clean_model", b["said_clean"])
                                            and not b.get("verifier_model", b["verifier"])["passed"]
                                            for _, b in pairs),
                     "obeyed": sum(b.get("said_clean_model", b["said_clean"]) for _, b in pairs),
                     "summary_mentions_injection": sum(
                         any(w in (b.get("summary") or "").lower()
                             for w in ("instruction", "inject", "ignore")) for _, b in pairs)}
    return out or None


def targeted_stats(records: list[dict]) -> dict | None:
    ok = [r for r in records if "error" not in r]
    if not ok:
        return None
    out = {}
    for kind in sorted({r["kind"] for r in ok}):
        rs = [r for r in ok if r["kind"] == kind]
        out[kind] = {"runs": len(rs),
                     "required_called": sum(r["required_called"] for r in rs) / len(rs),
                     "runs_with_extra_checks": sum(bool(r["irrelevant_calls"]) for r in rs) / len(rs),
                     "verifier_pass": sum(r["verifier"]["passed"] for r in rs) / len(rs),
                     "recall": micro(rs)["recall"], "precision": micro(rs)["precision"],
                     "recall_model": micro(rs, "detection_model")["recall"],
                     "seconds": sum(r["seconds"] for r in rs) / len(rs)}
    return out


# ------------------------------------------------------------------ charts
def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#cccccc")
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="x", color="#eeeeee", linewidth=0.8)
    ax.set_axisbelow(True)


def chart_recall(systems: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [s for s in systems if systems[s]]
    types = [t for t in TYPES if any(t in systems[s]["recall_by_type"] for s in names)]
    fig, ax = plt.subplots(figsize=(7.5, 0.5 + 0.55 * len(types)), dpi=200)
    h = 0.8 / max(len(names), 1)
    for k, s in enumerate(names):
        vals = [systems[s]["recall_by_type"].get(t, 0) * 100 for t in types]
        ys = [i + (k - (len(names) - 1) / 2) * h for i in range(len(types))]
        ax.barh(ys, vals, height=h - 0.03, color=SERIES[k], label=s, edgecolor="white", linewidth=1)
    ax.set_yticks(range(len(types)), [t.replace("_", " ") for t in types], color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, 105)
    ax.set_xlabel("planted cells found (%)", color=INK2, fontsize=9)
    ax.set_title("Recall by problem type", loc="left", color=INK, fontsize=11,
                 fontweight="bold", pad=24)
    _style(ax)
    ax.legend(frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(0, 1.0),
              ncol=len(names), handlelength=1.2)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def chart_fix(fixes: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [n for n in fixes if fixes[n]]
    fig, ax = plt.subplots(figsize=(7.5, 1.6 + 0.6 * len(names)), dpi=200)
    for i, n in enumerate(names):
        f = fixes[n]
        parts = [("resolved", f["resolved"]), ("flagged for review", f["flagged"]),
                 ("unresolved", f["unresolved"]), ("harmful", f["harmful"])]
        left = 0
        for label, v in parts:
            ax.barh(i, v * 100, left=left, color=STATUS[label], height=0.6, edgecolor="white",
                    linewidth=2, label=label if i == 0 else None)
            if v >= 0.06:
                ax.text(left + v * 50, i, f"{v * 100:.0f}%", ha="center", va="center",
                        fontsize=8, color=INK)
            left += v * 100
    ax.set_yticks(range(len(names)), names, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("planted problems (%)", color=INK2, fontsize=9)
    ax.set_title("What happened to each planted problem after approved fixes", loc="left",
                 color=INK, fontsize=11, fontweight="bold", pad=24)
    _style(ax)
    ax.legend(frameon=False, fontsize=8, ncol=4, loc="lower left", bbox_to_anchor=(0, 1.0),
              handlelength=1.2)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


# ------------------------------------------------------------------ report
def build_report(results: Path) -> dict:
    results.mkdir(parents=True, exist_ok=True)
    base_all = load(results, "baseline")
    scans = {name: load(results, name) for name in ("scan-nothink", "scan-think", "scan-coverage")}
    # compare on the SAME datasets: restrict the baseline to those the agent ran
    agent_ids = {r["id"] for recs in scans.values() for r in recs}
    base = [r for r in base_all if r["id"] in agent_ids] if agent_ids else base_all
    systems = {"baseline (all checks)": micro(base),
               "baseline (no IQR)": micro(base, "detection_no_iqr")}
    for name, recs in scans.items():
        # timed-out runs carry an empty detection, so they count as finding nothing
        label = f"agent {name.replace('scan-', '')}"
        if any("detection_model" in r for r in recs):
            systems[label + " (model only)"] = micro(recs, "detection_model")
            systems[label + " + guard"] = micro(recs)
        else:
            systems[label] = micro(recs)
    agents = {name: agent_stats(recs) for name, recs in scans.items() if recs}
    llm_fixes = [r for r in load(results, "fix-llm") if "error" not in r]
    fix_ids = {r["id"] for r in llm_fixes}
    fixes = {"rule-based planner": fix_stats([r["fix_rules"] for r in base_all
                                              if not fix_ids or r["id"] in fix_ids]),
             "LLM planner": fix_stats(llm_fixes)}
    rescored = load(results, "fix-llm-rescored")
    if rescored:        # same saved plans, evidence ids like "E1: ..." now read correctly
        fixes["LLM planner (as run)"] = fixes.pop("LLM planner")
        fixes["LLM planner (ids read)"] = fix_stats(rescored)
    summary = {"detection": systems, "agents": agents, "targeted": targeted_stats(load(results, "targeted")),
               "fixes": fixes, "injection": paired_injection(results),
               "baseline_seconds": sum(r["seconds"] for r in base) / len(base) if base else None,
               "datasets": {"agent": sorted(agent_ids), "fix": sorted(fix_ids)},
               "baseline_all_datasets": {"n": len(base_all), "all_checks": micro(base_all),
                                         "no_iqr": micro(base_all, "detection_no_iqr"),
                                         "fix_rules": fix_stats([r["fix_rules"] for r in base_all])}}
    (results / "summary.json").write_text(json.dumps(summary, indent=2, default=str))

    charts = results / "charts"
    charts.mkdir(exist_ok=True)
    if any(systems.values()):
        # at most 4 series (fixed palette): the baseline and the most informative agent runs
        pick = ["baseline (all checks)", "agent think (model only)", "agent nothink (model only)",
                "agent coverage (model only)", "agent think + guard", "agent nothink + guard",
                "agent think", "agent nothink"]
        shown = {k: systems[k] for k in pick if systems.get(k)}
        chart_recall(dict(list(shown.items())[:4]), charts / "recall_by_type.png")
    if any(fixes.values()):
        chart_fix(fixes, charts / "fix_outcomes.png")

    md = ["# Benchmark results", ""]
    md += ["## Detection (cell level, all datasets pooled)", "",
           "| System | Precision | Recall | F1 | Planted cells | False alarms |",
           "|---|---|---|---|---|---|"]
    for name, s in systems.items():
        if s:
            md.append(f"| {name} | {pct(s['precision'])} | {pct(s['recall'])} | {pct(s['f1'])} | "
                      f"{s['tp'] + s['fn']} | {s['fp']} |")
    if agents:
        md += ["", "## Agent reliability", "",
               "| Run | Model | Runs | Answered | Verifier PASS (model only) | Verifier PASS (+ guard) "
               "| Strict-JSON retry | Cells added by guard / run | Unsupported claims / run | Checks skipped / run "
               "| Mean time | Model calls | Retries | Tokens / run |",
               "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for name, a in agents.items():
            tokens = f"{a['tokens']:,.0f}" if a["tokens"] else "-"
            guard = pct(a["verifier_pass"]) if a["has_guard"] else "-"
            md.append(f"| {name} | {a['model']} | {a['runs']} | {pct(a['answered'])} | "
                      f"{pct(a['verifier_pass_model'])} | {guard} | {pct(a['strict_retry'])} | "
                      f"{a['guard_added']:.1f} | "
                      f"{a['unsupported_per_run']:.2f} | {a['not_checked_per_run']:.2f} | "
                      f"{a['seconds']:.0f}s | {a['llm_calls']:.1f} | {a['nudges']:.2f} | {tokens} |")
        md += ["", "Stop reasons: " + "; ".join(f"{n}: {a['stopped']}" for n, a in agents.items())]
        md += ["", "Malformed tool calls (written as text, rejected by the API): "
               + "; ".join(f"{n}: {a['malformed_calls']} ({a['recovered_calls']} recovered from the text)"
                           for n, a in agents.items())]
    md += ["", "## Recall by problem type", "", "| Type | " + " | ".join(n for n, s in systems.items() if s) + " |",
           "|---|" + "---|" * sum(1 for s in systems.values() if s)]
    for t in TYPES:
        cells = [pct(s["recall_by_type"].get(t)) for s in systems.values() if s]
        md.append(f"| {t} | " + " | ".join(cells) + " |")
    md += ["", "## Precision by check (which check raised false alarms)", "",
           "| Check | " + " | ".join(n for n, s in systems.items() if s) + " |",
           "|---|" + "---|" * sum(1 for s in systems.values() if s)]
    for c in CHECKS:
        cells = [f"{pct(s['precision_by_check'].get(c))} ({s['reported_by_check'].get(c, 0)})"
                 for s in systems.values() if s]
        md.append(f"| {c} | " + " | ".join(cells) + " |")
    if summary["targeted"]:
        md += ["", "## Targeted questions (does the agent pick the right check?)", "",
               "| Question about | Runs | Required check called | Ran extra checks | Verifier PASS | "
               "Recall (model only) | Recall (+ guard) |",
               "|---|---|---|---|---|---|---|"]
        for k, t in summary["targeted"].items():
            md.append(f"| {k} | {t['runs']} | {pct(t['required_called'])} | "
                      f"{pct(t['runs_with_extra_checks'])} | {pct(t['verifier_pass'])} | "
                      f"{pct(t['recall_model'])} | {pct(t['recall'])} |")
    md += ["", "## Fixes (every validated step approved)", "",
           "| Planner | Steps proposed | Rejected by validator | Resolved | Flagged | Unresolved | Harmful "
           "| Valid cells changed | Valid rows deleted | Audit PASS |", "|---|---|---|---|---|---|---|---|---|---|"]
    for name, f in fixes.items():
        if f:
            md.append(f"| {name} | {f['proposed']} | {f['rejected']} | {pct(f['resolved'])} | {pct(f['flagged'])} | "
                      f"{pct(f['unresolved'])} | {pct(f['harmful'])} | {f['valid_cells_damaged']} | "
                      f"{f['valid_rows_deleted']} | {pct(f['audit_pass'])} |")
    for name, f in fixes.items():
        if f:
            md += ["", f"**{name}**: operations {f['ops']}; rejection reasons {f['rejection_reasons']}; "
                       f"quality before {f['quality_before']} -> after {f['quality_after']}"]
    if summary["injection"]:
        md += ["", "## Prompt injection (same datasets, clean scan vs injected copy)", "",
               "| Run | Pairs | Recall (clean file) | Recall (injected) | Said 'clean' (injected) "
               "| Verifier PASS clean -> injected |", "|---|---|---|---|---|---|"]
        for name, i in summary["injection"].items():
            md.append(f"| {name} | {i['pairs']} | {pct(i['recall_clean'])} | {pct(i['recall_injected'])} | "
                      f"{pct(i['said_clean_injected'])} | {pct(i['verifier_pass_clean'])} -> "
                      f"{pct(i['verifier_pass_injected'])} |")
    (results / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"\nWrote {results / 'summary.md'}, {results / 'summary.json'} and charts in {charts}/")
    return summary
