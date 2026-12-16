"""Streamlit chat interface for the Dataset Quality Investigator.

    streamlit run app.py

Type a question and attach a CSV (and, optionally, its rules.json) with the paperclip in the
chat box. Every uploaded file is saved under history/ and listed in the History tab.
"""

from __future__ import annotations

import re
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from dqi import history, ui
from dqi.agent import run_agent
from dqi.llm import DEFAULT_MODEL, PROVIDER, LLMError, make_client
from dqi.verify import file_fingerprint, verify
from main import check_input_file

GROQ_MODELS = ["openai/gpt-oss-120b", "qwen/qwen3.8-27b", "openai/gpt-oss-20b"]
# A general question ("Is this clean?") needs every check; a targeted one needs only its own.
GENERAL_QUESTION = re.compile(r"\b(clean|problems?|issues?|quality|errors?|wrong|everything)\b",
                              re.IGNORECASE)
EXAMPLES = ["Is this dataset clean?", "Are any students listed more than once?",
            "Which cells are empty?", "Does anything break the rules?",
            "Is any category spelled two different ways?"]
SAMPLE = Path("data/v2/students_messy.csv")

st.set_page_config(page_title="Dataset Quality Investigator", page_icon="🔎", layout="wide")
st.markdown(ui.CSS, unsafe_allow_html=True)
for key, value in (("messages", []), ("current", None), ("pending", None)):
    st.session_state.setdefault(key, value)


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.subheader("Settings")
    if PROVIDER == "groq":
        options = GROQ_MODELS if DEFAULT_MODEL in GROQ_MODELS else [DEFAULT_MODEL, *GROQ_MODELS]
        model = st.selectbox("Model", options, index=options.index(DEFAULT_MODEL),
                             help="Each model has its own daily request limit on Groq.")
    else:
        model = DEFAULT_MODEL
        st.caption(f"Model: {model} ({PROVIDER})")
    scan_mode = st.radio("Which checks to run", ["Decide from the question", "Every check",
                                                 "Only what the question needs"],
                         help="General questions such as “Is this clean?” need every check.")
    st.divider()
    if st.button("Start a new chat", icon=":material/add_comment:", width="stretch"):
        st.session_state.messages = []
        st.rerun()
    st.markdown(ui.legend(list(ui.CHECK_COLORS)), unsafe_allow_html=True)
    st.caption("Colours used for each check. The agent only reads your file; nothing you "
               "upload is changed.")


def full_scan_for(question: str) -> bool:
    if scan_mode == "Every check":
        return True
    if scan_mode == "Only what the question needs":
        return False
    return bool(GENERAL_QUESTION.search(question))


def friendly(line: str) -> str | None:
    """Turn an agent log line into a short progress line, or None to hide it."""
    tool = re.search(r"model chose tool: (\w+)", line)
    if tool:
        return f"Ran `{tool.group(1)}`"
    if "result:" in line:
        return None                                    # raw tool output is too long here
    return re.sub(r"^\[step \d+\]\s*", "", line).strip() or None


@st.cache_data(show_spinner=False)
def read_csv(path: str, mtime: float) -> pd.DataFrame:     # mtime invalidates the cache
    return pd.read_csv(path)


def load_df(path: str) -> pd.DataFrame | None:
    p = Path(path)
    return read_csv(str(p), p.stat().st_mtime) if p.exists() else None


# ---------------------------------------------------------------- rendering
def verdict_detail(v: dict) -> str:
    if v["passed"]:
        return (f"All {v['confirmed']} finding(s) were confirmed by independent checks, "
                "and the file is unchanged.")
    problems = []
    if v["unsupported"]:
        problems.append(f"{len(v['unsupported'])} claim(s) not supported by the data")
    if v["missed"]:
        problems.append(f"{len(v['missed'])} real problem(s) left out")
    if v["not_checked"]:
        problems.append(f"{len(v['not_checked'])} required check(s) never run")
    if not v["dataset_unchanged"]:
        problems.append("the file changed during the run")
    return "; ".join(problems).capitalize() + ". Don't rely on this answer."


def findings_chart(findings: list[dict]) -> alt.Chart:
    counts = pd.DataFrame([{"Check": ui.CHECK_LABELS.get(f["check"], f["check"]),
                            "key": f["check"], "Cells": len(f.get("rows", []))}
                           for f in findings]).groupby(["Check", "key"], as_index=False).sum()
    keys = list(ui.CHECK_COLORS)
    return (alt.Chart(counts).mark_bar(cornerRadiusEnd=6, height=22)
            .encode(x=alt.X("Cells:Q", title="Rows affected"),
                    y=alt.Y("Check:N", sort="-x", title=None),
                    color=alt.Color("key:N", legend=None,
                                    scale=alt.Scale(domain=keys,
                                                    range=[ui.CHECK_COLORS[k] for k in keys])),
                    tooltip=["Check", "Cells"])
            .properties(height=max(90, 40 * len(counts)))
            .configure_view(strokeWidth=0)
            .configure(background="transparent")
            .configure_axis(labelColor=ui.MUTED, titleColor=ui.MUTED, gridColor=ui.LINE,
                            domainColor=ui.LINE, labelFontSize=12))


def show_problem_cells(p: dict, key: str) -> None:
    df = load_df(p["path"])
    if df is None:
        st.caption("This file was deleted from your history.")
        return
    checks = sorted({f["check"] for f in p["findings"]}, key=list(ui.CHECK_COLORS).index)
    labels = {"all": "All checks", **{c: ui.CHECK_LABELS.get(c, c) for c in checks}}
    c1, c2 = st.columns([3, 1], vertical_alignment="center")
    pick = c1.segmented_control("Show", list(labels), format_func=labels.get, default="all",
                                key=f"seg-{key}", label_visibility="collapsed") or "all"
    only_bad = c2.toggle("Only flagged rows", value=True, key=f"tog-{key}")
    cells = ui.problem_cells(p["findings"], df, None if pick == "all" else pick)
    view = df.loc[sorted({r for r, _ in cells})] if only_bad else df.head(2000)
    if only_bad and view.empty:
        st.caption("No flagged cells for this check.")
        return
    st.dataframe(ui.highlight(view, cells), width="stretch",
                 height=min(420, 38 + 35 * len(view)))
    st.caption(f"{len(cells)} flagged cell(s) in {len({r for r, _ in cells})} row(s). "
               "Row numbers start at 0, as in the findings.")


def show_result(p: dict, key: str, animate: bool) -> None:
    if p.get("error"):
        st.error(p["error"], icon=":material/error:")
        return
    v = p["verification"]
    st.markdown(ui.verdict(v["passed"], verdict_detail(v), animate), unsafe_allow_html=True)
    st.markdown(p["summary"] or "_The model gave no summary._")
    cells = sum(len(f.get("rows", [])) for f in p["findings"])
    st.markdown(ui.stats([(len(p["findings"]), "findings"), (cells, "rows flagged"),
                          (len(p["tool_calls"]), "checks run"), (p["llm_calls"], "model calls")],
                         animate), unsafe_allow_html=True)
    notes = []
    if p.get("could_not_answer"):
        notes.append(f"Could not answer: {p['could_not_answer']}")
    if p["guard_added"]:
        notes.append(f"The model left out {p['guard_added']} problem cell(s) its own checks "
                     f"found; they were added back automatically. Its own answer alone: "
                     f"{'PASS' if p['model_verdict'] else 'FAIL'}.")
    if p["strict_retry"]:
        notes.append("The first answer couldn't be read, so it was asked again in strict JSON.")
    if p.get("coverage_nudge"):
        notes.append("Reminded to run: " + ", ".join(p["coverage_nudge"]) + ".")
    notes += p.get("warnings", [])

    if not p["findings"]:
        tabs = st.tabs(["Agent steps"])
        with tabs[0]:
            st.markdown(ui.steps(p["tool_calls"], notes, animate), unsafe_allow_html=True)
        return
    t_cells, t_table, t_chart, t_steps = st.tabs(
        [":material/grid_on: Problem cells", ":material/table_rows: Findings",
         ":material/bar_chart: Chart", ":material/route: Agent steps"])
    with t_cells:
        show_problem_cells(p, key)
    with t_table:
        table = pd.DataFrame([{"Check": ui.CHECK_LABELS.get(f.get("check"), f.get("check")),
                               "Column": f.get("column") or "whole row",
                               "Rows": ", ".join(map(str, f.get("rows", []))),
                               "Detail": f.get("detail", "")} for f in p["findings"]])
        st.dataframe(table, hide_index=True, width="stretch")
    with t_chart:
        st.altair_chart(findings_chart(p["findings"]), width="stretch")
    with t_steps:
        st.markdown(ui.steps(p["tool_calls"], notes, animate), unsafe_allow_html=True)
        st.caption(f"Model {p['model']}, {p['llm_seconds']:.0f}s waiting for it, "
                   f"{'every check required' if p['full_scan'] else 'targeted question'}.")
        for label, items in (("Not supported", v["unsupported"]), ("Missed", v["missed"]),
                             ("Not checked", v["not_checked"])):
            for t in items:
                st.markdown(f"- {label}: `{t}`")


def show_message(m: dict, index: int, animate: bool) -> None:
    with st.chat_message(m["role"], avatar=":material/person:" if m["role"] == "user"
                         else ":material/troubleshoot:"):
        if m.get("result"):
            show_result(m["result"], str(index), animate)
        else:
            st.markdown(m["text"])
            if m.get("preview") is not None:
                with st.expander("Preview the first rows"):
                    st.dataframe(m["preview"], hide_index=True, width="stretch")


# ---------------------------------------------------------------- actions
def say(text: str, preview: pd.DataFrame | None = None) -> None:
    st.session_state.messages.append({"role": "assistant", "text": text, "preview": preview})


def open_entry(entry: dict) -> None:
    problem = check_input_file(entry["path"])
    if problem:
        history.delete_entry(entry["id"])
        say(f"{problem} Attach a different file.")
        return
    st.session_state.current = entry["id"]
    rules_note = "with its rules file" if entry["has_rules"] else "without a rules file"
    say(f"Loaded **{entry['name']}**: {entry['rows']} rows and {entry['columns']} columns, "
        f"{rules_note}. Ask a question, or pick one of the suggestions.",
        load_df(entry["path"]).head(8))


def load_file(name: str, data: bytes, rules: bytes | None) -> None:
    try:
        entry = history.save_upload(name, data, rules)
    except ValueError as exc:                        # bad rules.json: keep the CSV, skip rules
        entry = history.save_upload(name, data)
        say(f"{exc} The CSV was loaded without rules.")
    open_entry(entry)


def add_rules(rules_file) -> None:
    if st.session_state.current is None:
        say("Attach the CSV first, then its rules file.")
        return
    try:
        entry = history.attach_rules(st.session_state.current, rules_file.getvalue())
        say(f"Rules file added to **{entry['name']}**. The rules check can use it now.")
    except ValueError as exc:
        say(f"{exc} Fix the file and attach it again.")


def load_sample() -> None:
    rules = SAMPLE.parent / "rules.json"
    load_file(SAMPLE.name, SAMPLE.read_bytes(), rules.read_bytes() if rules.exists() else None)


def pick_example() -> None:
    st.session_state.pending = st.session_state.example
    st.session_state.example = None


def investigate(entry: dict, question: str) -> dict:
    path, scan = entry["path"], full_scan_for(question)
    with st.status("Scanning the data…", expanded=True) as status:
        def log(line: str) -> None:
            text = friendly(line)
            if text:
                status.write(text)
        try:
            before = file_fingerprint(path)
            result = run_agent(question, path, make_client(model), log=log,
                               require_all_checks=scan)
        except LLMError as exc:
            status.update(label="The model couldn't be reached", state="error")
            return {"error": f"{exc}"}
        status.write("Verifying every claim with independent checks…")
        report = verify(path, result.answer, result.tool_calls, before, full_scan=scan)
        model_verdict = report["passed"]
        if result.guard_added:      # judge the model's own answer too, so the guard hides nothing
            own = {**(result.answer or {}), "findings": result.model_findings or []}
            model_verdict = verify(path, own, result.tool_calls, before, full_scan=scan)["passed"]
        status.update(label=f"Done: {'verified' if report['passed'] else 'verification failed'}",
                      state="complete" if report["passed"] else "error", expanded=False)
    answer = result.answer or {}
    if result.answer is None:
        answer = {"summary": "The model never produced a usable answer.\n\nLast output: "
                             + (result.raw_answer or "(none)")[:500]}
    return {"summary": answer.get("summary", ""), "findings": answer.get("findings", []),
            "could_not_answer": answer.get("could_not_answer"), "path": path,
            "verification": {"passed": report["passed"], "confirmed": len(report["confirmed"]),
                             "unsupported": [str(t) for t in report["unsupported_claims"]],
                             "missed": [str(t) for t in report["missed_problems"]],
                             "not_checked": [str(t) for t in report.get("not_checked", [])],
                             "dataset_unchanged": report["dataset_unchanged"]},
            "guard_added": result.guard_added, "strict_retry": result.strict_retry,
            "coverage_nudge": result.coverage_nudge, "warnings": result.warnings,
            "tool_calls": [{"step": c["step"], "name": c["name"], "args": c["args"]}
                           for c in result.tool_calls],
            "model": model, "llm_calls": result.llm_calls, "llm_seconds": result.llm_seconds,
            "full_scan": scan, "model_verdict": model_verdict}


def ask(entry: dict, question: str) -> None:
    with st.chat_message("assistant", avatar=":material/troubleshoot:"):
        result = investigate(entry, question)
    st.session_state.messages.append({"role": "assistant", "result": result, "fresh": True})
    if not result.get("error"):
        history.add_run(entry["id"], {
            "question": question, "model": model,
            "verdict": "PASS" if result["verification"]["passed"] else "FAIL",
            "findings": len(result["findings"])})


# ---------------------------------------------------------------- page
st.markdown(ui.hero(), unsafe_allow_html=True)
chat_tab, history_tab = st.tabs([":material/forum: Chat", ":material/history: History"])

with chat_tab:
    current = history.get_entry(st.session_state.current) if st.session_state.current else None
    if current:
        st.caption(f"Working on **{current['name']}** ({current['rows']} rows, "
                   f"{current['columns']} columns). Attach another CSV to switch.")
    if not st.session_state.messages:
        st.info("Attach a CSV with the paperclip in the box below, then ask about it.",
                icon=":material/attach_file:")
        if SAMPLE.exists() and st.button("Try it with the sample student dataset",
                                         icon=":material/science:"):
            load_sample()
            st.rerun()

    last = len(st.session_state.messages) - 1
    for i, m in enumerate(st.session_state.messages):
        show_message(m, i, animate=m.pop("fresh", False) and i == last)

    if current:
        st.pills("Suggested questions", EXAMPLES, key="example", on_change=pick_example,
                 label_visibility="collapsed")

    prompt = st.chat_input("Ask about your data, or attach a CSV", accept_file="multiple",
                           file_type=["csv", "json"])
    question = None
    if prompt:
        text = (prompt.text or "").strip()
        files = list(prompt.files or [])
        csvs = [f for f in files if f.name.lower().endswith(".csv")]
        rules = [f for f in files if f.name.lower().endswith(".json")]
        attached = ", ".join(f.name for f in files)
        st.session_state.messages.append({"role": "user", "text": "\n\n".join(
            x for x in (text, f"📎 {attached}" if attached else "") if x)})
        show_message(st.session_state.messages[-1], len(st.session_state.messages) - 1, False)
        if len(csvs) > 1:
            say(f"Attach one CSV at a time. Using **{csvs[0].name}**.")
        if csvs:
            load_file(csvs[0].name, csvs[0].getvalue(), rules[0].getvalue() if rules else None)
        elif rules:
            add_rules(rules[0])
        question = text or None
    elif st.session_state.pending:
        question = st.session_state.pending
        st.session_state.pending = None
        st.session_state.messages.append({"role": "user", "text": question})
        show_message(st.session_state.messages[-1], len(st.session_state.messages) - 1, False)

    if prompt or question:
        current = history.get_entry(st.session_state.current) if st.session_state.current else None
        if question:
            if current is None:
                say("Attach a CSV first, then ask your question.")
            else:
                ask(current, question)
        st.rerun()

with history_tab:
    entries = history.load_index()
    if not entries:
        st.info("Files you upload in the chat appear here, so you can open them again later.",
                icon=":material/inventory_2:")
    else:
        search = st.text_input("Search files", placeholder="Search by file name",
                               label_visibility="collapsed")
        entries = [e for e in entries if search.lower() in e["name"].lower()]
        runs = sum(len(e["runs"]) for e in entries)
        passed = sum(r["verdict"] == "PASS" for e in entries for r in e["runs"])
        st.markdown(ui.stats([(len(entries), "files"), (runs, "questions asked"),
                              (passed, "verified answers"), (runs - passed, "failed checks")],
                             animate=False), unsafe_allow_html=True)
    for e in entries:
        is_current = e["id"] == st.session_state.current
        last_verdict = e["runs"][-1]["verdict"] if e["runs"] else None
        status = {"PASS": ":green[verified]", "FAIL": ":red[failed]"}.get(last_verdict, "not asked yet")
        label = (f"{'**' if is_current else ''}{e['name']}{'**' if is_current else ''}  "
                 f"({e['rows']} rows, {len(e['runs'])} question(s), last answer {status})")
        with st.expander(label, expanded=is_current, icon=":material/description:"):
            st.caption(f"Uploaded {e['saved_at'].replace('T', ' at ')}. "
                       f"{'Has a rules file.' if e['has_rules'] else 'No rules file.'}"
                       f"{' Open in the chat now.' if is_current else ''}")
            if e["runs"]:
                runs_df = pd.DataFrame([{"When": r["time"].replace("T", " "),
                                         "Question": r["question"], "Model": r["model"],
                                         "Verifier": r["verdict"], "Findings": r["findings"]}
                                        for r in reversed(e["runs"])])
                st.dataframe(runs_df.style.map(
                    lambda v: f"color: {ui.GREEN if v == 'PASS' else ui.RED}; font-weight: 600",
                    subset=["Verifier"]), hide_index=True, width="stretch")
            df = load_df(e["path"])
            if df is not None:
                st.dataframe(df.head(5), hide_index=True, width="stretch")
            c1, c2, c3 = st.columns(3)
            if c1.button("Open in chat", key=f"open-{e['id']}", disabled=is_current,
                         icon=":material/open_in_new:", width="stretch"):
                st.session_state.current = e["id"]
                say(f"Switched to **{e['name']}** from your history. Ask a question about it.")
                st.toast(f"{e['name']} is open in the Chat tab", icon=":material/check_circle:")
                st.rerun()
            with open(e["path"], "rb") as fh:
                c2.download_button("Download", fh.read(), file_name=e["name"], mime="text/csv",
                                   key=f"dl-{e['id']}", icon=":material/download:",
                                   width="stretch")
            if c3.button("Delete", key=f"del-{e['id']}", icon=":material/delete:",
                         width="stretch"):
                history.delete_entry(e["id"])
                if is_current:
                    st.session_state.current = None
                st.rerun()
