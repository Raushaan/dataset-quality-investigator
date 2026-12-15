"""The hosted-API client, tested against a fake web API (no network, no key needed)."""

import json

import pytest

import dqi.llm as llm
from dqi.agent import run_agent
from dqi.llm import LLMError, OpenAICompatClient, to_openai_messages
from dqi.verify import file_fingerprint, verify

V2 = "data/v2/students_messy.csv"


class FakeResponse:
    def __init__(self, status, body=None, headers=None):
        self.status_code, self._body, self.headers = status, body or {}, headers or {}
        self.ok, self.text = status < 400, json.dumps(body or {})

    def json(self):
        return self._body


def reply(name=None, args=None, content=""):
    msg = {"role": "assistant", "content": content}
    if name:
        msg["tool_calls"] = [{"id": f"id_{name}", "type": "function",
                              "function": {"name": name, "arguments": json.dumps(args or {})}}]
    return FakeResponse(200, {"choices": [{"message": msg}],
                              "usage": {"prompt_tokens": 100, "completion_tokens": 10}})


class FakeAPI:
    """Answers with a script and checks every request is valid OpenAI format."""

    def __init__(self, script):
        self.script, self.payloads = list(script), []

    def __call__(self, url, json=None, headers=None, timeout=None):
        assert headers["Authorization"] == "Bearer test-key"
        ids = set()
        for m in json["messages"]:
            for tc in m.get("tool_calls", []):
                assert isinstance(tc["function"]["arguments"], str) and tc["id"]
                ids.add(tc["id"])
            if m["role"] == "tool":
                assert m["tool_call_id"] in ids          # every result answers a real call
        self.payloads.append(json)
        return self.script.pop(0)


def client(think=True, model="qwen/qwen3.8-27b"):
    return OpenAICompatClient(model, "https://example.test/v1", "test-key", think=think)


def test_conversation_is_converted_with_matching_ids():
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "q"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"function": {"name": "a", "arguments": {"x": 1}}},
                {"function": {"name": "b", "arguments": {}}}]},
            {"role": "tool", "tool_name": "a", "content": "r1"},
            {"role": "tool", "tool_name": "b", "content": "r2"}]
    out = to_openai_messages(msgs)
    calls = out[2]["tool_calls"]
    assert calls[0]["function"]["arguments"] == '{"x": 1}'
    assert [out[3]["tool_call_id"], out[4]["tool_call_id"]] == [c["id"] for c in calls]


def test_full_agent_run_through_the_hosted_client(monkeypatch):
    script = [reply("get_dataset_overview"), reply("check_missing_values"),
              reply("check_unusual_values"), reply("check_duplicates"),
              reply("check_categories"), reply("check_rules"),
              reply("final_answer", {"summary": "s", "findings": [
                  {"check": "categories", "column": "major", "rows": [6, 8]}],
                  "could_not_answer": None})]
    api = FakeAPI(script)
    monkeypatch.setattr(llm.requests, "post", api)
    c = client()
    result = run_agent("Is this dataset clean?", V2, c, log=lambda *a: None)
    assert result.stopped_reason == "answered" and len(result.tool_calls) == 6
    report = verify(V2, result.answer, result.tool_calls, file_fingerprint(V2), full_scan=True)
    assert report["not_checked"] == [] and ("categories", "major", 6) in report["confirmed"]
    assert c.usage["calls"] == 7 and c.usage["prompt_tokens"] == 700
    assert api.payloads[0]["reasoning_effort"] == "default"


def test_thinking_off_and_json_mode(monkeypatch):
    api = FakeAPI([reply(content='{"summary": "x", "findings": []}')])
    monkeypatch.setattr(llm.requests, "post", api)
    client(think=False).chat([{"role": "user", "content": "JSON please"}],
                             tools=[{"type": "function"}], json_mode=True)
    sent = api.payloads[0]
    assert sent["reasoning_effort"] == "none" and "tools" not in sent
    assert sent["response_format"] == {"type": "json_object"}


def test_short_rate_limit_is_waited_out(monkeypatch):
    waits = []
    monkeypatch.setattr(llm.time, "sleep", waits.append)
    api = FakeAPI([FakeResponse(429, headers={"retry-after": "7"}), reply(content="ok")])
    monkeypatch.setattr(llm.requests, "post", api)
    assert client().chat([{"role": "user", "content": "hi"}])["content"] == "ok"
    assert waits == [8.0]


def test_daily_limit_stops_with_a_clear_message(monkeypatch):
    api = FakeAPI([FakeResponse(429, headers={"x-ratelimit-reset-tokens": "5h12m3s"})])
    monkeypatch.setattr(llm.requests, "post", api)
    with pytest.raises(LLMError, match="Daily rate limit"):
        client().chat([{"role": "user", "content": "hi"}])


def test_missing_key_is_explained(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(LLMError, match="GROQ_API_KEY"):
        llm.make_client(provider="groq")


def test_daily_request_cap_detected_from_the_error_text(monkeypatch):
    body = {"error": {"message": "Rate limit reached on requests per day (RPD): Limit 100, Used 100"}}
    api = FakeAPI([FakeResponse(429, body, headers={"retry-after": "30"})])
    monkeypatch.setattr(llm.requests, "post", api)
    with pytest.raises(LLMError, match="Daily rate limit"):
        client().chat([{"role": "user", "content": "hi"}])


def tool_use_failed(text):
    return FakeResponse(400, {"error": {"message": "Failed to call a function.", "type":
                                        "invalid_request_error", "code": "tool_use_failed",
                                        "failed_generation": text}})


def test_malformed_tool_call_is_recovered_from_the_text(monkeypatch):
    text = ("All checks are complete. Let me compile the findings.\n\n<tool_call>\n"
            "<function=final_answer>\n<parameter=summary>\nTwo problems.\n</parameter>\n"
            "<parameter=findings>\n[{\"check\": \"categories\", \"column\": \"major\", "
            "\"rows\": [6, 8]}]\n</parameter>\n<parameter=could_not_answer>\nnull\n"
            "</parameter>\n</function>\n</tool_call>")
    api = FakeAPI([tool_use_failed(text)])
    monkeypatch.setattr(llm.requests, "post", api)
    c = client()
    msg = c.chat([{"role": "user", "content": "go"}], tools=[{"type": "function"}])
    call = msg["tool_calls"][0]["function"]
    assert call["name"] == "final_answer" and call["arguments"]["findings"][0]["rows"] == [6, 8]
    assert call["arguments"]["could_not_answer"] is None
    assert c.usage["malformed_calls"] == 1 and c.usage["recovered_calls"] == 1


def test_json_style_and_unreadable_tool_calls(monkeypatch):
    ok = '<tool_call>{"name": "check_rules", "arguments": {}}</tool_call>'
    api = FakeAPI([tool_use_failed(ok), tool_use_failed("I will now call a tool but")])
    monkeypatch.setattr(llm.requests, "post", api)
    c = client()
    assert c.chat([{"role": "user", "content": "go"}])["tool_calls"][0]["function"]["name"] == "check_rules"
    msg = c.chat([{"role": "user", "content": "go"}])
    assert "tool_calls" not in msg and c.usage["malformed_calls"] == 2 and c.usage["recovered_calls"] == 1


def test_agent_finishes_after_a_recovered_final_answer(monkeypatch):
    text = ("<function=final_answer><parameter=summary>done</parameter>"
            "<parameter=findings>[]</parameter></function>")
    script = [reply("get_dataset_overview"), reply("check_missing_values"),
              tool_use_failed(text)]
    monkeypatch.setattr(llm.requests, "post", FakeAPI(script))
    result = run_agent("Any empty cells?", V2, client(), log=lambda *a: None)
    assert result.stopped_reason == "answered" and result.answer["summary"] == "done"


# ---- shapes of broken tool calls seen (or likely) on Groq; none may turn into "no problems"
from dqi.agent import answer_from_args
from dqi.fixes import _steps_from_message, validate_plan
from dqi.llm import parse_text_tool_calls, parse_value

FINDINGS = [{"check": "missing_values", "column": "gpa", "rows": [3], "detail": "empty"},
            {"check": "rules", "column": "age", "rows": [18], "detail": "15 < 16"}]


def test_parse_value_python_style_list():
    text = "[{'check': 'rules', 'column': None, 'rows': [1, 2], 'detail': 'x'}]"
    assert parse_value(text) == [{"check": "rules", "column": None, "rows": [1, 2], "detail": "x"}]


def test_parse_value_keeps_complete_items_of_a_cut_off_list():
    full = json.dumps(FINDINGS)
    cut = full[: full.index('"rows": [18]') + 5]          # second item cut off mid-way
    assert parse_value(cut) == FINDINGS[:1]


def test_bare_json_tool_call_without_tags_is_recovered():
    text = 'Done.\n{"name": "final_answer", "arguments": {"summary": "s", "findings": %s}}' % json.dumps(FINDINGS)
    calls = parse_text_tool_calls(text)
    assert calls[0]["function"]["name"] == "final_answer"
    assert calls[0]["function"]["arguments"]["findings"] == FINDINGS


def test_xml_call_without_closing_tags_is_recovered():
    text = ("<tool_call>\n<function=final_answer>\n<parameter=summary>\nTwo problems.\n"
            "<parameter=findings>\n" + json.dumps(FINDINGS) + "\n")
    args = parse_text_tool_calls(text)[0]["function"]["arguments"]
    assert args["summary"] == "Two problems." and args["findings"] == FINDINGS


def test_unreadable_findings_are_not_an_empty_answer():
    # Before the fix this returned findings=[]: the agent "answered" with nothing.
    assert answer_from_args({"summary": "s", "findings": "see above"}) is None
    assert answer_from_args({"summary": "s", "findings": json.dumps(FINDINGS)})["findings"] == FINDINGS
    assert answer_from_args({"summary": "clean", "findings": []})["findings"] == []


def test_agent_asks_again_when_findings_are_unreadable(tmp_path):
    from dqi.agent import run_agent
    csv = tmp_path / "d.csv"
    csv.write_text("student_id,gpa\nS1,3.1\nS2,\n")
    replies = iter([
        {"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": "check_missing_values", "arguments": {}}}]},
        {"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": "final_answer", "arguments": {"summary": "s", "findings": "[{broken"}}}]},
        {"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": "final_answer", "arguments": {"summary": "s", "findings": [
                {"check": "missing_values", "column": "gpa", "rows": [1], "detail": "empty"}]}}}]},
    ])

    class Fake:
        def chat(self, messages, tools=None, json_mode=False, schema=None):
            return next(replies)

    result = run_agent("Any missing values?", str(csv), Fake(), log=lambda *_: None)
    assert result.stopped_reason == "answered"
    assert result.llm_calls == 3
    assert result.answer["findings"][0]["rows"] == [1]


def test_planner_steps_sent_as_text_and_numeric_evidence_ids(tmp_path):
    csv = tmp_path / "d.csv"
    csv.write_text("student_id,gpa\nS1,3.1\nS2,9.5\n")
    evidence = [{"id": "E1", "check": "rules", "column": "gpa", "rows": [1]}]
    message = {"content": "", "tool_calls": [{"function": {"name": "propose_fixes", "arguments": {
        "steps": json.dumps([{"op": "set_missing", "column": "gpa", "rows": [1], "evidence": 1}])}}}]}
    steps = _steps_from_message(message)
    accepted, rejected = validate_plan(steps, evidence, str(csv))
    assert len(accepted) == 1 and not rejected


def test_evidence_id_with_description_is_read():
    from dqi.fixes import _evidence_id
    assert _evidence_id("E1: 'Information Systems ' should be 'Information Systems'") == "E1"
    assert _evidence_id("e12") == "E12" and _evidence_id(4) == "E4"
    assert _evidence_id("see E3") == "SEE E3"     # no guessing beyond a leading id


# ---- run 1 replayed: final answer rejected by the API with unreadable findings
ALL_CHECKS = ["check_missing_values", "check_unusual_values", "check_duplicates",
              "check_categories", "check_rules"]


def parallel(names):
    msg = {"role": "assistant", "content": "", "tool_calls": [
        {"id": f"id_{i}", "type": "function", "function": {"name": n, "arguments": "{}"}}
        for i, n in enumerate(names)]}
    return FakeResponse(200, {"choices": [{"message": msg}],
                              "usage": {"prompt_tokens": 100, "completion_tokens": 10}})


def test_run1_failure_now_recovers_with_strict_json(monkeypatch):
    broken = ("All checks are complete.\n<tool_call>\n<function=final_answer>\n"
              "<parameter=summary>\nNot clean.\n</parameter>\n<parameter=findings>\n"
              "[{\"check\": \"missing_values\", \"column\": \"gpa\", \"detail': : null, rows: [25]\n"
              "</parameter>\n</function>\n</tool_call>")
    strict_answer = {"summary": "Not clean.", "could_not_answer": None, "findings": [
        {"check": "missing_values", "column": "gpa", "rows": [25], "detail": "empty"}]}
    api = FakeAPI([
        reply("get_dataset_overview"),
        parallel(ALL_CHECKS),
        FakeResponse(400, {"error": {"code": "tool_use_failed", "failed_generation": broken}}),
        FakeResponse(200, {"choices": [{"message": {"role": "assistant",
                                                    "content": json.dumps(strict_answer)}}]}),
    ])
    monkeypatch.setattr(llm.requests, "post", api)
    c = client(think=False)
    result = run_agent("Is this dataset clean?", V2, c, log=lambda *_: None)

    assert result.stopped_reason == "answered" and result.strict_retry
    fmt = api.payloads[-1]["response_format"]
    assert fmt["type"] == "json_schema" and fmt["json_schema"]["strict"] is True
    assert "tools" not in api.payloads[-1]
    assert c.failed_generations == [broken]
    # the model only wrote 1 problem; the guard adds the rest of what the tools reported
    assert len(result.model_findings) == 1 and result.guard_added == 19
    report = verify(V2, result.answer, result.tool_calls, file_fingerprint(V2), full_scan=True)
    assert report["passed"]


def test_guard_off_keeps_the_models_answer(monkeypatch):
    api = FakeAPI([reply("get_dataset_overview"), parallel(ALL_CHECKS),
                   reply("final_answer", {"summary": "Clean.", "findings": []})])
    monkeypatch.setattr(llm.requests, "post", api)
    result = run_agent("Is this dataset clean?", V2, client(), log=lambda *_: None, guard=False)
    assert result.answer["findings"] == [] and result.guard_added == 0
    report = verify(V2, result.answer, result.tool_calls, file_fingerprint(V2), full_scan=True)
    assert not report["passed"]                       # the verifier still catches it


def test_guard_never_adds_what_the_tools_did_not_report(monkeypatch):
    # a targeted question: only missing values were checked, so only those can be added
    api = FakeAPI([reply("check_missing_values"),
                   reply("final_answer", {"summary": "s", "findings": []})])
    monkeypatch.setattr(llm.requests, "post", api)
    result = run_agent("Any empty cells?", V2, client(), log=lambda *_: None)
    assert {f["check"] for f in result.answer["findings"]} == {"missing_values"}
    assert result.guard_added == 2


def test_gpt_oss_uses_include_reasoning_not_reasoning_format(monkeypatch):
    api = FakeAPI([reply(content="hi")])
    monkeypatch.setattr(llm.requests, "post", api)
    client(model="openai/gpt-oss-20b").chat([{"role": "user", "content": "q"}])
    p = api.payloads[0]
    assert "reasoning_format" not in p and p["include_reasoning"] is False


def test_invalid_json_in_json_mode_is_handed_back_not_fatal(monkeypatch):
    api = FakeAPI([FakeResponse(400, {"error": {"code": "json_validate_failed",
                                                "failed_generation": '{"summary": "x", "find'}})])
    monkeypatch.setattr(llm.requests, "post", api)
    msg = client().chat([{"role": "user", "content": "q"}], json_mode=True, schema={"type": "object"})
    assert msg["content"].startswith('{"summary"')


def test_output_parse_failed_text_only_is_nudged_not_fatal(monkeypatch):
    # gpt-oss-20b on Groq: 400 output_parse_failed, failed_generation "Now compile findings."
    api = FakeAPI([
        reply("get_dataset_overview"), parallel(ALL_CHECKS),
        FakeResponse(400, {"error": {"code": "output_parse_failed",
                                     "failed_generation": "Now compile findings."}}),
        reply("final_answer", {"summary": "Not clean.", "findings": []}),
    ])
    monkeypatch.setattr(llm.requests, "post", api)
    c = client(model="openai/gpt-oss-20b")
    result = run_agent("Is this dataset clean?", V2, c, log=lambda *_: None)
    assert result.stopped_reason == "answered"
    assert c.usage["malformed_calls"] == 1 and c.failed_generations == ["Now compile findings."]


def test_choose_steps_without_keyboard_approves_nothing_more():
    from dqi.fixes import choose_steps

    def closed(prompt=""):
        raise EOFError
    assert choose_steps([{"op": "flag_for_review", "rows": [1]}], "ask", ask=closed) == []


def test_wait_mode_sleeps_through_the_daily_limit(monkeypatch):
    daily = FakeResponse(429, {"error": {"message": "Rate limit reached ... requests per day (RPD)"}},
                         {"retry-after": "40"})
    api = FakeAPI([daily, daily, reply(content="ok")])
    monkeypatch.setattr(llm.requests, "post", api)
    slept = []
    monkeypatch.setattr(llm.time, "sleep", slept.append)
    c = client()
    c.wait_daily = True
    assert c.chat([{"role": "user", "content": "q"}])["content"] == "ok"
    assert slept == [42, 42] and c.usage["waited_seconds"] == 84


# ---- coverage check: gpt-oss-20b answered a whole-dataset question without running check_rules
def test_coverage_check_asks_once_for_missing_checks(monkeypatch):
    first = ["check_missing_values", "check_unusual_values", "check_duplicates", "check_categories"]
    api = FakeAPI([
        parallel(first),
        reply("final_answer", {"summary": "s", "findings": []}),
        reply("check_rules"),
        reply("final_answer", {"summary": "s", "findings": []}),
    ])
    monkeypatch.setattr(llm.requests, "post", api)
    result = run_agent("Is this dataset clean?", V2, client(), log=lambda *_: None,
                       require_all_checks=True)
    assert result.coverage_nudge == ["check_rules"]
    assert result.stopped_reason == "answered" and result.llm_calls == 4
    assert "check_rules" in {c["name"] for c in result.tool_calls}
    report = verify(V2, result.answer, result.tool_calls, file_fingerprint(V2), full_scan=True)
    assert report["passed"]            # with the guard, the rule violations are now reported


def test_coverage_check_is_off_by_default_and_asks_only_once(monkeypatch):
    api = FakeAPI([parallel(["check_missing_values"]),
                   reply("final_answer", {"summary": "s", "findings": []})])
    monkeypatch.setattr(llm.requests, "post", api)
    assert run_agent("Is this dataset clean?", V2, client(), log=lambda *_: None).coverage_nudge is None

    api = FakeAPI([parallel(["check_missing_values"]),
                   reply("final_answer", {"summary": "s", "findings": []}),
                   reply("final_answer", {"summary": "s", "findings": []})])   # ignores the reminder
    monkeypatch.setattr(llm.requests, "post", api)
    result = run_agent("Is this dataset clean?", V2, client(), log=lambda *_: None,
                       require_all_checks=True)
    assert result.stopped_reason == "answered" and result.llm_calls == 3
