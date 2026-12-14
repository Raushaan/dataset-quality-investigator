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
