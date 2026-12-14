"""Clients for the language model. Both have the same chat() method.

  groq    (default when GROQ_API_KEY is set) - free hosted API, nothing runs on your Mac
  ollama  a local model through the Ollama app (needs enough free memory)

Choose with DQI_PROVIDER=groq|ollama|openai and DQI_MODEL=<model>. "openai" means any
OpenAI-compatible API: set DQI_API_URL and DQI_API_KEY as well.

    python -m dqi.llm        # check the connection, list models, try one tool call
"""

from __future__ import annotations

import json
import os
import re
import time

import requests

PRESETS = {
    "groq": {"url": "https://api.groq.com/openai/v1", "key_env": "GROQ_API_KEY",
             "model": "qwen/qwen3.8-27b"},
    "openai": {"url": os.getenv("DQI_API_URL", ""), "key_env": "DQI_API_KEY", "model": ""},
}
PROVIDER = os.getenv("DQI_PROVIDER") or ("groq" if os.getenv("GROQ_API_KEY") else "ollama")
DEFAULT_MODEL = os.getenv("DQI_MODEL") or (
    "qwen3:4b" if PROVIDER == "ollama" else PRESETS[PROVIDER]["model"])
DEFAULT_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
# Room for the prompt + several tool results (Ollama only).
CONTEXT_TOKENS = int(os.getenv("DQI_CONTEXT", "6144"))
# Qwen3 "thinking" (reasoning) on or off. Turn it off with DQI_THINK=0.
THINK = os.getenv("DQI_THINK", "1").lower() not in ("0", "false", "no")
LONGEST_WAIT = int(os.getenv("DQI_MAX_WAIT", "90"))   # seconds to wait out a per-minute limit


class LLMError(Exception):
    """The model could not be reached or returned something unusable."""


def _new_usage() -> dict:
    return {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0,
            "malformed_calls": 0, "recovered_calls": 0}


def _value(text: str):
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def parse_text_tool_calls(text: str) -> list[dict]:
    """Recover tool calls a model wrote as text instead of in the API's format.

    Handles Qwen's XML style
        <function=final_answer><parameter=summary>...</parameter>...</function>
    and the JSON style
        <tool_call>{"name": "...", "arguments": {...}}</tool_call>
    """
    calls = []
    for m in re.finditer(r"<function=([\w.\-]+)>(.*?)(?:</function>|$)", text, re.DOTALL):
        params = {}
        for p in re.finditer(r"<parameter=([\w.\-]+)>(.*?)(?=</parameter>|<parameter=|</function>|$)",
                             m.group(2), re.DOTALL):
            params[p.group(1)] = _value(p.group(2))
        calls.append({"name": m.group(1), "arguments": params})
    if not calls:
        for m in re.finditer(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", text, re.DOTALL):
            try:
                data = json.loads(m.group(1))
            except json.JSONDecodeError:
                continue
            if isinstance(data, dict) and data.get("name"):
                calls.append({"name": data["name"], "arguments": data.get("arguments") or {}})
    return [{"id": f"recovered_{i}", "function": c} for i, c in enumerate(calls, start=1)]


# ====================================================================== Ollama (local)
class OllamaClient:
    def __init__(self, model: str = "qwen3:4b", url: str = DEFAULT_URL,
                 timeout: int = 300, think: bool | None = None):
        self.model = model
        self.url = url.rstrip("/")
        self.timeout = timeout
        self.think = THINK if think is None else think   # Qwen3 thinking on/off
        self.usage = _new_usage()

    def chat(self, messages: list[dict], tools: list[dict] | None = None,
             json_mode: bool = False) -> dict:
        """Send the conversation; return the assistant message dict."""
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": 0, "num_ctx": CONTEXT_TOKENS},  # temperature 0 = repeatable
        }
        if tools:
            payload["tools"] = tools
        if json_mode:
            payload["format"] = "json"
        if self.model.startswith("qwen3"):
            payload["think"] = self.think

        try:
            response = requests.post(f"{self.url}/api/chat", json=payload,
                                     timeout=self.timeout)
        except requests.ConnectionError as exc:
            raise LLMError(
                f"Cannot reach Ollama at {self.url}. Start the Ollama app "
                "(or run `ollama serve`) and try again."
            ) from exc
        except requests.Timeout as exc:
            raise LLMError(f"The model did not answer within {self.timeout}s.") from exc

        if response.status_code == 404:
            raise LLMError(
                f"Model '{self.model}' is not installed. Run: ollama pull {self.model}"
            )
        if not response.ok:
            raise LLMError(f"Ollama error {response.status_code}: {response.text[:300]}")

        data = response.json()
        message = data.get("message")
        if not isinstance(message, dict):
            raise LLMError("Ollama returned a response without a message.")
        self.usage["calls"] += 1
        self.usage["prompt_tokens"] += data.get("prompt_eval_count", 0)
        self.usage["completion_tokens"] += data.get("eval_count", 0)
        return message


# ====================================================================== hosted APIs
def to_openai_messages(messages: list[dict]) -> list[dict]:
    """Convert the agent's Ollama-style conversation to the OpenAI format.

    OpenAI-style APIs need an id on every tool call and the same id on the tool
    result that answers it; arguments travel as a JSON string.
    """
    out, pending, counter = [], [], 0
    for m in messages:
        role = m.get("role")
        if role == "assistant" and m.get("tool_calls"):
            calls = []
            for tc in m["tool_calls"]:
                counter += 1
                fn = tc.get("function", {})
                args = fn.get("arguments", {})
                calls.append({"id": tc.get("id") or f"call_{counter}", "type": "function",
                              "function": {"name": fn.get("name", ""),
                                           "arguments": args if isinstance(args, str)
                                           else json.dumps(args)}})
            out.append({"role": "assistant", "content": m.get("content") or "",
                        "tool_calls": calls})
            pending = [c["id"] for c in calls]
        elif role == "tool":
            counter += 1
            out.append({"role": "tool", "content": m.get("content") or "",
                        "tool_call_id": pending.pop(0) if pending else f"call_{counter}"})
        else:
            out.append({"role": role, "content": m.get("content") or ""})
    return out


def _wait_seconds(response) -> float | None:
    """How long the API asks us to wait after a 429, in seconds."""
    for header in ("retry-after", "x-ratelimit-reset-tokens", "x-ratelimit-reset-requests"):
        value = response.headers.get(header)
        if not value:
            continue
        try:
            return float(value)
        except ValueError:      # Groq style: "7.66s", "1m30s", "2h5m"
            parts = re.findall(r"([\d.]+)(ms|h|m|s)", value)
            if parts:
                scale = {"h": 3600, "m": 60, "s": 1, "ms": 0.001}
                return sum(float(n) * scale[u] for n, u in parts)
    return None


class OpenAICompatClient:
    """Groq (or any OpenAI-compatible API) with the same chat() as OllamaClient."""

    def __init__(self, model: str, url: str, api_key: str, think: bool | None = None,
                 timeout: int = 120, max_wait: int = LONGEST_WAIT):
        self.model = model
        self.url = url.rstrip("/")
        self.api_key = api_key
        self.think = THINK if think is None else think
        self.timeout = timeout
        self.max_wait = max_wait
        self.usage = _new_usage()

    def _reasoning(self) -> dict:
        name = self.model.lower()
        if "qwen" in name:        # Qwen3 family: reasoning on ("default") or off ("none")
            return {"reasoning_effort": "default" if self.think else "none",
                    "reasoning_format": "hidden"}
        if "gpt-oss" in name:     # cannot switch off; low vs medium effort instead
            return {"reasoning_effort": "medium" if self.think else "low",
                    "reasoning_format": "hidden"}
        return {}

    def chat(self, messages: list[dict], tools: list[dict] | None = None,
             json_mode: bool = False) -> dict:
        payload = {"model": self.model, "messages": to_openai_messages(messages),
                   "temperature": 0, **self._reasoning()}
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        elif tools:
            payload["tools"] = tools
        headers = {"Authorization": f"Bearer {self.api_key}"}

        for attempt in range(8):
            try:
                response = requests.post(f"{self.url}/chat/completions", json=payload,
                                         headers=headers, timeout=self.timeout)
            except requests.ConnectionError as exc:
                raise LLMError(f"Cannot reach {self.url}. Check your internet connection.") from exc
            except requests.Timeout as exc:
                raise LLMError(f"The model did not answer within {self.timeout}s.") from exc

            if response.status_code == 429:
                wait = _wait_seconds(response)
                daily = "per day" in response.text.lower() or "(rpd)" in response.text.lower() \
                    or "(tpd)" in response.text.lower()
                if daily or (wait is not None and wait > self.max_wait):
                    wait = wait or 0
                    raise LLMError(
                        f"Daily rate limit reached for {self.model} (resets in about "
                        f"{wait / 3600:.1f} h). Rerun the same command later; finished work is kept.")
                time.sleep((wait or 10) + 1)          # per-minute limit: wait, then retry
                continue
            if response.status_code >= 500:
                time.sleep(5 * (attempt + 1))
                continue
            if response.status_code in (401, 403):
                raise LLMError("The API key was refused. Check GROQ_API_KEY (or DQI_API_KEY).")
            if response.status_code == 404:
                raise LLMError(f"Model '{self.model}' was not found. Run `python -m dqi.llm` "
                               "to list the models you can use, then set DQI_MODEL.")
            if response.status_code == 400 and "tool_use_failed" in response.text:
                return self._recover(response)
            if not response.ok:
                raise LLMError(f"API error {response.status_code}: {response.text[:300]}")
            return self._parse(response.json())
        raise LLMError("The API kept refusing the request (rate limit or server errors). "
                       "If you used today's requests, rerun tomorrow; finished work is kept.")

    def _recover(self, response) -> dict:
        """The model wrote a tool call the API could not read. Rebuild it from the text if
        possible; otherwise hand the text back so the agent loop can nudge the model."""
        self.usage["calls"] += 1
        self.usage["malformed_calls"] += 1
        try:
            text = response.json()["error"].get("failed_generation") or ""
        except (ValueError, KeyError, TypeError, AttributeError):
            text = ""
        calls = parse_text_tool_calls(text)
        before = re.split(r"<tool_call>|<function=", text)[0].strip()
        if calls:
            self.usage["recovered_calls"] += 1
            return {"role": "assistant", "content": before, "tool_calls": calls}
        return {"role": "assistant", "content": text}

    def _parse(self, data: dict) -> dict:
        try:
            msg = data["choices"][0]["message"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError("The API returned a response without a message.") from exc
        usage = data.get("usage") or {}
        self.usage["calls"] += 1
        self.usage["prompt_tokens"] += usage.get("prompt_tokens", 0)
        self.usage["completion_tokens"] += usage.get("completion_tokens", 0)
        self.usage["cached_tokens"] += (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0

        content = re.sub(r"<think>.*?</think>", "", msg.get("content") or "", flags=re.DOTALL).strip()
        message = {"role": "assistant", "content": content}
        calls = []
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function", {})
            args = fn.get("arguments") or "{}"
            try:
                args = json.loads(args) if isinstance(args, str) else args
            except json.JSONDecodeError:
                pass                                   # the agent turns this into a tool error
            calls.append({"id": tc.get("id"), "function": {"name": fn.get("name"), "arguments": args}})
        if calls:
            message["tool_calls"] = calls
        return message


# ====================================================================== choose a client
def make_client(model: str | None = None, think: bool | None = None,
                provider: str | None = None):
    provider = provider or PROVIDER
    if provider == "ollama":
        return OllamaClient(model or (DEFAULT_MODEL if PROVIDER == "ollama" else "qwen3:4b"),
                            think=think)
    if provider not in PRESETS:
        raise LLMError(f"Unknown provider '{provider}'. Use groq, ollama or openai.")
    preset = PRESETS[provider]
    key = os.getenv(preset["key_env"])
    if not key:
        raise LLMError(f"Set {preset['key_env']} first, e.g. export {preset['key_env']}=...")
    if not preset["url"]:
        raise LLMError("Set DQI_API_URL to the API's base URL (ending in /v1).")
    return OpenAICompatClient(model or (DEFAULT_MODEL if PROVIDER == provider else preset["model"]),
                              preset["url"], key, think=think)


def _check() -> None:
    print(f"provider: {PROVIDER}   model: {DEFAULT_MODEL}   thinking: {THINK}")
    client = make_client()
    if isinstance(client, OpenAICompatClient):
        r = requests.get(f"{client.url}/models", timeout=30,
                         headers={"Authorization": f"Bearer {client.api_key}"})
        if r.ok:
            names = sorted(m["id"] for m in r.json().get("data", []))
            print("models you can use:", ", ".join(names))
            if client.model not in names:
                print(f"!! '{client.model}' is not in that list: pick one and run "
                      f"export DQI_MODEL=<name>")
    tool = {"type": "function", "function": {"name": "say_ok", "description": "Say OK.",
            "parameters": {"type": "object", "properties": {"word": {"type": "string"}},
                           "required": ["word"]}}}
    started = time.perf_counter()
    reply = client.chat([{"role": "user", "content": "Call say_ok with word OK."}], tools=[tool])
    ok = bool(reply.get("tool_calls"))
    print(f"tool call test: {'PASS' if ok else 'FAIL'} ({time.perf_counter() - started:.1f}s)  "
          f"reply: {json.dumps(reply)[:200]}")
    print(f"tokens used: {client.usage}")


if __name__ == "__main__":
    try:
        _check()
    except LLMError as exc:
        print(f"ERROR: {exc}")
