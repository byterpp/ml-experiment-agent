"""LLM backends behind a tiny provider-agnostic interface.

The agent loop only depends on `LLM.complete()`, so it can be tested offline with
`ScriptedLLM` and run for real with `AnthropicLLM`.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Protocol


@dataclass
class ToolCall:
    id: str
    name: str
    input: dict


@dataclass
class AssistantTurn:
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0


class LLM(Protocol):
    def complete(self, system: str, messages: list[dict], tools: list[dict]) -> AssistantTurn: ...


class AnthropicLLM:
    """Claude via the official `anthropic` SDK (messages API with tool use)."""

    def __init__(self, model: str | None = None, max_tokens: int = 2048):
        try:
            import anthropic
        except ImportError as e:  # pragma: no cover
            raise RuntimeError("pip install anthropic") from e
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise RuntimeError("Set ANTHROPIC_API_KEY (see .env.example)")
        self.client = anthropic.Anthropic()
        self.model = model or os.environ.get("EXPAGENT_MODEL", "claude-sonnet-5-5")
        self.max_tokens = max_tokens

    def complete(self, system: str, messages: list[dict], tools: list[dict]) -> AssistantTurn:
        resp = self.client.messages.create(
            model=self.model, max_tokens=self.max_tokens, system=system, messages=messages, tools=tools
        )
        turn = AssistantTurn(input_tokens=resp.usage.input_tokens, output_tokens=resp.usage.output_tokens)
        for block in resp.content:
            if block.type == "text":
                turn.text += block.text
            elif block.type == "tool_use":
                turn.tool_calls.append(ToolCall(id=block.id, name=block.name, input=dict(block.input)))
        return turn


class OllamaLLM:
    """Local models (e.g. Qwen) via Ollama's /api/chat endpoint. Free, no API key, no extra dependencies.

    The agent keeps its history in Anthropic's message format; this class translates it to Ollama's
    OpenAI-style format on every call (tool_use blocks -> tool_calls, tool_result blocks -> role "tool").
    """

    def __init__(self, model: str | None = None, host: str | None = None, num_ctx: int = 16384,
                 timeout: float = 300):
        self.model = model or os.environ.get("EXPAGENT_MODEL", "qwen3:8b")
        self.host = (host or os.environ.get("OLLAMA_HOST", "http://localhost:11434")).rstrip("/")
        if not self.host.startswith("http"):
            self.host = "http://" + self.host
        self.num_ctx = num_ctx  # Ollama's small default context would silently cut off tool results
        self.timeout = timeout
        self._ids = 0

    @staticmethod
    def to_ollama_messages(system: str, messages: list[dict]) -> list[dict]:
        out: list[dict] = [{"role": "system", "content": system}]
        tool_names: dict[str, str] = {}
        for m in messages:
            content = m["content"]
            if isinstance(content, str):
                out.append({"role": m["role"], "content": content})
            elif m["role"] == "assistant":
                text = "".join(b["text"] for b in content if b["type"] == "text")
                calls = []
                for b in content:
                    if b["type"] == "tool_use":
                        tool_names[b["id"]] = b["name"]
                        calls.append({"function": {"name": b["name"], "arguments": b["input"]}})
                msg: dict = {"role": "assistant", "content": text}
                if calls:
                    msg["tool_calls"] = calls
                out.append(msg)
            else:  # user turn carrying tool results
                for b in content:
                    if b["type"] == "tool_result":
                        body = ("ERROR: " if b.get("is_error") else "") + b["content"]
                        out.append({"role": "tool", "content": body, "tool_name": tool_names.get(b["tool_use_id"], "")})
                    elif b["type"] == "text":
                        out.append({"role": "user", "content": b["text"]})
        return out

    @staticmethod
    def to_ollama_tools(tools: list[dict]) -> list[dict]:
        return [{"type": "function", "function": {"name": t["name"], "description": t["description"],
                                                  "parameters": t["input_schema"]}} for t in tools]

    def _post(self, payload: dict) -> dict:
        import json
        import urllib.error
        import urllib.request

        req = urllib.request.Request(f"{self.host}/api/chat", data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read())
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")
            if e.code == 404 and "not found" in detail:
                raise RuntimeError(f"Model '{self.model}' is not downloaded. Run: ollama pull {self.model}") from e
            raise RuntimeError(f"Ollama error {e.code}: {detail}") from e
        except urllib.error.URLError as e:
            raise RuntimeError(f"Can't reach Ollama at {self.host}. Is it running? ({e.reason})") from e

    def complete(self, system: str, messages: list[dict], tools: list[dict]) -> AssistantTurn:
        data = self._post({
            "model": self.model,
            "messages": self.to_ollama_messages(system, messages),
            "tools": self.to_ollama_tools(tools),
            "stream": False,
            "options": {"temperature": 0, "num_ctx": self.num_ctx},
        })
        msg = data.get("message", {})
        # Reasoning models (e.g. Qwen3) may wrap their thinking in <think> tags; keep only the answer.
        text = re.sub(r"<think>.*?</think>", "", msg.get("content") or "", flags=re.DOTALL).strip()
        turn = AssistantTurn(text=text, input_tokens=data.get("prompt_eval_count", 0),
                             output_tokens=data.get("eval_count", 0))
        for call in msg.get("tool_calls") or []:
            fn = call.get("function", {})
            args = fn.get("arguments") or {}
            if isinstance(args, str):  # some models return arguments as a JSON string
                import json

                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {}
            self._ids += 1
            turn.tool_calls.append(ToolCall(id=call.get("id") or f"call_{self._ids}", name=fn.get("name", ""),
                                            input=args))
        return turn


def make_llm(provider: str = "ollama", model: str | None = None) -> LLM:
    if provider == "ollama":
        return OllamaLLM(model=model)
    if provider == "anthropic":
        return AnthropicLLM(model=model)
    raise ValueError(f"Unknown provider '{provider}' (use 'ollama' or 'anthropic')")


class ScriptedLLM:
    """Deterministic fake LLM for tests: replays a fixed list of turns and records what it saw."""

    def __init__(self, turns: list[AssistantTurn]):
        self.turns = list(turns)
        self.calls: list[list[dict]] = []

    def complete(self, system: str, messages: list[dict], tools: list[dict]) -> AssistantTurn:
        self.calls.append([dict(m) for m in messages])
        if not self.turns:
            raise RuntimeError("ScriptedLLM ran out of turns")
        return self.turns.pop(0)
