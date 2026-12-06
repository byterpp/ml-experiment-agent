"""The agent loop: ask the model, run the tools it requests, feed results back, repeat."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

from .llm import LLM, AssistantTurn
from .tools import Tool

SYSTEM_PROMPT = """You are an ML experiment analyst. You help an engineer understand their neural network \
training runs using the tools provided.

Rules:
- Never invent numbers. Every value you report must come from a tool result.
- If you don't know run or metric names, call list_runs first.
- When asked which run is best, use compare_runs and say which metric you ranked by.
- When asked what went wrong or how to improve a run, call detect_issues and base advice on its findings.
- Be concise: lead with the answer, then the key numbers, then (if useful) one concrete next step."""


@dataclass
class Step:
    tool: str
    input: dict
    output: str
    is_error: bool
    seconds: float


@dataclass
class AgentResult:
    answer: str
    steps: list[Step] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    stopped_early: bool = False

    @property
    def tools_used(self) -> list[str]:
        return [s.tool for s in self.steps]


class Agent:
    def __init__(self, llm: LLM, tools: dict[str, Tool], max_steps: int = 8, system: str = SYSTEM_PROMPT,
                 max_tool_output_chars: int = 8000):
        self.llm = llm
        self.tools = tools
        self.max_steps = max_steps
        self.system = system
        self.max_tool_output_chars = max_tool_output_chars

    def _run_tool(self, name: str, args: dict) -> tuple[str, bool]:
        tool = self.tools.get(name)
        if tool is None:
            return f"Unknown tool '{name}'. Available: {', '.join(self.tools)}", True
        try:
            out = json.dumps(tool.fn(**args), default=str)
        except TypeError as e:  # wrong/missing arguments from the model
            return f"Invalid arguments for {name}: {e}", True
        except Exception as e:  # noqa: BLE001 - tool-level failure: report it so the model can recover
            return f"{type(e).__name__}: {e}", True
        if len(out) > self.max_tool_output_chars:
            out = out[: self.max_tool_output_chars] + "... [truncated]"
        return out, False

    @staticmethod
    def _assistant_message(turn: AssistantTurn) -> dict:
        content: list[dict] = []
        if turn.text:
            content.append({"type": "text", "text": turn.text})
        for c in turn.tool_calls:
            content.append({"type": "tool_use", "id": c.id, "name": c.name, "input": c.input})
        return {"role": "assistant", "content": content}

    def run(self, question: str, verbose: bool = False) -> AgentResult:
        messages: list[dict] = [{"role": "user", "content": question}]
        specs = [t.spec() for t in self.tools.values()]
        result = AgentResult(answer="")

        for _ in range(self.max_steps):
            turn = self.llm.complete(self.system, messages, specs)
            result.input_tokens += turn.input_tokens
            result.output_tokens += turn.output_tokens
            messages.append(self._assistant_message(turn))

            if not turn.tool_calls:
                result.answer = turn.text.strip()
                return result

            tool_results = []
            for call in turn.tool_calls:
                t0 = time.perf_counter()
                output, is_error = self._run_tool(call.name, call.input)
                step = Step(call.name, call.input, output, is_error, time.perf_counter() - t0)
                result.steps.append(step)
                if verbose:
                    flag = " [ERROR]" if is_error else ""
                    print(f"  -> {call.name}({json.dumps(call.input)}){flag}")
                tool_results.append(
                    {"type": "tool_result", "tool_use_id": call.id, "content": output, "is_error": is_error}
                )
            messages.append({"role": "user", "content": tool_results})

        result.stopped_early = True
        result.answer = "I couldn't finish within the step limit. Partial findings are in the tool trace."
        return result
