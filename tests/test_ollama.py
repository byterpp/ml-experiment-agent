"""OllamaLLM tests against a tiny fake Ollama HTTP server (no real model needed)."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import ClassVar

import pytest

from expagent import Agent, build_tools
from expagent.llm import OllamaLLM


class FakeOllama(BaseHTTPRequestHandler):
    requests: ClassVar[list[dict]] = []
    responses: ClassVar[list[dict]] = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeOllama.requests.append(body)
        if body["model"] == "missing":
            self.send_response(404)
            self.end_headers()
            self.wfile.write(b'{"error":"model \\"missing\\" not found, try pulling it first"}')
            return
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(FakeOllama.responses.pop(0)).encode())

    def log_message(self, *args):
        pass


@pytest.fixture
def server():
    FakeOllama.requests, FakeOllama.responses = [], []
    httpd = HTTPServer(("127.0.0.1", 0), FakeOllama)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}"
    httpd.shutdown()


def test_full_agent_loop_over_http(store, server):
    FakeOllama.responses = [
        {"message": {"role": "assistant", "content": "",
                     "tool_calls": [{"function": {"name": "compare_runs", "arguments": {"metric": "val_acc"}}}]},
         "prompt_eval_count": 50, "eval_count": 10},
        {"message": {"role": "assistant", "content": "<think>ranking says dropout</think>dropout0.3_lr1e-3 wins."},
         "prompt_eval_count": 80, "eval_count": 8},
    ]
    agent = Agent(OllamaLLM(model="qwen3:8b", host=server), build_tools(store))
    res = agent.run("Which run is best?")

    assert res.answer == "dropout0.3_lr1e-3 wins."  # <think> block stripped
    assert res.tools_used == ["compare_runs"]
    assert (res.input_tokens, res.output_tokens) == (130, 18)

    second = FakeOllama.requests[1]
    assert second["tools"][0]["type"] == "function"
    assert second["options"]["num_ctx"] >= 8192
    roles = [m["role"] for m in second["messages"]]
    assert roles == ["system", "user", "assistant", "tool"]
    tool_msg = second["messages"][-1]
    assert tool_msg["tool_name"] == "compare_runs"
    assert json.loads(tool_msg["content"])["ranking"][0]["run"] == "dropout0.3_lr1e-3"


def test_string_arguments_are_parsed(store, server):
    FakeOllama.responses = [
        {"message": {"content": "", "tool_calls": [{"function": {"name": "get_run_summary",
                                                                 "arguments": '{"run": "baseline_lr1e-3"}'}}]}},
        {"message": {"content": "ok"}},
    ]
    res = Agent(OllamaLLM(host=server), build_tools(store)).run("summary")
    assert not res.steps[0].is_error


def test_tool_errors_are_marked_for_the_model():
    msgs = OllamaLLM.to_ollama_messages("sys", [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "1", "name": "get_run_summary", "input": {}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "1", "content": "bad", "is_error": True}]},
    ])
    assert msgs[-1] == {"role": "tool", "content": "ERROR: bad", "tool_name": "get_run_summary"}


def test_missing_model_gives_pull_hint(server):
    with pytest.raises(RuntimeError, match="ollama pull missing"):
        OllamaLLM(model="missing", host=server).complete("s", [{"role": "user", "content": "q"}], [])


def test_ollama_not_running():
    with pytest.raises(RuntimeError, match="Is it running"):
        OllamaLLM(host="http://127.0.0.1:1", timeout=2).complete("s", [{"role": "user", "content": "q"}], [])
