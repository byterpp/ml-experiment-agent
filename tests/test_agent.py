"""Agent-loop tests with a scripted fake LLM: no API key or network needed."""

import json

from expagent import Agent, AssistantTurn, ScriptedLLM, ToolCall, build_tools


def _agent(store, turns, **kw):
    llm = ScriptedLLM(turns)
    return Agent(llm, build_tools(store), **kw), llm


def test_answers_directly_without_tools(store):
    agent, _ = _agent(store, [AssistantTurn(text="Hello!")])
    res = agent.run("hi")
    assert res.answer == "Hello!" and res.steps == []


def test_tool_result_is_fed_back_to_model(store):
    agent, llm = _agent(store, [
        AssistantTurn(tool_calls=[ToolCall("t1", "compare_runs", {"metric": "val_acc"})]),
        AssistantTurn(text="dropout0.3_lr1e-3 is best."),
    ])
    res = agent.run("Which run is best?")
    assert res.tools_used == ["compare_runs"]
    assert res.answer.startswith("dropout0.3")

    # Second model call must contain the tool_result with real data, linked to the right id.
    last_msg = llm.calls[1][-1]
    block = last_msg["content"][0]
    assert block["type"] == "tool_result" and block["tool_use_id"] == "t1" and not block["is_error"]
    assert json.loads(block["content"])["ranking"][0]["run"] == "dropout0.3_lr1e-3"


def test_parallel_tool_calls(store):
    agent, llm = _agent(store, [
        AssistantTurn(tool_calls=[
            ToolCall("a", "detect_issues", {"run": "high_lr1e-1"}),
            ToolCall("b", "detect_issues", {"run": "small_lr1e-5"}),
        ]),
        AssistantTurn(text="done"),
    ])
    res = agent.run("What's wrong with these two?")
    assert res.tools_used == ["detect_issues", "detect_issues"]
    assert [b["tool_use_id"] for b in llm.calls[1][-1]["content"]] == ["a", "b"]


def test_tool_error_is_returned_so_model_can_recover(store):
    agent, _ = _agent(store, [
        AssistantTurn(tool_calls=[ToolCall("t1", "get_run_summary", {"run": "baseline"})]),
        AssistantTurn(tool_calls=[ToolCall("t2", "get_run_summary", {"run": "baseline_lr1e-3"})]),
        AssistantTurn(text="ok"),
    ])
    res = agent.run("Summarise baseline")
    assert res.steps[0].is_error and "baseline_lr1e-3" in res.steps[0].output  # error lists valid names
    assert not res.steps[1].is_error
    assert res.answer == "ok"


def test_unknown_tool_and_bad_arguments(store):
    agent, _ = _agent(store, [
        AssistantTurn(tool_calls=[ToolCall("x", "delete_everything", {})]),
        AssistantTurn(tool_calls=[ToolCall("y", "compare_runs", {"wrong_arg": 1})]),
        AssistantTurn(text="sorry"),
    ])
    res = agent.run("?")
    assert all(s.is_error for s in res.steps)
    assert "Unknown tool" in res.steps[0].output
    assert "Invalid arguments" in res.steps[1].output


def test_step_limit_stops_infinite_loops(store):
    looping = [AssistantTurn(tool_calls=[ToolCall(str(i), "list_runs", {})]) for i in range(10)]
    agent, _ = _agent(store, looping, max_steps=3)
    res = agent.run("loop")
    assert res.stopped_early and len(res.steps) == 3


def test_long_tool_output_is_truncated(store):
    agent, llm = _agent(store, [
        AssistantTurn(tool_calls=[ToolCall("t", "list_runs", {})]),
        AssistantTurn(text="ok"),
    ], max_tool_output_chars=100)
    agent.run("list")
    assert llm.calls[1][-1]["content"][0]["content"].endswith("[truncated]")
