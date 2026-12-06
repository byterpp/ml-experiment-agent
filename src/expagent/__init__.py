"""expagent: an LLM agent that analyses neural network training runs."""

from .agent import Agent, AgentResult
from .llm import AnthropicLLM, AssistantTurn, ScriptedLLM, ToolCall
from .runs import RunStore
from .tools import build_tools

__all__ = ["Agent", "AgentResult", "AnthropicLLM", "AssistantTurn", "RunStore", "ScriptedLLM", "ToolCall", "build_tools"]
__version__ = "0.1.0"
