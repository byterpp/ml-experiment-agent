"""Command-line interface.

    expagent ask "Which run has the best val_acc?"                       # local Qwen via Ollama
    expagent --provider anthropic ask "Which run has the best val_acc?"  # Claude API
    expagent chat --runs examples/runs
"""

from __future__ import annotations

import argparse
import sys

from .agent import Agent
from .llm import make_llm
from .runs import RunStore
from .tools import build_tools


def _load_dotenv() -> None:
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass


def make_agent(runs_dir: str, provider: str, model: str | None, plot_dir: str) -> Agent:
    return Agent(make_llm(provider, model), build_tools(RunStore(runs_dir), plot_dir=plot_dir))


def _print_result(res) -> None:
    print(f"\n{res.answer}\n")
    print(f"[{len(res.steps)} tool calls | {res.input_tokens} in / {res.output_tokens} out tokens]")


def main(argv: list[str] | None = None) -> int:
    _load_dotenv()
    p = argparse.ArgumentParser(prog="expagent", description="Ask questions about your ML training runs.")
    p.add_argument("--runs", default="examples/runs", help="Directory with run folders")
    p.add_argument("--provider", choices=["ollama", "anthropic"], default="ollama",
                   help="ollama = free local model (default), anthropic = Claude API")
    p.add_argument("--model", default=None,
                   help="Model name (default: $EXPAGENT_MODEL, else qwen3:8b for ollama / claude-sonnet-5-5)")
    p.add_argument("--plots", default="plots", help="Where plot_metric saves PNGs")
    sub = p.add_subparsers(dest="cmd", required=True)
    ask = sub.add_parser("ask", help="Ask a single question")
    ask.add_argument("question")
    sub.add_parser("chat", help="Interactive mode (each question is answered independently)")
    args = p.parse_args(argv)

    try:
        agent = make_agent(args.runs, args.provider, args.model, args.plots)
    except (RuntimeError, FileNotFoundError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    if args.cmd == "ask":
        try:
            _print_result(agent.run(args.question, verbose=True))
        except RuntimeError as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
        return 0

    print("Ask about your runs (empty line to quit).")
    while True:
        try:
            q = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q:
            break
        try:
            _print_result(agent.run(q, verbose=True))
        except RuntimeError as e:
            print(f"error: {e}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
