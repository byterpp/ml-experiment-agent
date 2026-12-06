"""Run the agent against evals/questions.jsonl with a real model and score it.

    python evals/run_evals.py                                   # local model via Ollama (free)
    python evals/run_evals.py --model qwen3:4b                  # compare a smaller model
    python evals/run_evals.py --provider anthropic              # Claude, needs ANTHROPIC_API_KEY

Each case is checked for: required substrings in the answer, forbidden substrings
(hallucination guard), and whether the expected tools were actually called.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from make_sample_runs import make_runs

from expagent import Agent, RunStore, build_tools
from expagent.llm import make_llm


def score(case: dict, answer: str, tools_used: list[str]) -> dict:
    low = answer.lower()
    checks = {}
    if case.get("must_contain"):
        checks["contains_all"] = all(s.lower() in low for s in case["must_contain"])
    if case.get("must_contain_any"):
        checks["contains_any"] = any(s.lower() in low for s in case["must_contain_any"])
    if case.get("must_not_contain"):
        checks["no_forbidden"] = not any(s.lower() in low for s in case["must_not_contain"])
    if case.get("must_use_tools"):
        checks["tools"] = all(t in tools_used for t in case["must_use_tools"])
    return {"passed": all(checks.values()), "checks": checks}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--provider", choices=["ollama", "anthropic"], default="ollama")
    p.add_argument("--model", default=None)
    p.add_argument("--out", default=None, help="Default: evals/results_<model>.json")
    args = p.parse_args()

    cases = [json.loads(line) for line in (ROOT / "evals" / "questions.jsonl").read_text().splitlines() if line.strip()]
    llm = make_llm(args.provider, args.model)

    with tempfile.TemporaryDirectory() as tmp:
        make_runs(Path(tmp) / "runs")
        agent = Agent(llm, build_tools(RunStore(Path(tmp) / "runs"), plot_dir=str(Path(tmp) / "plots")))
        results = []
        for case in cases:
            t0 = time.perf_counter()
            res = agent.run(case["question"])
            s = score(case, res.answer, res.tools_used)
            results.append({"id": case["id"], **s, "tools_used": res.tools_used, "answer": res.answer,
                            "seconds": round(time.perf_counter() - t0, 2),
                            "tokens": res.input_tokens + res.output_tokens})
            print(f"{'PASS' if s['passed'] else 'FAIL'}  {case['id']:<16} tools={res.tools_used}")

    passed = sum(r["passed"] for r in results)
    summary = {"provider": args.provider, "model": llm.model, "passed": passed, "total": len(results),
               "avg_tool_calls": round(sum(len(r["tools_used"]) for r in results) / len(results), 2),
               "avg_seconds": round(sum(r["seconds"] for r in results) / len(results), 2),
               "total_tokens": sum(r["tokens"] for r in results), "results": results}
    out = args.out or str(ROOT / "evals" / f"results_{llm.model.replace(':', '_').replace('/', '_')}.json")
    Path(out).write_text(json.dumps(summary, indent=2))
    print(f"\n{passed}/{len(results)} passed | avg {summary['avg_tool_calls']} tool calls | "
          f"{summary['total_tokens']} tokens -> {out}")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
