# ml-experiment-agent

[![tests](https://github.com/byterpp/ml-experiment-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/byterpp/ml-experiment-agent/actions/workflows/ci.yml)

An LLM agent that answers questions about neural network training runs:
*"Which run is best?"*, *"Why did this one diverge?"*, *"When should I have stopped training?"*.

I trained many models for my engineering thesis (audio denoising) and kept digging through CSV logs
by hand to compare runs and spot problems. This project automates that with a tool-calling agent:
the LLM decides which analysis to run, the tools do the actual number-crunching, and the model
explains the result. **The model never computes or invents numbers itself.** Every value comes from a tool.

![val_loss across runs](docs/val_loss.png)

## How it works

```
question ──► LLM ──► tool call(s) ──► Python tools (pandas) ──► results ──► LLM ──► answer
              ▲                                                     │
              └─────────────────── loop (max N steps) ──────────────┘
```

The agent loop (`src/expagent/agent.py`) is written from scratch, with no agent framework, so every
step is visible and testable:

1. Send the question, a system prompt and the tool schemas to the model.
2. If the model requests tools, execute them (several in parallel if requested), and send results back.
3. Repeat until the model answers in plain text or the step limit is hit.

| Tool | What it does |
|---|---|
| `list_runs` | Runs, hyperparameters, logged metrics |
| `get_run_summary` | Final and best values (with epoch) of every metric |
| `compare_runs` | Ranks runs by a metric; knows that loss is lower-is-better and accuracy higher-is-better |
| `detect_issues` | Heuristic diagnostics: **divergence** (NaN / exploding loss), **overfitting** (val loss rising while train loss falls), **underfitting** (train loss barely moves), plateau |
| `plot_metric` | Saves a PNG comparing runs (log scale for losses) |

## Design decisions

- **Tools compute, the LLM explains.** LLMs are unreliable at arithmetic over tables, so all ranking and
  diagnostics are deterministic Python. This also makes the tools unit-testable without any model.
- **Errors go back to the model, not up the stack.** A wrong run name returns an `is_error` result that lists
  valid names, so the model can correct itself (covered by `test_tool_error_is_returned_so_model_can_recover`).
- **Guardrails:** step limit against infinite tool loops, truncation of large tool outputs (context budget),
  path-traversal check on run names (the model controls tool arguments, so they are untrusted input).
- **Provider-agnostic core.** The loop depends only on a small `LLM` protocol with three implementations:
  `OllamaLLM` (local models, plain HTTP, no extra dependencies), `AnthropicLLM` (Claude API) and `ScriptedLLM`,
  which replays fixed responses so the loop is tested offline and deterministically. History is kept in one
  format and translated per backend (e.g. `tool_use`/`tool_result` blocks to Ollama's `tool_calls` / `role: "tool"`).
- **Small-model friendly.** Ollama's default context window is small enough to silently cut off tool results,
  so the context is raised explicitly; `<think>` blocks from reasoning models are stripped; tool arguments
  sent as a JSON string instead of an object are parsed.

## Quick start

Runs **fully locally and for free** with a small open model (Qwen3 via [Ollama](https://ollama.com)).
Claude via the Anthropic API is an optional second backend.

```bash
git clone https://github.com/byterpp/ml-experiment-agent
cd ml-experiment-agent
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

ollama pull qwen3:8b                                # ~5 GB; use qwen3:4b on weaker machines

expagent ask "Which run has the best validation accuracy?"
expagent ask "What went wrong with high_lr1e-1 and how do I fix it?"
expagent --model qwen3:4b chat

# optional: Claude (put ANTHROPIC_API_KEY in .env, see .env.example)
expagent --provider anthropic ask "Is no_dropout_lr1e-3 overfitting?"
```

### Using your own runs

One folder per run, containing `metrics.csv` (must have an `epoch` column, any other columns are metrics)
and an optional `config.json` with hyperparameters:

```
my_runs/
  run_a/  config.json  metrics.csv
  run_b/  config.json  metrics.csv
```

```bash
expagent --runs my_runs ask "Compare all runs by val_loss"
```

## Testing and evaluation

**Unit tests** (no model or API key needed): tools on synthetic runs with known behaviour; the agent loop
with a scripted model (tool-result wiring, parallel calls, error recovery, unknown tools, bad arguments,
step limit, truncation); and the Ollama backend against a fake Ollama HTTP server.

```bash
pytest -q
```

**Evals** (`evals/`): 12 questions run against a real model on the sample runs. Each answer is scored
on required facts, forbidden content (e.g. inventing an F1 score that was never logged) and whether the
right tools were called. The script reports pass rate, average tool calls, latency and token usage.

```bash
python evals/run_evals.py                         # qwen3:8b via Ollama
python evals/run_evals.py --model qwen3:4b        # how much does model size matter?
python evals/run_evals.py --provider anthropic    # Claude, for comparison
```

Results are saved per model in `evals/results_<model>.json`, so models can be compared side by side.

The sample runs in `scripts/make_sample_runs.py` are synthetic, with deliberately planted problems
(a diverging run, an overfitting run, an underfitting run) so there is a known ground truth to evaluate against.

### Results

| model | passed | avg tool calls | avg time / question | tokens |
|---|---|---|---|---|
| qwen3:8b (local, Ollama) | 9/12 | 1.7 | 16.6 s | 36,192 |

Full answers are in [`evals/results_qwen3_8b.json`](evals/results_qwen3_8b.json). The three failures are worth more than the
nine passes:

- **Hallucinated comparisons (`underfit`).** Asked why `small_lr1e-5` is worse, the model looked up only that one run and
  then compared it to the others with invented numbers ("~0.95 val loss in other runs", "~65% accuracy in top runs").
  The best runs actually reach 0.34–0.43 val loss and 86–89% accuracy. The diagnosis (learning rate too low) was right, but the evidence was made up,
  which is exactly what the system prompt forbids. The eval caught it only indirectly, because `detect_issues` was never
  called. Next step: a check that every number in the answer appears in some tool output.
- **No recovery from a wrong argument (`best_loss`).** It called `compare_runs` with metric `"validation loss"`. The tool
  answered with the list of valid names (`val_loss`), but instead of retrying, the model asked the user what to do.
- **A false negative of the grader (`dropout_effect`).** The answer was correct (dropout 0.1 → 0.3 improved val_loss
  0.432 → 0.336) but didn't spell out the run name the grader looks for. Keyword grading is cheap and transparent,
  but too strict for paraphrased answers.

## Limitations and next steps

- Diagnostics are heuristics with fixed thresholds, so they can misfire on very noisy curves.
- Each question is answered independently (no conversation memory between questions yet).
- Next: read TensorBoard / Weights & Biases logs directly, add a "suggest next experiment" tool,
  and compare eval results across models.

## Project structure

```
src/expagent/
  agent.py    agent loop, system prompt, trace of every tool call
  llm.py      LLM protocol; Ollama (local), Anthropic and scripted test backends
  tools.py    tool implementations + JSON schemas
  runs.py     loading runs from disk
  cli.py      `expagent ask` / `expagent chat`
evals/        eval questions + scoring script
tests/        pytest suite (runs in GitHub Actions)
scripts/      synthetic run generator
```
