import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("run_evals", Path(__file__).parents[1] / "evals" / "run_evals.py")
run_evals = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run_evals)


def test_score_pass():
    case = {"must_contain": ["dropout0.3"], "must_use_tools": ["compare_runs"]}
    assert run_evals.score(case, "Best: dropout0.3_lr1e-3", ["compare_runs"])["passed"]


def test_score_fails_without_tool():
    case = {"must_contain": ["dropout0.3"], "must_use_tools": ["compare_runs"]}
    assert not run_evals.score(case, "Best: dropout0.3_lr1e-3", [])["passed"]


def test_score_forbidden_text():
    case = {"must_not_contain": ["F1 score of 0."]}
    assert not run_evals.score(case, "It has an F1 score of 0.91", [])["passed"]
