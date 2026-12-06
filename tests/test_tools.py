import pytest

from expagent.runs import RunNotFoundError
from expagent.tools import build_tools, compare_runs, detect_issues, get_run_summary, list_runs, metric_direction


def test_metric_direction():
    assert metric_direction("val_loss") == "min"
    assert metric_direction("val_acc") == "max"
    assert metric_direction("wer") == "min"


def test_list_runs(store):
    names = [r["name"] for r in list_runs(store)["runs"]]
    assert len(names) == 5 and "baseline_lr1e-3" in names


def test_compare_runs_accuracy_higher_is_better(store):
    ranking = compare_runs(store, "val_acc")["ranking"]
    assert ranking[0]["run"] == "dropout0.3_lr1e-3"
    assert ranking[-1]["run"] == "high_lr1e-1"


def test_compare_runs_loss_lower_is_better(store):
    ranking = compare_runs(store, "val_loss")["ranking"]
    assert ranking[0]["run"] == "dropout0.3_lr1e-3"
    values = [r["best_value"] for r in ranking]
    assert values == sorted(values)


def test_compare_runs_subset(store):
    ranking = compare_runs(store, "val_acc", runs=["baseline_lr1e-3", "small_lr1e-5"])["ranking"]
    assert [r["run"] for r in ranking] == ["baseline_lr1e-3", "small_lr1e-5"]


def test_summary_best_epoch(store):
    s = get_run_summary(store, "no_dropout_lr1e-3")
    assert s["best"]["val_loss"]["epoch"] == 7
    assert s["config"]["dropout"] == 0.0


@pytest.mark.parametrize(
    "run,expected",
    [
        ("high_lr1e-1", "divergence"),
        ("no_dropout_lr1e-3", "overfitting"),
        ("small_lr1e-5", "underfitting"),
    ],
)
def test_detect_issues_finds_known_problem(store, run, expected):
    types = {i["type"] for i in detect_issues(store, run)["issues"]}
    assert expected in types


@pytest.mark.parametrize("run", ["baseline_lr1e-3", "dropout0.3_lr1e-3"])
def test_healthy_runs_have_no_issues(store, run):
    assert detect_issues(store, run)["healthy"]


def test_unknown_run_lists_alternatives(store):
    with pytest.raises(RunNotFoundError, match="baseline_lr1e-3"):
        get_run_summary(store, "does_not_exist")


def test_path_traversal_is_rejected(store):
    with pytest.raises(RunNotFoundError):
        store.get("../runs")


def test_unknown_metric_is_reported_not_crashed(store):
    out = compare_runs(store, "f1", runs=["baseline_lr1e-3"])
    assert out["ranking"] == []
    assert "Available" in out["skipped"][0]["reason"]


def test_plot_metric(store, tmp_path):
    tools = build_tools(store, plot_dir=str(tmp_path / "plots"))
    out = tools["plot_metric"].fn(metric="val_loss")
    assert (tmp_path / "plots" / "val_loss.png").exists()
    assert len(out["runs"]) == 5


def test_tool_specs_are_valid(store):
    for tool in build_tools(store).values():
        spec = tool.spec()
        assert spec["input_schema"]["type"] == "object"
        assert spec["description"]
