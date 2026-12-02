"""Tests of suite files and the suite runner, on runs small enough for a CPU."""

import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from scene_recon import suite as suite_module
from scene_recon.config import flatten_settings
from scene_recon.registry import ConfigError
from scene_recon.report import write_report
from scene_recon.run_files import RunFiles
from scene_recon.suite import PreflightError, SuiteReportError, load_suite, run_suite

from conftest import CONFIG_DIR, srn_overrides, write_srn_scene, write_srn_splits


def _write_suite(
    tmp_path: Path,
    runs: dict,
    stages: list[str] | None = None,
    seeds: list[int] | None = None,
    parallel_runs: int | None = None,
    report_every_minutes: float | None = None,
) -> Path:
    """Write a suite file whose runs build on the smoke test, shrunk to a few training steps."""
    content = {
        "suite_name": "test_suite",
        "stages": stages or ["train", "evaluate", "profile"],
        "common": {
            "base": str(CONFIG_DIR / "smoke_test.yaml"),
            "experiment": {"output_dir": str(tmp_path / "runs"), "device": "cpu"},
            "data": {split: {"image_size": 16} for split in ("train", "val", "test")},
            "training": {
                "num_steps": 4,
                "batch_size": 2,
                "rays_per_scene": 32,
                "log_every": 2,
                "validate_every": 2,
                "checkpoint_every": 2,
            },
            "validation": {"num_scenes": 1, "num_target_views": 1},
            "evaluation": {"num_scenes": 2, "num_target_views": 2, "num_preview_scenes": 2},
            "profiling": {"num_frames": 1, "num_warmup_frames": 0},
        },
        "runs": runs,
    }
    if seeds is not None:
        content["seeds"] = seeds
    if parallel_runs is not None:
        content["parallel_runs"] = parallel_runs
    if report_every_minutes is not None:
        content["report_every_minutes"] = report_every_minutes
    path = tmp_path / "suite.yaml"
    path.write_text(yaml.safe_dump(content, sort_keys=False))  # keep the runs in the given order
    return path


TWO_RUNS = {
    "narrow": {"model": {"decoder": {"hidden_width": 16}}},
    "wide": {"model": {"decoder": {"hidden_width": 48}}},
}


class _CallRecorder:
    """Replaces a stage function in the suite module, recording calls and optionally running the real one."""

    def __init__(self, monkeypatch, name: str, run_real_function: bool = True) -> None:
        self.calls: list[tuple] = []
        real_function = getattr(suite_module, name)

        def recorder(config, *args, **kwargs):
            self.calls.append((config.experiment.run_name, args, kwargs))
            if run_real_function:
                return real_function(config, *args, **kwargs)
            raise AssertionError(f"{name} should not have been called")

        monkeypatch.setattr(suite_module, name, recorder)


# ---------------------------------------------------------------- loading


def test_runs_combine_common_settings_with_their_own(tmp_path: Path):
    suite = load_suite(_write_suite(tmp_path, TWO_RUNS))

    assert list(suite.runs) == ["narrow", "wide"]
    assert suite.directory == tmp_path / "runs" / "test_suite"
    for run_name, config in suite.runs.items():
        assert config.experiment.run_name == run_name
        assert config.run_dir == suite.directory / run_name
        assert config.training.num_steps == 4  # from common
        assert config.model["encoder"]["num_features"] == 16  # from the smoke test the common section builds on
    assert suite.runs["narrow"].model["decoder"]["hidden_width"] == 16
    assert suite.runs["wide"].model["decoder"]["hidden_width"] == 48


def test_command_line_overrides_apply_to_every_run(tmp_path: Path):
    suite = load_suite(_write_suite(tmp_path, TWO_RUNS), overrides=["training.num_steps=9"])

    assert all(config.training.num_steps == 9 for config in suite.runs.values())


def test_a_run_can_name_its_own_base_files(tmp_path: Path):
    model_file = tmp_path / "my_model.yaml"
    model_file.write_text(yaml.safe_dump({"model": {"decoder": {"hidden_width": 24}}}))

    suite = load_suite(_write_suite(tmp_path, {"from_file": {"base": "my_model.yaml"}}))

    assert suite.runs["from_file"].model["decoder"]["hidden_width"] == 24


def test_every_broken_run_is_reported_at_once(tmp_path: Path):
    runs = {
        "typo": {"training": {"num_stepz": 3}},
        "fine": {},
        "missing_file": {"base": "does_not_exist.yaml"},
    }

    with pytest.raises(ConfigError) as error:
        load_suite(_write_suite(tmp_path, runs))

    assert "typo" in str(error.value) and "num_stepz" in str(error.value)
    assert "missing_file" in str(error.value) and "does_not_exist.yaml" in str(error.value)
    assert "fine:" not in str(error.value)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"stages": ["train", "deploy"]}, "Unknown stage"),
        ({"runs": {"bad/name": {}}}, "Invalid run name"),
        ({"suite_name": "has space"}, "Invalid suite_name"),
        ({"extra_key": 1}, "Unknown key"),
        ({"suite_name": ".."}, "Invalid suite_name"),
        ({"runs": {".": {}}}, "Invalid run name"),
        ({"runs": {"Run": {}, "run": {}}}, "differ only in upper/lower case"),
    ],
)
def test_malformed_suite_files_are_rejected(tmp_path: Path, change: dict, message: str):
    path = _write_suite(tmp_path, TWO_RUNS)
    content = yaml.safe_load(path.read_text())
    content.update(change)
    path.write_text(yaml.safe_dump(content))

    with pytest.raises(ConfigError, match=message):
        load_suite(path)


def test_stages_always_run_in_pipeline_order(tmp_path: Path):
    suite = load_suite(_write_suite(tmp_path, TWO_RUNS, stages=["profile", "train"]))

    assert suite.stages == ["train", "profile"]


@pytest.mark.parametrize(
    "run_change",
    [
        {"evaluation": {"metrics": ["psnr"]}},
        {"validation": {"source_views": [1]}},
        {"profiling": {"num_frames": 2}},
        {"data": {"test": {"num_scenes": 3}}},
        {"renderer": {"ray_chunk_size": 512}},  # rendering speed depends on it (review B(c))
        {"experiment": {"float32_matmul_precision": "highest"}},  # so does it on this
    ],
)
def test_runs_must_be_measured_identically(tmp_path: Path, run_change: dict):
    runs = {"reference": {}, "different": run_change}

    with pytest.raises(ConfigError, match="must be the same for every run") as error:
        load_suite(_write_suite(tmp_path, runs))

    assert "different=" in str(error.value)


def test_report_lists_what_differs_between_runs(tmp_path: Path):
    runs = {**TWO_RUNS, "fewer_samples": {"renderer": {"num_coarse_samples": 16}}}
    suite = load_suite(_write_suite(tmp_path, runs))

    run_suite(suite)

    report = (suite.directory / "summary.md").read_text()
    differences = report.split("## What differs between runs")[1].split("##")[0]
    assert "| `model.decoder.hidden_width` | `16` | `48` | `64` |" in differences
    assert "| `renderer.num_coarse_samples` | `24` | `24` | `16` |" in differences
    assert "trained on identical data" in differences
    assert "training.num_steps" not in differences


def test_shipped_smoke_suite_is_valid():
    suite = load_suite(CONFIG_DIR / "suites" / "smoke_suite.yaml")

    assert list(suite.runs) == ["tiny_narrow", "tiny_wide", "tiny_without_fine_pass"]


# ---------------------------------------------------------------- running


def test_suite_runs_every_stage_of_every_run_and_writes_the_report(tmp_path: Path):
    suite = load_suite(_write_suite(tmp_path, TWO_RUNS))

    failures = run_suite(suite)

    assert failures == {}
    for config in suite.runs.values():
        files = RunFiles(config.run_dir)
        assert files.checkpoint.is_file() and files.evaluation.is_file() and files.profile.is_file()
        assert len(list(files.previews(1).iterdir())) == 2

    with open(suite.directory / "summary.csv", encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    assert [row["run"] for row in rows] == ["narrow", "wide"]
    assert all(row["status"] == "evaluated" and row["psnr_1v"] and row["ssim_2v"] for row in rows)
    # Every row ends in the csv module's "\r\n" exactly once, also on Windows.
    for name in ("summary.csv", "paired_comparison.csv"):
        assert b"\r\r\n" not in (suite.directory / name).read_bytes()

    # The report is UTF-8 on every platform; its tables use characters such as "↑".
    report = (suite.directory / "summary.md").read_bytes().decode("utf-8")
    assert "↑" in report
    assert "## Quality with 1 input view" in report and "## Quality with 2 input views" in report
    # Figures are linked with forward slashes, which every Markdown viewer follows (Windows paths use "\\").
    assert "](plots/metrics_vs_source_views.png)" in report and "](plots\\" not in report
    plots = {path.name for path in (suite.directory / "plots").iterdir()}
    assert plots == {
        "metrics_vs_source_views.png",
        "quality_vs_speed.png",
        "training_curves.png",
        "renders_1_source_views.png",
        "renders_2_source_views.png",
    }


def test_running_a_finished_suite_again_repeats_no_work(tmp_path: Path, monkeypatch):
    suite = load_suite(_write_suite(tmp_path, TWO_RUNS))
    run_suite(suite)

    for stage in ("run_training", "run_evaluation", "run_profiling"):
        _CallRecorder(monkeypatch, stage, run_real_function=False)

    assert run_suite(load_suite(_write_suite(tmp_path, TWO_RUNS))) == {}


def test_more_training_steps_resume_training_and_redo_evaluation(tmp_path: Path, monkeypatch):
    run_suite(load_suite(_write_suite(tmp_path, TWO_RUNS)))
    training = _CallRecorder(monkeypatch, "run_training")
    evaluation = _CallRecorder(monkeypatch, "run_evaluation")
    _CallRecorder(monkeypatch, "run_profiling", run_real_function=False)

    suite = load_suite(_write_suite(tmp_path, TWO_RUNS), overrides=["training.num_steps=6"])
    run_suite(suite)

    assert training.calls == [("narrow", (), {"resume": True}), ("wide", (), {"resume": True})]
    assert [call[0] for call in evaluation.calls] == ["narrow", "wide"]
    for config in suite.runs.values():
        evaluation = json.loads(RunFiles(config.run_dir).evaluation.read_text())
        assert evaluation["checkpoint"]["step"] == 6


def test_changed_evaluation_settings_redo_only_the_evaluation(tmp_path: Path, monkeypatch):
    run_suite(load_suite(_write_suite(tmp_path, TWO_RUNS)))
    _CallRecorder(monkeypatch, "run_training", run_real_function=False)
    evaluation = _CallRecorder(monkeypatch, "run_evaluation")
    _CallRecorder(monkeypatch, "run_profiling", run_real_function=False)

    run_suite(load_suite(_write_suite(tmp_path, TWO_RUNS), overrides=["evaluation.metrics=[psnr]"]))

    assert [call[0] for call in evaluation.calls] == ["narrow", "wide"]


def test_a_failing_run_does_not_stop_the_others(tmp_path: Path, monkeypatch):
    real_training = suite_module.run_training

    def training_that_fails_for_narrow(config, *args, **kwargs):
        if config.experiment.run_name == "narrow":
            raise RuntimeError("CUDA out of memory (simulated)")
        return real_training(config, *args, **kwargs)

    monkeypatch.setattr(suite_module, "run_training", training_that_fails_for_narrow)
    suite = load_suite(_write_suite(tmp_path, TWO_RUNS))

    failures = run_suite(suite)

    assert list(failures) == ["narrow"] and "out of memory" in failures["narrow"]
    assert RunFiles(suite.runs["wide"].run_dir).evaluation.is_file()
    report = (suite.directory / "summary.md").read_text()
    assert "## Failed runs" in report and "| narrow | failed |" in report


def test_preflight_stops_the_suite_before_any_training(tmp_path: Path):
    runs = {
        "fine": {},
        "unknown_encoder": {"model": {"encoder": {"name": "no_such_encoder"}}},
        "too_many_source_views": {"training": {"num_source_views": [1, 9]}},
    }
    suite = load_suite(_write_suite(tmp_path, runs))

    with pytest.raises(PreflightError) as error:
        run_suite(suite)

    assert "2 of 3 run(s) cannot start" in str(error.value)
    assert "no_such_encoder" in str(error.value) and "up to 9 source views" in str(error.value)
    assert not RunFiles(suite.runs["fine"].run_dir).checkpoint.exists()


def test_a_trained_run_whose_model_changed_is_not_resumed(tmp_path: Path):
    run_suite(load_suite(_write_suite(tmp_path, TWO_RUNS)))
    changed = {**TWO_RUNS, "wide": {"model": {"decoder": {"hidden_width": 64}}}}

    with pytest.raises(PreflightError, match="model.decoder.hidden_width: trained with 48, requested 64"):
        run_suite(load_suite(_write_suite(tmp_path, changed), overrides=["training.num_steps=6"]))



# ---------------------------------------------------------------- provenance and recovery


def test_a_finished_run_whose_training_settings_changed_is_not_skipped_silently(tmp_path: Path):
    run_suite(load_suite(_write_suite(tmp_path, TWO_RUNS)))
    changed = {**TWO_RUNS, "wide": {**TWO_RUNS["wide"], "optimization": {"learning_rate": 0.05}}}

    with pytest.raises(PreflightError, match="optimization.learning_rate: trained with 0.001, requested 0.05"):
        run_suite(load_suite(_write_suite(tmp_path, changed)))


def _evaluated_elsewhere(suite, run: str, change) -> None:
    """Change the software record of a run's evaluation.json, as if it was evaluated on another machine."""
    evaluation_file = RunFiles(suite.runs[run].run_dir).evaluation
    evaluation = json.loads(evaluation_file.read_text(encoding="utf-8"))
    change(evaluation)
    evaluation_file.write_text(json.dumps(evaluation), encoding="utf-8")


def _paired_rows(suite) -> dict[str, dict]:
    with open(suite.directory / "paired_comparison.csv", encoding="utf-8") as file:
        return {row["metric"]: row for row in csv.DictReader(file)}


def test_report_keeps_evaluations_from_other_software_and_says_which(tmp_path: Path):
    """Review F46, F54, F66 and F67: a saved evaluation stays current, so the report can be made on another machine."""
    suite = load_suite(_write_suite(tmp_path, TWO_RUNS))
    run_suite(suite)
    # SciPy is not named anywhere in the project: SSIM uses it through scikit-image.
    _evaluated_elsewhere(suite, "wide", lambda evaluation: evaluation["software"]["packages"].update(scipy="0.0.1"))

    write_report(suite.name, suite.directory, suite.grouped_runs(), {}, suite.stages)

    report = (suite.directory / "summary.md").read_text(encoding="utf-8")
    assert "## Quality with" in report and "evaluation:" not in report  # nothing left out
    assert "the runs were evaluated with different software" in report
    assert "| evaluation software that differs | scipy " in report and "scipy 0.0.1 |" in report
    with open(suite.directory / "summary.csv", encoding="utf-8") as file:
        hashes = {row["run"]: row["evaluation_software"] for row in csv.DictReader(file)}
    assert len(hashes["wide"]) == 12 and hashes["wide"] != hashes["narrow"]
    for row in _paired_rows(suite).values():  # every metric of the pair: the report cannot tell which depends on SciPy
        assert row["software"] == "different" and row["verdict"].endswith("scored with different software")


@pytest.mark.parametrize(
    ("damage", "problem"),
    [
        (lambda evaluation: evaluation.pop("software"), "not recorded"),
        (lambda evaluation: evaluation.update(software=None), "not recorded"),
        (lambda evaluation: evaluation["software"]["packages"].update(torch=["2.8"]), "damaged"),
        (lambda evaluation: evaluation["software"].update(device=None), "device model unknown"),
        (lambda evaluation: evaluation["software"].update(packages=None), "package list unreadable"),
    ],
    ids=["missing", "null", "malformed_version", "unnamed_device", "unreadable_packages"],
)
def test_an_evaluation_without_a_readable_software_record_makes_the_comparison_unknown(tmp_path: Path, damage, problem):
    """Review F59, F65, F68, F76 and F77: never taken for the same software; the report says why, and is written."""
    suite = load_suite(_write_suite(tmp_path, TWO_RUNS))
    run_suite(suite)
    _evaluated_elsewhere(suite, "wide", damage)

    write_report(suite.name, suite.directory, suite.grouped_runs(), {}, suite.stages)

    report = (suite.directory / "summary.md").read_text(encoding="utf-8")
    assert "## Quality with" in report and "the software of some evaluations cannot be compared" in report
    assert f"*{problem}*: " in report and f"| {problem} |" in report
    for row in _paired_rows(suite).values():
        assert row["software"] == "unknown" and row["verdict"].endswith("the software of a score is unknown")


def test_report_leaves_out_results_that_no_longer_match(tmp_path: Path):
    run_suite(load_suite(_write_suite(tmp_path, TWO_RUNS)))
    changed = load_suite(_write_suite(tmp_path, TWO_RUNS), overrides=["evaluation.source_view_sets=[[0, 6]]"])

    write_report(changed.name, changed.directory, changed.grouped_runs(), {}, changed.stages)

    report = (changed.directory / "summary.md").read_text()
    assert "## Quality with" not in report
    assert "- **narrow**, evaluation: made with different evaluation" in report
    with open(changed.directory / "summary.csv") as file:
        rows = list(csv.DictReader(file))
    assert all(row["status"] == "trained" for row in rows)
    assert not any(column.startswith("psnr") for column in rows[0])


def test_a_failed_reevaluation_does_not_bring_back_the_old_score(tmp_path: Path, monkeypatch):
    run_suite(load_suite(_write_suite(tmp_path, TWO_RUNS)))

    def failing_evaluation(config, *args, **kwargs):
        raise RuntimeError("evaluation crashed (simulated)")

    monkeypatch.setattr(suite_module, "run_evaluation", failing_evaluation)
    changed = load_suite(_write_suite(tmp_path, TWO_RUNS), overrides=["evaluation.source_view_sets=[[0, 6]]"])

    failures = run_suite(changed)

    assert set(failures) == {"narrow", "wide"}
    report = (changed.directory / "summary.md").read_text()
    assert "## Quality with" not in report and "| narrow | failed |" in report


def test_unknown_metric_stops_the_suite_before_training(tmp_path: Path):
    suite = load_suite(_write_suite(tmp_path, TWO_RUNS), overrides=["evaluation.metrics=[definitely_unknown_metric]"])

    with pytest.raises(PreflightError, match="Unknown metric 'definitely_unknown_metric'"):
        run_suite(suite)

    assert not any(RunFiles(config.run_dir).checkpoint.exists() for config in suite.runs.values())


def test_a_profile_only_suite_needs_no_training_data(tmp_path: Path):
    runs = {"only_profiled": {"data": {"train": {"name": "srn", "split_dir": "/does/not/exist", "near": 0.8, "far": 1.8}}}}
    suite = load_suite(_write_suite(tmp_path, runs, stages=["profile"]))

    assert run_suite(suite) == {}
    assert RunFiles(suite.runs["only_profiled"].run_dir).profile.is_file()


def test_a_damaged_results_file_is_redone_and_does_not_stop_the_suite(tmp_path: Path, monkeypatch):
    suite = load_suite(_write_suite(tmp_path, TWO_RUNS))
    run_suite(suite)
    narrow = RunFiles(suite.runs["narrow"].run_dir)
    narrow.evaluation.write_text('{"checkpoint":')  # as if a crash cut the write short
    narrow.profile.write_text("not json at all")
    _CallRecorder(monkeypatch, "run_training", run_real_function=False)
    evaluation = _CallRecorder(monkeypatch, "run_evaluation")
    profiling = _CallRecorder(monkeypatch, "run_profiling")

    assert run_suite(load_suite(_write_suite(tmp_path, TWO_RUNS))) == {}

    assert [call[0] for call in evaluation.calls] == ["narrow"]
    assert [call[0] for call in profiling.calls] == ["narrow"]
    assert json.loads(narrow.evaluation.read_text())["protocols"]


@pytest.mark.parametrize(
    "damaged",
    ['{"step": 4,', '{"step": 4, "training_seconds": 1.0, "step": 300}', '{"step": "4", "training_seconds": 1.0}'],
    ids=["cut_short", "key_given_twice", "not_a_number"],
)
def test_a_damaged_progress_file_is_replaced_by_the_checkpoint(tmp_path: Path, monkeypatch, damaged: str):
    """Review F94: the step is read from the checkpoint itself, so more training steps resume training."""
    from scene_recon.checkpoints import progress_file

    suite = load_suite(_write_suite(tmp_path, TWO_RUNS))
    run_suite(suite)
    narrow = RunFiles(suite.runs["narrow"].run_dir)
    progress_file(narrow.checkpoint).write_text(damaged)
    training = _CallRecorder(monkeypatch, "run_training")
    _CallRecorder(monkeypatch, "run_profiling", run_real_function=False)

    assert run_suite(load_suite(_write_suite(tmp_path, TWO_RUNS), overrides=["training.num_steps=6"])) == {}

    assert training.calls == [("narrow", (), {"resume": True}), ("wide", (), {"resume": True})]
    assert json.loads(progress_file(narrow.checkpoint).read_text())["step"] == 6  # written again by the training


def test_report_survives_damaged_files(tmp_path: Path):
    suite = load_suite(_write_suite(tmp_path, TWO_RUNS))
    run_suite(suite)
    RunFiles(suite.runs["wide"].run_dir).profile.write_text("{")

    write_report(suite.name, suite.directory, suite.grouped_runs(), {}, suite.stages)

    assert "- **wide**, profile: profile.json is damaged" in (suite.directory / "summary.md").read_text()


def test_output_directory_can_be_overridden_for_a_whole_suite(tmp_path: Path):
    suite = load_suite(_write_suite(tmp_path, TWO_RUNS), overrides=[f"experiment.output_dir={tmp_path / 'elsewhere'}"])

    assert suite.directory == tmp_path / "elsewhere" / "test_suite"
    assert all(config.run_dir.parent == suite.directory for config in suite.runs.values())


def test_runs_cannot_choose_their_own_output_directory(tmp_path: Path):
    runs = {**TWO_RUNS, "elsewhere": {"experiment": {"output_dir": str(tmp_path / "other")}}}

    with pytest.raises(ConfigError, match="different experiment.output_dir"):
        load_suite(_write_suite(tmp_path, runs))



# ---------------------------------------------------------------- several seeds


def test_seeds_repeat_every_run_once_per_seed(tmp_path: Path):
    suite = load_suite(_write_suite(tmp_path, TWO_RUNS, seeds=[3, 7]))

    assert list(suite.runs) == ["narrow/seed_3", "narrow/seed_7", "wide/seed_3", "wide/seed_7"]
    assert suite.groups == {"narrow": ["narrow/seed_3", "narrow/seed_7"], "wide": ["wide/seed_3", "wide/seed_7"]}
    config = suite.runs["wide/seed_7"]
    assert config.experiment.seed == 7
    assert config.run_dir == suite.directory / "wide" / "seed_7"


@pytest.mark.parametrize("seeds", [[], [1, 1], [-1], [0.5], "0"])
def test_invalid_seed_lists_are_rejected(tmp_path: Path, seeds):
    with pytest.raises(ConfigError, match="'seeds' must be"):
        load_suite(_write_suite(tmp_path, TWO_RUNS, seeds=seeds))


@pytest.mark.parametrize("parallel_runs", [0, 1.5, True, "2"])
def test_invalid_numbers_of_parallel_runs_are_rejected(tmp_path: Path, parallel_runs):
    with pytest.raises(ConfigError, match="'parallel_runs' must be"):
        load_suite(_write_suite(tmp_path, TWO_RUNS, parallel_runs=parallel_runs))


@pytest.mark.parametrize("minutes", [0, -5, True, "30"])
def test_invalid_report_intervals_are_rejected(tmp_path: Path, minutes):
    with pytest.raises(ConfigError, match="'report_every_minutes' must be"):
        load_suite(_write_suite(tmp_path, TWO_RUNS, parallel_runs=2, report_every_minutes=minutes))


def test_runs_in_parallel_score_as_one_after_another_and_are_profiled_alone(tmp_path: Path, monkeypatch):
    """Each run trains and is scored in a process of its own; speed is measured once all have finished."""
    reports = []
    real_write_report = suite_module._write_report
    monkeypatch.setattr(suite_module, "_write_report", lambda *args: reports.append(1) or real_write_report(*args))
    scores, suites = {}, {}
    for parallel_runs in (1, 2):
        folder = tmp_path / f"parallel_{parallel_runs}"
        folder.mkdir()
        # In parallel, the report is also rewritten every 0.06 seconds while the runs go on.
        minutes = 0.001 if parallel_runs == 2 else None
        path = _write_suite(folder, TWO_RUNS, parallel_runs=parallel_runs, report_every_minutes=minutes)
        suites[parallel_runs] = suite = load_suite(path)
        reports.clear()
        assert run_suite(suite) == {}
        evaluations = {name: json.loads(RunFiles(config.run_dir).evaluation.read_text()) for name, config in suite.runs.items()}
        scores[parallel_runs] = {
            name: [(protocol["mean"], protocol["per_scene"]) for protocol in evaluation["protocols"]]
            for name, evaluation in evaluations.items()
        }

    assert scores[2] == scores[1]
    # After each run's training and scoring, and after each run's profile: 4 reports, and more on the timer.
    assert len(reports) > 4
    run_files = [RunFiles(config.run_dir) for config in suites[2].runs.values()]
    last_scored = max(files.evaluation.stat().st_mtime_ns for files in run_files)
    assert all(files.profile.stat().st_mtime_ns >= last_scored for files in run_files)
    assert (suites[2].directory / "summary.md").is_file()


def test_report_of_a_multi_seed_suite_shows_spread_and_paired_comparisons(tmp_path: Path):
    suite = load_suite(_write_suite(tmp_path, TWO_RUNS, seeds=[0, 1]))

    assert run_suite(suite) == {}

    report = (suite.directory / "summary.md").read_text()
    assert "Every run was trained 2 times, with seeds 0, 1." in report
    assert "| narrow | 2 of 2 evaluated |" in report
    quality = report.split("## Quality with 1 input view")[1].split("##")[0]
    assert "±" in quality
    comparison = report.split("## Paired comparison with narrow")[1]
    assert "| wide |" in comparison and "[" in comparison
    assert "For each seed, all runs were trained on identical data" in report

    with open(suite.directory / "summary.csv") as file:
        rows = list(csv.DictReader(file))
    assert [(row["run"], row["seed"]) for row in rows] == [("narrow", "0"), ("narrow", "1"), ("wide", "0"), ("wide", "1")]
    with open(suite.directory / "paired_comparison.csv") as file:
        comparisons = list(csv.DictReader(file))
    assert {row["run"] for row in comparisons} == {"wide"}
    assert all(row["reference"] == "narrow" and int(row["num_scenes"]) == 2 for row in comparisons)


def test_single_seed_report_also_compares_runs_scene_by_scene(tmp_path: Path):
    suite = load_suite(_write_suite(tmp_path, TWO_RUNS))
    run_suite(suite)

    report = (suite.directory / "summary.md").read_text()

    assert "## Paired comparison with narrow" in report and "±" not in report


# ---------------------------------------------------------------- follow-up review (#2)


def _write_srn_suite(path: Path, runs: dict) -> Path:
    content = {
        "suite_name": "srn_suite",
        "stages": ["train", "evaluate"],
        "common": {"base": str(CONFIG_DIR / "smoke_test.yaml")},
        "runs": runs,
    }
    path.write_text(yaml.safe_dump(content, sort_keys=False))
    return path


def _run_cli_in_new_process(suite_file: Path, overrides: list[str]) -> subprocess.CompletedProcess:
    command = [sys.executable, "-m", "scene_recon", "run-suite", "--config", str(suite_file), "--set", *overrides]
    return subprocess.run(command, capture_output=True, text=True, timeout=600)


def test_a_finished_run_is_not_reused_after_its_training_data_changed(tmp_path: Path):
    """R1: the review's reproduction, with two separate command-line processes."""
    splits = write_srn_splits(tmp_path / "srn")
    overrides = srn_overrides(splits, tmp_path / "runs")
    first = _run_cli_in_new_process(_write_srn_suite(tmp_path / "suite.yaml", {"run_a": {}}), overrides)
    assert first.returncode == 0, first.stderr

    # Change the training data at the same path, as copying in another dataset would.
    write_srn_scene(splits["train"] / "car_c", num_views=6, image_size=8)
    runs = {"run_a": {}, "run_b": {"model": {"decoder": {"hidden_width": 32}}}}
    second = _run_cli_in_new_process(_write_srn_suite(tmp_path / "suite.yaml", runs), overrides)

    assert second.returncode != 0
    assert "run_a" in second.stderr and "trained on different data" in second.stderr
    assert not (tmp_path / "runs" / "srn_suite" / "run_b" / "checkpoints").exists()


def test_report_warns_when_checkpoints_record_different_training_data(smoke_config, monkeypatch):
    from scene_recon.config import parse_config
    from scene_recon.data.synthetic import SyntheticSpheresDataset
    from scene_recon.training import Trainer

    def config_for(run_name: str):
        return parse_config({**smoke_config.raw, "experiment": {**smoke_config.raw["experiment"], "run_name": run_name}})

    Trainer(config_for("before")).train()
    real_fingerprint = SyntheticSpheresDataset.fingerprint
    monkeypatch.setattr(SyntheticSpheresDataset, "fingerprint", lambda self: {**real_fingerprint(self), "version": 2})
    Trainer(config_for("after")).train()

    groups = {name: {name: config_for(name)} for name in ("before", "after")}
    write_report("mixed", smoke_config.run_dir.parent, groups, {}, ["train", "evaluate", "profile"])

    report = (smoke_config.run_dir.parent / "summary.md").read_text()
    assert "Warning: the runs' checkpoints record different training data" in report
    assert "| training data recorded in the checkpoint |" in report
    assert "trained on identical data" not in report


def test_suites_reject_invalid_group_overrides_before_anything_runs(tmp_path: Path):
    runs = {**TWO_RUNS, "nan_lr": {"optimization": {"group_overrides": {"encoder": {"learning_rate": float("nan")}}}}}

    with pytest.raises(ConfigError, match="(?s)nan_lr.*must be a finite number"):
        load_suite(_write_suite(tmp_path, runs))


# ---------------------------------------------------------------- suite outputs and run names (R9)


@pytest.mark.parametrize(
    "name", ["summary.md", "Summary.MD", "summary.csv", "paired_comparison.csv", "plots", "summary.md.tmp"]
)
def test_run_names_that_collide_with_suite_outputs_are_rejected(tmp_path: Path, name: str):
    with pytest.raises(ConfigError, match="is reserved"):
        load_suite(_write_suite(tmp_path, {name: {}}))


def test_a_run_named_like_the_suite_log_is_rejected_by_the_command_line(tmp_path: Path):
    from scene_recon import cli

    suite_file = _write_suite(tmp_path, {"suite.log": {}})

    with pytest.raises(SystemExit, match="is reserved"):
        cli.main(["run-suite", "--config", str(suite_file)])
    assert not (tmp_path / "runs" / "test_suite" / "suite.log").exists()


def test_a_report_that_keeps_failing_fails_the_suite_after_all_runs(tmp_path: Path, monkeypatch):
    def broken_report(*args, **kwargs):
        raise OSError("disk full (simulated)")

    monkeypatch.setattr(suite_module, "write_report", broken_report)
    suite = load_suite(_write_suite(tmp_path, TWO_RUNS))

    with pytest.raises(SuiteReportError, match="disk full") as error:
        run_suite(suite)

    assert error.value.failures == {}
    assert all(RunFiles(config.run_dir).evaluation.is_file() for config in suite.runs.values())


def test_a_report_that_fails_once_does_not_fail_the_suite(tmp_path: Path, monkeypatch):
    real_write_report, calls = suite_module.write_report, []

    def flaky_report(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise OSError("temporary failure (simulated)")
        return real_write_report(*args, **kwargs)

    monkeypatch.setattr(suite_module, "write_report", flaky_report)
    suite = load_suite(_write_suite(tmp_path, TWO_RUNS))

    assert run_suite(suite) == {}
    assert (suite.directory / "summary.md").is_file()


# ---------------------------------------------------------------- results of unfinished training (#3 N3)


def _fail_training_of(monkeypatch, run_name: str) -> None:
    """Make training of one run fail before it writes a new checkpoint (a simulated crash)."""
    real_training = suite_module.run_training

    def training(config, *args, **kwargs):
        if config.experiment.run_name == run_name:
            raise RuntimeError("training crashed (simulated)")
        return real_training(config, *args, **kwargs)

    monkeypatch.setattr(suite_module, "run_training", training)


def _comparison_rows(suite) -> list[dict]:
    with open(suite.directory / "paired_comparison.csv") as file:
        return list(csv.DictReader(file))


def test_a_failed_training_extension_is_not_compared_as_a_finished_experiment(tmp_path: Path, monkeypatch):
    """The review's scenario: both runs extended from 4 to 6 steps; the reference's extension fails."""
    run_suite(load_suite(_write_suite(tmp_path, TWO_RUNS)))
    _fail_training_of(monkeypatch, "narrow")
    extended = load_suite(_write_suite(tmp_path, TWO_RUNS), overrides=["training.num_steps=6"])

    assert list(run_suite(extended)) == ["narrow"]

    report = (extended.directory / "summary.md").read_text()
    assert "| narrow | failed | 4 of 6 |" in report and "| wide | evaluated | 6 |" in report
    quality = report.split("## Quality with 1 input view")[1].split("##")[0]
    assert " *" in quality.split("| narrow |")[1].split("\n")[0]  # the step-4 score, marked interim
    comparison = report.split("## Paired comparison with narrow")[1].split("## ")[0]
    assert "Not available yet" in comparison
    assert "evaluated at step 4, but 6 training steps were requested and training failed" in comparison
    assert _comparison_rows(extended) == []

    # Once the extension succeeds, the ordinary comparison is back.
    monkeypatch.undo()
    assert run_suite(load_suite(_write_suite(tmp_path, TWO_RUNS), overrides=["training.num_steps=6"])) == {}
    assert {row["run"] for row in _comparison_rows(extended)} == {"wide"}


def test_a_run_trained_past_the_requested_steps_is_not_compared(tmp_path: Path):
    """The review's scenario: one run was trained longer by hand; the suite asks for the shorter length again."""
    longer = {**TWO_RUNS, "wide": {**TWO_RUNS["wide"], "training": {"num_steps": 6}}}
    run_suite(load_suite(_write_suite(tmp_path, longer)))

    suite = load_suite(_write_suite(tmp_path, TWO_RUNS))
    assert run_suite(suite) == {}

    assert _comparison_rows(suite) == []
    report = (suite.directory / "summary.md").read_text()
    assert "- **wide**: evaluated at step 6, past the 4 training steps requested" in report


def test_figures_of_an_earlier_report_are_not_left_behind(tmp_path: Path):
    run_suite(load_suite(_write_suite(tmp_path, TWO_RUNS), overrides=["training.num_steps=6"]))
    assert len(list((tmp_path / "runs" / "test_suite" / "plots").iterdir())) > 1

    (tmp_path / "runs" / "test_suite" / "plots" / "renders_annotated_source_views.png").write_bytes(b"a teammate's")

    suite = load_suite(_write_suite(tmp_path, TWO_RUNS))  # 4 steps: both runs are past it now, so neither is scored
    run_suite(suite)

    # The report's own figures it has no data for are gone; a file it did not make stays.
    plots = {path.name for path in (suite.directory / "plots").iterdir()}
    assert plots == {"training_curves.png", "renders_annotated_source_views.png"}


def test_an_unfinished_candidate_is_listed_as_not_compared(tmp_path: Path, monkeypatch):
    runs = {**TWO_RUNS, "third": {"model": {"decoder": {"hidden_width": 24}}}}
    run_suite(load_suite(_write_suite(tmp_path, runs)))
    _fail_training_of(monkeypatch, "wide")
    extended = load_suite(_write_suite(tmp_path, runs), overrides=["training.num_steps=6"])

    run_suite(extended)

    assert {row["run"] for row in _comparison_rows(extended)} == {"third"}
    report = (extended.directory / "summary.md").read_text()
    assert "Not compared, because they are not at their requested number of training steps" in report
    assert "- **wide**: evaluated at step 4, but 6 training steps were requested and training failed" in report


def test_evaluating_existing_checkpoints_only_still_compares_them(tmp_path: Path):
    run_suite(load_suite(_write_suite(tmp_path, TWO_RUNS)))
    # No training requested: the step-4 checkpoints are what is being compared, whatever num_steps says.
    evaluation_only = load_suite(
        _write_suite(tmp_path, TWO_RUNS, stages=["evaluate"]), overrides=["training.num_steps=6"]
    )

    assert run_suite(evaluation_only) == {}
    assert {row["run"] for row in _comparison_rows(evaluation_only)} == {"wide"}


def test_a_profiling_failure_after_a_finished_evaluation_keeps_the_comparison(tmp_path: Path, monkeypatch):
    real_profiling = suite_module.run_profiling

    def profiling(config, *args, **kwargs):
        if config.experiment.run_name == "wide":
            raise RuntimeError("profiling crashed (simulated)")
        return real_profiling(config, *args, **kwargs)

    monkeypatch.setattr(suite_module, "run_profiling", profiling)
    suite = load_suite(_write_suite(tmp_path, TWO_RUNS))

    assert list(run_suite(suite)) == ["wide"]
    assert {row["run"] for row in _comparison_rows(suite)} == {"wide"}


def test_the_proposal_comparison_loads_as_shipped():
    """Review F1: the complete suite must load as shipped."""
    path = CONFIG_DIR / "suites" / "proposal_comparison.yaml"

    suite = load_suite(path)

    runs = ["convnextv2_mlp", "hiera_mlp", "convnextv2_transformer", "hiera_transformer"]
    assert list(suite.grouped_runs()) == runs  # convnextv2_mlp first: the reference
    assert suite.parallel_runs == len(runs)  # all four train and are scored at the same time
    text = path.read_text(encoding="utf-8")
    seeds = yaml.safe_load(text)["seeds"]
    assert set(suite.runs) == {f"{run}/seed_{seed}" for run in suite.grouped_runs() for seed in seeds}
    # Scored on every view of the first 50 test scenes that is not a source view.
    for config in suite.runs.values():
        assert (config.evaluation.num_scenes, config.evaluation.num_target_views) == (50, None)


def _with_suite_keys(path: Path, **keys) -> Path:
    """Add top-level keys to a suite file written by ``_write_suite``."""
    content = yaml.safe_load(path.read_text())
    content.update(keys)
    path.write_text(yaml.safe_dump(content, sort_keys=False))
    return path


def test_set_may_change_only_the_free_settings(tmp_path: Path):
    path = _with_suite_keys(_write_suite(tmp_path, TWO_RUNS), free_settings=["training.num_steps", "profiling"])

    with pytest.raises(ConfigError, match="training.first_phase_steps \\(0 -> 1\\)"):
        load_suite(path, overrides=["training.first_phase_steps=1"])
    # Settings that change what is trained without naming it, and settings --set would add.
    with pytest.raises(ConfigError, match="renderer.background_color"):
        load_suite(path, overrides=["renderer.background_color=[0.0, 0.0, 0.0]"])
    with pytest.raises(ConfigError, match="optimization.group_overrides"):
        load_suite(path, overrides=["optimization.group_overrides.decoder.learning_rate=1.0e-5"])
    # Replacing a whole section removes the settings it does not repeat.
    with pytest.raises(ConfigError, match="training.batch_size \\(2 -> nothing\\)"):
        load_suite(path, overrides=["training={num_steps: 4}"])
    # A free setting, everything inside a free section, and others at the value the files give, are accepted.
    suite = load_suite(
        path, overrides=["training.num_steps=6", "profiling.num_frames=2", "training.first_phase_steps=0"]
    )
    assert {config.training.num_steps for config in suite.runs.values()} == {6}
    assert {config.profiling.num_frames for config in suite.runs.values()} == {2}


def test_set_is_checked_for_every_run(tmp_path: Path):
    """An override of one run never changes what the files give the next (they share 'common')."""
    path = _with_suite_keys(_write_suite(tmp_path, TWO_RUNS), free_settings=["training.num_steps"])

    with pytest.raises(ConfigError, match="2 run\\(s\\)"):
        load_suite(path, overrides=["training.first_phase_steps=1"])


def test_a_free_setting_must_exist(tmp_path: Path):
    path = _with_suite_keys(_write_suite(tmp_path, TWO_RUNS), free_settings=["training.num_stepz"])

    with pytest.raises(ConfigError, match="training.num_stepz, which is not a setting"):
        load_suite(path)


@pytest.mark.parametrize(
    ("keys", "message"),
    [
        ({"free_settings": "training.num_steps"}, "free_settings"),
        ({"free_settings": [3]}, "free_settings"),
        ({"free_settings": None}, "free_settings"),  # an empty "free_settings:" frees nothing by mistake
        ({"train_past_first_phase": "yes"}, "train_past_first_phase"),
        ({"decay_over_budget": "yes"}, "decay_over_budget"),
    ],
)
def test_invalid_protection_keys_are_rejected(tmp_path: Path, keys: dict, message: str):
    with pytest.raises(ConfigError, match=message):
        load_suite(_with_suite_keys(_write_suite(tmp_path, TWO_RUNS), **keys))


def test_a_suite_can_require_training_past_the_first_phase(tmp_path: Path):
    path = _with_suite_keys(_write_suite(tmp_path, TWO_RUNS), train_past_first_phase=True)

    assert load_suite(path, overrides=["training.first_phase_steps=3"])  # 4 steps: one on whole images
    with pytest.raises(ConfigError, match="never train on whole images"):
        load_suite(path, overrides=["training.first_phase_steps=4"])
    with pytest.raises(ConfigError, match="never train on whole images"):
        load_suite(path, overrides=["training.first_phase_steps=3", "training.num_steps=2"])


def test_a_run_that_starts_training_lets_its_learning_rate_fall_over_its_whole_budget(tmp_path: Path):
    path = _with_suite_keys(_write_suite(tmp_path, TWO_RUNS), decay_over_budget=True)

    with pytest.raises(PreflightError, match="decay_steps"):
        run_suite(load_suite(path, overrides=["optimization.decay_steps=3"]))  # 4 training steps
    assert run_suite(load_suite(path, overrides=["optimization.decay_steps=4"])) == {}
    # Training further keeps the schedule the runs were trained with.
    assert run_suite(load_suite(path, overrides=["optimization.decay_steps=4", "training.num_steps=6"])) == {}


def test_the_proposal_comparison_refuses_another_learning_rate_schedule(tmp_path: Path):
    suite = load_suite(
        CONFIG_DIR / "suites" / "proposal_comparison.yaml",
        overrides=["optimization.decay_steps=1", f"experiment.output_dir={tmp_path}"],
    )

    with pytest.raises(PreflightError, match="decay_steps"):
        run_suite(suite)


@pytest.mark.parametrize(
    "overrides",
    [
        ["training.num_steps=300000"],  # ends with the first phase: never a whole image
        ["training.num_steps=25000", "optimization.decay_steps=25000"],
        ["training.num_steps=350000", "training.first_phase_steps=25"],  # switches far too early
        ["training.first_phase_steps=200000"],
        ["training.first_phase_rays_in_object_box=false"],
        ["training.num_source_views=[2]"],
        ["evaluation.num_scenes=5"],  # fewer test cars
        ["evaluation.num_target_views=25"],  # fewer views of each
        ["evaluation.source_view_sets=[[64]]"],
        # Settings that change the protocol without naming it.
        ["renderer.background_color=[0.0, 0.0, 0.0]"],  # the box around the car would be the whole image
        ["optimization.group_overrides.encoder.learning_rate=1.0e-5"],  # an encoder learning rate of its own
        ["data.test={name: synthetic_spheres, num_scenes: 1, num_views: 105, image_size: 128, seed: 0}"],
        ["data.test.split_dir=data/srn_cars/cars_val"],
    ],
)
def test_the_proposal_comparison_refuses_another_protocol(overrides: list[str]):
    """Whatever --set asks for, the comparison switches to whole images at step 300,000 and scores 50 whole cars."""
    with pytest.raises(ConfigError):
        load_suite(CONFIG_DIR / "suites" / "proposal_comparison.yaml", overrides=overrides)


@pytest.mark.parametrize(
    "overrides",
    [
        ["experiment.output_dir=elsewhere", "experiment.device=cuda"],  # what scripts/run_comparison.sh sets
        ["training.num_steps=350000", "optimization.decay_steps=350000"],  # another budget, past the first phase
        ["training.num_steps=450000", "optimization.decay_steps=400000"],  # time to spare: train further
        ["evaluation.metric_batch_size=10"],  # less memory while scoring
        ["training.num_workers=4"],  # fewer loading processes
    ],
)
def test_the_proposal_comparison_accepts_what_the_guides_ask_for(overrides: list[str]):
    suite = load_suite(CONFIG_DIR / "suites" / "proposal_comparison.yaml", overrides=overrides)

    requested = dict(override.split("=", 1) for override in overrides)
    if "experiment.output_dir" in requested:  # the suite writes into a folder of its own inside it
        assert suite.directory == Path(requested.pop("experiment.output_dir")) / "proposal_comparison"
    for config in suite.runs.values():
        assert config.training.first_phase_steps == 300_000
        for name, value in requested.items():
            # The parsed setting, as training, scoring and the device choice read it.
            section, setting = name.split(".")
            assert getattr(getattr(config, section), setting) == yaml.safe_load(value), name


def test_the_trial_is_the_comparison_with_a_few_steps():
    """The trial (scripts/run_comparison.sh, step 1) checks the very runs of the comparison, scored as there."""
    comparison = load_suite(CONFIG_DIR / "suites" / "proposal_comparison.yaml")
    trial = load_suite(CONFIG_DIR / "suites" / "proposal_comparison_trial.yaml")

    assert list(trial.runs) == list(comparison.runs)  # the same runs and seeds, in the same order
    assert (trial.stages, trial.parallel_runs) == (comparison.stages, comparison.parallel_runs)
    allowed = {
        "training.num_steps",
        "training.first_phase_steps",
        "training.validate_every",
        "training.checkpoint_every",
        "evaluation.num_scenes",
        "experiment.output_dir",  # each suite writes into a folder of its own
    }
    for key, config in comparison.runs.items():
        real, short = flatten_settings(config.raw), flatten_settings(trial.runs[key].raw)
        assert set(real) == set(short)
        assert {name for name in real if real[name] != short[name]} <= allowed, key
        training = trial.runs[key].training
        # 50 steps, the first 25 in the first phase, so both phases are tried; a validation and a checkpoint.
        assert (training.num_steps, training.first_phase_steps) == (50, 25)
        assert (training.validate_every, training.checkpoint_every) == (50, 50)
        # One whole test car: every view that is not a source view, as the comparison scores each car.
        evaluation = trial.runs[key].evaluation
        assert (evaluation.num_scenes, evaluation.num_target_views) == (1, None)
    assert trial.directory != comparison.directory


def test_every_comparison_run_trains_with_the_same_untuned_recipe():
    """The runs of each seed differ in their model alone: the same training, schedule and measurement for all."""
    comparison = load_suite(CONFIG_DIR / "suites" / "proposal_comparison.yaml")

    def everything_but_the_model(config) -> dict:
        return {
            name: value
            for name, value in flatten_settings(config.raw).items()
            if not name.startswith("model.") and name != "experiment.run_name"
        }

    by_seed: dict[int, list[dict]] = {}
    for config in comparison.runs.values():
        by_seed.setdefault(config.experiment.seed, []).append(everything_but_the_model(config))
    for settings in by_seed.values():
        assert len(settings) == len(comparison.grouped_runs()), "every model has every seed"
        assert all(each == settings[0] for each in settings), "the comparison runs differ in more than the model"
    # No part of any model learns at a rate of its own.
    assert all(config.optimization.group_overrides == {} for config in comparison.runs.values())
    # pixelNeRF's two phases: the first 300,000 of 400,000 steps with two source views and rays from the object.
    for config in comparison.runs.values():
        assert (config.training.first_phase_steps, config.training.num_steps) == (300_000, 400_000)
        assert config.optimization.decay_steps == config.training.num_steps
        assert config.training.first_phase_rays_in_object_box is True
        assert list(config.training.first_phase_num_source_views) == [2]
        assert list(config.training.num_source_views) == [1, 2]
        assert (config.training.batch_size, config.training.rays_per_scene) == (4, 128)
        assert [list(views) for views in config.evaluation.source_view_sets] == [[64], [64, 104]]


def _budget_settings(steps: int, suite_steps: int, suite_first_phase: int) -> list[str]:
    """The settings scripts/run_comparison.sh gives every run for a budget, from its follow_budget function."""
    script = (CONFIG_DIR.parent / "scripts" / "run_comparison.sh").read_text(encoding="utf-8")
    start = script.index("follow_budget() {")
    function = script[start : script.index("\n}\n", start) + 3]
    variables = f"steps={steps}; suite_steps={suite_steps}; suite_first_phase={suite_first_phase}"
    result = subprocess.run(
        ["bash", "-c", f'{function}\n{variables}; follow_budget; printf "%s\\n" "${{budget[@]}}"'],
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.split()


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_the_run_script_never_moves_the_end_of_the_first_phase():
    """The switch to whole images stays at the YAML's 300,000 steps, as pixelNeRF's, whatever the budget."""
    # The suite's own budget: the YAML settings as they are.
    assert _budget_settings(400_000, suite_steps=400_000, suite_first_phase=300_000) == []
    # Another budget: its steps and the learning rate's fall over them, nothing about the first phase.
    assert _budget_settings(350_000, suite_steps=400_000, suite_first_phase=300_000) == [
        "training.num_steps=350000",
        "optimization.decay_steps=350000",
    ]


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
@pytest.mark.parametrize(("steps", "accepted"), [(300_001, True), (300_000, False), (25_000, False)])
def test_the_run_script_refuses_a_budget_that_ends_in_the_first_phase(steps: int, accepted: bool):
    script = (CONFIG_DIR.parent / "scripts" / "run_comparison.sh").read_text(encoding="utf-8")
    start = script.index("check_budget() {")
    function = script[start : script.index("\n}\n", start) + 3]

    result = subprocess.run(
        ["bash", "-c", f"{function}\nsteps={steps}; suite_steps=400000; suite_first_phase=300000; check_budget"],
        capture_output=True,
        text=True,
    )

    assert (result.returncode == 0) == accepted
    if not accepted:
        assert "never train on whole images" in result.stderr
