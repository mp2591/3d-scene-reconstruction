"""Check which experiment produced a result, and whether a saved result is still valid.

This module answers three questions:

1. Can this checkpoint be used with this config?
   (``check_checkpoint_matches_config``). The settings that determine the
   trained weights (seed, training data, model, loss, rendering, optimization
   and batch settings) must match the config the checkpoint was trained with.
   Only the settings in ``CONTINUATION_SETTINGS``, such as the step budget or
   the device, may change. The checkpoint must also have the current
   ``COMPATIBILITY_VERSION``.
2. Does a saved evaluation still describe the run? (``evaluation_status``).
   Only if it was made from the same checkpoint file (by SHA-256 hash), with
   the current measurement settings and ``COMPATIBILITY_VERSION``. A model
   without trainable parameters has no checkpoint, so its evaluation records
   the model config and a hash of its weights instead
   (``untrained_model_record``).
3. Does a saved profile still describe the run? (``profile_status``). Only if
   it was made with the current model, rendering and profiling settings and
   ``COMPATIBILITY_VERSION``, on the same kind of device and software.

The suite uses 2 and 3 to decide what to redo, and the report leaves
out-of-date results out of its tables and plots.
"""

from __future__ import annotations

import functools
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from scene_recon.build import build_dataset, build_seeded_model, configured_float32_matmul_precision, resolve_device
from scene_recon.checkpoints import (
    COMPATIBILITY_VERSION,
    TrainingProgress,
    read_checkpoint_compatibility_version,
    read_checkpoint_config,
    read_checkpoint_training_data,
)
from scene_recon.config import Config, flatten_settings, setting_in_sections
from scene_recon.data.base import SceneDataset
from scene_recon.environment import UNREADABLE_VERSION, device_description
from scene_recon.models.base import weights_sha256
from scene_recon.registry import ConfigError
from scene_recon.run_files import RunFiles, read_json

CONTINUATION_SETTINGS = (
    "experiment.run_name",
    "experiment.output_dir",
    "experiment.device",
    "training.num_steps",
    "training.num_workers",
    "training.log_every",
    "training.validate_every",
    "training.checkpoint_every",
    "renderer.ray_chunk_size",  # only used to render whole images, never in training
    "validation",
    "evaluation",
    "profiling",
    "data.val",
    "data.test",
)
"""Settings that may change after training without affecting the trained weights.

They control how long and where training runs, and how the result is measured.
"""

_NOT_SET = "(not set)"


# ---------------------------------------------------------------- checkpoints


def training_identity(raw_config: dict[str, Any]) -> dict[str, Any]:
    """Return the settings of a config that determine the trained weights, as dotted names."""
    return {
        name: value
        for name, value in flatten_settings(raw_config).items()
        if not setting_in_sections(name, CONTINUATION_SETTINGS)
    }


def check_checkpoint_matches_config(checkpoint_path: Path, config: Config) -> None:
    """Refuse to use a checkpoint with settings it was not trained with.

    Raises:
        ConfigError: If the checkpoint has another ``COMPATIBILITY_VERSION``, or if
            any setting differs (the message lists the trained and requested values).
    """
    check_checkpoint_is_compatible(checkpoint_path)
    trained = training_identity(read_checkpoint_config(checkpoint_path))
    requested = training_identity(config.raw)

    names = list(requested) + [name for name in trained if name not in requested]
    differences = [
        f"  {name}: trained with {_show(trained.get(name, _NOT_SET))}, requested {_show(requested.get(name, _NOT_SET))}"
        for name in names
        if _canonical(trained.get(name, _NOT_SET)) != _canonical(requested.get(name, _NOT_SET))
    ]
    if differences:
        raise ConfigError(
            f"{checkpoint_path} was trained with different settings than requested:\n"
            + "\n".join(differences)
            + "\nA checkpoint is only continued, evaluated or profiled with the settings it was trained with. "
            "To train with these settings, start a new run (another experiment.run_name, or another run "
            "in the suite). Settings that may change for an existing run: " + ", ".join(CONTINUATION_SETTINGS) + "."
        )


def check_checkpoint_is_compatible(checkpoint_path: Path) -> None:
    """Refuse a checkpoint that the current code would use differently.

    Raises:
        ConfigError: If the checkpoint's ``COMPATIBILITY_VERSION`` is not the code's.
    """
    version = read_checkpoint_compatibility_version(checkpoint_path)
    if version == COMPATIBILITY_VERSION:
        return
    if version < COMPATIBILITY_VERSION:
        raise ConfigError(
            f"{checkpoint_path} was written by an older version of the code (compatibility version {version}, "
            f"the code is at {COMPATIBILITY_VERSION}). Since then the code uses or trains weights differently, "
            "so this checkpoint is no longer what its config describes; COMPATIBILITY_VERSION in "
            "scene_recon/checkpoints.py says what changed. Train it again under a new name: another "
            "experiment.run_name for a single run, "
            "or another suite_name (or run name) in the suite file for a suite."
        )
    raise ConfigError(
        f"{checkpoint_path} was written by a newer version of the code (compatibility version {version}, "
        f"the code is at {COMPATIBILITY_VERSION}). Update the code to use it."
    )


def check_training_data_unchanged(checkpoint_path: Path, train_scenes: SceneDataset) -> None:
    """Refuse to continue training on other data than the checkpoint was trained on.

    The check compares data fingerprints (``SceneDataset.fingerprint``). For
    SRN these hold only the class and the number of scenes, so images replaced
    in place, for example by a resized copy, are not noticed.
    """
    check_training_fingerprint(checkpoint_path, train_scenes.fingerprint)


def check_training_fingerprint(checkpoint_path: Path, current_fingerprint: Callable[[], dict]) -> None:
    """Same as ``check_training_data_unchanged``, but with a precomputed fingerprint.

    This is used when many checkpoints are checked against one split, so the
    fingerprint is computed only once.
    """
    trained_on = read_checkpoint_training_data(checkpoint_path)
    if trained_on is None:  # older checkpoint without a data fingerprint
        return
    current = _canonical(current_fingerprint())
    if set(trained_on) != set(current):
        # A fingerprint with other fields, such as a hash of the files, cannot be
        # compared with the current one.
        raise ConfigError(
            f"{checkpoint_path} records its training data in an older fingerprint format "
            f"({_show(trained_on)}), which cannot confirm that the training split still holds the same "
            "content. It cannot be resumed or reused for training; start a new run to train. It can still "
            "be evaluated and profiled."
        )
    if _canonical(trained_on) != current:
        raise ConfigError(
            f"{checkpoint_path} was trained on different data than the training split now contains "
            f"(trained on {_show(trained_on)}, now {_show(current)}). Start a new run to train on the new data."
        )


def checkpoint_digest(path: Path) -> str:
    """Return the SHA-256 hash of a checkpoint file's content."""
    status = path.stat()
    return _file_digest(str(path.resolve()), status.st_size, status.st_mtime_ns)


@functools.lru_cache(maxsize=64)
def _file_digest(path: str, size: int, modified_ns: int) -> str:
    # Size and modification time are only in the cache key to avoid hashing a
    # file twice in one process. The digest itself is of the content.
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def untrained_model_record(config: Config, model: Any) -> dict[str, Any]:
    """Return what identifies a model evaluated as built: its config and a hash of its weights."""
    return _canonical({"config": config.raw["model"], "weights_sha256": weights_sha256(model)})


def checkpoint_record(checkpoint_path: Path, progress: TrainingProgress) -> dict[str, Any]:
    """Return what a result file records about the checkpoint it was made from."""
    return {
        "path": str(checkpoint_path),
        "sha256": checkpoint_digest(checkpoint_path),
        "step": progress.step,
        "training_hours": progress.training_seconds / 3600,
    }


# ---------------------------------------------------------------- measurement settings


def evaluation_settings(config: Config) -> dict[str, Any]:
    """Return the settings and test data, besides the weights, that determine evaluation results.

    ``evaluation.metric_batch_size`` is left out because it only changes the
    scores by rounding.
    """
    evaluation = {name: value for name, value in config.raw["evaluation"].items() if name != "metric_batch_size"}
    return _canonical(
        {
            "compatibility_version": COMPATIBILITY_VERSION,
            "evaluation": evaluation,
            "float32_matmul_precision": config.experiment.float32_matmul_precision,
            "renderer": config.raw["renderer"],
            "test_data": config.raw["data"]["test"],
            "test_data_fingerprint": build_dataset(config, "test").fingerprint(),
        }
    )


def profiling_settings(config: Config) -> dict[str, Any]:
    """Return the settings, workload and hardware that determine a speed measurement.

    The workload includes the test data itself, since the same config can point
    to images of another resolution.
    """
    test_scenes = build_dataset(config, "test")
    return _canonical(
        {
            "compatibility_version": COMPATIBILITY_VERSION,
            "profiling": config.raw["profiling"],
            "float32_matmul_precision": config.experiment.float32_matmul_precision,
            "renderer": config.raw["renderer"],
            "model": config.raw["model"],
            "source_views": config.evaluation.source_view_sets[0],
            "test_data": config.raw["data"]["test"],
            "test_data_fingerprint": test_scenes.fingerprint(),
            "image_size": list(test_scenes.load_scene(0, [0]).image_size),
            "device": device_description(resolve_device(config.experiment.device)),
        }
    )


# ---------------------------------------------------------------- saved results


@dataclass(frozen=True)
class OutputStatus:
    """Whether a saved results file still describes its run."""

    state: str
    """``"current"``, ``"stale"`` (made from another checkpoint or with other
    settings), ``"unreadable"`` (damaged) or ``"missing"``."""

    reason: str
    """Why it is not current, in words. Empty when current."""

    content: dict[str, Any] | None
    """The file's content, if it could be read."""

    @property
    def is_current(self) -> bool:
        return self.state == "current"


def evaluation_status(config: Config) -> OutputStatus:
    """Check whether the run's ``evaluation.json`` was made from its current checkpoint and settings."""
    files = RunFiles(config.run_dir)
    content, problem = _read_result(files.evaluation, required_keys=("checkpoint", "settings", "protocols"))
    if problem is not None:
        return problem
    if content["settings"] != evaluation_settings(config):
        return OutputStatus(
            "stale", "made with different evaluation, rendering or test-data settings, other test data, "
            "or an older version of the code", content
        )
    if content["checkpoint"] is None:
        # Made from a model without trainable parameters, as built (see run_evaluation).
        if files.checkpoint.is_file():
            return OutputStatus("stale", "made from the model as built, but the run now has a checkpoint", content)
        with configured_float32_matmul_precision(config):  # the model is built as its evaluation built it
            model = build_seeded_model(config)
        if content.get("untrained_model") != untrained_model_record(config, model):
            return OutputStatus("stale", "made from a model built with other settings or weights", content)
        return OutputStatus("current", "", content)
    if not files.checkpoint.is_file():
        return OutputStatus("stale", "the run has no checkpoint", content)
    if content["checkpoint"].get("sha256") != checkpoint_digest(files.checkpoint):
        return OutputStatus("stale", "made from a different checkpoint than the run's current one", content)
    return OutputStatus("current", "", content)


def profile_status(config: Config) -> OutputStatus:
    """Check whether the run's ``profile.json`` was made with the current settings and kind of device."""
    files = RunFiles(config.run_dir)
    content, problem = _read_result(files.profile, required_keys=("settings", "parameters", "rendering"))
    if problem is not None:
        return problem
    settings = profiling_settings(config)
    if settings["device"]["timm"] == UNREADABLE_VERSION:
        return OutputStatus(
            "stale", "the installed version of timm cannot be read, so the speed cannot be checked against it; "
            "repair the timm installation", content
        )
    if content["settings"] != settings:
        return OutputStatus(
            "stale", "made with different settings, test data, device or software, or an older version of the code",
            content,
        )
    return OutputStatus("current", "", content)


def _read_result(path: Path, required_keys: tuple[str, ...]) -> tuple[dict[str, Any] | None, OutputStatus | None]:
    """Read a results file. Returns its content, or the status explaining why it cannot be used."""
    if not path.exists():
        return None, OutputStatus("missing", "not produced yet", None)
    content = read_json(path)
    if content is None or not all(key in content for key in required_keys):
        return None, OutputStatus("unreadable", f"{path.name} is damaged or from an older version", None)
    return content, None


def _canonical(value: Any) -> Any:
    """Round-trip a value through JSON so it compares equal to what a result file stores (lists, not tuples)."""
    return json.loads(json.dumps(value))


def _show(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value)
