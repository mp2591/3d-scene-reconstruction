"""Saving and restoring training state."""

from __future__ import annotations

import json
import logging
import random
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler

from scene_recon.environment import environment
from scene_recon.run_files import read_json, write_atomically

logger = logging.getLogger(__name__)

COMPATIBILITY_VERSION = 5
"""Version number for checkpoints.

Increment this when the same config would now train or use the weights
differently, for example after renaming a layer or changing the ray
sampling. Checkpoints with a different version are rejected, and results
made from them are marked as out of date (see ``scene_recon.provenance``).
Version 5 changed the fine sampling to match pixelNeRF and made the last
segment of each ray end at ``far``.
"""


@dataclass
class TrainingProgress:
    """Training progress saved with each checkpoint."""

    step: int = 0
    """Number of finished optimization steps."""

    training_seconds: float = 0.0
    """Time spent in training steps, summed over resumed runs.

    Validation and checkpointing are not included.
    """


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: Optimizer,
    scheduler: LRScheduler,
    progress: TrainingProgress,
    raw_config: dict[str, Any],
    training_data: dict[str, Any],
    starting_weights: dict[str, Any],
) -> None:
    """Save everything needed to resume training or evaluate the model.

    Besides the model, optimizer and scheduler states, the checkpoint stores
    the config, a fingerprint of the training data, the source and SHA-256
    hash of each pretrained part the run started from, the Python, NumPy and
    PyTorch random states, and the software environment. The progress is also written to a small JSON file
    next to the checkpoint, so it can be read without loading the weights.
    """
    state = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "step": progress.step,
        "training_seconds": progress.training_seconds,
        "config": raw_config,
        "training_data": training_data,
        "starting_weights": starting_weights,
        "compatibility_version": COMPATIBILITY_VERSION,
        "random_state": _global_random_state(),
        "environment": environment(),
    }
    # Delete the old progress file first. If saving stops after the checkpoint
    # was replaced, read_progress then reads the new checkpoint instead of
    # stale progress.
    progress_file(path).unlink(missing_ok=True)
    write_atomically(path, lambda temporary_path: torch.save(state, temporary_path))
    write_atomically(
        progress_file(path), lambda temporary_path: temporary_path.write_text(json.dumps(asdict(progress)), encoding="utf-8")
    )


def load_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: Optimizer | None = None,
    scheduler: LRScheduler | None = None,
) -> TrainingProgress:
    """Load a checkpoint into a model, and optionally into an optimizer and scheduler.

    Pass the optimizer and scheduler to resume training, or leave them out to
    load only the weights for evaluation. Passing an optimizer also restores
    the saved random states. The CUDA states are restored only if the
    machine has the same number of GPUs.

    This does not check that the checkpoint matches the config. Call
    ``provenance.check_checkpoint_matches_config`` for that.
    """
    if not path.is_file():
        raise FileNotFoundError(f"No checkpoint at {path}. Train the model first, or pass --checkpoint.")
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"])
    if optimizer is not None:
        optimizer.load_state_dict(state["optimizer"])
        _restore_global_random_state(state.get("random_state"))
    if scheduler is not None:
        scheduler.load_state_dict(state["scheduler"])
    return TrainingProgress(step=state["step"], training_seconds=state["training_seconds"])


def read_progress(checkpoint_path: Path) -> TrainingProgress | None:
    """Return the training progress of a checkpoint, or ``None`` if there is no checkpoint.

    The progress is read from the JSON file next to the checkpoint. If that
    file is missing or invalid, it is read from the checkpoint itself, which
    is slower.
    """
    if not checkpoint_path.is_file():
        return None

    sidecar = progress_file(checkpoint_path)
    if sidecar.is_file():
        progress = _recorded_progress(read_json(sidecar))
        if progress is not None:
            return progress
        logger.warning("%s is damaged; the training progress is read from %s instead.", sidecar, checkpoint_path.name)

    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True, mmap=True)
    return TrainingProgress(step=state["step"], training_seconds=state["training_seconds"])


def _recorded_progress(content: dict[str, Any] | None) -> TrainingProgress | None:
    """Return the recorded progress, or ``None`` if the fields or values are invalid."""
    if content is None or set(content) != {field.name for field in fields(TrainingProgress)}:
        return None
    step, seconds = content["step"], content["training_seconds"]
    if isinstance(step, bool) or not isinstance(step, int) or step < 0:
        return None
    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not seconds >= 0:
        return None
    return TrainingProgress(step=step, training_seconds=float(seconds))


def read_checkpoint_config(path: Path) -> dict[str, Any]:
    """Return the config a checkpoint was trained with, without loading the weights."""
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)["config"]


def read_checkpoint_training_data(path: Path) -> dict[str, Any] | None:
    """Return the training data fingerprint of a checkpoint, or ``None`` if it was not saved."""
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True).get("training_data")


def read_checkpoint_starting_weights(path: Path) -> dict[str, Any] | None:
    """Return the source and hash of the pretrained weights a run started from, or ``None``."""
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True).get("starting_weights")


def read_checkpoint_compatibility_version(path: Path) -> int:
    """Return the ``COMPATIBILITY_VERSION`` of a checkpoint (1 if it has none)."""
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True).get("compatibility_version", 1)


def _global_random_state() -> dict[str, Any]:
    """Collect the Python, NumPy and PyTorch (CPU and CUDA) random states."""
    numpy_kind, numpy_keys, numpy_position, numpy_has_gauss, numpy_cached_gauss = np.random.get_state()
    state: dict[str, Any] = {
        "cpu": torch.get_rng_state(),
        "python": random.getstate(),
        # Saved as plain numbers because weights_only loading does not accept NumPy arrays.
        "numpy": [numpy_kind, numpy_keys.tolist(), numpy_position, numpy_has_gauss, numpy_cached_gauss],
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_global_random_state(state: dict[str, Any] | None) -> None:
    if state is None:  # older checkpoint without random states
        return
    torch.set_rng_state(state["cpu"])
    if "python" in state:
        random.setstate(_as_tuples(state["python"]))
    if "numpy" in state:
        kind, keys, position, has_gauss, cached_gauss = state["numpy"]
        np.random.set_state((kind, np.array(keys, dtype=np.uint32), position, has_gauss, cached_gauss))
    # The number of GPUs can differ if the run was moved to another machine.
    if "cuda" in state and torch.cuda.is_available() and len(state["cuda"]) == torch.cuda.device_count():
        torch.cuda.set_rng_state_all(state["cuda"])


def _as_tuples(value: Any) -> Any:
    """Convert nested lists back to tuples, as ``random.setstate`` expects."""
    return tuple(_as_tuples(item) for item in value) if isinstance(value, (list, tuple)) else value


def progress_file(checkpoint_path: Path) -> Path:
    """Return the path of the progress JSON file for a checkpoint."""
    return checkpoint_path.with_suffix(".json")
