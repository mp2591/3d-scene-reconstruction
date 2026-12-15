"""Measure the cost of a model: parameter counts and rendering speed.

Training time is recorded by the trainer (``TrainingProgress.training_seconds``).
"""

from __future__ import annotations

import time
from typing import Any

import torch
from torch import nn

from scene_recon.models.base import ReconstructionModel
from scene_recon.rendering import VolumeRenderer
from scene_recon.structures import SceneViews


def count_parameters(model: ReconstructionModel) -> dict[str, Any]:
    """Count the model's parameters in total and per parameter group."""
    return {
        "total": sum(parameter.numel() for parameter in model.parameters()),
        "trainable": sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad),
        "groups": {
            group.name: sum(parameter.numel() for parameter in group.parameters)
            for group in model.parameter_groups()
        },
    }


@torch.no_grad()
def measure_rendering_speed(
    model: ReconstructionModel,
    renderer: VolumeRenderer,
    source_views: SceneViews,
    target_view: SceneViews,
    num_frames: int,
    num_warmup_frames: int,
    min_free_gpu_memory: float,
) -> dict[str, float]:
    """Time full-frame rendering of one scene.

    Encoding the source views and rendering a frame are timed separately, since
    a viewer encodes a scene once and then renders many frames from it.

    Args:
        model: The model, already on the device to measure on.
        renderer: The renderer. Its sample counts set the cost per ray.
        source_views: One scene (B = 1) with the views the model is conditioned on.
        target_view: The same scene with exactly one view, which sets the camera
            and image size of the rendered frame.
        num_frames: Number of timed frames to average over.
        num_warmup_frames: Untimed frames rendered first, so one-time costs
            (memory allocation, CUDA kernel selection) are not counted.
        min_free_gpu_memory: Fraction of GPU memory that must stay free
            (``profiling.min_free_gpu_memory``).

    Returns:
        A dict with ``encode_seconds``, ``seconds_per_frame``,
        ``frames_per_second`` and three memory values in GB (``None`` on a CPU):
        ``peak_memory_allocated_gb`` (peak memory used by tensors),
        ``peak_memory_reserved_gb`` (peak memory reserved by PyTorch) and
        ``least_free_memory_gb`` (the lowest free memory the driver reported).

    Raises:
        RuntimeError: If rendering filled the GPU memory. Some drivers then move
            memory to main memory, which would make the measured speed wrong.
    """
    modes = {module: module.training for module in model.modules()}  # a part may be frozen in eval mode
    order = _parents_first(model)  # collected now, because in eval mode a part may add temporary submodules
    try:
        model.eval()  # inside the try: if a part fails to switch, the parts already switched are restored
        device = source_views.images.device
        scene_encoding = model.encode_scene(source_views)  # warm-up for the encoder
        _wait_for_gpu(device)
        start = time.perf_counter()
        scene_encoding = model.encode_scene(source_views)
        _wait_for_gpu(device)
        encode_seconds = time.perf_counter() - start

        # The free memory is read after each frame is queued and once all frames
        # have run. Memory that another program uses only briefly between two
        # readings is missed.
        _start_counting_memory(device)
        least_free = None
        # Draw random sample positions as evaluation does, so that their cost is timed too.
        generator = torch.Generator().manual_seed(0)
        for _ in range(num_warmup_frames):
            renderer.render_images(model, scene_encoding, target_view, generator)
            least_free = _least(least_free, free_gpu_memory(device))
        _wait_for_gpu(device)
        start = time.perf_counter()
        for _ in range(num_frames):
            renderer.render_images(model, scene_encoding, target_view, generator)
            least_free = _least(least_free, free_gpu_memory(device))
        _wait_for_gpu(device)
        seconds_per_frame = (time.perf_counter() - start) / num_frames
        least_free = _least(least_free, free_gpu_memory(device))
        memory = _check_memory_fits(device, renderer, least_free, min_free_gpu_memory)
    finally:
        _restore_modes(order, modes)
    return {
        "encode_seconds": encode_seconds,
        "seconds_per_frame": seconds_per_frame,
        "frames_per_second": 1.0 / seconds_per_frame,
        "peak_memory_allocated_gb": memory["allocated"] / 1e9 if memory else None,
        "peak_memory_reserved_gb": memory["reserved"] / 1e9 if memory else None,
        "least_free_memory_gb": memory["least_free"] / 1e9 if memory else None,
    }


def _restore_modes(order: list[nn.Module], modes: dict[nn.Module, bool]) -> None:
    """Put every part of the model back into its previous train or eval mode.

    Each part is switched with its own ``train()``, since some parts do more than
    set a flag (for example an adapter that merges its weights for evaluation).
    Parents are switched first (``order`` comes from ``_parents_first``), because
    ``train()`` also switches every child.
    """
    for module in order:
        if module.training != modes[module]:
            module.train(modes[module])
    for module, training in modes.items():
        module.training = training  # a part whose train() leaves its own flag alone


def _parents_first(model: nn.Module) -> list[nn.Module]:
    """Return every part of the model, each listed after all parts that contain it."""
    finished: list[nn.Module] = []
    visited: set[nn.Module] = set()

    def visit(module: nn.Module) -> None:
        visited.add(module)
        for child in module.children():
            if child not in visited:
                visit(child)
        finished.append(module)  # after everything it contains

    visit(model)
    return finished[::-1]


def _start_counting_memory(device: torch.device) -> None:
    """Release cached memory so that the memory peaks only count rendering."""
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)


def _least(least: int | None, value: int | None) -> int | None:
    """Return the smaller of two memory readings. ``None`` means no reading."""
    if least is None:
        return value
    if value is None:
        return least
    return min(least, value)


def _check_memory_fits(
    device: torch.device, renderer: VolumeRenderer, least_free: int, min_free_gpu_memory: float
) -> dict[str, int] | None:
    """Check that the rendered frames fit on the GPU and return the memory statistics.

    Returns:
        ``gpu_memory(device)`` plus ``least_free``, the lowest free memory at a
        reading, in bytes. ``None`` on a CPU.
    """
    if device.type != "cuda":
        return None
    memory = {**gpu_memory(device), "least_free": least_free}
    if memory["reserved"] > memory["total"] or least_free < min_free_gpu_memory * memory["total"]:
        raise RuntimeError(
            f"Rendering filled the memory of {device}: PyTorch reserved up to {memory['reserved'] / 1e9:.1f} GB "
            f"of {memory['total'] / 1e9:.1f} GB, and at one point only {least_free / 1e9:.1f} GB was free "
            f"(profiling.min_free_gpu_memory asks for {min_free_gpu_memory:.0%}). Part of it may have been "
            "moved to main memory, so the measured speed would be wrong. Lower renderer.ray_chunk_size "
            f"(now {renderer.settings.ray_chunk_size}) for every run of the suite, or close other programs "
            "that use the GPU."
        )
    return memory


def gpu_memory(device: torch.device) -> dict[str, int]:
    """Return the peak GPU memory PyTorch used since the last reset, and the total, in bytes.

    * ``allocated``: peak memory used by tensors;
    * ``reserved``: peak memory reserved by PyTorch, including its cache;
    * ``total``: the GPU's memory.
    """
    return {
        "allocated": torch.cuda.max_memory_allocated(device),
        "reserved": torch.cuda.max_memory_reserved(device),
        "total": torch.cuda.mem_get_info(device)[1],
    }


def free_gpu_memory(device: torch.device) -> int | None:
    """Return the free memory the driver reports for a GPU, in bytes, or ``None`` on a CPU."""
    return torch.cuda.mem_get_info(device)[0] if device.type == "cuda" else None


def _wait_for_gpu(device: torch.device) -> None:
    """Block until queued GPU work has finished.

    CUDA calls return before the work is done; without this, a timer would
    measure how long it takes to queue the work rather than to do it.
    """
    if device.type == "cuda":
        torch.cuda.synchronize(device)
