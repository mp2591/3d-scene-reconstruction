"""Record the software and hardware a result was produced with.

This record is saved in every checkpoint, evaluation and profile.
"""

from __future__ import annotations

import functools
import importlib
import importlib.metadata
import importlib.util
import logging
import platform
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import torch

logger = logging.getLogger(__name__)


@functools.lru_cache(maxsize=1)
def environment() -> dict[str, Any]:
    """Return the versions, source revision and hardware of the current process."""
    return {
        "python": platform.python_version(),
        "torch": str(torch.__version__),  # a str subclass, which weights_only loading would reject
        "timm": package_version("timm"),  # implements the ConvNeXt V2 encoder
        "lpips": package_version("lpips"),  # implements the LPIPS metric
        "cuda": torch.version.cuda,
        "platform": platform.platform(),
        "gpus": [torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())],
        **_source_revision(),
    }


PACKAGE_NAME = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
"""Pattern for a normalized package name (PEP 503, lower case)."""


def is_valid_package(name, version) -> bool:
    """Return whether a package name and version can be used in a software record.

    The name must be normalized and the version must not contain spaces. The
    version check is loose on purpose, so unusual version strings are accepted.
    """
    valid_name = isinstance(name, str) and PACKAGE_NAME.fullmatch(name) is not None
    return valid_name and isinstance(version, str) and re.fullmatch(r"\S+", version) is not None


def evaluation_software(device: torch.device) -> dict[str, Any]:
    """Describe the software and device used for an evaluation.

    The suite report treats two evaluations as made with the same software only
    if these records are identical. The record does not cover the GPU driver,
    the operating system or the source code (code changes that affect results
    increase ``COMPATIBILITY_VERSION`` instead).

    Returns:
        A dict with ``python`` (its version), ``cuda`` (the CUDA version PyTorch
        was built with, or ``"none"``), ``device_type`` (``cuda``, ``cpu``, ...),
        ``device`` (see ``device_model``, or ``None``) and ``packages`` (every
        installed package and its version by normalized name, or ``None`` if
        some package metadata cannot be read).
    """
    return {
        "python": platform.python_version(),
        "cuda": torch.version.cuda or "none",
        "device_type": device.type,
        "device": device_model(device),
        "packages": installed_packages(),
    }


def installed_packages() -> dict[str, str] | None:
    """Return every installed package and its version, by normalized name, sorted.

    If a package is installed twice, the copy Python would import is listed.
    Returns ``None`` (with a warning) if a package's metadata cannot be read or
    is invalid, or if the packages cannot be listed.
    """
    packages: dict[str, str] = {}
    try:
        distributions = iter(importlib.metadata.distributions())
    except Exception as error:
        _warn_packages_cannot_be_listed(error)
        return None
    while True:
        try:
            distribution = next(distributions, _NO_MORE_PACKAGES)
            if distribution is None:
                raise TypeError("a package finder listed None instead of a package")
        except Exception as error:  # finding the next package failed: no package is to blame
            _warn_packages_cannot_be_listed(error)
            return None
        if distribution is _NO_MORE_PACKAGES:
            return dict(sorted(packages.items()))
        try:
            name, version = distribution.metadata["Name"], distribution.version
            normalized = re.sub(r"[-_.]+", "-", name).lower() if isinstance(name, str) else name
            if not is_valid_package(normalized, version):
                raise ValueError(f"no valid name or version (name {name!r}, version {version!r})")
        except Exception as error:  # any damage: an unreadable file, not UTF-8, a broken archive, a missing field
            logger.warning(
                "The metadata of the installed package in %s cannot be read (%s: %s), so the software of this "
                "evaluation is not recorded. Reinstall or remove that package.",
                _metadata_folder(distribution),
                type(error).__name__,
                error,
            )
            return None
        packages.setdefault(normalized, version)


_NO_MORE_PACKAGES = object()
"""Marks the end of the package list (a broken package finder may return ``None``)."""


def _metadata_folder(distribution: Any) -> str:
    """Return the folder of a package's metadata, for warnings. Never raises."""
    try:
        return str(getattr(distribution, "_path", "an unknown folder"))
    except Exception:
        return "an unknown folder"


def _warn_packages_cannot_be_listed(error: Exception) -> None:
    logger.warning(
        "The installed packages cannot be listed (%s: %s), so the software of this evaluation is not recorded. "
        "Check that every folder on Python's search path (sys.path) can be read.",
        type(error).__name__,
        error,
    )


def device_model(device: torch.device) -> str | None:
    """Return the model name of the device scores are computed on, or ``None``.

    For an NVIDIA GPU this is the GPU name. On a CPU it is the CPU name plus the
    number of PyTorch threads, since the thread count can change the last digits
    of a sum.
    """
    if device.type == "cuda":
        return torch.cuda.get_device_name(device) if torch.cuda.is_available() else None
    if device.type == "cpu":
        model = cpu_model()
        return f"{model}, {torch.get_num_threads()} threads" if model else None
    return None


@functools.lru_cache(maxsize=1)
def cpu_model() -> str | None:
    """Return the CPU model name reported by the operating system, or ``None``."""
    try:
        if sys.platform == "win32":
            import winreg

            key_path = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key_path) as key:
                name = winreg.QueryValueEx(key, "ProcessorNameString")[0]
        elif sys.platform == "darwin":
            command = ["sysctl", "-n", "machdep.cpu.brand_string"]
            name = subprocess.run(command, capture_output=True, text=True, timeout=10, check=True).stdout
        else:
            lines = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace").splitlines()
            name = next((line.split(":", 1)[1] for line in lines if line.startswith("model name")), "")
    except (OSError, subprocess.SubprocessError):
        return None
    return " ".join(str(name).split()) or None


def device_description(device: torch.device) -> dict[str, Any]:
    """Describe what a speed measurement depends on: the device, its model, PyTorch, ``timm`` and the CPU threads."""
    if device.type == "cuda":
        name = torch.cuda.get_device_name(device) if torch.cuda.is_available() else "CUDA not available"
    else:
        name = f"{platform.machine()} CPU, {torch.get_num_threads()} threads"
    return {"device": str(device), "name": name, "torch": str(torch.__version__), "timm": loaded_version("timm")}


def package_version(name: str) -> str | None:
    """Return the installed version of a package, or ``None`` if it is missing or unreadable."""
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None
    except Exception as error:  # broken metadata should never stop the actual work
        logger.warning("The version of %s cannot be read (%s: %s).", name, type(error).__name__, error)
        return None


UNREADABLE_VERSION = "unreadable"
"""Returned by ``loaded_version`` for a package whose version cannot be read."""


def loaded_version(name: str) -> str | None:
    """Return the version of a package's code.

    The version is read from the package metadata, or from the module's
    ``__version__`` if the metadata is damaged. Returns ``None`` if the package is
    not installed, and ``UNREADABLE_VERSION`` if neither can be read.
    """
    try:
        version = importlib.metadata.version(name)
    except Exception:  # not installed or damaged metadata, so try the module itself
        version = None
    if isinstance(version, str) and version.strip():
        return version
    try:
        if importlib.util.find_spec(name) is None:
            return None  # not installed
        version = getattr(importlib.import_module(name), "__version__", None)
    except Exception as error:  # installed, but it cannot be imported
        logger.warning("The version of %s cannot be read (%s: %s).", name, type(error).__name__, error)
        return UNREADABLE_VERSION
    if isinstance(version, str) and version.strip():
        return version
    logger.warning("The version of %s cannot be read: neither its metadata nor the module gives one.", name)
    return UNREADABLE_VERSION


def _source_revision() -> dict[str, Any]:
    """Return the git commit of the code and whether it had uncommitted changes."""
    package_dir = Path(__file__).parent

    def git(*arguments: str) -> str | None:
        try:
            result = subprocess.run(
                ["git", *arguments], cwd=package_dir, capture_output=True, text=True, timeout=10, check=True
            )
        except (OSError, subprocess.SubprocessError):
            return None  # not a git checkout, or git is not installed
        return result.stdout.strip()

    revision = git("rev-parse", "HEAD")
    if revision is None:
        return {"source_revision": None, "source_modified": None}
    return {"source_revision": revision, "source_modified": bool(git("status", "--porcelain"))}
