"""
Run Manifest Generation for BFS2.

This module provides utilities for creating and managing run manifests,
which enable reproducibility and provenance tracking.

A manifest captures:
- Run metadata (IDs, timestamps, duration)
- Configuration hash for reproducibility
- Git information (commit, branch)
- Environment information (Python version, GPU)
- Output artifacts and their checksums

Usage:
    from bfs2.io.manifest import write_run_manifest, RunManifest

    manifest = write_run_manifest(request, result, output_dir)
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

__all__ = [
    "RunManifest",
    "write_run_manifest",
    "load_run_manifest",
    "hash_config",
    "get_git_info",
    "get_gpu_info",
    "get_environment_info",
]


@dataclass
class RunManifest:
    """
    Complete manifest for a pipeline run.

    This captures all information needed to reproduce a run
    and trace the provenance of outputs.
    """

    # Identifiers
    run_id: str = ""
    analysis_id: str = ""

    # Timing
    started_at: str = ""
    completed_at: str = ""
    duration_seconds: float = 0.0

    # Status
    success: bool = True
    error_message: str | None = None
    stage: str = ""

    # Configuration
    config_path: str | None = None
    config_csv_path: str | None = None
    config_hash: str | None = None
    request_type: str = ""
    request_params: dict[str, Any] = field(default_factory=dict)

    # Environment
    python_version: str = ""
    bfs2_version: str = ""
    platform: str = ""
    hostname: str = ""

    # Git
    git_commit: str | None = None
    git_branch: str | None = None
    git_dirty: bool = False

    # GPU
    gpu_available: bool = False
    gpu_name: str | None = None
    gpu_memory_gb: float | None = None
    cuda_version: str | None = None

    # Artifacts
    artifacts: dict[str, str] = field(default_factory=dict)
    artifact_checksums: dict[str, str] = field(default_factory=dict)

    # Metrics
    summary_metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        """Convert to JSON string."""
        return json.dumps(self.to_dict(), indent=indent, default=str)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RunManifest:
        """Create from dictionary."""
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})

    @classmethod
    def from_json(cls, json_str: str) -> RunManifest:
        """Create from JSON string."""
        return cls.from_dict(json.loads(json_str))


def get_git_info(repo_path: Path | None = None) -> dict[str, Any]:
    """
    Get current git repository information.

    Args:
        repo_path: Path to git repository (None = current directory)

    Returns:
        Dictionary with commit, branch, and dirty status
    """
    try:
        cwd = str(repo_path) if repo_path else None

        # Get commit hash
        commit = (
            subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                stderr=subprocess.DEVNULL,
                cwd=cwd,
            )
            .decode()
            .strip()
        )

        # Get branch name
        branch = (
            subprocess.check_output(
                ["git", "rev-parse", "--abbrev-ref", "HEAD"],
                stderr=subprocess.DEVNULL,
                cwd=cwd,
            )
            .decode()
            .strip()
        )

        # Check for uncommitted changes
        try:
            subprocess.check_call(
                ["git", "diff", "--quiet"],
                stderr=subprocess.DEVNULL,
                cwd=cwd,
            )
            dirty = False
        except subprocess.CalledProcessError:
            dirty = True

        return {
            "commit": commit,
            "branch": branch,
            "dirty": dirty,
        }
    except Exception:
        return {
            "commit": None,
            "branch": None,
            "dirty": False,
        }


def get_gpu_info() -> dict[str, Any]:
    """
    Get GPU information if available.

    Returns:
        Dictionary with GPU details or empty if unavailable
    """
    result: dict[str, Any] = {
        "available": False,
        "name": None,
        "memory_gb": None,
        "cuda_version": None,
    }

    try:
        import cupy as cp

        device = cp.cuda.Device()

        result["available"] = True
        result["memory_gb"] = round(device.mem_info[1] / (1024**3), 2)

        # Try to get device name
        try:
            name = cp.cuda.runtime.getDeviceProperties(device.id)["name"]
            result["name"] = name.decode() if isinstance(name, bytes) else str(name)
        except Exception:
            result["name"] = f"GPU {device.id}"

        # Try to get CUDA version
        try:
            cuda_version = cp.cuda.runtime.runtimeGetVersion()
            major = cuda_version // 1000
            minor = (cuda_version % 1000) // 10
            result["cuda_version"] = f"{major}.{minor}"
        except Exception:
            pass

    except ImportError:
        pass
    except Exception:
        pass

    return result


def get_environment_info() -> dict[str, Any]:
    """
    Get environment information.

    Returns:
        Dictionary with Python version, platform, hostname, etc.
    """
    import platform as plat

    # Get BFS2 version
    try:
        from bfs2 import __version__

        bfs2_version = __version__
    except Exception:
        bfs2_version = "unknown"

    return {
        "python_version": sys.version,
        "bfs2_version": bfs2_version,
        "platform": plat.platform(),
        "hostname": plat.node(),
    }


def hash_config(config_path: Path) -> str:
    """
    Generate deterministic hash of configuration file.

    Args:
        config_path: Path to configuration file (YAML or JSON)

    Returns:
        SHA256 hash (first 16 characters)
    """
    if not config_path.exists():
        return ""

    content = config_path.read_bytes()
    return hashlib.sha256(content).hexdigest()[:16]


def hash_dict(config: dict[str, Any]) -> str:
    """
    Generate deterministic hash of configuration dictionary.

    Args:
        config: Configuration dictionary

    Returns:
        SHA256 hash (first 16 characters)
    """
    # Sort keys for deterministic serialization
    normalized = json.dumps(config, sort_keys=True, default=str)
    return hashlib.sha256(normalized.encode()).hexdigest()[:16]


def hash_file(file_path: Path) -> str:
    """
    Generate SHA256 hash of file contents.

    Args:
        file_path: Path to file

    Returns:
        Full SHA256 hash
    """
    sha256 = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


def _find_project_root(output_dir: Path) -> Path:
    """Walk up from output_dir to find the project root.

    Checks for ``configs/`` subdir first (definitive marker), then for
    stage directories (``segmented/``, ``tracked/``, ``preprocessed/``)
    as siblings (heuristic). Falls back to ``output_dir.parent`` if
    output_dir looks like a scene subfolder inside a stage directory.
    """
    _STAGE_DIRS = {"segmented", "tracked", "preprocessed", "features"}

    d = output_dir
    for _ in range(5):
        if (d / "configs").is_dir():
            return d
        # If this directory *contains* stage subdirs, it is likely the project root
        children = {c.name for c in d.iterdir() if c.is_dir()} if d.is_dir() else set()
        if children & _STAGE_DIRS:
            return d
        parent = d.parent
        if parent == d:
            break
        d = parent
    # Last resort: if output_dir is nested inside a stage dir, go to its parent
    if output_dir.parent.name in _STAGE_DIRS:
        return output_dir.parent.parent
    return output_dir


def _resolve_config_csv_path(request: Any, output_dir: Path) -> str | None:
    """Find the processing_parameters.csv path used for this run."""
    # Check if config_csv_path is explicitly set on the request
    csv_path = getattr(request, "config_csv_path", None)
    if csv_path and Path(str(csv_path)).exists():
        return str(csv_path)

    # Check extra_params for a stored path
    extra = getattr(request, "extra_params", None)
    if extra and isinstance(extra, dict):
        csv_path = extra.get("_config_csv_path")
        if csv_path and Path(str(csv_path)).exists():
            return str(csv_path)

    # Try standard location — walk up to 3 levels from output_dir
    d = output_dir
    for _ in range(4):
        candidate = d / "configs" / "processing_parameters.csv"
        if candidate.exists():
            return str(candidate)
        parent = d.parent
        if parent == d:
            break
        d = parent

    return None


def write_run_manifest(
    request: Any,
    result: Any,
    output_dir: Path | None = None,
    extra_artifacts: dict[str, Path] | None = None,
) -> Path:
    """
    Write run manifest to JSON file.

    Args:
        request: Request dataclass
        result: Result dataclass
        output_dir: Output directory (defaults to request.output_dir)
        extra_artifacts: Additional artifacts to include

    Returns:
        Path to manifest file
    """
    # Determine output directory
    if output_dir is None:
        output_dir = getattr(request, "output_dir", Path("project"))
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Get environment info
    env_info = get_environment_info()
    git_info = get_git_info()
    gpu_info = get_gpu_info()

    # Extract request parameters (filter sensitive fields)
    SENSITIVE_FIELDS = {"api_key", "password", "secret", "token", "credential", "auth"}
    request_params = {}
    if hasattr(request, "__dataclass_fields__"):
        for field_name in request.__dataclass_fields__:
            # Skip fields that may contain secrets
            if any(s in field_name.lower() for s in SENSITIVE_FIELDS):
                continue
            value = getattr(request, field_name)
            # Convert Path objects to strings
            if isinstance(value, Path):
                value = str(value)
            request_params[field_name] = value

    # Build manifest
    manifest = RunManifest(
        run_id=getattr(request, "run_id", ""),
        analysis_id=getattr(request, "analysis_id", ""),
        started_at=getattr(result, "started_at", ""),
        completed_at=getattr(result, "completed_at", ""),
        duration_seconds=getattr(result, "duration_seconds", 0.0),
        success=getattr(result, "success", True),
        error_message=getattr(result, "error_message", None),
        stage=request.__class__.__name__.replace("Request", "").lower(),
        config_path=str(request.config_path) if hasattr(request, "config_path") and request.config_path else None,
        config_csv_path=_resolve_config_csv_path(request, output_dir),
        config_hash=hash_dict(request_params),
        request_type=request.__class__.__name__,
        request_params=request_params,
        python_version=env_info["python_version"],
        bfs2_version=env_info["bfs2_version"],
        platform=env_info["platform"],
        hostname=env_info["hostname"],
        git_commit=git_info["commit"],
        git_branch=git_info["branch"],
        git_dirty=git_info["dirty"],
        gpu_available=gpu_info["available"],
        gpu_name=gpu_info["name"],
        gpu_memory_gb=gpu_info["memory_gb"],
        cuda_version=gpu_info["cuda_version"],
        summary_metrics=getattr(result, "summary_metrics", {}),
    )

    # Add artifacts
    if hasattr(result, "artifacts") and result.artifacts:
        for name, path in result.artifacts.outputs.items():
            manifest.artifacts[name] = str(path)
        manifest.artifact_checksums = dict(result.artifacts.checksums)

    if extra_artifacts:
        for name, path in extra_artifacts.items():
            manifest.artifacts[name] = str(path)
            if path.exists() and path.is_file():
                manifest.artifact_checksums[name] = hash_file(path)

    # Write provenance under performance_reports/provenance_run/{scene}/
    input_path = getattr(request, "input_path", None)

    scene_name = ""
    tp_tag = ""
    if input_path:
        import re as _re

        source_path = Path(str(input_path))
        # Strip trailing resolution-level suffixes from multiscale zarr paths (e.g. "sample.zarr/0")
        while source_path.name.isdigit() and source_path.parent.suffix == ".zarr":
            source_path = source_path.parent
        stem = source_path.stem
        name = source_path.name if source_path.is_dir() else stem
        scene_match = _re.match(r"(.+_S\d+)", name)
        scene_name = scene_match.group(1) if scene_match else name
        tp_match = _re.search(r"_T(\d+)", stem)
        if tp_match:
            tp_tag = f"_T{tp_match.group(1)}"

    # Place performance_reports at the project root.
    config_csv = getattr(request, "config_path", None)
    if config_csv and Path(str(config_csv)).exists():
        csv_parent = Path(str(config_csv)).parent
        project_root = csv_parent.parent if csv_parent.name == "configs" else csv_parent
        base = project_root / "performance_reports"
    else:
        project_root = _find_project_root(Path(output_dir))
        out = Path(output_dir)
        if project_root == out and scene_name and out.name == scene_name:
            # Fallback: output_dir is a scene subfolder, go to parent
            base = out.parent / "performance_reports"
        else:
            base = project_root / "performance_reports"
    manifest_logs_dir = base / "provenance_run"
    if scene_name:
        manifest_logs_dir = manifest_logs_dir / scene_name

    manifest_logs_dir.mkdir(parents=True, exist_ok=True)
    run_id = manifest.run_id or datetime.now().strftime("%Y%m%d_%H%M%S")
    # The stage goes in the name: a folder of provenance_T0001_run_*.json files
    # said nothing about which step wrote them without opening each one.
    stage_tag = f"_{manifest.stage}" if manifest.stage else ""
    manifest_path = manifest_logs_dir / f"provenance{stage_tag}{tp_tag}_{run_id}.json"

    with open(manifest_path, "w", encoding="utf-8") as f:
        f.write(manifest.to_json())

    return manifest_path


def load_run_manifest(manifest_path: Path) -> RunManifest:
    """
    Load run manifest from JSON file.

    Args:
        manifest_path: Path to manifest file

    Returns:
        RunManifest object
    """
    with open(manifest_path, encoding="utf-8") as f:
        return RunManifest.from_json(f.read())


def find_manifests(
    directory: Path,
    pattern: str | None = None,
) -> list[Path]:
    """
    Find all manifest files in a directory.

    Args:
        directory: Directory to search
        pattern: Glob pattern for manifest files. If None, searches for both
                 "provenance_*.json" (new format) and "manifest_*.json" (legacy).

    Returns:
        List of manifest file paths, sorted by modification time
    """
    # Search recursively to find manifests in per-input subfolders
    patterns = [pattern] if pattern is not None else ["provenance_*.json", "manifest_*.json"]
    manifests: set[Path] = set()
    for glob_pattern in patterns:
        manifests.update(directory.rglob(glob_pattern))
    return sorted(manifests, key=lambda p: p.stat().st_mtime, reverse=True)
