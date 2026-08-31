"""The benchmark harness must record the CUDA version it ran on.

Results are only comparable within one (GPU, driver, CUDA) triple, so an empty
cuda_version in metadata.json makes a whole results set ambiguous — which is
exactly what happened: driver 610.47 prints "CUDA UMD Version: 13.3" and the
original regex only matched "CUDA Version:", so every run recorded "".

These drive ``bench.gpu_metadata()`` itself rather than a regex copied into the
test: a duplicate pattern passes even when the parser it stands in for has
drifted, which is the failure this module exists to catch.
"""

from __future__ import annotations

import importlib.util
import subprocess
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "bench", Path(__file__).resolve().parents[1] / "scripts" / "benchmark_performance.py"
)
bench = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(bench)

_QUERY_CSV = "0, NVIDIA RTX PRO 6000, 610.47, 98304 MiB"


def _fake_run(banner: str):
    """Stand in for the two subprocess.run calls gpu_metadata() makes.

    The first is ``nvidia-smi --query-gpu=...`` (CSV rows); the second is the bare
    ``nvidia-smi`` banner the CUDA version is parsed out of.
    """

    def run(cmd, *args, **kwargs):
        stdout = banner if len(cmd) == 1 else f"{_QUERY_CSV}\n"
        return subprocess.CompletedProcess(cmd, 0, stdout=stdout, stderr="")

    return run


@pytest.mark.unit
@pytest.mark.parametrize(
    ("banner", "expected"),
    [
        ("| NVIDIA-SMI 610.47  KMD Version: 610.47  CUDA UMD Version: 13.3   |", "13.3"),
        ("| NVIDIA-SMI 580.65  Driver Version: 580.65  CUDA Version: 13.2    |", "13.2"),
        ("| NVIDIA-SMI 550.90  Driver Version: 550.90  CUDA Version: 12.4    |", "12.4"),
    ],
)
def test_gpu_metadata_records_the_cuda_version_from_both_banner_styles(banner, expected, monkeypatch):
    monkeypatch.setattr(bench, "_nvidia_smi", lambda: "nvidia-smi")
    monkeypatch.setattr(bench.subprocess, "run", _fake_run(banner))
    assert bench.gpu_metadata()["cuda_version"] == expected


@pytest.mark.unit
def test_gpu_metadata_records_an_empty_cuda_version_when_the_banner_has_none(monkeypatch):
    """A banner with no CUDA line must not raise — the GPU rows are still worth recording."""
    monkeypatch.setattr(bench, "_nvidia_smi", lambda: "nvidia-smi")
    monkeypatch.setattr(bench.subprocess, "run", _fake_run("| NVIDIA-SMI 550.90 |"))
    meta = bench.gpu_metadata()
    assert meta["cuda_version"] == ""
    assert meta["gpus"] == _QUERY_CSV


@pytest.mark.unit
def test_gpu_metadata_raises_when_the_query_fails(monkeypatch):
    """A telemetry failure must not masquerade as "no GPUs" — results would be unstamped."""
    monkeypatch.setattr(bench, "_nvidia_smi", lambda: "nvidia-smi")

    def failing(cmd, *args, **kwargs):
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="boom")

    monkeypatch.setattr(bench.subprocess, "run", failing)
    with pytest.raises(RuntimeError, match="nvidia-smi --query-gpu failed"):
        bench.gpu_metadata()
