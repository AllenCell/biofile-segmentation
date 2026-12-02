"""The denoise launcher hands the runner its share of the one host-RAM budget."""

from __future__ import annotations

import subprocess
import sys

import pytest

from bfs2.preprocessing import denoise_parallel


class _FakeStdout:
    def __init__(self) -> None:
        self._done = False

    def readline(self) -> str:
        if self._done:
            return ""
        self._done = True
        return "ok\n"

    def close(self) -> None:
        return None


def _argv(tmp_path, monkeypatch, **kwargs) -> list[str]:
    captured: dict = {}

    class _FakeProc:
        def __init__(self, **popen_kwargs) -> None:
            captured["args"] = popen_kwargs.get("args")
            self.stdout = _FakeStdout()
            self.returncode = 0

        def poll(self):
            return 0 if self.stdout._done else None

    monkeypatch.setattr(subprocess, "Popen", lambda **popen_kwargs: _FakeProc(**popen_kwargs))
    denoise_parallel.denoise_all_channels_task(
        raw_path=str(tmp_path),
        output_dir=str(tmp_path / "out"),
        channels=[0],
        tp_start=1,
        tp_end=1,
        mode="dynamic",
        norm="percentile",
        p_low=1.0,
        p_high=99.0,
        channel_params={},
        cp3_python=sys.executable,
        **kwargs,
    )
    return captured["args"]


@pytest.mark.unit
def test_runner_gets_the_host_ram_budget_only_when_one_is_set(tmp_path, monkeypatch):
    """Test that --host_ram_budget_gb reaches the runner argv, and is left out when unset."""
    argv = _argv(tmp_path, monkeypatch, host_ram_budget_gb=12.5)
    assert argv[argv.index("--host_ram_budget_gb") + 1] == "12.500"
    assert "--host_ram_budget_gb" not in _argv(tmp_path, monkeypatch)


def _plan(tmp_path, monkeypatch, n_gpus: int, n_tps: int, devices: list[int] | None = None, **extra) -> list[dict]:
    input_dir = tmp_path / "in"
    input_dir.mkdir(exist_ok=True)
    for t in range(1, n_tps + 1):
        (input_dir / f"s_C0_T{t:04d}.tif").touch()
    calls: list[dict] = []

    def fake_task(**kwargs):
        calls.append(kwargs)
        return 0, "ok", 1

    monkeypatch.setattr(denoise_parallel, "denoise_all_channels_task", fake_task)
    monkeypatch.setattr(denoise_parallel, "_resolve_conda_env_name", lambda env_name: (env_name, False))
    monkeypatch.setattr(denoise_parallel, "host_ram_budget_bytes", lambda: 48 * 10**9)
    params = {
        "denoise_method": "constant",
        "denoise_channels": "0",
        "tp_range": f"1-{n_tps}",
        "const_ch0_raw_max": 200,
        "const_ch0_out_min": 0.05,
        "const_ch0_out_max": 1.5,
        "cp3_env_type": "conda",
        **extra,
    }
    code, _ = denoise_parallel.denoise_cp3_parallel(
        raw_path=str(input_dir),
        output_dir=str(tmp_path / "out"),
        params=params,
        scene_idx=0,
        gpu_devices=devices if devices is not None else list(range(n_gpus)),
    )
    assert code == 0
    return calls


@pytest.mark.unit
def test_one_subprocess_gets_the_whole_budget_and_shards_split_it(tmp_path, monkeypatch):
    """Test that a single runner gets the whole budget and per-GPU shards running at once split it."""
    (single,) = _plan(tmp_path, monkeypatch, n_gpus=1, n_tps=4)
    assert single["host_ram_budget_gb"] == pytest.approx(48.0)
    shards = _plan(tmp_path, monkeypatch, n_gpus=2, n_tps=64)
    assert len(shards) == 2
    assert [c["host_ram_budget_gb"] for c in shards] == [pytest.approx(24.0)] * 2


@pytest.mark.unit
def test_per_gpu_denoise_groups_running_at_once_split_the_budget(tmp_path, monkeypatch):
    """Test that a one-GPU call shares the budget with the orchestrator's other per-GPU groups."""
    # resolve_gpu_devices drops ids the host does not have; the test must not depend on its GPU count.
    monkeypatch.setattr(
        denoise_parallel, "resolve_gpu_devices", lambda spec, **_k: [int(d) for d in str(spec).split(",")]
    )
    (group,) = _plan(tmp_path, monkeypatch, n_gpus=1, n_tps=4, devices=[1], gpu_devices="0,1")
    assert group["host_ram_budget_gb"] == pytest.approx(24.0)
    (cpu,) = _plan(tmp_path, monkeypatch, n_gpus=1, n_tps=4, gpu_devices="0,1", denoise_use_gpu="false")
    assert cpu["host_ram_budget_gb"] == pytest.approx(48.0)
