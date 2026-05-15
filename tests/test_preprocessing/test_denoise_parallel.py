"""Unit tests for denoise parallel orchestration safeguards."""

import subprocess
import sys
from pathlib import Path

import pytest

from bfs2.preprocessing import denoise_parallel


@pytest.mark.unit
def test_denoise_cp3_parallel_keeps_gpu_slots_for_3d(tmp_path, monkeypatch):
    """Test that denoise_cp3_parallel keeps gpu_slots for 3D inputs when batches are large enough."""
    input_dir = tmp_path / "input"
    input_dir.mkdir(parents=True)
    # Create enough timepoints so gpu_slots are preserved (>= gpu_slots * 2 per GPU)
    for t in range(1, 33):
        (input_dir / f"sample_C0_T{t:04d}.tif").touch()

    output_dir = tmp_path / "out"
    captured: dict = {}

    def fake_all_channels_task(**kwargs):
        captured.update(kwargs)
        return 0, "ok", 1

    monkeypatch.setattr(denoise_parallel, "denoise_all_channels_task", fake_all_channels_task)
    monkeypatch.setattr(denoise_parallel, "_resolve_conda_env_name", lambda env_name: (env_name, False))

    params = {
        "denoise_method": "constant",
        "denoise_channels": "0",
        "tp_range": "1-32",
        "denoise_eval_mode": "3d",
        "gpu_workers": 16,
        "gpu_slots_per_device": 8,
        "const_ch0_raw_max": 200,
        "const_ch0_out_min": 0.05,
        "const_ch0_out_max": 1.5,
        "cp3_env_type": "conda",
    }

    exit_code, _ = denoise_parallel.denoise_cp3_parallel(
        raw_path=str(input_dir),
        output_dir=str(output_dir),
        params=params,
        scene_idx=0,
        gpu_devices=[0, 1],
    )

    assert exit_code == 0
    assert captured["gpu_slots"] == 8


@pytest.mark.unit
def test_denoise_cp3_parallel_keeps_gpu_slots_for_slice_mode(tmp_path, monkeypatch):
    """Test that denoise_cp3_parallel respects gpu_slots_per_device for slice mode when batches are large."""
    input_dir = tmp_path / "input"
    input_dir.mkdir(parents=True)
    # Create enough timepoints so gpu_slots are preserved (>= gpu_slots * 2 per GPU)
    for t in range(1, 13):
        (input_dir / f"sample_C0_T{t:04d}.tif").touch()

    output_dir = tmp_path / "out"
    captured: dict = {}

    def fake_all_channels_task(**kwargs):
        captured.update(kwargs)
        return 0, "ok", 1

    monkeypatch.setattr(denoise_parallel, "denoise_all_channels_task", fake_all_channels_task)
    monkeypatch.setattr(denoise_parallel, "_resolve_conda_env_name", lambda env_name: (env_name, False))

    params = {
        "denoise_method": "constant",
        "denoise_channels": "0",
        "tp_range": "1-12",
        "denoise_eval_mode": "slice",
        "gpu_workers": 8,
        "gpu_slots_per_device": 3,
        "const_ch0_raw_max": 200,
        "const_ch0_out_min": 0.05,
        "const_ch0_out_max": 1.5,
        "cp3_env_type": "conda",
    }

    exit_code, _ = denoise_parallel.denoise_cp3_parallel(
        raw_path=str(input_dir),
        output_dir=str(output_dir),
        params=params,
        scene_idx=0,
        gpu_devices=[0, 1],
    )

    assert exit_code == 0
    assert captured["gpu_slots"] == 3


@pytest.mark.unit
def test_denoise_cp3_parallel_resolves_conda_python_for_sharded_launch(tmp_path, monkeypatch):
    """Parallel denoise should prefer the env python over concurrent conda run invocations."""
    input_dir = tmp_path / "input"
    input_dir.mkdir(parents=True)
    (input_dir / "sample_C1_T0001.tif").touch()

    output_dir = tmp_path / "out"
    captured: dict = {}
    fake_python = str(tmp_path / "cp3_env" / "python.exe")

    def fake_all_channels_task(**kwargs):
        captured.update(kwargs)
        return 0, "ok", 1

    monkeypatch.setattr(denoise_parallel, "denoise_all_channels_task", fake_all_channels_task)
    monkeypatch.setattr(denoise_parallel, "_resolve_conda_env_name", lambda env_name: (env_name, False))
    monkeypatch.setattr(denoise_parallel, "_get_conda_env_python", lambda env_name: fake_python)

    params = {
        "cp3_env_type": "conda",
        "cp3_env_name": "cp3_3.13",
        "denoise_method": "constant",
        "denoise_channels": "1",
        "tp_range": "1-1",
        "denoise_eval_mode": "3d",
        "gpu_workers": 8,
        "gpu_slots_per_device": 4,
        "const_ch1_raw_max": 200,
        "const_ch1_out_min": 0.05,
        "const_ch1_out_max": 1.5,
    }

    exit_code, _ = denoise_parallel.denoise_cp3_parallel(
        raw_path=str(input_dir),
        output_dir=str(output_dir),
        params=params,
        scene_idx=0,
        gpu_devices=[0, 1],
    )

    assert exit_code == 0
    assert captured["cp3_python"] == fake_python


@pytest.mark.unit
def test_denoise_cp3_parallel_resolves_venv_by_env_name_for_windows_installer(tmp_path, monkeypatch):
    """Regression: Windows installer has cp3_env_type=venv + env_name as a sibling
    venv directory of the BFS root (e.g. 'cp3_3.13'). Must not fall back to conda.
    """
    input_dir = tmp_path / "input"
    input_dir.mkdir(parents=True)
    (input_dir / "sample_C1_T0001.tif").touch()
    output_dir = tmp_path / "out"

    # Simulate Windows installer layout: BFS root contains a venv named cp3_3.13
    bfs_root = tmp_path / "bfs_root"
    bfs_root.mkdir()
    cp3_venv = bfs_root / "cp3_3.13"
    (cp3_venv / "Scripts").mkdir(parents=True)
    (cp3_venv / "Scripts" / "python.exe").write_text("")
    (cp3_venv / "bin").mkdir()
    (cp3_venv / "bin" / "python").write_text("")

    from bfs2.preprocessing import denoise as denoise_mod

    monkeypatch.setattr(denoise_mod, "_find_bfs_root_candidates", lambda: [bfs_root])

    captured: dict = {}

    def fake_all_channels_task(**kwargs):
        captured.update(kwargs)
        return 0, "ok", 1

    monkeypatch.setattr(denoise_parallel, "denoise_all_channels_task", fake_all_channels_task)

    params = {
        "cp3_env_type": "venv",
        "cp3_env_name": "cp3_3.13",
        "denoise_method": "constant",
        "denoise_channels": "1",
        "tp_range": "1-1",
        "denoise_eval_mode": "3d",
        "gpu_workers": 4,
        "gpu_slots_per_device": 1,
        "const_ch1_raw_max": 200,
        "const_ch1_out_min": 0.05,
        "const_ch1_out_max": 1.5,
    }

    exit_code, _ = denoise_parallel.denoise_cp3_parallel(
        raw_path=str(input_dir),
        output_dir=str(output_dir),
        params=params,
        scene_idx=0,
        gpu_devices=[0],
    )

    assert exit_code == 0
    resolved_python = captured["cp3_python"]
    assert resolved_python is not None
    assert Path(resolved_python).parent.parent == cp3_venv


@pytest.mark.unit
def test_denoise_all_channels_task_merges_stderr_to_avoid_pipe_deadlock(tmp_path, monkeypatch):
    """Subprocess stderr must be merged so runner cannot block on a full stderr pipe."""

    captured_popen_kwargs: dict = {}

    class _FakeStdout:
        def __init__(self):
            self._lines = ["runner line\n", ""]
            self._idx = 0

        def readline(self):
            if self._idx >= len(self._lines):
                return ""
            line = self._lines[self._idx]
            self._idx += 1
            return line

        def close(self):
            return None

    class _FakeProc:
        def __init__(self, **kwargs):
            captured_popen_kwargs.update(kwargs)
            self.stdout = _FakeStdout()
            self.returncode = 1

        def poll(self):
            # Return None until stdout is exhausted, then done.
            return 0 if self.stdout._idx >= len(self.stdout._lines) else None

    monkeypatch.setattr(subprocess, "Popen", lambda **kwargs: _FakeProc(**kwargs))

    out_dir = tmp_path / "out"
    exit_code, _message, _n = denoise_parallel.denoise_all_channels_task(
        raw_path=str(tmp_path),
        output_dir=str(out_dir),
        channels=[0],
        tp_start=1,
        tp_end=1,
        mode="dynamic",
        norm="percentile",
        p_low=1.0,
        p_high=99.0,
        channel_params={},
        cp3_python=sys.executable,
    )

    assert exit_code == 1
    assert captured_popen_kwargs["stderr"] is subprocess.STDOUT


@pytest.mark.unit
def test_denoise_cp3_parallel_missing_env_type_falls_back_to_conda(tmp_path, monkeypatch):
    """Backward compat: params that omit cp3_env_type but provide cp3_env_name
    must still resolve via conda, not hit the hard-error branch."""
    input_dir = tmp_path / "input"
    input_dir.mkdir(parents=True)
    (input_dir / "sample_C0_T0001.tif").touch()
    output_dir = tmp_path / "out"

    captured: dict = {}
    fake_python = str(tmp_path / "cp3_env" / "python.exe")

    def fake_all_channels_task(**kwargs):
        captured.update(kwargs)
        return 0, "ok", 1

    monkeypatch.setattr(denoise_parallel, "denoise_all_channels_task", fake_all_channels_task)
    monkeypatch.setattr(denoise_parallel, "_resolve_conda_env_name", lambda env_name: (env_name, False))
    monkeypatch.setattr(denoise_parallel, "_get_conda_env_python", lambda env_name: fake_python)

    params = {
        # Note: no cp3_env_type key at all — mirrors older saved configs.
        "cp3_env_name": "bfs2-cp3",
        "denoise_method": "constant",
        "denoise_channels": "0",
        "tp_range": "1-1",
        "denoise_eval_mode": "3d",
        "gpu_workers": 4,
        "gpu_slots_per_device": 1,
        "const_ch0_raw_max": 200,
        "const_ch0_out_min": 0.05,
        "const_ch0_out_max": 1.5,
    }

    exit_code, _ = denoise_parallel.denoise_cp3_parallel(
        raw_path=str(input_dir),
        output_dir=str(output_dir),
        params=params,
        scene_idx=0,
        gpu_devices=[0],
    )

    assert exit_code == 0
    assert captured["cp3_python"] == fake_python
