"""Unit tests for denoise parallel orchestration safeguards."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from bfs2.preprocessing import denoise_parallel


@pytest.mark.unit
def test_denoise_cp3_parallel_keeps_gpu_slots_for_3d(tmp_path, monkeypatch):
    """3D inputs keep the requested gpu_slots when the batch is large enough and
    VRAM is not the constraint (the autotuner returns the requested count)."""
    input_dir = tmp_path / "input"
    input_dir.mkdir(parents=True)
    # Create enough timepoints so gpu_slots are preserved (>= gpu_slots * 2 per GPU)
    for t in range(1, 33):
        _finished_tiff(input_dir / f"sample_C0_T{t:04d}.tif")

    output_dir = tmp_path / "out"
    captured: dict = {}

    def fake_all_channels_task(**kwargs):
        captured.update(kwargs)
        return 0, "ok", 1

    monkeypatch.setattr(denoise_parallel, "denoise_all_channels_task", fake_all_channels_task)
    monkeypatch.setattr(denoise_parallel, "_resolve_conda_env_name", lambda env_name: (env_name, False))
    # Autotuner is VRAM-bound; force "plenty of VRAM" so slots are preserved.
    monkeypatch.setattr(
        "bfs2.utils.gpu_scheduler.autotune_gpu_slots_per_device",
        lambda requested_slots, n_workers=None, device=None, vram_per_slot_gb=8.0: requested_slots,
    )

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
def test_denoise_cp3_parallel_all_resolves_both_channels_from_tiff_dir(tmp_path, monkeypatch):
    """denoise_channels='all' over a TIFF *directory* must enumerate every
    channel from the _C<n>_ filenames. BioImage can't open a directory, so the
    old metadata-only path collapsed 'all' to [0] and denoised only C0."""
    input_dir = tmp_path / "fused.ome_S0"
    input_dir.mkdir(parents=True)
    for ch in (0, 1):
        for t in range(1, 5):
            _finished_tiff(input_dir / f"fused.ome_S0_C{ch}_T{t:04d}.tif")

    captured: dict = {}

    def fake_all_channels_task(**kwargs):
        captured.update(kwargs)
        return 0, "ok", 1

    monkeypatch.setattr(denoise_parallel, "denoise_all_channels_task", fake_all_channels_task)
    monkeypatch.setattr(denoise_parallel, "_resolve_conda_env_name", lambda env_name: (env_name, False))
    monkeypatch.setattr(
        "bfs2.utils.gpu_scheduler.autotune_gpu_slots_per_device",
        lambda requested_slots, n_workers=None, device=None, vram_per_slot_gb=8.0: requested_slots,
    )

    params = {
        "denoise_method": "constant",
        "denoise_channels": "all",
        "tp_range": "1-4",
        "denoise_eval_mode": "3d",
        "cp3_env_type": "conda",
        "const_ch0_raw_max": 200,
        "const_ch1_raw_max": 200,
    }

    exit_code, _ = denoise_parallel.denoise_cp3_parallel(
        raw_path=str(input_dir),
        output_dir=str(tmp_path / "out"),
        params=params,
        scene_idx=0,
        gpu_devices=[0, 1],
    )

    assert exit_code == 0
    assert captured["channels"] == [0, 1]


@pytest.mark.unit
def test_denoise_cp3_parallel_preserves_gpu_slots_for_single_tp_multi_scene(tmp_path, monkeypatch):
    """Single-timepoint multi-scene batches (manifest) must count scenes when
    deciding whether to shrink gpu_slots. Without this, 2 channels x 1 tp x 13
    scenes collapses to to_process_count=2 and gpu_slots drops from 4 to 1,
    capping GPU utilization."""
    input_dir = tmp_path / "sample_S0"
    input_dir.mkdir(parents=True)
    for ch in (0, 1):
        _finished_tiff(input_dir / f"sample_S0_C{ch}_T0001.tif")

    output_dir = tmp_path / "out"
    captured: dict = {}

    def fake_all_channels_task(**kwargs):
        captured.update(kwargs)
        return 0, "ok", 1

    monkeypatch.setattr(denoise_parallel, "denoise_all_channels_task", fake_all_channels_task)
    monkeypatch.setattr(denoise_parallel, "_resolve_conda_env_name", lambda env_name: (env_name, False))

    monkeypatch.setattr(
        "bfs2.utils.gpu_scheduler.autotune_gpu_slots_per_device",
        lambda requested_slots, n_workers=None, device=None, vram_per_slot_gb=8.0: requested_slots,
    )

    params = {
        "denoise_method": "constant",
        "denoise_channels": "0,1",
        "tp_range": "1",
        "denoise_eval_mode": "3d",
        "gpu_workers": 8,
        "gpu_slots_per_device": 4,
        "const_ch0_raw_max": 650,
        "const_ch0_out_min": 0.055,
        "const_ch0_out_max": 1.0,
        "const_ch1_raw_max": 650,
        "const_ch1_out_min": 0.055,
        "const_ch1_out_max": 1.0,
        "cp3_env_type": "conda",
    }

    scene_manifest = [{"raw": str(input_dir), "out": str(output_dir), "scene_idx": i} for i in range(13)]

    exit_code, _ = denoise_parallel.denoise_cp3_parallel(
        raw_path=str(input_dir),
        output_dir=str(output_dir),
        params=params,
        scene_idx=0,
        gpu_devices=[0],
        scene_manifest=scene_manifest,
    )

    assert exit_code == 0
    # 2 channels * 1 tp * 13 scenes = 26 effective tasks on 1 GPU → slots unchanged from 4.
    assert captured["gpu_slots"] == 4, f"gpu_slots should stay at 4 for 13-scene batch, got {captured['gpu_slots']}"


@pytest.mark.unit
def test_denoise_cp3_parallel_keeps_gpu_slots_for_slice_mode(tmp_path, monkeypatch):
    """Test that denoise_cp3_parallel respects gpu_slots_per_device for slice mode when batches are large."""
    input_dir = tmp_path / "input"
    input_dir.mkdir(parents=True)
    # Create enough timepoints so gpu_slots are preserved (>= gpu_slots * 2 per GPU)
    for t in range(1, 13):
        _finished_tiff(input_dir / f"sample_C0_T{t:04d}.tif")

    output_dir = tmp_path / "out"
    captured: dict = {}

    def fake_all_channels_task(**kwargs):
        captured.update(kwargs)
        return 0, "ok", 1

    monkeypatch.setattr(denoise_parallel, "denoise_all_channels_task", fake_all_channels_task)
    monkeypatch.setattr(denoise_parallel, "_resolve_conda_env_name", lambda env_name: (env_name, False))
    # Autotuner is VRAM-bound; force "plenty of VRAM" so slots are preserved. Unstubbed,
    # it read the worker's live free VRAM: an earlier GPU test in the same xdist worker
    # left CuPy pool memory held, the tuner saw ~20 GiB free, and 3 slots became 2.
    monkeypatch.setattr(
        "bfs2.utils.gpu_scheduler.autotune_gpu_slots_per_device",
        lambda requested_slots, n_workers=None, device=None, vram_per_slot_gb=8.0: requested_slots,
    )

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
    _finished_tiff(input_dir / "sample_C1_T0001.tif")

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
    _finished_tiff(input_dir / "sample_C1_T0001.tif")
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
@pytest.mark.unit
def test_denoise_all_channels_task_forwards_perf_flags(tmp_path, monkeypatch):
    """New perf flags (cudnn_benchmark, use_bfloat16, compile_model, save_queue_depth)
    must reach the subprocess via the CLI argv."""

    captured: dict = {}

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

    class _FakeProc:
        def __init__(self, **kwargs) -> None:
            captured["args"] = kwargs.get("args")
            self.stdout = _FakeStdout()
            self.returncode = 0

        def poll(self):
            return 0 if self.stdout._done else None

    monkeypatch.setattr(subprocess, "Popen", lambda **kwargs: _FakeProc(**kwargs))

    out_dir = tmp_path / "out"
    denoise_parallel.denoise_all_channels_task(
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
        save_queue_depth=32,
        cudnn_benchmark=False,
        use_bfloat16=True,
        compile_model=True,
    )

    argv = captured["args"]
    # cudnn_benchmark is always present (string-valued so 'false' is explicit)
    assert "--cudnn_benchmark" in argv
    assert argv[argv.index("--cudnn_benchmark") + 1] == "false"
    # use_bfloat16 / compile_model are bare flags (only present when True)
    assert "--use_bfloat16" in argv
    assert "--compile_model" in argv
    # save_queue_depth flows through only when > 0
    assert "--save_queue_depth" in argv
    assert argv[argv.index("--save_queue_depth") + 1] == "32"


@pytest.mark.unit
@pytest.mark.parametrize(("mode", "forwarded"), [("selfcal", True), ("dynamic", False)])
def test_denoise_all_channels_task_forwards_the_selfcal_reference_tp_only_for_selfcal(
    tmp_path, monkeypatch, mode, forwarded
):
    """The runner refuses --selfcal_reference_tp outside --mode selfcal, so only selfcal may pass it."""
    captured: dict = {}

    class _FakeStdout:
        def readline(self) -> str:
            return ""

        def close(self) -> None:
            return None

    class _FakeProc:
        def __init__(self, **kwargs) -> None:
            captured["args"] = kwargs.get("args")
            self.stdout = _FakeStdout()
            self.returncode = 0

        def poll(self):
            return 0

    monkeypatch.setattr(subprocess, "Popen", lambda **kwargs: _FakeProc(**kwargs))

    denoise_parallel.denoise_all_channels_task(
        raw_path=str(tmp_path),
        output_dir=str(tmp_path / "out"),
        channels=[0],
        tp_start=1,
        tp_end=1,
        mode=mode,
        norm="percentile",
        p_low=1.0,
        p_high=99.0,
        channel_params={},
        cp3_python=sys.executable,
        selfcal_reference_tp=102,
    )

    argv = captured["args"]
    assert ("--selfcal_reference_tp" in argv) is forwarded
    if forwarded:
        assert argv[argv.index("--selfcal_reference_tp") + 1] == "102"


@pytest.mark.unit
def test_denoise_all_channels_task_omits_perf_flags_when_default(tmp_path, monkeypatch):
    """Default perf flag values should not pollute the CLI:
    use_bfloat16=False and compile_model=False are bare flags, omitted when False;
    save_queue_depth=0 means 'auto' and should not be forwarded.
    cudnn_benchmark, being string-valued, is always present."""

    captured: dict = {}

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

    class _FakeProc:
        def __init__(self, **kwargs) -> None:
            captured["args"] = kwargs.get("args")
            self.stdout = _FakeStdout()
            self.returncode = 0

        def poll(self):
            return 0 if self.stdout._done else None

    monkeypatch.setattr(subprocess, "Popen", lambda **kwargs: _FakeProc(**kwargs))

    out_dir = tmp_path / "out"
    denoise_parallel.denoise_all_channels_task(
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

    argv = captured["args"]
    assert "--use_bfloat16" not in argv
    assert "--compile_model" not in argv
    assert "--save_queue_depth" not in argv
    assert "--cudnn_benchmark" in argv
    assert argv[argv.index("--cudnn_benchmark") + 1] == "true"


@pytest.mark.unit
def test_denoise_all_channels_task_drops_bfloat16_when_tensorrt_enabled(tmp_path, monkeypatch):
    """bf16 + TensorRT crashes the runner, so TensorRT wins and --use_bfloat16 is not forwarded."""

    captured: dict = {}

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

    class _FakeProc:
        def __init__(self, **kwargs) -> None:
            captured["args"] = kwargs.get("args")
            self.stdout = _FakeStdout()
            self.returncode = 0

        def poll(self):
            return 0 if self.stdout._done else None

    monkeypatch.setattr(subprocess, "Popen", lambda **kwargs: _FakeProc(**kwargs))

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
        use_bfloat16=True,
        use_tensorrt=True,
    )

    argv = captured["args"]
    assert "--use_tensorrt" in argv
    assert "--use_bfloat16" not in argv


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
def test_denoise_all_channels_task_timeout_with_all_files_reports_success(tmp_path, monkeypatch):
    """A subprocess that hangs during shutdown but wrote all files must report success,
    not a false failure — see denoise_parallel.py timeout branch."""
    import time as _time

    input_dir = tmp_path / "sample_S0"
    input_dir.mkdir(parents=True)
    out_dir = tmp_path / "out"
    out_dir.mkdir(parents=True)

    channels = [0, 1]
    tp = 1
    outputs = [
        out_dir / denoise_parallel.get_expected_output_filename(str(input_dir), ch, tp, scene_idx=None)
        for ch in channels
    ]

    killed: dict[str, bool] = {"called": False}

    class _HangStdout:
        def readline(self):
            return ""

        def close(self):
            return None

    class _HangProc:
        def __init__(self, **_kwargs):
            for output in outputs:  # written by this run, before it hangs on shutdown
                output.touch()
            self.stdout = _HangStdout()
            self.returncode = -9  # set once killed

        def poll(self):
            return None if not killed["called"] else self.returncode

        def kill(self):
            killed["called"] = True

        def wait(self, timeout=None):
            return self.returncode

    monkeypatch.setattr(subprocess, "Popen", lambda **kwargs: _HangProc(**kwargs))

    real_time = _time.time
    t0 = real_time()
    time_calls = {"n": 0}

    def fake_time():
        time_calls["n"] += 1
        # First call establishes start_time; subsequent calls jump far past the timeout
        return t0 if time_calls["n"] == 1 else t0 + 10_000

    monkeypatch.setattr(_time, "time", fake_time)

    exit_code, message, n_processed = denoise_parallel.denoise_all_channels_task(
        raw_path=str(input_dir),
        output_dir=str(out_dir),
        channels=channels,
        tp_start=tp,
        tp_end=tp,
        mode="constant",
        norm="none",
        p_low=1.0,
        p_high=99.0,
        channel_params={0: (1000, 0.0, 1.0), 1: (1000, 0.0, 1.0)},
        cp3_python=sys.executable,
    )

    assert killed["called"], "subprocess.kill() must be invoked when timeout fires"
    assert exit_code == 0, f"Timeout with all files on disk must report success; got {exit_code}: {message}"
    assert n_processed == len(channels), f"Expected {len(channels)} files processed, got {n_processed}"
    assert "hung on shutdown" in message


@pytest.mark.unit
def test_denoise_cp3_parallel_missing_env_type_falls_back_to_conda(tmp_path, monkeypatch):
    """Backward compat: params that omit cp3_env_type but provide cp3_env_name
    must still resolve via conda, not hit the hard-error branch."""
    input_dir = tmp_path / "input"
    input_dir.mkdir(parents=True)
    _finished_tiff(input_dir / "sample_C0_T0001.tif")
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


@pytest.mark.unit
def test_denoise_cp3_parallel_preserves_user_range_when_tail_already_done(tmp_path, monkeypatch):
    """When the highest requested timepoint is already on disk from a prior run,
    the global tp_end forwarded to the subprocess must remain the user-requested
    end (300), not max(filtered_list) which would shrink to 299.

    Regression test for the "stopped denoise at 299 not 300" bug.
    """
    input_dir = tmp_path / "input"
    input_dir.mkdir(parents=True)
    for t in range(1, 301):
        _finished_tiff(input_dir / f"sample_C0_T{t:04d}.tif")

    # Simulate a prior partial run: TP 300 is the only one already on disk; the
    # gap to fill is TPs 1..299. Before the fix, max(filtered) shrinks tp_end
    # to 299 and the runner would never re-consider 300.
    output_dir = tmp_path / "out"
    output_dir.mkdir(parents=True)
    _finished_tiff(output_dir / "sample_C0_T0300.tif")

    captured: dict = {}

    def fake_all_channels_task(**kwargs):
        captured.update(kwargs)
        return 0, "ok", 1

    monkeypatch.setattr(denoise_parallel, "denoise_all_channels_task", fake_all_channels_task)
    monkeypatch.setattr(denoise_parallel, "_resolve_conda_env_name", lambda env_name: (env_name, False))

    params = {
        "denoise_method": "constant",
        "denoise_channels": "0",
        "tp_range": "1-300",
        "denoise_eval_mode": "3d",
        "gpu_workers": 4,
        "gpu_slots_per_device": 1,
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
        gpu_devices=[0],
    )

    assert exit_code == 0
    assert captured["tp_start"] == 1
    assert captured["tp_end"] == 300, (
        "tp_end must remain user-requested 300 even though the only missing "
        "TPs are 1..299 — otherwise a partial completion at the tail makes the "
        "high TP unreachable on subsequent runs."
    )
    assert captured["channel_tasks"] == {0: list(range(1, 300))}


@pytest.mark.unit
def test_denoise_cp3_parallel_handles_non_contiguous_missing_tps(tmp_path, monkeypatch):
    """Sparse missing TPs (e.g. only TP 50 and TP 200 missing in a 1-300 range)
    must be forwarded as an explicit (ch, tp) task set so the subprocess
    processes both — not just the run between them.
    """
    input_dir = tmp_path / "input"
    input_dir.mkdir(parents=True)
    for t in range(1, 301):
        _finished_tiff(input_dir / f"sample_C0_T{t:04d}.tif")

    output_dir = tmp_path / "out"
    output_dir.mkdir(parents=True)
    for t in range(1, 301):
        if t in (50, 200):
            continue
        _finished_tiff(output_dir / f"sample_C0_T{t:04d}.tif")

    captured: dict = {}

    def fake_all_channels_task(**kwargs):
        captured.update(kwargs)
        return 0, "ok", 2

    monkeypatch.setattr(denoise_parallel, "denoise_all_channels_task", fake_all_channels_task)
    monkeypatch.setattr(denoise_parallel, "_resolve_conda_env_name", lambda env_name: (env_name, False))

    params = {
        "denoise_method": "constant",
        "denoise_channels": "0",
        "tp_range": "1-300",
        "denoise_eval_mode": "3d",
        "gpu_workers": 4,
        "gpu_slots_per_device": 1,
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
        gpu_devices=[0],
    )

    assert exit_code == 0
    assert captured["tp_start"] == 1
    assert captured["tp_end"] == 300
    assert captured["channel_tasks"] == {0: [50, 200]}


@pytest.mark.unit
def test_denoise_all_channels_task_writes_tasks_file_and_passes_arg(tmp_path, monkeypatch):
    """When channel_tasks is provided, denoise_all_channels_task must pass
    --tasks_file <path> to the subprocess pointing at a JSON sidecar that
    enumerates the explicit (ch, tp) work set."""

    captured: dict = {}
    captured_tasks_payload: dict = {}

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

    class _FakeProc:
        def __init__(self, **kwargs) -> None:
            captured["args"] = kwargs.get("args")
            # Read the tasks-file BEFORE the parent's cleanup pass deletes it.
            argv = kwargs.get("args") or []
            if "--tasks_file" in argv:
                import json as _json

                tf = Path(argv[argv.index("--tasks_file") + 1])
                if tf.exists():
                    captured_tasks_payload.update(_json.loads(tf.read_text()))
            self.stdout = _FakeStdout()
            self.returncode = 0

        def poll(self):
            return 0 if self.stdout._done else None

    monkeypatch.setattr(subprocess, "Popen", lambda **kwargs: _FakeProc(**kwargs))

    out_dir = tmp_path / "out"
    out_dir.mkdir(parents=True)

    denoise_parallel.denoise_all_channels_task(
        raw_path=str(tmp_path),
        output_dir=str(out_dir),
        channels=[0, 1],
        tp_start=1,
        tp_end=300,
        mode="dynamic",
        norm="percentile",
        p_low=1.0,
        p_high=99.0,
        channel_params={},
        cp3_python=sys.executable,
        channel_tasks={0: [50, 300], 1: [50, 300]},
    )

    argv = captured["args"]
    assert "--tasks_file" in argv, "expected --tasks_file to be forwarded"
    idx = argv.index("--tasks_file")
    tasks_path = Path(argv[idx + 1])
    assert tasks_path.name.startswith(".denoise_tasks_")

    # tp_start/tp_end still mirror the requested range.
    assert "--tp_start" in argv and argv[argv.index("--tp_start") + 1] == "1"
    assert "--tp_end" in argv and argv[argv.index("--tp_end") + 1] == "300"

    # The sidecar payload must enumerate the exact (ch, tp) pairs we requested.
    pairs = {tuple(p) for p in captured_tasks_payload["tasks"]}
    assert pairs == {(0, 50), (0, 300), (1, 50), (1, 300)}


@pytest.mark.unit
def test_denoise_all_channels_task_skips_tasks_file_when_not_provided(tmp_path, monkeypatch):
    """Without channel_tasks, no tasks-file argument should be emitted — preserves
    backward compatibility for callers that haven't migrated yet."""

    captured: dict = {}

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

    class _FakeProc:
        def __init__(self, **kwargs) -> None:
            captured["args"] = kwargs.get("args")
            self.stdout = _FakeStdout()
            self.returncode = 0

        def poll(self):
            return 0 if self.stdout._done else None

    monkeypatch.setattr(subprocess, "Popen", lambda **kwargs: _FakeProc(**kwargs))

    out_dir = tmp_path / "out"
    out_dir.mkdir(parents=True)

    denoise_parallel.denoise_all_channels_task(
        raw_path=str(tmp_path),
        output_dir=str(out_dir),
        channels=[0],
        tp_start=1,
        tp_end=10,
        mode="dynamic",
        norm="percentile",
        p_low=1.0,
        p_high=99.0,
        channel_params={},
        cp3_python=sys.executable,
    )

    argv = captured["args"]
    assert "--tasks_file" not in argv


# ---------------------------------------------------------------------------
# Progress / stall watchdog helpers
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_parse_progress_count_extracts_completed():
    """parse_progress_count pulls the cumulative completed= count from a heartbeat."""
    line = "[gpu0] heartbeat: completed=16/0 writes=16/16 pending_writes=0 avg_eval_s=107.56"
    assert denoise_parallel.parse_progress_count(line) == 16


@pytest.mark.unit
def test_parse_progress_count_returns_none_without_count():
    """Lines without a completed= token yield None."""
    assert denoise_parallel.parse_progress_count("[CP3 Runner] Loading models...") is None


@pytest.mark.unit
def test_detect_progress_increment_resets_and_tracks():
    """An increasing completed= count is progress and updates the tracked value."""
    made, last = denoise_parallel.detect_progress("completed=5", 3)
    assert made is True
    assert last == 5


@pytest.mark.unit
def test_detect_progress_repeated_heartbeat_is_not_progress():
    """A heartbeat repeating the same count is NOT progress (so a hang is caught)."""
    made, last = denoise_parallel.detect_progress("completed=5", 5)
    assert made is False
    assert last == 5


@pytest.mark.unit
def test_detect_progress_progress_line_counts():
    """A fresh [Progress] line counts as progress even without a completed= token."""
    made, last = denoise_parallel.detect_progress("[Progress] 5/? T=181 C=1 | 0.0 tp/s", 4)
    assert made is True
    assert last == 4


@pytest.mark.unit
def test_should_abort_on_stall():
    """No progress for longer than stall_timeout_s aborts with a stall reason."""
    abort, reason = denoise_parallel.should_abort_subprocess(
        now=2000.0, last_progress_time=0.0, start_time=0.0, stall_timeout_s=1800.0
    )
    assert abort is True
    assert "no progress" in reason


@pytest.mark.unit
def test_should_not_abort_while_progressing():
    """A job that advanced recently is never aborted, even after a long runtime."""
    abort, reason = denoise_parallel.should_abort_subprocess(
        now=100_000.0, last_progress_time=99_500.0, start_time=0.0, stall_timeout_s=1800.0
    )
    assert abort is False
    assert reason == ""


@pytest.mark.unit
def test_should_abort_on_absolute_ceiling_when_enabled():
    """When max_runtime_s>0, exceeding it aborts even if progress is recent."""
    abort, reason = denoise_parallel.should_abort_subprocess(
        now=5000.0,
        last_progress_time=4999.0,
        start_time=0.0,
        stall_timeout_s=1800.0,
        max_runtime_s=4000.0,
    )
    assert abort is True
    assert "max runtime" in reason


@pytest.mark.unit
def test_progressing_stream_survives_beyond_old_fixed_budget(tmp_path, monkeypatch):
    """A subprocess emitting steady progress for far longer than the old
    num_timepoints*30s budget must run to completion, not be killed."""
    import time as _time

    out_dir = tmp_path / "out"
    out_dir.mkdir(parents=True)
    # The run writes every expected output, so verification reports success.
    output = out_dir / denoise_parallel.get_expected_output_filename(str(tmp_path), 0, 1, scene_idx=None)

    class _ProgressStdout:
        def __init__(self):
            # Two slow heartbeats that DO advance completed=, then EOF.
            self._lines = [
                "[gpu0] heartbeat: completed=1/0 writes=1/1 pending_writes=0\n",
                "[gpu0] heartbeat: completed=2/0 writes=2/2 pending_writes=0\n",
                "",
            ]
            self._idx = 0

        def readline(self):
            if self._idx >= len(self._lines):
                return ""
            line = self._lines[self._idx]
            self._idx += 1
            return line

        def close(self):
            return None

    class _ProgressProc:
        def __init__(self, **_kwargs):
            output.touch()
            self.stdout = _ProgressStdout()
            self.returncode = 0

        def poll(self):
            return 0 if self.stdout._idx >= len(self.stdout._lines) else None

        def kill(self):  # pragma: no cover - must never be called in this test
            raise AssertionError("progressing subprocess must not be killed")

        def wait(self, timeout=None):  # pragma: no cover - kill not expected
            return self.returncode

    monkeypatch.setattr(subprocess, "Popen", lambda **kwargs: _ProgressProc(**kwargs))

    # Advance wall clock 1000s per readline so each step is well past the old
    # 30s/timepoint budget, yet within the 1800s stall window per step.
    t0 = _time.time()
    counter = {"n": 0}

    def fake_time():
        counter["n"] += 1
        return t0 + counter["n"] * 1000.0

    monkeypatch.setattr(_time, "time", fake_time)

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

    assert exit_code == 0


@pytest.mark.unit
def test_denoise_cp3_parallel_autotune_reduces_oversubscribed_slots(tmp_path, monkeypatch):
    """When the VRAM-aware autotuner says the device can't hold the requested
    slots, gpu_slots is reduced to the tuned value (the over-scheduled fallback)."""
    input_dir = tmp_path / "input"
    input_dir.mkdir(parents=True)
    for t in range(1, 33):
        _finished_tiff(input_dir / f"sample_C0_T{t:04d}.tif")

    output_dir = tmp_path / "out"
    captured: dict = {}

    def fake_all_channels_task(**kwargs):
        captured.update(kwargs)
        return 0, "ok", 1

    monkeypatch.setattr(denoise_parallel, "denoise_all_channels_task", fake_all_channels_task)
    monkeypatch.setattr(denoise_parallel, "_resolve_conda_env_name", lambda env_name: (env_name, False))
    # Simulate a VRAM-constrained device: only 2 slots fit despite 8 requested.
    monkeypatch.setattr(
        "bfs2.utils.gpu_scheduler.autotune_gpu_slots_per_device",
        lambda requested_slots, n_workers=None, device=None, vram_per_slot_gb=8.0: 2,
    )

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
    assert captured["gpu_slots"] == 2


@pytest.mark.unit
def test_denoise_cp3_parallel_forwards_watchdog_params(tmp_path, monkeypatch):
    """Watchdog knobs from params reach denoise_all_channels_task."""
    input_dir = tmp_path / "input"
    input_dir.mkdir(parents=True)
    for t in range(1, 9):
        _finished_tiff(input_dir / f"sample_C0_T{t:04d}.tif")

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
        "tp_range": "1-8",
        "denoise_eval_mode": "3d",
        "gpu_workers": 4,
        "gpu_slots_per_device": 1,
        "denoise_stall_timeout_s": 1234,
        "denoise_max_runtime_s": 9999,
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
        gpu_devices=[0],
    )

    assert exit_code == 0
    assert captured["stall_timeout_s"] == 1234.0
    assert captured["max_runtime_s"] == 9999.0


@pytest.mark.unit
def test_resolve_device_isolation_single_gpu_pins_and_remaps():
    """A single physical GPU id pins via CUDA_VISIBLE_DEVICES and remaps --device to 0."""
    device_arg, visible = denoise_parallel.resolve_device_isolation("1")
    assert device_arg == "0"
    assert visible == "1"


@pytest.mark.unit
def test_resolve_device_isolation_single_gpu_zero():
    """GPU 0 still gets isolated (visible='0', remapped to 0)."""
    device_arg, visible = denoise_parallel.resolve_device_isolation("0")
    assert device_arg == "0"
    assert visible == "0"


@pytest.mark.unit
def test_resolve_device_isolation_multi_gpu_passes_through():
    """A multi-GPU list keeps legacy behavior: no isolation, list passed through."""
    device_arg, visible = denoise_parallel.resolve_device_isolation("0,1")
    assert device_arg == "0,1"
    assert visible is None


@pytest.mark.unit
def test_resolve_device_isolation_none_is_noop():
    """Unset device leaves both unset."""
    assert denoise_parallel.resolve_device_isolation(None) == (None, None)


@pytest.mark.unit
def test_resolve_device_isolation_strips_whitespace():
    """Whitespace around a single id is tolerated."""
    assert denoise_parallel.resolve_device_isolation(" 1 ") == ("0", "1")


@pytest.mark.unit
def test_resolve_device_isolation_single_gpu_maps_through_a_single_gpu_parent():
    """Parent started with CUDA_VISIBLE_DEVICES=1: its logical GPU 0 is physical GPU 1."""
    assert denoise_parallel.resolve_device_isolation("0", "1") == ("0", "1")


@pytest.mark.unit
def test_resolve_device_isolation_single_gpu_maps_through_a_multi_gpu_parent():
    """Parent with CUDA_VISIBLE_DEVICES=2,3: its logical GPU 1 is physical GPU 3."""
    assert denoise_parallel.resolve_device_isolation("1", "2,3") == ("0", "3")


@pytest.mark.unit
def test_resolve_device_isolation_single_gpu_outside_the_parent_restriction_raises():
    """A gpu_device the parent cannot see must not silently run on another job's GPU."""
    with pytest.raises(ValueError, match="GPU 1 is not visible"):
        denoise_parallel.resolve_device_isolation("1", "1")


@pytest.mark.unit
def test_resolve_device_isolation_multi_gpu_keeps_the_parent_restriction():
    """No pinning means the child keeps the inherited variable, so --device ids stay logical."""
    assert denoise_parallel.resolve_device_isolation("0,1", "2,3") == ("0,1", None)


@pytest.mark.unit
def test_denoise_all_channels_task_pins_single_gpu_via_cuda_visible_devices(tmp_path, monkeypatch):
    """Sharded single-GPU launch sets CUDA_VISIBLE_DEVICES and remaps --device to 0."""
    captured: dict = {}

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

    class _FakeProc:
        def __init__(self, **kwargs) -> None:
            captured["args"] = kwargs.get("args")
            captured["env"] = kwargs.get("env")
            self.stdout = _FakeStdout()
            self.returncode = 0

        def poll(self):
            return 0 if self.stdout._done else None

    monkeypatch.setattr(subprocess, "Popen", lambda **kwargs: _FakeProc(**kwargs))
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)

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
        gpu_device="1",
    )

    argv = captured["args"]
    assert "--device" in argv
    assert argv[argv.index("--device") + 1] == "0"
    assert captured["env"].get("CUDA_VISIBLE_DEVICES") == "1"


@pytest.mark.unit
def test_denoise_all_channels_task_pins_the_physical_gpu_under_a_parent_restriction(tmp_path, monkeypatch):
    """Parent with CUDA_VISIBLE_DEVICES=2,3 and gpu_device=1 must pin the child to physical GPU 3."""
    captured: dict = {}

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

    class _FakeProc:
        def __init__(self, **kwargs) -> None:
            captured["args"] = kwargs.get("args")
            captured["env"] = kwargs.get("env")
            self.stdout = _FakeStdout()
            self.returncode = 0

        def poll(self):
            return 0 if self.stdout._done else None

    monkeypatch.setattr(subprocess, "Popen", lambda **kwargs: _FakeProc(**kwargs))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,3")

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
        gpu_device="1",
    )

    argv = captured["args"]
    assert argv[argv.index("--device") + 1] == "0"
    assert captured["env"].get("CUDA_VISIBLE_DEVICES") == "3"


@pytest.mark.unit
def test_denoise_all_channels_task_invisible_gpu_fails_before_writing_sidecars(tmp_path, monkeypatch):
    """A gpu_device the parent cannot see must raise before any .denoise_*.json sidecar exists.

    The sidecars are removed in the launch's own ``finally``, which an earlier raise never reaches.
    """
    out = tmp_path / "out"
    monkeypatch.setattr(subprocess, "Popen", lambda **kwargs: pytest.fail("subprocess must not start"))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")

    with pytest.raises(ValueError, match="GPU 1 is not visible"):
        denoise_parallel.denoise_all_channels_task(
            raw_path=str(tmp_path),
            output_dir=str(out),
            channels=[0],
            tp_start=1,
            tp_end=1,
            mode="dynamic",
            norm="percentile",
            p_low=1.0,
            p_high=99.0,
            channel_params={},
            cp3_python=sys.executable,
            gpu_device="1",
            channel_tasks={0: [1]},
            scene_manifest=[{"raw_path": "a", "output_dir": "a"}, {"raw_path": "b", "output_dir": "b"}],
        )

    assert not out.exists() or list(out.glob(".denoise_*.json")) == []


@pytest.mark.unit
def test_denoise_all_channels_task_multi_gpu_does_not_pin(tmp_path, monkeypatch):
    """Non-sharded multi-GPU launch passes the list through and keeps the inherited CUDA_VISIBLE_DEVICES."""
    captured: dict = {}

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

    class _FakeProc:
        def __init__(self, **kwargs) -> None:
            captured["args"] = kwargs.get("args")
            captured["env"] = kwargs.get("env")
            self.stdout = _FakeStdout()
            self.returncode = 0

        def poll(self):
            return 0 if self.stdout._done else None

    monkeypatch.setattr(subprocess, "Popen", lambda **kwargs: _FakeProc(**kwargs))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3")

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
        gpu_device="0,1",
    )

    argv = captured["args"]
    assert argv[argv.index("--device") + 1] == "0,1"
    # The child keeps the restriction its parent ran under; deleting it would expose every GPU.
    assert captured["env"].get("CUDA_VISIBLE_DEVICES") == "0,1,2,3"


@pytest.mark.unit
def test_plan_gpu_slots_keeps_slots_when_each_slot_has_work():
    """A slot only needs one task to overlap eval with the next task's I/O, so
    slots are preserved as long as tasks_per_gpu >= requested slots."""
    # 2 FL channels x 1 tp on a single GPU → 2 tasks, 2 slots stay put (the old
    # `>= slots * 2` rule collapsed this to 1 and idled the GPU between evals).
    assert denoise_parallel.plan_gpu_slots_for_workload(2, 1, 2) == 2
    # Plenty of work: keep the full requested slot count.
    assert denoise_parallel.plan_gpu_slots_for_workload(4, 1, 26) == 4
    assert denoise_parallel.plan_gpu_slots_for_workload(8, 2, 32) == 8


@pytest.mark.unit
def test_plan_gpu_slots_shrinks_only_when_tasks_below_slots():
    """When a GPU has fewer tasks than slots, shrink to what it can keep busy."""
    # 1 task per GPU can't overlap anything → single slot.
    assert denoise_parallel.plan_gpu_slots_for_workload(4, 1, 1) == 1
    # 3 tasks split over 2 GPUs → 1 task/GPU → 1 slot.
    assert denoise_parallel.plan_gpu_slots_for_workload(4, 2, 3) == 1
    # 6 tasks split over 2 GPUs → 3 task/GPU → capped at 3 of the 4 requested.
    assert denoise_parallel.plan_gpu_slots_for_workload(4, 2, 6) == 3


@pytest.mark.unit
def test_plan_gpu_slots_floors_and_handles_degenerate_inputs():
    """Never returns below 1; tolerates zero/negative gpu counts and tasks."""
    assert denoise_parallel.plan_gpu_slots_for_workload(1, 1, 0) == 1
    assert denoise_parallel.plan_gpu_slots_for_workload(4, 0, 8) == 4  # n_gpus floored to 1
    assert denoise_parallel.plan_gpu_slots_for_workload(0, 1, 100) == 1  # slots floored to 1
    assert denoise_parallel.plan_gpu_slots_for_workload(4, 2, 0) == 1


@pytest.mark.unit
def test_denoise_cp3_parallel_keeps_slots_for_two_channel_single_scene(tmp_path, monkeypatch):
    """A single-scene 2-FL-channel batch (2 tasks on one GPU) must keep 2 slots
    so the GPU overlaps eval with I/O instead of idling. Previously the
    `tasks_per_gpu >= slots * 2` rule collapsed this to 1 slot."""
    input_dir = tmp_path / "sample_S0"
    input_dir.mkdir(parents=True)
    for ch in (0, 1):
        _finished_tiff(input_dir / f"sample_S0_C{ch}_T0001.tif")

    output_dir = tmp_path / "out"
    captured: dict = {}

    def fake_all_channels_task(**kwargs):
        captured.update(kwargs)
        return 0, "ok", 1

    monkeypatch.setattr(denoise_parallel, "denoise_all_channels_task", fake_all_channels_task)
    monkeypatch.setattr(denoise_parallel, "_resolve_conda_env_name", lambda env_name: (env_name, False))
    monkeypatch.setattr(
        "bfs2.utils.gpu_scheduler.autotune_gpu_slots_per_device",
        lambda requested_slots, n_workers=None, device=None, vram_per_slot_gb=8.0: requested_slots,
    )

    params = {
        "denoise_method": "constant",
        "denoise_channels": "0,1",
        "tp_range": "1",
        "denoise_eval_mode": "3d",
        "gpu_workers": 4,
        "gpu_slots_per_device": 2,
        "const_ch0_raw_max": 650,
        "const_ch1_raw_max": 650,
        "cp3_env_type": "conda",
    }

    exit_code, _ = denoise_parallel.denoise_cp3_parallel(
        raw_path=str(input_dir),
        output_dir=str(output_dir),
        params=params,
        scene_idx=0,
        gpu_devices=[0],
    )

    assert exit_code == 0
    assert captured["gpu_slots"] == 2, f"2 tasks on 1 GPU should keep 2 slots, got {captured['gpu_slots']}"


import pytest


def _finished_tiff(path) -> None:
    """Write a tiny finished TIFF stack: skip-if-exists now opens an existing output before trusting it."""
    import numpy as np
    import tifffile

    tifffile.imwrite(path, np.zeros((2, 4, 4), dtype=np.uint16))


@pytest.mark.unit
def test_role_raw_max_mult_derives_from_channel_roles():
    """dynamic/selfcal raw_max mult is derived from nuclei_channel_index/cyto_channel_index (matching
    the two-pass recast) so a bat-built param file needs no per-index dyn_ch mults."""
    from bfs2.preprocessing.denoise_parallel import _role_raw_max_mult

    params = {"nuclei_channel_index": "1", "cyto_channel_index": "0"}
    assert _role_raw_max_mult(0, params) == pytest.approx(5.87)  # cyto
    assert _role_raw_max_mult(1, params) == pytest.approx(3.13)  # nuclei
    assert _role_raw_max_mult(3, params) == pytest.approx(3.13)  # other FL channel
    assert _role_raw_max_mult(0, {}) == pytest.approx(3.13)  # no roles -> default


@pytest.mark.unit
def test_role_raw_max_mult_respects_swapped_role_indices():
    """If the dataset's roles are swapped (cyto=1, nuclei=0), the mult follows the ROLE, not a fixed
    index — which is the whole point of letting the bats map channel names to indices."""
    from bfs2.preprocessing.denoise_parallel import _role_raw_max_mult

    params = {"nuclei_channel_index": "0", "cyto_channel_index": "1"}
    assert _role_raw_max_mult(0, params) == pytest.approx(3.13)  # nuclei now ch0
    assert _role_raw_max_mult(1, params) == pytest.approx(5.87)  # cyto now ch1


class _ScriptedStdout:
    """Feed a fixed list of subprocess stdout lines, then EOF."""

    def __init__(self, lines: list[str]) -> None:
        self._lines = list(lines)

    def readline(self) -> str:
        return self._lines.pop(0) if self._lines else ""

    def close(self) -> None:
        return None

    @property
    def drained(self) -> bool:
        return not self._lines


def _scripted_proc(monkeypatch, lines: list[str], returncode: int = 0):
    class _FakeProc:
        def __init__(self, **kwargs) -> None:
            self.stdout = _ScriptedStdout(lines)
            self.returncode = returncode

        def poll(self):
            return self.returncode if self.stdout.drained else None

    monkeypatch.setattr(subprocess, "Popen", lambda **kwargs: _FakeProc(**kwargs))


def _run_task(tmp_path, out_dir):
    return denoise_parallel.denoise_all_channels_task(
        raw_path=str(tmp_path / "sample.nd2"),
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


@pytest.mark.unit
@pytest.mark.parametrize("produce_output", [False, True])
def test_denoise_all_channels_task_reports_through_logging_not_print(
    tmp_path, monkeypatch, caplog, capsys, produce_output
):
    """Progress and subprocess-failure output must go through `logger`, not `print`.

    Bare `print()` in library code bypasses the structured logger: the lines
    never reach the JSONL run log, carry no level/context, and cannot be
    silenced or raised to DEBUG by the console-level control. Both the success
    and the no-output-files branches emitted such prints.
    """
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    _scripted_proc(monkeypatch, ["[CP3 Runner] boom: CUDA error\n"])

    if produce_output:
        output = out_dir / denoise_parallel.get_expected_output_filename(str(tmp_path / "sample.nd2"), 0, 1, None)
        scripted = subprocess.Popen

        def launch_and_write(**kwargs):
            proc = scripted(**kwargs)
            output.write_bytes(b"")  # written by this run
            return proc

        monkeypatch.setattr(subprocess, "Popen", launch_and_write)

    with caplog.at_level("INFO", logger="bfs2.preprocessing.denoise_parallel"):
        rc, _msg, files_found = _run_task(tmp_path, out_dir)

    text = "\n".join(r.getMessage() for r in caplog.records)
    stdout = capsys.readouterr().out

    # The per-task progress banner is logged, never printed.
    assert "sharded timepoints with" in text
    assert "sharded timepoints with" not in stdout

    if produce_output:
        assert rc == 0 and files_found == 1
        assert "output files verified" in text
        assert "files completed" not in stdout
    else:
        assert rc == 1 and files_found == 0
        # The captured subprocess tail is the only diagnostic for this failure —
        # it must be an ERROR record, not a bare stdout write.
        assert "Subprocess output:" in text
        assert any(r.levelname == "ERROR" and "Subprocess output:" in r.getMessage() for r in caplog.records)
        assert "Subprocess output:" not in stdout


def _recast_scene(folder, outputs, channels=(0, 1)):
    """A scene folder holding denoised outputs ``[(ch, tp), ...]`` and a recast for ``channels``."""
    import json

    from bfs2.preprocessing.denoise_cp3_runner import SELFCAL_SIDECAR

    folder.mkdir(parents=True, exist_ok=True)
    for ch, tp in outputs:
        _finished_tiff(folder / f"img_C{ch}_T{tp:04d}.tif")
    sidecar = folder / SELFCAL_SIDECAR
    sidecar.write_text(json.dumps({str(ch): {"raw_max": 100.0 + ch} for ch in channels}), encoding="utf-8")
    return sidecar


def _recast_channels(sidecar):
    import json

    return sorted(json.loads(sidecar.read_text(encoding="utf-8"))) if sidecar.exists() else None


@pytest.mark.unit
def test_a_partial_rerun_keeps_the_timelapse_recast_of_the_timepoints_it_leaves(tmp_path):
    """Rerunning T1-T2 of a T1-T4 timelapse (skip-if-exists off) must not re-measure the recast:
    T3-T4 keep theirs, so the rerun timepoints would land on a different intensity range."""
    sidecar = _recast_scene(tmp_path / "s", [(0, t) for t in range(1, 5)] + [(1, 1), (1, 2)])
    dropped = denoise_parallel.discard_stale_selfcal_recasts([tmp_path / "s"], [0, 1], [1, 2], skip_existing=False)
    assert _recast_channels(sidecar) == ["0"], "channel 0 keeps T3-T4, so it keeps its recast"
    assert dropped == [f"{sidecar} channel 1"], "channel 1's every output is rewritten"


@pytest.mark.unit
def test_a_full_recompute_measures_every_recast_afresh(tmp_path):
    sidecar = _recast_scene(tmp_path / "s", [(0, 1), (0, 2), (1, 1), (1, 2)])
    denoise_parallel.discard_stale_selfcal_recasts([tmp_path / "s"], [0, 1], [1, 2], skip_existing=False)
    assert _recast_channels(sidecar) is None, "nothing survives, so the sidecar goes"


@pytest.mark.unit
def test_a_resume_keeps_the_recast_its_outputs_were_written_with(tmp_path):
    kept = _recast_scene(tmp_path / "kept" / "Denoised", [(0, 1)], channels=(0,))
    fresh = _recast_scene(tmp_path / "fresh", [], channels=(0,))
    dropped = denoise_parallel.discard_stale_selfcal_recasts(
        [tmp_path / "kept", tmp_path / "fresh"], [0], [1, 2], skip_existing=True
    )
    assert _recast_channels(kept) == ["0"], "outputs in Denoised/ count, like the pre-flight scan"
    assert _recast_channels(fresh) is None and dropped == [f"{fresh} channel 0"], "no output: nothing to match"


@pytest.mark.unit
def test_a_channel_this_run_does_not_process_keeps_its_recast(tmp_path):
    sidecar = _recast_scene(tmp_path / "s", [(0, 1)])
    denoise_parallel.discard_stale_selfcal_recasts([tmp_path / "s"], [0], [1], skip_existing=False)
    assert _recast_channels(sidecar) == ["1"]


@pytest.mark.unit
def test_discard_stale_selfcal_recasts_refuses_to_run_on_a_recast_it_cannot_update(tmp_path, monkeypatch):
    _recast_scene(tmp_path, [], channels=(0,))

    def locked(self, *args, **kwargs):
        raise PermissionError("in use")

    monkeypatch.setattr(Path, "unlink", locked)
    with pytest.raises(RuntimeError, match="Delete it by hand"):
        denoise_parallel.discard_stale_selfcal_recasts([tmp_path], [0], [1], skip_existing=False)


def _manifest_run(tmp_path, monkeypatch, timepoints_by_raw, tp_range=""):
    """Run a manifest batch (no tp_range by default); returns the exit code and every runner launch."""
    calls: list[dict] = []

    def fake_all_channels_task(**kwargs):
        calls.append(kwargs)
        return 0, "ok", 1

    monkeypatch.setattr(denoise_parallel, "denoise_all_channels_task", fake_all_channels_task)
    monkeypatch.setattr(denoise_parallel, "_resolve_conda_env_name", lambda env_name: (env_name, False))
    monkeypatch.setattr(denoise_parallel, "all_timepoints", lambda raw, scene: timepoints_by_raw[raw])
    monkeypatch.setattr(
        "bfs2.utils.gpu_scheduler.autotune_gpu_slots_per_device",
        lambda requested_slots, n_workers=None, device=None, vram_per_slot_gb=8.0: requested_slots,
    )
    params = {
        "denoise_method": "constant",
        "denoise_channels": "0",
        "tp_range": tp_range,
        "denoise_eval_mode": "3d",
        "const_ch0_raw_max": 650,
        "const_ch0_out_min": 0.055,
        "const_ch0_out_max": 1.0,
        "cp3_env_type": "conda",
    }
    manifest = [
        {"raw": raw, "out": str(tmp_path / f"out_{i}"), "scene_idx": 0} for i, raw in enumerate(timepoints_by_raw)
    ]
    exit_code, _ = denoise_parallel.denoise_cp3_parallel(
        raw_path=manifest[0]["raw"],
        output_dir=manifest[0]["out"],
        params=params,
        scene_idx=0,
        gpu_devices=[0],
        scene_manifest=manifest,
    )
    return exit_code, calls


@pytest.mark.unit
def test_a_batch_whose_scenes_differ_in_timepoints_runs_each_scene_on_its_own_plan(tmp_path, monkeypatch):
    """The batch read its timepoints from the first scene only, so a second scene with T1-T2 was cut to T1."""
    exit_code, calls = _manifest_run(tmp_path, monkeypatch, {"a.nd2": [1], "b.nd2": [1, 2]})
    assert exit_code == 0
    assert [(c["raw_path"], c.get("scene_manifest"), c["tp_start"], c["tp_end"]) for c in calls] == [
        ("a.nd2", None, 1, 1),
        ("b.nd2", None, 1, 2),
    ]


@pytest.mark.unit
def test_a_batch_whose_scenes_share_their_timepoints_stays_one_batch(tmp_path, monkeypatch):
    exit_code, calls = _manifest_run(tmp_path, monkeypatch, {"a.nd2": [1, 2], "b.nd2": [1, 2]})
    assert exit_code == 0 and len(calls) == 1 and len(calls[0]["scene_manifest"]) == 2


@pytest.mark.unit
def test_an_unreadable_scene_folder_stops_before_touching_its_recast(tmp_path, monkeypatch):
    """An unreadable folder must not read as "no output survives" and discard a recast still in use."""
    sidecar = _recast_scene(tmp_path / "s", [(0, 1)], channels=(0,))
    real_iterdir = Path.iterdir

    def flaky(self):
        if self == tmp_path / "s":
            raise OSError("the share dropped")
        return real_iterdir(self)

    monkeypatch.setattr(Path, "iterdir", flaky)
    with pytest.raises(RuntimeError, match="cannot tell which survive"):
        denoise_parallel.discard_stale_selfcal_recasts([tmp_path / "s"], [0], [1], skip_existing=False)
    assert _recast_channels(sidecar) == ["0"]


@pytest.mark.unit
def test_an_old_output_does_not_pass_for_a_rewrite_that_never_happened(tmp_path, monkeypatch):
    """With skip-if-exists off the old file is still there: a runner that exits 0 without rewriting
    it must not be reported as complete."""
    input_dir = tmp_path / "sample_S0"
    input_dir.mkdir()
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    old = out_dir / denoise_parallel.get_expected_output_filename(str(input_dir), 0, 1, scene_idx=None)
    old.touch()
    # written just before this run (inside any timestamp slack), and never rewritten by it

    def run(rewrite):
        class _Stdout:
            def readline(self):
                return ""

            def close(self):
                return None

        class _Runner:
            def __init__(self, **_kwargs):
                if rewrite:
                    # The runner writes the output during this run (a clearly later time, so the
                    # test does not depend on the filesystem's timestamp resolution).
                    later = old.stat().st_mtime_ns + 5_000_000_000
                    os.utime(old, ns=(later, later))
                self.stdout = _Stdout()
                self.returncode = 0

            def poll(self):
                return 0

            def wait(self, timeout=None):
                return 0

            def kill(self):
                return None

        monkeypatch.setattr(subprocess, "Popen", lambda **kwargs: _Runner(**kwargs))
        return denoise_parallel.denoise_all_channels_task(
            raw_path=str(input_dir),
            output_dir=str(out_dir),
            channels=[0],
            tp_start=1,
            tp_end=1,
            mode="constant",
            norm="none",
            p_low=1.0,
            p_high=99.0,
            channel_params={0: (1000, 0.0, 1.0)},
            cp3_python=sys.executable,
        )

    exit_code, message, n_processed = run(rewrite=False)
    assert exit_code != 0 and n_processed == 0, message
    exit_code, message, n_processed = run(rewrite=True)
    assert exit_code == 0 and n_processed == 1, message


@pytest.mark.unit
def test_an_output_whose_time_could_not_be_read_before_the_run_never_counts_as_rewritten(tmp_path, monkeypatch):
    input_dir = tmp_path / "sample_S0"
    input_dir.mkdir()
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    output = out_dir / denoise_parallel.get_expected_output_filename(str(input_dir), 0, 1, scene_idx=None)
    output.write_bytes(b"old")
    real_stat = Path.stat
    launched = {"yes": False}

    def stat_fails_before_launch(self, *args, **kwargs):
        if self == output and not launched["yes"]:
            raise PermissionError("locked by the share")
        return real_stat(self, *args, **kwargs)

    class _Stdout:
        def readline(self):
            return ""

        def close(self):
            return None

    class _Runner:
        def __init__(self, **_kwargs):
            launched["yes"] = True  # readable from here on, and never rewritten
            self.stdout = _Stdout()
            self.returncode = 0

        def poll(self):
            return 0

        def wait(self, timeout=None):
            return 0

        def kill(self):
            return None

    monkeypatch.setattr(Path, "stat", stat_fails_before_launch)
    monkeypatch.setattr(subprocess, "Popen", lambda **kwargs: _Runner(**kwargs))
    exit_code, message, n_processed = denoise_parallel.denoise_all_channels_task(
        raw_path=str(input_dir),
        output_dir=str(out_dir),
        channels=[0],
        tp_start=1,
        tp_end=1,
        mode="constant",
        norm="none",
        p_low=1.0,
        p_high=99.0,
        channel_params={0: (1000, 0.0, 1.0)},
        cp3_python=sys.executable,
    )
    assert exit_code != 0 and n_processed == 0, message


def _run_all_channels_task_argv(tmp_path, monkeypatch, **kwargs) -> list[str]:
    """Launch denoise_all_channels_task against a fake Popen and return the runner argv."""
    captured: dict = {}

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

    class _FakeProc:
        def __init__(self, **popen_kwargs) -> None:
            captured["args"] = popen_kwargs.get("args")
            self.stdout = _FakeStdout()
            self.returncode = 0

        def poll(self):
            return 0 if self.stdout._done else None

    monkeypatch.setattr(subprocess, "Popen", lambda **popen_kwargs: _FakeProc(**popen_kwargs))
    out_dir = tmp_path / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    denoise_parallel.denoise_all_channels_task(
        raw_path=str(tmp_path),
        output_dir=str(out_dir),
        channels=[0],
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
def test_denoise_all_channels_task_forwards_a_window_starting_at_t0000(tmp_path, monkeypatch):
    argv = _run_all_channels_task_argv(tmp_path, monkeypatch, tp_start=0, tp_end=9)
    assert argv[argv.index("--tp_start") + 1] == "0"
    assert argv[argv.index("--tp_end") + 1] == "9"


@pytest.mark.unit
def test_denoise_all_channels_task_forwards_no_window_when_none_requested(tmp_path, monkeypatch):
    """A 0-0 "no range" pair read as a real window once the runner stopped testing truthiness."""
    argv = _run_all_channels_task_argv(tmp_path, monkeypatch, tp_start=1, tp_end=5, forward_tp_range=False)
    assert "--tp_start" not in argv and "--tp_end" not in argv


@pytest.mark.unit
def test_denoise_cp3_parallel_forwards_a_window_on_a_series_staged_from_t0000(tmp_path, monkeypatch):
    """tp_range 1-3 over T0000..T0009 is filename T0000-T0002, and must reach the runner as a window."""
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    for t in range(10):
        _finished_tiff(input_dir / f"sample_C0_T{t:04d}.tif")
    captured: dict = {}

    def fake_all_channels_task(**kwargs):
        captured.update(kwargs)
        return 0, "ok", 3

    monkeypatch.setattr(denoise_parallel, "denoise_all_channels_task", fake_all_channels_task)
    monkeypatch.setattr(denoise_parallel, "_resolve_conda_env_name", lambda env_name: (env_name, False))
    params = {
        "denoise_method": "constant",
        "denoise_channels": "0",
        "tp_range": "1-3",
        "denoise_eval_mode": "3d",
        "const_ch0_raw_max": 200,
        "const_ch0_out_min": 0.05,
        "const_ch0_out_max": 1.5,
        "cp3_env_type": "conda",
    }
    exit_code, _ = denoise_parallel.denoise_cp3_parallel(
        raw_path=str(input_dir), output_dir=str(tmp_path / "out"), params=params, scene_idx=0, gpu_devices=[0]
    )
    assert exit_code == 0
    assert (captured["tp_start"], captured["tp_end"], captured["forward_tp_range"]) == (0, 2, True)


@pytest.mark.unit
def test_an_nd2_batch_with_no_range_forwards_no_window(tmp_path, monkeypatch):
    exit_code, calls = _manifest_run(tmp_path, monkeypatch, {"a.nd2": [1, 2], "b.nd2": [1, 2]})
    assert exit_code == 0 and len(calls) == 1
    assert calls[0]["forward_tp_range"] is False


@pytest.mark.unit
def test_an_nd2_batch_with_a_range_forwards_that_window(tmp_path, monkeypatch):
    exit_code, calls = _manifest_run(tmp_path, monkeypatch, {"a.nd2": [1, 2, 3], "b.nd2": [1, 2, 3]}, "2-3")
    assert exit_code == 0 and len(calls) == 1
    assert (calls[0]["tp_start"], calls[0]["tp_end"], calls[0]["forward_tp_range"]) == (2, 3, True)


@pytest.mark.unit
def test_denoise_all_channels_task_forwards_the_denoise_model(tmp_path, monkeypatch):
    """Without --denoise_model the runner loads its own default (denoise_cyto3) whatever the CSV says."""
    argv = _run_all_channels_task_argv(tmp_path, monkeypatch, tp_start=1, tp_end=1, denoise_model="denoise_nuclei")
    assert argv[argv.index("--denoise_model") + 1] == "denoise_nuclei"


@pytest.mark.unit
def test_denoise_cp3_parallel_forwards_the_denoise_model_to_every_gpu_shard(tmp_path, monkeypatch):
    """The sharded multi-GPU path launched one runner per GPU, none of them told which model to load."""
    import threading

    input_dir = tmp_path / "input"
    input_dir.mkdir()
    for t in range(1, 5):
        _finished_tiff(input_dir / f"sample_C0_T{t:04d}.tif")
    launched: list[list[str]] = []
    lock = threading.Lock()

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

    class _FakeProc:
        def __init__(self, **popen_kwargs) -> None:
            with lock:
                launched.append(list(popen_kwargs.get("args")))
            self.stdout = _FakeStdout()
            self.returncode = 0

        def poll(self):
            return 0 if self.stdout._done else None

    monkeypatch.setattr(subprocess, "Popen", lambda **popen_kwargs: _FakeProc(**popen_kwargs))
    params = {
        "cp3_python": sys.executable,
        "cp3_env_type": "venv",
        "denoise_model": "denoise_nuclei",
        "denoise_method": "constant",
        "denoise_channels": "0",
        "denoise_skip_if_exists": "False",
        "denoise_force_device_sharding": "true",
        "denoise_shard_min_tp": 1,
        "denoise_use_tensorrt": "false",
    }
    # The fake runner writes no outputs, so the run reports failure; only the launches matter here.
    denoise_parallel.denoise_cp3_parallel(
        raw_path=str(input_dir), output_dir=str(tmp_path / "out"), params=params, gpu_devices=[0, 1]
    )
    assert len(launched) == 2, launched
    for argv in launched:
        assert argv[argv.index("--denoise_model") + 1] == "denoise_nuclei"


@pytest.mark.unit
def test_denoise_cp3_parallel_rejects_an_unknown_denoise_model_before_launching(tmp_path, monkeypatch):
    """A direct caller's typo must raise, not reach the runner and run Cellpose's default model."""

    def fail_launch(**kwargs):
        raise AssertionError("runner launched with an unvalidated model")

    monkeypatch.setattr(denoise_parallel, "denoise_all_channels_task", fail_launch)
    with pytest.raises(ValueError, match="denoise_model='denoise_nucleus'"):
        denoise_parallel.denoise_cp3_parallel(
            raw_path=str(tmp_path), output_dir=str(tmp_path / "out"), params={"denoise_model": "denoise_nucleus"}
        )


@pytest.mark.unit
@pytest.mark.parametrize(
    ("value", "expected"), [("", "denoise_cyto3"), (None, "denoise_cyto3"), (" deblur_nuclei ", "deblur_nuclei")]
)
def test_resolve_denoise_model_defaults_blank_and_strips(value, expected):
    from bfs2.preprocessing.denoise import resolve_denoise_model

    assert resolve_denoise_model({"denoise_model": value}) == expected
    assert resolve_denoise_model({}) == "denoise_cyto3"
