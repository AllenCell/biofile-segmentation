"""Cross-project denoise normalisation: planning, statistics, reference matching, persistence.

The CP3 denoise is replaced by the runner's own ``run_profile`` driving a per-plane
fake model (CI has no Cellpose), so everything from the sampled TIFFs to the
written processing CSVs and the shared JSON runs for real.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import tifffile

pytest.importorskip("scipy")

from bfs2.config.params_io import load_params_csv, update_params_in_csv  # noqa: E402
from bfs2.preprocessing import denoise_cp3_runner as runner  # noqa: E402
from bfs2.preprocessing import denoise_parallel  # noqa: E402
from bfs2.preprocessing import denoise_profile as dp  # noqa: E402


class _PlaneModel:
    def eval(self, x, **_kwargs):
        return np.sqrt(np.asarray(x, dtype=np.float32)) * np.float32(0.8) - np.float32(0.01)


def _fake_runner(tasks, _work_dir, params):
    denoiser = runner.ThreadedDenoiser(model=_PlaneModel(), max_workers=1, use_gpu=False)
    s = dp.selfcal_settings(params)
    denoiser.selfcal_black_k, denoiser.selfcal_headroom = s["black_k"], s["headroom"]
    denoiser.selfcal_bright_k, denoiser.selfcal_area_max = s["bright_k"], s["area_max"]
    denoiser.selfcal_black_point_frac = s["black_point_frac"]
    try:
        return runner.run_profile(
            denoiser, tasks, eval_mode="3d", anchor_pct=float(params["denoise_profile_anchor_pct"])
        )
    finally:
        denoiser.shutdown()


_REAL_RUNNER_PROFILE = dp.run_runner_profile


@pytest.fixture(autouse=True)
def _fake_cp3(monkeypatch):
    monkeypatch.setattr(dp, "run_runner_profile", _fake_runner)


def _stack(seed: int, gain: float, tail: float = 1.0, shape=(7, 60, 60)) -> np.ndarray:
    rng = np.random.default_rng(seed)
    vol = rng.gamma(2.0, 60.0, size=shape)
    z, y, x = shape
    for _ in range(z * 4):
        cz, cy, cx = rng.integers(0, z), rng.integers(4, y - 4), rng.integers(4, x - 4)
        vol[cz, cy - 3 : cy + 4, cx - 3 : cx + 4] += rng.uniform(600, 1200)
    if tail > 1.0:  # one large saturated region (~0.3% of the foreground): a longer bright tail
        cz, cy, cx = rng.integers(0, z), rng.integers(6, y - 6), rng.integers(6, x - 6)
        vol[cz, cy - 3 : cy + 3, cx - 3 : cx + 3] = 60000 / gain
    return np.clip(vol * gain, 0, 65535).astype(np.uint16)


def _project(
    root: Path, *, gain: float, tail: float = 1.0, n_scenes: int = 3, n_t: int = 4, controls: str = ""
) -> Path:
    """A project with a file list, a processing CSV and the denoise input TIFFs."""
    (root / "configs").mkdir(parents=True)
    pd.DataFrame({"path": [str(root / "acq.nd2")] * n_scenes, "scene_index": list(range(n_scenes))}).to_csv(
        root / "configs" / "files.csv", index=False
    )
    update_params_in_csv(
        dp.project_params_csv(root),
        {
            "file_list_csv": "configs/files.csv",
            "denoise_channels": "0",
            "selfcal_area_max_um2": "0.5",
            "voxel_xy_um": "0.145",
            "denoise_profile_control_scenes": controls,
        },
    )
    for s in range(n_scenes):
        scene = root / "preprocessed" / "Raw" / f"acq_S{s}"
        scene.mkdir(parents=True)
        for t in range(1, n_t + 1):
            vol = _stack(10 * s + t, gain * (1.0 - 0.02 * t), tail)
            tifffile.imwrite(scene / f"acq_S{s}_C0_T{t:04d}.tif", vol, compression="zstd")
    return root


@pytest.mark.unit
def test_index_lists_and_timepoint_sampling():
    """Test parse_index_list and the first / N-spread samples."""
    assert dp.parse_index_list("0-3, 7,5") == [0, 1, 2, 3, 5, 7]
    assert dp.sample_timepoints([4, 2, 9, 7], "first") == [2]
    assert dp.sample_timepoints(list(range(1, 101)), "3") == [1, 51, 100]
    assert dp.sample_timepoints([5, 6], "10") == [5, 6]
    with pytest.raises(ValueError):
        dp.sample_timepoints([1], "0")


@pytest.mark.unit
def test_volume_raw_max_is_the_runners_selfcal_rule(tmp_path):
    """Test the plane-by-plane raw_max against the runner's _median_per_slice_p99 on the array."""
    for seed in range(4):
        vol = _stack(seed, 1.0, shape=(int(5 + seed), 23, 31))
        path = tmp_path / f"v{seed}.tif"
        tifffile.imwrite(path, vol, compression="zstd")
        assert dp.volume_raw_max(path, 3.13) == 3.13 * runner._median_per_slice_p99(vol.astype(np.float32))


@pytest.mark.unit
def test_plan_reads_the_file_list_scope_and_the_denoise_input(tmp_path):
    """Test plan_plate for scope filelist and scenes."""
    root = _project(tmp_path / "A", gain=1.0, controls="0,2")
    plan = dp.plan_plate(root, scope="filelist", timepoints="2")
    assert [s.label for s in plan.scenes] == ["acq_S0", "acq_S1", "acq_S2"]
    assert all(s.timepoints == [1, 4] for s in plan.scenes) and plan.channels == [0]
    assert plan.control_scenes == {0, 2}
    assert [s.scene_index for s in dp.plan_plate(root, scope="scenes", scenes="1-2").scenes] == [1, 2]
    with pytest.raises(ValueError, match="selects no scenes"):
        dp.plan_plate(root, scope="scenes", scenes="9")


def _profile(tmp_path, reference: str = "", **kwargs):
    roots = [
        _project(tmp_path / "A", gain=1.0),
        _project(tmp_path / "B", gain=0.55),  # a dimmer scope
        _project(tmp_path / "C", gain=1.6, tail=2.5),  # brighter, with a long bright tail
    ]
    ref = str(roots[0]) if reference == "A" else reference
    report = dp.profile_projects(
        roots, scope="projects", reference=ref, shared_json=tmp_path / "profile.json", **kwargs
    )
    return roots, report


@pytest.mark.unit
def test_every_plate_is_matched_to_the_reference_and_persisted(tmp_path):
    """Test the matched recast, the CSV rows, the shared JSON and that the reference keeps its own recast."""
    roots, report = _profile(tmp_path, reference="A", timepoints="2")
    f_ref = report["reference_fraction"]["0"]
    ref_stats = report["plates"][str(roots[0])]["channels"]["0"]
    assert ref_stats["out_min"] == ref_stats["black_point"]
    assert ref_stats["out_max_matched"] == pytest.approx(ref_stats["out_max"], rel=1e-12)
    for root in roots:
        stats = report["plates"][str(root)]["channels"]["0"]
        mapped = (stats["anchor"] - stats["out_min"]) / (stats["out_max_matched"] - stats["out_min"])
        assert mapped == pytest.approx(f_ref, rel=1e-12)  # every plate's anchor lands where the reference's does
        params = load_params_csv(dp.project_params_csv(root))
        assert params["const_ch0_raw_max"] == str(stats["raw_max"])
        assert float(params["const_ch0_out_min"]) == stats["out_min"]
        assert float(params["const_ch0_out_max"]) == stats["out_max_matched"]
        assert params["denoise_profile_json"] == str(tmp_path / "profile.json")
        assert stats["raw_max"] == int(np.median(stats["raw_max_volumes"]))
        assert len(stats["volumes"]) == 3 * 2
    saved = json.loads((tmp_path / "profile.json").read_text())
    assert saved["reference"] == str(roots[0]) and saved["timepoints"] == "2"
    assert saved["plates"][str(roots[1])]["scenes"][0] == {"label": "acq_S0", "scene_index": 0, "timepoints": [1, 4]}
    assert "bfs2" in saved["code_version"]
    raw_maxes = [report["plates"][str(r)]["channels"]["0"]["raw_max"] for r in roots]
    assert raw_maxes[1] < raw_maxes[0] < raw_maxes[2]  # input scaling follows each scope's brightness


@pytest.mark.unit
def test_clip_fraction_bounds_hold_and_flag_the_long_tailed_plate(tmp_path):
    """Test the histogram bounds against the exact clipped fraction of the plate's sampled foreground."""
    roots, report = _profile(tmp_path, reference="A")
    for root in roots:
        stats = report["plates"][str(root)]["channels"]["0"]
        lo, hi = stats["clip_fraction_bounds"]
        clipped = total = 0
        for v in stats["volumes"]:
            vol = tifffile.imread(v["input"]).astype(np.float32)
            out = _PlaneModel().eval(np.clip(vol / np.float32(v["raw_max"]), 0, None))
            fg = out[out > v["black_point"]]
            clipped += int((fg > stats["out_max_matched"]).sum())
            total += fg.size
        assert lo <= clipped / total <= hi
    assert report["plates"][str(roots[2])]["channels"]["0"]["clip_flag"]
    assert any(w.startswith("C C0: the matched recast clips") for w in report["warnings"])
    table = dp.plate_table(report)
    assert {r["plate"] for r in table} == {"A", "B", "C"} and any("clipping" in r["flags"] for r in table)


@pytest.mark.unit
def test_median_reference_and_control_anchor(tmp_path):
    """Test reference=median (median anchor fraction) and the control-scene anchor."""
    roots, report = _profile(tmp_path, reference="median", write_csv=False)
    fractions = [report["plates"][str(r)]["channels"]["0"]["anchor_fraction"] for r in roots]
    assert report["reference_fraction"]["0"] == float(np.median(fractions))
    assert load_params_csv(dp.project_params_csv(roots[0]))["const_ch0_out_min"] == "0.0"  # untouched default

    with pytest.raises(ValueError, match="none of the sampled scenes is a control"):
        dp.profile_projects([roots[0]], anchor="control", shared_json=tmp_path / "x.json")
    update_params_in_csv(dp.project_params_csv(roots[0]), {"denoise_profile_control_scenes": "1"})
    report = dp.profile_projects([roots[0]], anchor="control", shared_json=tmp_path / "y.json", write_csv=False)
    stats = report["plates"][str(roots[0])]["channels"]["0"]
    controls = [v["anchor"] for v in stats["volumes"] if v["scene_index"] == 1]
    assert stats["anchor"] == float(np.median(controls)) and stats["n_anchor_volumes"] == 1


@pytest.mark.unit
def test_a_low_headroom_reference_and_outlier_plates_are_reported(tmp_path, monkeypatch):
    """Test the f > 0.8 reference warning and the robust outlier flags, on crafted statistics."""
    roots = [_project(tmp_path / n, gain=1.0, n_scenes=1, n_t=1) for n in "ABCD"]
    spans = {"A": 0.85, "B": 0.4, "C": 0.42, "D": 0.41}

    def crafted(tasks, _work, _params):
        name = Path(tasks[0]["input"]).parents[3].name
        return [
            {
                **t,
                "black_point": 0.1,
                "out_max": 1.1,
                "anchor": 0.1 + spans[name],
                "fg_hist_bins": [],
                "fg_hist_counts": [],
            }
            for t in tasks
        ]

    monkeypatch.setattr(dp, "run_runner_profile", crafted)
    report = dp.profile_projects(roots, scope="projects", reference=str(roots[0]), shared_json=tmp_path / "p.json")
    assert any("< 20% headroom" in w and "reference=median" in w for w in report["warnings"])
    assert report["plates"][str(roots[0])]["channels"]["0"].get("outliers") == ["span"]
    assert dp.robust_outliers({"a": 1.0, "b": 1.0}) == set()
    assert dp.robust_outliers({"a": 1.0, "b": 1.1, "c": 0.9, "d": 9.0}) == {"d"}


@pytest.mark.unit
def test_api_request_and_params_builder(tmp_path):
    """Test run_denoise_profile (success and failure) and profile_request_from_params."""
    from bfs2.api import run_denoise_profile
    from bfs2.types.requests import DenoiseProfileRequest

    root = _project(tmp_path / "A", gain=1.0, n_scenes=2, n_t=2)
    update_params_in_csv(
        dp.project_params_csv(root), {"denoise_profile_timepoints": "2", "denoise_profile_anchor_pct": "98"}
    )
    request = dp.profile_request_from_params(root)
    assert request.project_roots == [root.resolve()] and request.timepoints == "2" and request.anchor_pct == 98.0
    result = run_denoise_profile(request)
    assert result.success and result.json_path and result.json_path.exists()
    assert result.plates[0]["volumes"] == 4 and result.reference == str(root.resolve())

    bad = DenoiseProfileRequest(output_dir=root, project_roots=[tmp_path / "missing"])
    failed = run_denoise_profile(bad)
    assert not failed.success and "no processing parameters" in failed.error_message
    with pytest.raises(ValueError, match="profiles one project"):
        DenoiseProfileRequest(output_dir=root, project_roots=[root, root], scope="filelist")
    with pytest.raises(ValueError, match="anchor"):
        DenoiseProfileRequest(output_dir=root, project_roots=[root], anchor="mean")
    update_params_in_csv(
        dp.project_params_csv(root),
        {"denoise_profile_scope": "projects", "denoise_profile_project_roots": f"{root};{tmp_path / 'B'}"},
    )
    assert dp.profile_request_from_params(root).project_roots == [root, tmp_path / "B"]


@pytest.mark.unit
def test_dynamic_baseline_flags_reach_the_runner_only_when_enabled(tmp_path, monkeypatch):
    """Test _dynamic_baseline_kwargs and the runner argv it produces."""
    assert denoise_parallel._dynamic_baseline_kwargs({}, "dynamic", {0: (3.13, 0, 99.99)}) == {}
    assert denoise_parallel._dynamic_baseline_kwargs({"denoise_dynamic_baseline": "selfcal"}, "selfcal", {}) == {}
    with pytest.raises(ValueError, match="needs the constant recast"):
        denoise_parallel._dynamic_baseline_kwargs({"denoise_dynamic_baseline": "constant"}, "dynamic", {0: ()})
    kwargs = denoise_parallel._dynamic_baseline_kwargs(
        {
            "denoise_dynamic_baseline": "constant",
            "denoise_dynamic_max_adjust": "0.05",
            "const_ch0_raw_max": "900",
            "const_ch0_out_min": "0.05",
            "const_ch0_out_max": "0.7",
        },
        "dynamic",
        {0: (3.13, 0.0, 99.99)},
    )
    assert kwargs["baseline_constants"] == {0: (900.0, 0.05, 0.7)} and kwargs["dynamic_max_adjust"] == 0.05

    captured: dict = {}

    class _Proc:
        def __init__(self, **kw):
            captured["args"] = kw.get("args")
            self.stdout = type("S", (), {"readline": lambda self: "", "close": lambda self: None})()
            self.returncode = 0

        def poll(self):
            return 0

    monkeypatch.setattr(subprocess, "Popen", lambda **kw: _Proc(**kw))
    for extra in ({}, kwargs):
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
            channel_params={0: (3.13, 0.0, 99.99)},
            cp3_python=sys.executable,
            **extra,
        )
        argv = captured["args"]
        assert ("--dynamic_baseline" in argv) is bool(extra)
    assert argv[argv.index("--dynamic_baseline") + 1] == "constant" and "--ch0_out_max" in argv


@pytest.mark.unit
def test_cli_command_is_routed_by_fire_through_the_console(tmp_path, capsys):
    """Test `bfs denoise_profile <project> --dry_run` through BFS2Console, as the bfs entry point runs it."""
    fire = pytest.importorskip("fire")
    from bfs2.cli_entry import BFS2Console

    root = _project(tmp_path / "A", gain=1.0, n_scenes=1, n_t=1)
    before = dp.project_params_csv(root).read_bytes()
    rc = fire.Fire(BFS2Console, command=["denoise_profile", str(root), "--dry_run"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "A C0 (reference): raw_max=" in out and "Report:" in out
    assert dp.project_params_csv(root).read_bytes() == before  # dry run leaves the CSV alone


@pytest.mark.unit
def test_rest_endpoint_runs_the_profile_as_a_job(tmp_path, monkeypatch):
    """Test POST /api/v1/denoise/profile: the job completes with the plate table; outside roots are refused."""
    pytest.importorskip("fastapi")
    import importlib

    from fastapi.testclient import TestClient

    import bfs2.service.app as service_app

    monkeypatch.setenv("BFS_SERVICE_ROOT", str(tmp_path))
    monkeypatch.delenv("BFS_API_KEY", raising=False)
    importlib.reload(service_app)
    client = TestClient(service_app.create_app(), client=("127.0.0.1", 50000))
    root = _project(tmp_path / "A", gain=1.0, n_scenes=1, n_t=1)
    job = client.post("/api/v1/denoise/profile", json={"project_root": str(root), "write_csv": False}).json()
    info = client.get(f"/api/v1/jobs/{job['job_id']}").json()
    assert info["status"] == "completed", info
    assert info["result"]["plates"][0]["plate"] == "A"
    refused = client.post("/api/v1/denoise/profile", json={"project_root": "/etc"})
    assert refused.status_code == 403
    update_params_in_csv(
        dp.project_params_csv(root),
        {"denoise_profile_scope": "projects", "denoise_profile_project_roots": f"{root};/etc"},
    )
    from_csv = client.post("/api/v1/denoise/profile", json={"project_root": str(root)})
    assert from_csv.status_code == 403  # a root listed in the project's CSV is confined too


@pytest.mark.unit
def test_a_scene_reference_run_is_never_timepoint_sharded():
    """Test selfcal and a dynamic baseline keep one subprocess per run; plain dynamic/constant may shard."""
    assert denoise_parallel._uses_scene_reference("selfcal", {})
    assert denoise_parallel._uses_scene_reference("dynamic", {"dynamic_baseline": "selfcal"})
    assert not denoise_parallel._uses_scene_reference("dynamic", {})
    assert not denoise_parallel._uses_scene_reference("constant", {})


@pytest.mark.unit
def test_each_profile_call_gets_its_own_work_dir_and_the_reference_is_stripped(tmp_path, monkeypatch):
    """Test two plates / two calls never share runner task files, and a padded reference still matches."""
    seen: list[Path] = []

    def _recording(tasks, work_dir, params):
        seen.append(Path(work_dir))
        return _fake_runner(tasks, work_dir, params)

    monkeypatch.setattr(dp, "run_runner_profile", _recording)
    roots = [_project(tmp_path / n, gain=g, n_scenes=1, n_t=1) for n, g in (("A", 1.0), ("B", 0.7))]
    for _ in range(2):
        report = dp.profile_projects(
            roots, scope="projects", reference=f"  {roots[1]} ", work_dir=tmp_path / "work", write_csv=False
        )
    assert report["reference"] == str(roots[1].resolve())
    assert len(set(seen)) == 4 and all(p.parent == tmp_path / "work" for p in seen)


@pytest.mark.unit
def test_a_cancelled_profile_job_stays_cancelled(tmp_path, monkeypatch):
    """Test the worker keeps CANCELLED (and releases the stop flag) when DELETE arrives mid-run."""
    pytest.importorskip("fastapi")
    import asyncio
    import importlib
    import types

    from fastapi.testclient import TestClient

    import bfs2.api
    import bfs2.service.app as service_app

    monkeypatch.setenv("BFS_SERVICE_ROOT", str(tmp_path))
    monkeypatch.delenv("BFS_API_KEY", raising=False)
    importlib.reload(service_app)
    client = TestClient(service_app.create_app(), client=("127.0.0.1", 50000))
    job_id = service_app._create_job("denoise_profile", tmp_path).job_id

    def _run(_request):
        client.delete(f"/api/v1/jobs/{job_id}")
        return types.SimpleNamespace(success=True, to_dict=dict, error_message=None)

    monkeypatch.setattr(bfs2.api, "run_denoise_profile", _run)
    asyncio.run(service_app._run_denoise_profile_job(job_id, object()))
    job = service_app._jobs[job_id]
    assert job.status == service_app.JobStatus.CANCELLED and job.result is None
    assert job_id not in service_app._cancelled_jobs


@pytest.mark.unit
def test_a_whole_raw_max_reaches_the_runner_as_integer_text(tmp_path, monkeypatch):
    """Test const_ch0_raw_max '2000.0' is passed as '2000' (the runner's argparse type=int), and 2000.5 refused."""
    base = {"denoise_dynamic_baseline": "constant", "const_ch0_out_min": "0.05", "const_ch0_out_max": "0.7"}
    kwargs = denoise_parallel._dynamic_baseline_kwargs({**base, "const_ch0_raw_max": "2000.0"}, "dynamic", {0: ()})
    with pytest.raises(ValueError, match="whole number"):
        denoise_parallel._dynamic_baseline_kwargs({**base, "const_ch0_raw_max": "2000.5"}, "dynamic", {0: ()})
    captured: dict = {}

    class _Proc:
        def __init__(self, **kw):
            captured["args"] = kw.get("args")
            self.stdout = type("S", (), {"readline": lambda self: "", "close": lambda self: None})()
            self.returncode = 0

        def poll(self):
            return 0

    monkeypatch.setattr(subprocess, "Popen", lambda **kw: _Proc(**kw))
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
        channel_params={0: (3.13, 0.0, 99.99)},
        cp3_python=sys.executable,
        **kwargs,
    )
    argv = captured["args"]
    assert argv[argv.index("--ch0_raw_max") + 1] == "2000"


@pytest.mark.unit
@pytest.mark.parametrize(
    "names",
    [
        ["p_C0_T0001.tiff", "p_C0_T0002.tiff"],
        ["p_C0_T0001.ome.tif", "p_C0_T0002.ome.tif"],
        ["p_T0001.tif", "p_T0002.tif"],
    ],
)
def test_profile_reads_every_input_the_planner_finds(tmp_path, names):
    """Test .tiff, .ome.tif and channel-less single-channel folders: every planned timepoint has its file."""
    from bfs2.preprocessing.denoise_parallel import tiff_dir_timepoints

    for name in names:
        tifffile.imwrite(tmp_path / name, np.zeros((2, 4, 4), np.uint16))
    scene = dp.SceneSample("s", 0, tmp_path, sorted(tiff_dir_timepoints(tmp_path, 0)))
    assert scene.timepoints == [1, 2]
    assert [dp._tiff_for(scene, 0, t).name for t in scene.timepoints] == names
    with pytest.raises(FileNotFoundError):
        dp._tiff_for(scene, 0, 3)


@pytest.mark.unit
def test_profile_projects_blank_reference_row_is_left_as_the_user_wrote_it(tmp_path):
    """Test the profile keeps the resolved reference in its JSON, not in the plates' input row.

    Writing the first root back into every plate's denoise_profile_reference made a later profile
    run from another plate refuse that reference as not one of its projects."""
    roots = [
        _project(tmp_path / "A", gain=1.0, n_scenes=2, n_t=2),
        _project(tmp_path / "B", gain=0.6, n_scenes=2, n_t=2),
    ]
    report = dp.profile_projects(roots, scope="projects", reference="", shared_json=tmp_path / "profile.json")
    assert report["reference"] == str(roots[0].resolve())
    assert json.loads((tmp_path / "profile.json").read_text())["reference"] == str(roots[0].resolve())
    for root in roots:
        assert load_params_csv(dp.project_params_csv(root))["denoise_profile_reference"] == ""
    # The second plate profiled on its own: its blank reference still means "this plate".
    alone = dp.profile_projects([roots[1]], reference=dp.profile_request_from_params(roots[1]).reference)
    assert alone["reference"] == str(roots[1].resolve())


@pytest.mark.unit
@pytest.mark.parametrize(
    ("gpu_device", "inherited", "device_arg", "visible"),
    [
        ("1", None, "0", "1"),
        ("1", "2,3", "0", "3"),
        ("0,1", "2,3", "0,1", "2,3"),
        ("", "2,3", None, "2,3"),
        ("", None, None, None),
    ],
    ids=[
        "one-gpu-pinned",
        "one-gpu-under-parent-restriction",
        "multi-gpu-keeps-inherited",
        "unset-keeps-inherited",
        "unset",
    ],
)
def test_run_runner_profile_gpu_device_pins_the_subprocess_like_the_denoise_stage(
    monkeypatch, tmp_path, gpu_device, inherited, device_arg, visible
):
    """Test the profile subprocess gets resolve_device_isolation's CUDA_VISIBLE_DEVICES with its --device."""
    seen: dict = {}

    def _run(cmd, check, env=None):
        seen["cmd"], seen["env"] = cmd, dict(os.environ if env is None else env)  # what the child inherits
        Path(cmd[cmd.index("--profile_out") + 1]).write_text(json.dumps({"results": [{"ok": 1}]}))

    monkeypatch.setattr(dp, "_cp3_python", lambda _params: sys.executable)
    monkeypatch.setattr(subprocess, "run", _run)
    if inherited is None:
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    else:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", inherited)
    assert _REAL_RUNNER_PROFILE([{"t": 1}], tmp_path / "work", {"gpu_device": gpu_device}) == [{"ok": 1}]
    cmd = seen["cmd"]
    assert (cmd[cmd.index("--device") + 1] if "--device" in cmd else None) == device_arg
    assert seen["env"].get("CUDA_VISIBLE_DEVICES") == visible
