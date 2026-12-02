"""Self-calibrated denoise is the default, and a single-task run must not silently fall back to dynamic."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from bfs2.config._default_params import DEFAULT_PARAMS
from bfs2.preprocessing import denoise as denoise_mod
from bfs2.preprocessing import denoise_parallel


def _finished_tiff(path) -> None:
    """Write a tiny finished TIFF stack: skip-if-exists now opens an existing output before trusting it."""
    import numpy as np
    import tifffile

    tifffile.imwrite(path, np.zeros((2, 4, 4), dtype=np.uint16))


pytestmark = pytest.mark.unit


def test_the_registry_default_is_self_calibrated():
    [row] = [r for r in DEFAULT_PARAMS if r["Parameter"] == "denoise_method"]
    assert row["Value"] == "selfcal"


@pytest.mark.parametrize("method", ["selfcal", "Constant (self-calibrated)", None])
def test_a_single_channel_single_timepoint_selfcal_run_uses_the_parallel_runner(tmp_path, monkeypatch, method):
    raw = tmp_path / "a.tif"
    raw.write_bytes(b"x")
    calls = []

    def fake_parallel(**kwargs):
        calls.append(kwargs["params"].get("denoise_method"))
        return 0, tmp_path / "out"

    monkeypatch.setattr(denoise_parallel, "denoise_cp3_parallel", fake_parallel)
    monkeypatch.setattr(denoise_mod, "build_denoise_command", lambda **_: pytest.fail("sequential path used"))
    params = {"denoise_channels": "0", "tp_range": "1-1", "denoise_use_gpu": "False"}
    if method is not None:
        params["denoise_method"] = method
    code, _out = denoise_mod.denoise_cp3(str(raw), tmp_path / "out", params)
    assert code == 0 and calls == [method]


def test_the_sequential_command_refuses_selfcal_instead_of_running_dynamic(tmp_path):
    raw = tmp_path / "a.tif"
    raw.write_bytes(b"x")
    with pytest.raises(ValueError, match="parallel denoise runner"):
        denoise_mod.build_denoise_command(
            raw_path=str(raw),
            output_dir=tmp_path / "out",
            params={"denoise_method": "selfcal", "cp3_env_type": "conda"},
        )


def _capture_parallel_task(monkeypatch) -> dict:
    captured: dict = {}

    def fake_all_channels_task(**kwargs):
        captured.update(kwargs)
        return 0, "ok", 1

    monkeypatch.setattr(denoise_parallel, "denoise_all_channels_task", fake_all_channels_task)
    monkeypatch.setattr(denoise_parallel, "_resolve_conda_env_name", lambda env_name: (env_name, False))
    return captured


def test_no_timepoint_range_denoises_every_timepoint_of_a_tiff_folder(tmp_path, monkeypatch):
    """With no tp_range the parallel runner used to request timepoint [0], which matches none of
    the runner's 1-based timepoints: a selfcal run (always parallel now) denoised nothing."""
    folder = tmp_path / "scene_S0"
    folder.mkdir()
    for t in (1, 2, 3):
        _finished_tiff(folder / f"scene_S0_C0_T{t:04d}.tif")
    captured = _capture_parallel_task(monkeypatch)
    code, _ = denoise_parallel.denoise_cp3_parallel(
        raw_path=str(folder),
        output_dir=str(tmp_path / "out"),
        params={"denoise_method": "selfcal", "denoise_channels": "0", "tp_range": "", "cp3_env_type": "conda"},
        scene_idx=0,
    )
    assert code == 0
    assert (captured["tp_start"], captured["tp_end"]) == (1, 3)
    assert captured["channel_tasks"] == {0: [1, 2, 3]}


@pytest.mark.parametrize(
    ("method", "value", "expected"),
    [("selfcal", "102.0", 102), ("selfcal", "", None), ("dynamic", "102", None), ("dynamic", "abc", None)],
)
def test_selfcal_reference_tp_reaches_the_runner_task(tmp_path, monkeypatch, caplog, method, value, expected):
    """A spreadsheet writes the timepoint as 102.0, and a blank cell means each position's first timepoint.
    Another method only says it ignores the value, even one that is not a timepoint."""
    folder = tmp_path / "scene_S0"
    folder.mkdir()
    _finished_tiff(folder / "scene_S0_C0_T0001.tif")
    captured = _capture_parallel_task(monkeypatch)
    code, _ = denoise_parallel.denoise_cp3_parallel(
        raw_path=str(folder),
        output_dir=str(tmp_path / "out"),
        params={
            "denoise_method": method,
            "denoise_channels": "0",
            "tp_range": "",
            "cp3_env_type": "conda",
            "selfcal_reference_tp": value,
        },
        scene_idx=0,
    )
    assert code == 0
    assert captured["selfcal_reference_tp"] == expected
    assert (f"selfcal_reference_tp={value} is ignored" in caplog.text) is (method != "selfcal")


@pytest.mark.parametrize("value", ["102.7", "abc", "nan", "inf", "-3"])
def test_a_selfcal_reference_tp_that_is_not_a_timepoint_is_refused(tmp_path, monkeypatch, value):
    """102.7 and -3 were taken as T102 and T-3, and abc/nan/inf failed with an error that named no parameter."""
    folder = tmp_path / "scene_S0"
    folder.mkdir()
    _finished_tiff(folder / "scene_S0_C0_T0001.tif")
    _capture_parallel_task(monkeypatch)
    with pytest.raises(ValueError, match=re.escape(f"selfcal_reference_tp={value!r}")):
        denoise_parallel.denoise_cp3_parallel(
            raw_path=str(folder),
            output_dir=str(tmp_path / "out"),
            params={
                "denoise_method": "selfcal",
                "denoise_channels": "0",
                "tp_range": "",
                "cp3_env_type": "conda",
                "selfcal_reference_tp": value,
            },
            scene_idx=0,
        )


def test_no_timepoint_range_plans_each_channel_on_its_own_files(tmp_path, monkeypatch):
    """The folder's timepoints are a union over channels; a channel missing one must not be asked
    for it, or the runner can never produce it and the run ends partial."""
    folder = tmp_path / "scene_S0"
    folder.mkdir()
    for ch, tps in ((0, (1, 2, 3)), (1, (1,))):
        for t in tps:
            _finished_tiff(folder / f"scene_S0_C{ch}_T{t:04d}.tif")
    captured = _capture_parallel_task(monkeypatch)
    code, _ = denoise_parallel.denoise_cp3_parallel(
        raw_path=str(folder),
        output_dir=str(tmp_path / "out"),
        params={"denoise_method": "selfcal", "denoise_channels": "0,1", "tp_range": "", "cp3_env_type": "conda"},
        scene_idx=0,
    )
    assert code == 0
    assert captured["channel_tasks"] == {0: [1, 2, 3], 1: [1]}


def test_no_timepoint_range_finds_the_timepoints_of_ome_tiff_names(tmp_path, monkeypatch):
    """The runner reads ``_T0001.ome.tif``; the timepoint scan must read the same names."""
    folder = tmp_path / "scene_S0"
    folder.mkdir()
    for t in (1, 2):
        _finished_tiff(folder / f"scene_S0_C0_T{t:04d}.ome.tif")
    assert denoise_parallel.all_timepoints(str(folder), 0) == [1, 2]
    captured = _capture_parallel_task(monkeypatch)
    code, _ = denoise_parallel.denoise_cp3_parallel(
        raw_path=str(folder),
        output_dir=str(tmp_path / "out"),
        params={"denoise_method": "selfcal", "denoise_channels": "0", "tp_range": "", "cp3_env_type": "conda"},
        scene_idx=0,
    )
    assert code == 0 and captured["channel_tasks"] == {0: [1, 2]}


def test_skip_if_exists_without_a_range_is_left_to_the_parallel_runner(tmp_path, monkeypatch):
    """With no tp_range the early check passes on one output per channel, so a run stopped after
    its first timepoint was reported complete. The parallel runner skips each existing output."""
    raw = tmp_path / "a.tif"
    raw.write_bytes(b"x")
    out = tmp_path / "out"
    out.mkdir()
    _finished_tiff(out / "a_S0_C0_T0001.tif")
    calls = []

    def fake_parallel(**kwargs):
        calls.append(kwargs)
        return 0, out

    monkeypatch.setattr(denoise_parallel, "denoise_cp3_parallel", fake_parallel)
    params = {"denoise_channels": "0", "tp_range": "", "denoise_skip_if_exists": "True", "denoise_use_gpu": "False"}
    code, _ = denoise_mod.denoise_cp3(str(raw), out, params, scene_idx=0)
    assert code == 0 and len(calls) == 1


def test_no_timepoint_range_reads_the_count_from_a_files_metadata(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from bfs2.io import metadata_extractor

    raw = tmp_path / "a.nd2"
    raw.write_bytes(b"x")
    monkeypatch.setattr(
        metadata_extractor, "extract_metadata", lambda path, scene=None: SimpleNamespace(n_timepoints=4)
    )
    assert denoise_parallel.all_timepoints(str(raw), 0) == [1, 2, 3, 4]


def test_an_unreadable_timepoint_count_fails_instead_of_denoising_nothing(tmp_path, monkeypatch):
    from bfs2.io import metadata_extractor

    def unreadable(path, scene=None):
        raise OSError("cannot open")

    monkeypatch.setattr(metadata_extractor, "extract_metadata", unreadable)
    raw = tmp_path / "a.nd2"
    raw.write_bytes(b"x")
    captured = _capture_parallel_task(monkeypatch)
    messages: list[str] = []
    code, _ = denoise_parallel.denoise_cp3_parallel(
        raw_path=str(raw),
        output_dir=str(tmp_path / "out"),
        params={"denoise_method": "selfcal", "denoise_channels": "0", "tp_range": "", "cp3_env_type": "conda"},
        scene_idx=0,
        output_callback=messages.append,
    )
    assert code == 1 and not captured
    assert any("set tp_range" in m for m in messages)


@pytest.mark.parametrize(
    ("stored", "key"),
    [
        ("Dynamic Rescaling", "dynamic"),
        ("Constant Rescaling", "constant"),
        ("Constant (self-calibrated)", "selfcal"),
        ("selfcal", "selfcal"),
        ("", ""),
    ],
)
def test_denoise_method_labels_map_to_the_radio_keys(stored, key):
    from bfs2.config.params_io import canonical_denoise_method

    assert canonical_denoise_method(stored) == key


def test_migration_heals_a_denoise_method_label(tmp_path):
    """A label missed every radio option, so the page fell back to selfcal and Run saved it."""
    from bfs2.config.params_io import ensure_default_params, load_params_csv, migrate_params_csv, update_params_in_csv

    csv = tmp_path / "processing_parameters.csv"
    ensure_default_params(csv)
    update_params_in_csv(csv, {"denoise_method": "Dynamic Rescaling"})
    migrate_params_csv(csv)
    assert load_params_csv(csv)["denoise_method"] == "dynamic"


def test_ome_tiff_channels_are_discovered_for_all_channels(tmp_path, monkeypatch):
    """Only _C#_T####.tif names were read, so denoise_channels='all' on an OME-TIFF folder fell back
    to channel 0 and silently left the other channels undenoised."""
    folder = tmp_path / "scene_S0"
    folder.mkdir()
    for ch in (0, 1):
        _finished_tiff(folder / f"scene_S0_C{ch}_T0001.ome.tif")
    assert denoise_parallel.get_available_channels_from_tiff_dir(folder) == {0, 1}
    captured = _capture_parallel_task(monkeypatch)
    code, _ = denoise_parallel.denoise_cp3_parallel(
        raw_path=str(folder),
        output_dir=str(tmp_path / "out"),
        params={"denoise_method": "selfcal", "denoise_channels": "all", "tp_range": "", "cp3_env_type": "conda"},
        scene_idx=0,
    )
    assert code == 0 and captured["channel_tasks"] == {0: [1], 1: [1]}


@pytest.mark.parametrize(("skip", "planned"), [("True", [2]), ("False", [1, 2])])
def test_skip_if_exists_off_recomputes_existing_outputs(tmp_path, monkeypatch, skip, planned):
    """The planner dropped every existing output whatever the setting, so a selfcal rerun with new
    settings (every selfcal run goes through it) left the old outputs and reported success."""
    folder = tmp_path / "scene_S0"
    folder.mkdir()
    for t in (1, 2):
        _finished_tiff(folder / f"scene_S0_C0_T{t:04d}.tif")
    out = tmp_path / "out"
    out.mkdir()
    _finished_tiff(out / "scene_S0_C0_T0001.tif")
    captured = _capture_parallel_task(monkeypatch)
    params = {
        "denoise_method": "selfcal",
        "denoise_channels": "0",
        "tp_range": "",
        "cp3_env_type": "conda",
        "denoise_skip_if_exists": skip,
    }
    code, _ = denoise_parallel.denoise_cp3_parallel(
        raw_path=str(folder), output_dir=str(out), params=params, scene_idx=0
    )
    assert code == 0 and captured["channel_tasks"] == {0: planned}


def test_a_batched_scene_without_a_range_is_skipped_only_when_every_timepoint_is_done(tmp_path, monkeypatch):
    """Without tp_range the batch pre-check accepted one output per channel as complete."""
    raw = tmp_path / "raw_S0"
    raw.mkdir()
    for ch in (0, 1):
        for t in (1, 2):
            _finished_tiff(raw / f"raw_S0_C{ch}_T{t:04d}.tif")
    complete, partial = tmp_path / "complete", tmp_path / "partial"
    for folder, timepoints in ((complete, (1, 2)), (partial, (1,))):
        folder.mkdir()
        for ch in (0, 1):
            for t in timepoints:
                _finished_tiff(folder / f"raw_S0_C{ch}_T{t:04d}.tif")
    processed: list[str] = []

    def fake_parallel(**kwargs):
        processed.append(kwargs["output_dir"])
        return 0, Path(kwargs["output_dir"])

    def fake_denoise_cp3(*, raw_path, output_dir, **kwargs):
        processed.append(str(output_dir))
        return 0, Path(output_dir)

    monkeypatch.setattr(denoise_parallel, "denoise_cp3_parallel", fake_parallel)
    monkeypatch.setattr(denoise_mod, "denoise_cp3", fake_denoise_cp3)
    denoise_mod.denoise_cp3_batched(
        [
            {"raw_path": str(raw), "output_dir": str(complete), "scene_idx": 0},
            {"raw_path": str(raw), "output_dir": str(partial), "scene_idx": 0},
        ],
        params={"denoise_skip_if_exists": "True", "denoise_channels": "0,1", "tp_range": "", "denoise_use_gpu": False},
    )
    assert processed == [str(partial)]


def test_tiff_spelled_with_four_letters_is_an_input_too(tmp_path, monkeypatch):
    """The runner and the planner globbed only *.tif, so scene_C1_T0001.tiff was never denoised."""
    from bfs2.preprocessing import denoise_cp3_runner as runner

    folder = tmp_path / "scene_S0"
    folder.mkdir()
    for ch in (0, 1):
        for t in (1, 2):
            _finished_tiff(folder / f"scene_S0_C{ch}_T{t:04d}.tiff")
    assert denoise_parallel.get_available_channels_from_tiff_dir(folder) == {0, 1}
    assert denoise_parallel.all_timepoints(str(folder), 0) == [1, 2]
    assert runner._resolve_all_channels(str(folder)) == [0, 1]
    assert [f.name for f in runner._list_tiff_files(folder, "*_C1_T*")] == [
        "scene_S0_C1_T0001.tiff",
        "scene_S0_C1_T0002.tiff",
    ]
    captured = _capture_parallel_task(monkeypatch)
    code, _ = denoise_parallel.denoise_cp3_parallel(
        raw_path=str(folder),
        output_dir=str(tmp_path / "out"),
        params={"denoise_method": "selfcal", "denoise_channels": "all", "tp_range": "", "cp3_env_type": "conda"},
        scene_idx=0,
    )
    assert code == 0 and captured["channel_tasks"] == {0: [1, 2], 1: [1, 2]}


def test_batched_completeness_reads_the_channels_from_the_input_not_a_stale_count(tmp_path, monkeypatch):
    """channel_count=2 from another input made a scene whose third channel was never denoised look complete."""
    raw = tmp_path / "raw_S0"
    raw.mkdir()
    out = tmp_path / "out"
    out.mkdir()
    for ch in (0, 1, 2):
        _finished_tiff(raw / f"raw_S0_C{ch}_T0001.tif")
    for ch in (0, 1):
        _finished_tiff(out / f"raw_S0_C{ch}_T0001.tif")
    processed: list[str] = []

    def fake_denoise_cp3(*, raw_path, output_dir, **kwargs):
        processed.append(str(output_dir))
        return 0, Path(output_dir)

    monkeypatch.setattr(denoise_mod, "denoise_cp3", fake_denoise_cp3)
    denoise_mod.denoise_cp3_batched(
        [{"raw_path": str(raw), "output_dir": str(out), "scene_idx": 0}],
        params={
            "denoise_skip_if_exists": "True",
            "denoise_channels": "all",
            "channel_count": "2",
            "tp_range": "",
            "denoise_use_gpu": False,
        },
    )
    assert processed == [str(out)]


def _freezer(tmp_path, *, headroom=0.2):
    import threading

    from bfs2.preprocessing import denoise_cp3_runner as runner

    denoiser = object.__new__(runner.ThreadedDenoiser)
    denoiser._selfcal_cond = threading.Condition()
    denoiser._selfcal_cache = {}
    denoiser._selfcal_timepoints = {}
    denoiser._selfcal_failed = {}
    denoiser.selfcal_headroom = headroom
    denoiser.selfcal_bright_k = 3.0
    denoiser.selfcal_area_max = 757
    denoiser.selfcal_black_point_frac = 0.10
    denoiser.selfcal_black_k = 3.0
    denoiser.selfcal_reference_tp = None
    denoiser.use_bfloat16 = False
    denoiser.selfcal_inference = {"denoise_model": "denoise_nuclei", "eval_mode": "3d"}
    return denoiser, tmp_path / "scene_S0" / runner.SELFCAL_SIDECAR


def _freeze(denoiser, scene, ch, field, measured, *, sidecar, settings):
    """The frozen ``field``, measuring it as ``measured`` when this timepoint is the one to measure it."""
    frozen = denoiser._selfcal_frozen(scene, ch, 1, field, sidecar=sidecar, settings=settings)
    if frozen is None:
        denoiser._selfcal_set(scene, ch, field, measured, sidecar=sidecar, settings=settings)
        frozen = measured
    return frozen


def test_a_resumed_selfcal_run_keeps_the_recast_its_first_timepoints_used(tmp_path):
    """The recast was frozen in memory by whichever timepoint ran first, so a resumed run that
    started at T5 wrote T5.. with a different contrast stretch than T1..T4."""
    params = {"raw_max_mult": 3.13, "out_max_pct": 99.99}
    first, sidecar = _freezer(tmp_path)
    settings = first._selfcal_settings(params)
    assert _freeze(first, "S0", 0, "raw_max", 1000.0, sidecar=sidecar, settings=settings) == 1000.0
    assert _freeze(first, "S0", 0, "components", (1.0, 2.0, 3.0), sidecar=sidecar, settings=settings) == (
        1.0,
        2.0,
        3.0,
    )
    resumed, _ = _freezer(tmp_path)
    assert _freeze(resumed, "S0", 0, "raw_max", 777.0, sidecar=sidecar, settings=settings) == 1000.0
    assert _freeze(resumed, "S0", 0, "components", (9.0, 9.0, 9.0), sidecar=sidecar, settings=settings) == (
        1.0,
        2.0,
        3.0,
    )
    assert _freeze(resumed, "S0", 1, "raw_max", 55.0, sidecar=sidecar, settings=settings) == 55.0
    retuned, _ = _freezer(tmp_path, headroom=0.5)
    new_settings = retuned._selfcal_settings(params)
    assert _freeze(retuned, "S0", 0, "raw_max", 777.0, sidecar=sidecar, settings=new_settings) == 777.0, (
        "other settings: recomputed, not reused"
    )
    other_model, _ = _freezer(tmp_path)
    other_model.selfcal_inference = {"denoise_model": "upsample_nuclei", "eval_mode": "3d"}
    model_settings = other_model._selfcal_settings(params)
    assert _freeze(other_model, "S0", 1, "raw_max", 66.0, sidecar=sidecar, settings=model_settings) == 66.0, (
        "another model's recast is not reused"
    )


def test_two_inputs_for_one_timepoint_are_refused_not_both_denoised(tmp_path):
    """A channel's output is named by its timepoint, so scene_C0_T0001.tif beside
    scene_C0_T0001.ome.tiff, or beside other_C0_T0001.tif, both wrote the same file."""
    from bfs2.preprocessing import denoise_cp3_runner as runner

    folder = tmp_path / "scene_S0"
    folder.mkdir()
    for name in ("scene_S0_C0_T0001.tif", "scene_S0_C0_T0002.tif", "scene_S0_C1_T0001.tif"):
        (folder / name).touch()
    listed = runner._list_tiff_files(folder, "*_C0_T*")
    assert [(t, f.name) for t, f in runner._files_by_timepoint(listed)] == [
        (1, "scene_S0_C0_T0001.tif"),
        (2, "scene_S0_C0_T0002.tif"),
    ]
    for duplicate in ("scene_S0_C0_T0001.ome.tiff", "other_C0_T0001.tif"):
        (folder / duplicate).touch()
        with pytest.raises(ValueError, match="both timepoint 1"):
            runner._files_by_timepoint(runner._list_tiff_files(folder, "*_C0_T*"))
        (folder / duplicate).unlink()
    _finished_tiff(folder / "scene_S0_C1_T0001.tiff")
    assert runner._resolve_all_channels(str(folder)) == [0, 1], "discovery still sees every channel"
