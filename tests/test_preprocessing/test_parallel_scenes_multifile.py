"""The Performance-tab ``parallel_scenes`` slider must fan out across FILES.

It used to apply only to the stage-by-stage branch, which runs when every row of
the file list comes from ONE multi-scene file::

    unique_files = df[path_col].nunique()
    if unique_files == 1 and len(df) > 1:
        # stage-by-stage, parallel_scenes workers

For the common plate layout — many files, one scene each — the other branch ran,
processing rows strictly one at a time. The slider was inert, and because every
downstream autotuner sizes itself from the work it is handed, they all collapsed
to 1: ``Reduced gpu_slots 5 -> 1 (only 1 tasks per GPU across 1 scene(s))`` and
``Multi-GPU z-attenuation: devices=[0, 1] x 1 slot(s)/device``.

Measured on a 116-file plate: 141 s/file at ``parallel_scenes=1`` and 143 s/file
at ``parallel_scenes=8`` — no difference, because the knob did nothing.
"""

from __future__ import annotations

import threading
from pathlib import Path

import pytest


@pytest.mark.unit
def test_segmentation_workers_are_not_driven_by_the_preprocessing_slider():
    """Test that ``parallel_scenes`` does NOT size segmentation.

    It was briefly wired through, on the reasoning that one "process N scenes in
    parallel" control should apply everywhere. That is wrong: preprocessing
    workers are I/O- and subprocess-bound and cheap, while a segmentation worker
    holds a ~1.2 GB Cellpose model plus multi-GB 3D flow tensors. Eight
    concurrent files pinned two 48 GB GPUs at 47 GiB and lost 13 of 25 files to
    CUDA OOM. Segmentation has its own performance controls.
    """
    import inspect

    from bfs2.cli import _segmentation_batch_workers
    from bfs2.segmentation import orchestrator as seg_orch

    pytest.importorskip("streamlit")
    from bfs2.ui.streamlit_app.pages import segment as seg_page

    # Signature takes no slider, and the GPU-count auto-scale is unchanged.
    assert _segmentation_batch_workers(1, 2, True) == 2
    assert _segmentation_batch_workers(1, 1, True) == 1
    assert _segmentation_batch_workers(4, 2, True) == 4
    assert _segmentation_batch_workers(1, 0, False) == 1

    # No live read of the slider in the segmentation paths (comments are fine).
    for module in (seg_orch, seg_page):
        for line in inspect.getsource(module).splitlines():
            code = line.split("#", 1)[0]
            assert "parallel_scenes" not in code, (
                f"{module.__name__} reads parallel_scenes in code: {line.strip()!r}. "
                f"Segmentation must be sized by its own knobs, not a preprocessing slider."
            )


@pytest.mark.unit
def test_multifile_batch_runs_rows_concurrently(monkeypatch, tmp_path):
    """Test that ``_process_csv_batch`` really overlaps rows when the slider is > 1.

    Drives the orchestrator's own per-row path — not a stand-in for it — with a
    stubbed row processor that blocks until every row is in flight. Serially the
    barrier can never be satisfied, so the peak pins at 1 and the assertion
    fails; that is what makes this discriminate rather than merely describe.
    """
    import pandas as pd

    from bfs2.preprocessing import orchestrator

    n_rows = 4
    in_flight = 0
    peak = 0
    lock = threading.Lock()
    barrier = threading.Barrier(n_rows, timeout=10)

    def _fake_row(**kwargs):
        nonlocal in_flight, peak
        with lock:
            in_flight += 1
            peak = max(peak, in_flight)
        try:
            barrier.wait()
        except threading.BrokenBarrierError:  # pragma: no cover - serial fallback
            pass
        with lock:
            in_flight -= 1
        return {"success": True, "output_dir": str(tmp_path), "stages_run": ["preprocess"]}

    monkeypatch.setattr(orchestrator, "_process_csv_row", _fake_row)
    monkeypatch.setattr(orchestrator, "_check_preprocess_stop", lambda _p: None)
    monkeypatch.setattr(orchestrator, "_precalculate_crop_coords", lambda df, *_a, **_k: df)
    monkeypatch.setattr(orchestrator, "_ensure_dual_nuclei_stage_channels", lambda _p: None)
    monkeypatch.setattr(orchestrator, "_run_dual_nuclei_merge", lambda *_a, **_k: (None, None))

    csv_path = tmp_path / "file_list.csv"
    df = pd.DataFrame({"path": [f"/data/file_{i}.nd2" for i in range(n_rows)]})
    df.to_csv(csv_path, index=False)

    orchestrator._process_csv_batch(
        csv_path=csv_path,
        output_dir=tmp_path,
        params={"parallel_scenes": "4"},
        black_reference=False,
        black_reference_mode="offset",
        black_reference_offset=0,
        black_reference_path=None,
        z_attenuation=False,
        z_attenuation_model="exp",
        denoise=False,
        denoise_model="",
    )

    assert peak == n_rows, (
        f"only {peak} row(s) ran concurrently with parallel_scenes={n_rows}; the multi-file "
        f"path is still serialising, so every downstream autotuner sees one file of work."
    )


@pytest.mark.unit
def test_stop_is_polled_while_parallel_rows_are_still_running(monkeypatch, tmp_path):
    """Test that the Stop button stays live during a parallel preprocess.

    The fan-out originally drained with ``for fut in as_completed(futures)``,
    which blocks until a row finishes — so with rows that take minutes, the stop
    check between iterations never ran and Stop did nothing until the whole
    batch was done. Asserted by holding every row open and counting the polls
    that happen in the meantime.
    """
    import pandas as pd

    from bfs2.preprocessing import orchestrator

    n_rows = 2
    release = threading.Event()
    polls_while_busy = 0
    rows_running = 0
    lock = threading.Lock()

    def _fake_row(**_kwargs):
        nonlocal rows_running
        with lock:
            rows_running += 1
        release.wait(timeout=30)
        with lock:
            rows_running -= 1
        return {"success": True, "output_dir": str(tmp_path), "stages_run": ["preprocess"]}

    def _fake_stop(_params):
        nonlocal polls_while_busy
        with lock:
            if rows_running:
                polls_while_busy += 1
                if polls_while_busy >= 2:
                    release.set()

    monkeypatch.setattr(orchestrator, "_process_csv_row", _fake_row)
    monkeypatch.setattr(orchestrator, "_check_preprocess_stop", _fake_stop)
    monkeypatch.setattr(orchestrator, "_precalculate_crop_coords", lambda df, *_a, **_k: df)
    monkeypatch.setattr(orchestrator, "_ensure_dual_nuclei_stage_channels", lambda _p: None)
    monkeypatch.setattr(orchestrator, "_run_dual_nuclei_merge", lambda *_a, **_k: (None, None))

    csv_path = tmp_path / "file_list.csv"
    pd.DataFrame({"path": [f"/data/file_{i}.nd2" for i in range(n_rows)]}).to_csv(csv_path, index=False)

    orchestrator._process_csv_batch(
        csv_path=csv_path,
        output_dir=tmp_path,
        params={"parallel_scenes": str(n_rows)},
        black_reference=False,
        black_reference_mode="offset",
        black_reference_offset=0,
        black_reference_path=None,
        z_attenuation=False,
        z_attenuation_model="exp",
        denoise=False,
        denoise_model="",
    )

    assert polls_while_busy >= 2, (
        f"stop was polled {polls_while_busy} time(s) while rows were in flight; the drain loop "
        f"is blocking again, so Stop is dead for the whole of a parallel preprocess."
    )


@pytest.mark.unit
def test_each_concurrent_row_gets_a_private_params_copy(monkeypatch, tmp_path):
    """Test that rows cannot see each other's params.

    ``_process_csv_row`` mutates the params it is handed (channel indices, crop
    coords, per-row overrides). Sharing one dict across concurrent rows lets a
    late row read an earlier row's crop box — silently cropping the wrong
    region, with no error anywhere. Asserted by mutating from inside each row
    and checking nothing leaks, which a shared dict cannot satisfy.
    """
    import pandas as pd

    from bfs2.preprocessing import orchestrator

    n_rows = 4
    seen: list[dict] = []
    lock = threading.Lock()
    barrier = threading.Barrier(n_rows, timeout=30)

    def _fake_row(**kwargs):
        row_params = kwargs["params"]
        marker = str(kwargs["row"]["path"])
        row_params["crop_coords"] = marker
        try:
            barrier.wait()  # hold every row open so a shared dict would be observed
        except threading.BrokenBarrierError:  # pragma: no cover - serial fallback
            pass
        with lock:
            seen.append({"id": id(row_params), "marker": marker, "read_back": row_params["crop_coords"]})
        return {"success": True, "output_dir": str(tmp_path), "stages_run": ["preprocess"]}

    monkeypatch.setattr(orchestrator, "_process_csv_row", _fake_row)
    monkeypatch.setattr(orchestrator, "_check_preprocess_stop", lambda _p: None)
    monkeypatch.setattr(orchestrator, "_precalculate_crop_coords", lambda df, *_a, **_k: df)
    monkeypatch.setattr(orchestrator, "_ensure_dual_nuclei_stage_channels", lambda _p: None)
    monkeypatch.setattr(orchestrator, "_run_dual_nuclei_merge", lambda *_a, **_k: (None, None))

    csv_path = tmp_path / "file_list.csv"
    shared = {"parallel_scenes": "4"}
    pd.DataFrame({"path": [f"/data/file_{i}.nd2" for i in range(n_rows)]}).to_csv(csv_path, index=False)

    orchestrator._process_csv_batch(
        csv_path=csv_path,
        output_dir=tmp_path,
        params=shared,
        black_reference=False,
        black_reference_mode="offset",
        black_reference_offset=0,
        black_reference_path=None,
        z_attenuation=False,
        z_attenuation_model="exp",
        denoise=False,
        denoise_model="",
    )

    assert len(seen) == n_rows
    assert len({entry["id"] for entry in seen}) == n_rows, "rows shared one params dict"
    for entry in seen:
        assert entry["read_back"] == entry["marker"], "another row overwrote this row's crop coords"
    assert "crop_coords" not in shared, "a row mutated the caller's params dict"


@pytest.mark.unit
@pytest.mark.parametrize(
    ("name", "params", "stage", "expected"),
    [
        ("slider set", {"parallel_scenes": "8"}, "preprocess", 8),
        ("slider at 1", {"parallel_scenes": "1"}, "preprocess", 1),
        ("absent", {}, "preprocess", 1),
        ("empty string", {"parallel_scenes": ""}, "preprocess", 1),
        ("junk", {"parallel_scenes": "abc"}, "preprocess", 1),
        ("zero", {"parallel_scenes": "0"}, "preprocess", 1),
        ("no params", None, "preprocess", 1),
        # GPU-model-bound stages keep their own concurrency control.
        ("segment ignores the slider", {"parallel_scenes": "8"}, "segment", 1),
        ("features ignores the slider", {"parallel_scenes": "8"}, "features", 1),
        ("track ignores the slider", {"parallel_scenes": "8"}, "track", 1),
    ],
)
def test_batch_parallel_scenes_applies_only_to_preprocess(name, params, stage, expected):
    """Test the headless batch loop's per-stage worker width.

    Params load as strings, so ``int(params.get(...))`` trips over an empty or
    malformed value; every degenerate input must fall back to serial rather than
    raise mid-run. And only preprocess fans out: applying this to segment ran 8
    Cellpose volumes at once and exhausted 48 GB of VRAM.
    """
    from bfs2.cli import _batch_parallel_scenes

    assert _batch_parallel_scenes(params, stage) == expected, name


def _batch_concurrency(tmp_path, monkeypatch, stages: str, parallel_scenes: str, n_files: int = 4):
    """Drive `bfs batch` with a blocking stub and report per-stage peak concurrency."""
    import pandas as pd

    from bfs2.cli import BFS2CLI
    from bfs2.config.params_io import ensure_default_params, update_params_in_csv

    params_csv = tmp_path / "configs" / "processing_parameters.csv"
    ensure_default_params(params_csv)
    update_params_in_csv(params_csv, {"parallel_scenes": parallel_scenes})

    paths = []
    for i in range(n_files):
        raw = tmp_path / f"pos{i:03d}.nd2"
        raw.write_bytes(b"")
        paths.append(str(raw))
    filelist = tmp_path / "file_list.csv"
    pd.DataFrame({"path": paths, "scene_index": [0] * n_files, "selected": [True] * n_files}).to_csv(
        filelist, index=False
    )

    in_flight: dict[str, int] = {}
    peak: dict[str, int] = {}
    order: list[tuple[str, str]] = []
    lock = threading.Lock()
    # One barrier per stage: a serial loop can never fill it, so it times out and
    # peak pins at 1 — which is exactly the failure this test must detect.
    barriers = {stage: threading.Barrier(n_files, timeout=5) for stage in stages.split(",")}

    def fake_run_batch_pipeline(**kwargs):
        stage = kwargs["stages"][0]
        with lock:
            in_flight[stage] = in_flight.get(stage, 0) + 1
            peak[stage] = max(peak.get(stage, 0), in_flight[stage])
            order.append((stage, "start"))
        try:
            barriers[stage].wait()
        except threading.BrokenBarrierError:  # pragma: no cover - serial fallback
            pass
        with lock:
            in_flight[stage] -= 1
            order.append((stage, "end"))
        return {"success": True}

    cli = BFS2CLI()
    monkeypatch.setattr(cli, "_run_batch_pipeline", fake_run_batch_pipeline)
    code = cli.batch(
        str(params_csv),
        str(filelist),
        stages=stages,
        output_dir=str(tmp_path / "project"),
        gpu=False,
    )
    return code, peak, order


@pytest.mark.unit
def test_headless_batch_loop_fans_out_across_files(tmp_path, monkeypatch):
    """Test that `bfs batch` really overlaps files during preprocess.

    This loop — not the orchestrator — is where headless runs serialised:
    `bfs batch` explodes the file list into one entry per (file, scene) and ran
    the whole pipeline once per entry, so the orchestrator only ever received a
    single row and every autotuner below it sized itself to 1 task. The GUI took
    a different route and was unaffected, which is why the two diverged.
    """
    code, peak, _ = _batch_concurrency(tmp_path, monkeypatch, "preprocess", parallel_scenes="4", n_files=4)

    assert code == 0
    assert peak["preprocess"] == 4, (
        f"only {peak.get('preprocess')} file(s) ran concurrently with parallel_scenes=4; "
        f"the headless batch loop is still serialising."
    )


@pytest.mark.unit
def test_headless_batch_loop_keeps_segment_serial(tmp_path, monkeypatch):
    """Test that the slider does not fan out a GPU-model-bound stage.

    Eight concurrent segmentations pinned two 48 GB GPUs and lost 13 of 25 files
    to CUDA OOM. Only preprocess may use this knob.
    """
    code, peak, _ = _batch_concurrency(tmp_path, monkeypatch, "segment", parallel_scenes="4", n_files=4)

    assert code == 0
    assert peak["segment"] == 1, f"segment ran {peak.get('segment')} files at once; it must stay serial"


@pytest.mark.unit
def test_headless_batch_stages_remain_a_barrier(tmp_path, monkeypatch):
    """Test that no file starts segment before every file has finished preprocess.

    Downstream stages read the previous stage's outputs for every file, so the
    fan-out must sit INSIDE the per-stage loop.
    """
    code, _, order = _batch_concurrency(tmp_path, monkeypatch, "preprocess,segment", parallel_scenes="4", n_files=4)

    assert code == 0
    last_preprocess_end = max(i for i, (stage, event) in enumerate(order) if stage == "preprocess")
    first_segment_start = min(i for i, (stage, event) in enumerate(order) if stage == "segment")
    assert first_segment_start > last_preprocess_end, "segment started before preprocess finished for every file"


@pytest.mark.unit
def test_boolean_params_are_coerced_not_truthiness_tested():
    """Test that a disabled flag from CSV actually reads as disabled.

    Params load as strings, so ``params.get("x", False)`` returns ``"False"`` —
    a non-empty string, i.e. truthy. Every boolean read through that idiom is
    permanently ON; the BR QC checkbox could never turn itself off.
    """
    from bfs2.preprocessing.black_reference import _bool_param
    from bfs2.preprocessing.orchestrator import _param_bool

    for fn in (_param_bool, _bool_param):
        assert fn({"flag": "False"}, "flag", True) is False, f"{fn.__name__}: 'False' must read as False"
        assert fn({"flag": "false"}, "flag", True) is False, fn.__name__
        assert fn({"flag": "0"}, "flag", True) is False, fn.__name__
        assert fn({"flag": "True"}, "flag", False) is True, fn.__name__
        assert fn({"flag": "yes"}, "flag", False) is True, fn.__name__
        # Absent / empty / unparseable fall back to the caller's default. The
        # non-empty invalid string matters most: it is the one a typo produces,
        # and truthiness would read it as True.
        assert fn({}, "flag", True) is True, fn.__name__
        assert fn({"flag": ""}, "flag", True) is True, fn.__name__
        assert fn({"flag": "invalid"}, "flag", True) is True, fn.__name__
        assert fn({"flag": "invalid"}, "flag", False) is False, fn.__name__
        assert fn(None, "flag", False) is False, fn.__name__


@pytest.mark.unit
def test_br_qc_call_sites_do_not_use_raw_truthiness():
    """Test that the BR QC switches go through the coercing reader.

    Guards the call sites, since the bug is invisible at the callee: passing
    ``params.get("blackref_save_projections", False)`` type-checks fine and
    silently means "always on".
    """
    import inspect

    from bfs2.preprocessing import black_reference, orchestrator

    for module in (orchestrator, black_reference):
        source = inspect.getsource(module)
        # The raw form is the bug; an explicit coercion is fine. Match the
        # assignment so a correctly-coerced read is not flagged.
        for raw in ("save_br_projections=params.get(", "save_br_projections=file_params.get("):
            assert raw not in source, (
                f"{module.__name__} still assigns save_br_projections from a raw .get(); "
                f"the CSV's 'False' is a truthy string, so QC could never be switched off."
            )


@pytest.mark.unit
def test_gpu_denoise_groups_are_bounded_by_the_device_count(monkeypatch, tmp_path):
    """Test that concurrent rows cannot each claim every GPU for denoising.

    In the multi-file path a row's denoise runs with ``gpu_device=None``, which
    makes ``denoise_cp3_parallel`` spread over ALL visible devices. Four
    concurrent rows therefore put 4 x workers Cellpose 3 models on the same two
    cards — the same shape as the segmentation fan-out that lost 13 of 25 files
    to CUDA OOM.
    """
    from bfs2.preprocessing import orchestrator

    monkeypatch.setattr(orchestrator, "_DENOISE_GPU_GATE", None)
    monkeypatch.setattr(orchestrator, "_DENOISE_GPU_GATE_SIZE", 0)
    monkeypatch.setattr(orchestrator, "resolve_gpu_devices", lambda *_a, **_k: [0, 1])

    in_flight = 0
    peak = 0
    lock = threading.Lock()
    release = threading.Event()

    def _fake_denoise(**kwargs):
        nonlocal in_flight, peak
        out = Path(kwargs["output_dir"])
        out.mkdir(parents=True, exist_ok=True)
        (out / "denoised.tif").write_bytes(b"")
        with lock:
            in_flight += 1
            peak = max(peak, in_flight)
        release.wait(timeout=1.0)
        with lock:
            in_flight -= 1
        return 0, out

    def _row(i: int) -> None:
        orchestrator._run_checked_denoise(
            raw_path=tmp_path / f"raw_{i}",
            output_dir=tmp_path / f"out_{i}",
            params={"denoise_use_gpu": "True"},
            cp3_python=None,
            cp3_env_name="bfs2-cp3",
            denoise_cp3_fn=_fake_denoise,
        )

    threads = [threading.Thread(target=_row, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert peak <= 2, f"{peak} rows denoised at once on 2 GPUs; the device gate is not bounding them"


@pytest.mark.unit
def test_cpu_denoise_is_not_gated(monkeypatch, tmp_path):
    """Test that the GPU bound does not serialise CPU denoising.

    The gate exists to protect VRAM. With ``denoise_use_gpu`` off there is
    nothing to protect and throttling to the device count would be a pure
    throughput loss.
    """
    from bfs2.preprocessing import orchestrator

    monkeypatch.setattr(orchestrator, "_DENOISE_GPU_GATE", None)
    monkeypatch.setattr(orchestrator, "_DENOISE_GPU_GATE_SIZE", 0)
    monkeypatch.setattr(orchestrator, "resolve_gpu_devices", lambda *_a, **_k: [0])

    in_flight = 0
    peak = 0
    lock = threading.Lock()
    barrier = threading.Barrier(3, timeout=5)

    def _fake_denoise(**kwargs):
        nonlocal in_flight, peak
        out = Path(kwargs["output_dir"])
        out.mkdir(parents=True, exist_ok=True)
        (out / "denoised.tif").write_bytes(b"")
        with lock:
            in_flight += 1
            peak = max(peak, in_flight)
        try:
            barrier.wait()
        except threading.BrokenBarrierError:  # pragma: no cover - gated fallback
            pass
        with lock:
            in_flight -= 1
        return 0, out

    def _row(i: int) -> None:
        orchestrator._run_checked_denoise(
            raw_path=tmp_path / f"cpu_raw_{i}",
            output_dir=tmp_path / f"cpu_out_{i}",
            params={"denoise_use_gpu": "False"},
            cp3_python=None,
            cp3_env_name="bfs2-cp3",
            denoise_cp3_fn=_fake_denoise,
        )

    threads = [threading.Thread(target=_row, args=(i,)) for i in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert peak == 3, f"CPU denoise was throttled to {peak}; the gate must apply to GPU runs only"


@pytest.mark.unit
def test_a_stop_request_inside_a_row_aborts_the_batch(monkeypatch, tmp_path):
    """Test that a stop raised deep inside a row is not filed as a file failure.

    ``_process_csv_row`` polls ``_check_preprocess_stop`` inside its stages, so
    the per-row ``except Exception`` swallowed the abort: every running row was
    logged as "File failed", and the batch kept starting queued rows until the
    outer poll happened to notice.
    """
    import pandas as pd

    from bfs2.preprocessing import orchestrator
    from bfs2.utils.stop_flag import StopProcessing

    def _fake_row(**_kwargs):
        raise StopProcessing("Preprocessing stopped by user request")

    monkeypatch.setattr(orchestrator, "_process_csv_row", _fake_row)
    monkeypatch.setattr(orchestrator, "_check_preprocess_stop", lambda _p: None)
    monkeypatch.setattr(orchestrator, "_precalculate_crop_coords", lambda df, *_a, **_k: df)
    monkeypatch.setattr(orchestrator, "_ensure_dual_nuclei_stage_channels", lambda _p: None)
    monkeypatch.setattr(orchestrator, "_run_dual_nuclei_merge", lambda *_a, **_k: (None, None))

    csv_path = tmp_path / "file_list.csv"
    pd.DataFrame({"path": [f"/data/file_{i}.nd2" for i in range(3)]}).to_csv(csv_path, index=False)

    for workers in ("1", "3"):  # sequential and parallel branches both
        with pytest.raises(StopProcessing):
            orchestrator._process_csv_batch(
                csv_path=csv_path,
                output_dir=tmp_path,
                params={"parallel_scenes": workers},
                black_reference=False,
                black_reference_mode="offset",
                black_reference_offset=0,
                black_reference_path=None,
                z_attenuation=False,
                z_attenuation_model="exp",
                denoise=False,
                denoise_model="",
            )


@pytest.mark.unit
def test_clear_br_cache_keeps_the_lock_registry():
    """Test that clearing the BR caches does not drop the per-source locks.

    Dropping them races ``setdefault``, and a thread already holding the lock
    for a key would keep it while the next caller received a brand-new one —
    both would then decode the same BR, or write the same QC set, which is what
    the registry exists to prevent.
    """
    from bfs2.preprocessing import black_reference as br

    lock = br._br_load_lock("some/br.nd2")
    br.clear_br_cache()

    assert br._br_load_lock("some/br.nd2") is lock, "clear_br_cache replaced a live lock"
