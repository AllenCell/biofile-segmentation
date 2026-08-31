"""Tests for the CZIReader benchmark harness (``scripts/bench_czi_reader.py``).

The phases themselves need a real CZI and a network, so they are not exercised
here. What is tested is the pure logic that decides what the numbers *mean* —
the unit conversions, the best-of-N reduction, and the verdict — because those
are what a reader trusts when deciding whether the link, the CPU, or libCZI is
the limit, and a silent error there sends the next investigation the wrong way.
"""

import importlib.util
import sys
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "bench_reader_harness.py"


def _load_module():
    """Import the script by path — scripts/ is not a package."""
    spec = importlib.util.spec_from_file_location("bench_reader_harness", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["bench_reader_harness"] = module
    spec.loader.exec_module(module)
    return module


bench = _load_module()


def _load_cli(name: str):
    """Load one of the thin CLI wrappers (the harness itself has no main())."""
    path = _SCRIPT.parent / name
    spec = importlib.util.spec_from_file_location(name[:-3], path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name[:-3]] = module
    spec.loader.exec_module(module)
    return module


czi_cli = _load_cli("bench_czi_reader.py")


@pytest.mark.unit
@pytest.mark.parametrize(
    "path,expected",
    [
        ("https://example.com/a.czi", True),
        ("http://example.com/a.czi", True),
        ("s3://bucket/a.czi", False),
        ("/data/a.czi", False),
        (r"C:\data\a.czi", False),
    ],
)
def test_is_remote_matches_the_schemes_libczi_streams(path, expected):
    """Only http(s) is remote here: it is what curl streams and what raw HTTP can probe."""
    assert bench.is_remote(path) is expected


@pytest.mark.unit
def test_ensure_bfs2_importable_is_a_noop_when_already_installed():
    """An installed bfs2 must win — never shadow the env the caller meant to measure."""
    before = list(sys.path)
    assert bench.ensure_bfs2_importable() is False
    assert sys.path == before


@pytest.mark.unit
def test_ensure_bfs2_importable_adds_the_checkout_when_missing(monkeypatch):
    """Running from scripts/ puts only that dir on sys.path, so `bfs2` was unimportable."""
    monkeypatch.setattr(bench.importlib.util, "find_spec", lambda _name: None)
    monkeypatch.setattr(sys, "path", list(sys.path))

    assert bench.ensure_bfs2_importable() is True

    root = str(Path(bench.__file__).resolve().parent.parent)
    assert sys.path[0] == root
    assert (Path(root) / "bfs2" / "__init__.py").exists()


@pytest.mark.unit
def test_stack_megabytes_uses_decimal_mb():
    """MB must be decimal so it divides cleanly into the MB/s and Gbit/s columns."""
    # 40 z x 1000 x 1000 x 2 bytes = 80,000,000 bytes
    assert bench.stack_megabytes(40, 1000, 1000, 2) == pytest.approx(80.0)


@pytest.mark.unit
def test_rates_converts_to_mbps_and_gbit():
    mbps, gbit = bench.rates(800.0, 2.0)
    assert mbps == pytest.approx(400.0)
    assert gbit == pytest.approx(3.2)


@pytest.mark.unit
def test_rates_returns_zero_for_nonpositive_time():
    """A zero-length measurement must not raise or report infinite throughput."""
    assert bench.rates(100.0, 0.0) == (0.0, 0.0)
    assert bench.rates(100.0, -1.0) == (0.0, 0.0)


@pytest.mark.unit
def test_best_of_returns_best_and_median():
    """Best is the headline; median exposes an unstable link when the two diverge."""
    samples = iter([5.0, 1.0, 3.0])
    best, median = bench.best_of(lambda: next(samples), repeats=3)
    assert best == 1.0
    assert median == 3.0


@pytest.mark.unit
def test_best_of_runs_at_least_once_for_nonsense_repeats():
    calls = []
    best, median = bench.best_of(lambda: calls.append(1) or 2.0, repeats=0)
    assert calls == [1]
    assert best == median == 2.0


@pytest.mark.unit
def test_verdict_flags_a_link_limited_reader():
    """Close to raw HTTP means there is nothing left to win in the reader."""
    message = bench.verdict(reader_mbps=300.0, raw_mbps=400.0)
    assert "link is the limit" in message


@pytest.mark.unit
def test_verdict_flags_a_reader_limited_by_its_own_request_pattern():
    """A wide gap points at the reader, not back at thread tuning."""
    message = bench.verdict(reader_mbps=89.0, raw_mbps=666.0)
    assert "7.5x gap" in message
    assert "Neither the link nor CPU is the limit" in message


@pytest.mark.unit
def test_verdict_never_names_a_backend_it_did_not_measure():
    """This harness serves CZI and ND2; the ND2 run must not blame libCZI.

    The first bench_nd2_reader.py run printed "this is libCZI's per-subblock
    request pattern" for RemoteND2Reader, which does not use libCZI at all.
    """
    message = bench.verdict(reader_mbps=49.0, raw_mbps=757.0, label="ND2 reader")
    assert "libCZI" not in message
    assert message.startswith("ND2 reader")


@pytest.mark.unit
def test_verdict_label_defaults_without_a_caller_supplied_name():
    """The label is optional so the harness stays usable from a bare call."""
    assert bench.verdict(reader_mbps=49.0, raw_mbps=757.0).startswith("reader")


@pytest.mark.unit
@pytest.mark.parametrize("raw,reader", [(0.0, 100.0), (100.0, 0.0), (0.0, 0.0)])
def test_verdict_without_a_baseline_says_so(raw, reader):
    """Never imply a conclusion when the comparison was not run."""
    assert "No baseline" in bench.verdict(reader_mbps=reader, raw_mbps=raw)


@pytest.mark.unit
def test_cpu_sampler_reports_none_without_psutil(monkeypatch):
    """psutil is optional; timings are the point and CPU is corroboration."""
    monkeypatch.setitem(sys.modules, "psutil", None)
    sampler = bench.CpuSampler()
    monkeypatch.setattr(sampler, "_proc", None)
    with sampler:
        pass
    assert sampler.cores is None


@pytest.mark.unit
def test_timepoint_warning_is_silent_when_every_read_is_distinct():
    assert bench.timepoint_warning(available=81, needed=16) is None
    assert bench.timepoint_warning(available=16, needed=16) is None


@pytest.mark.unit
def test_timepoint_warning_fires_when_the_sweep_wraps():
    """Wrapping means later rows are cache hits — the trap that faked a 5x speedup."""
    message = bench.timepoint_warning(available=1, needed=7)
    assert "1 timepoint(s) available but 7 reads planned" in message
    assert "subblock cache" in message


@pytest.mark.unit
def test_cpu_note_is_empty_without_a_reading():
    assert bench._cpu_note(None) == ""
    assert "2.0 cores" in bench._cpu_note(2.0)


@pytest.mark.unit
def test_reader_adapter_carries_everything_the_phases_need():
    """The adapter is the whole ND2/CZI seam — one missing field breaks a phase."""
    adapter = bench.ReaderAdapter(
        label="ND2", path="x.nd2", make=lambda: None, shape=lambda _r: (4, 5), reset=lambda: None
    )
    assert adapter.label == "ND2"
    assert adapter.shape(None) == (4, 5)
    assert adapter.make() is None
    assert adapter.reset() is None


@pytest.mark.unit
def test_nd2_harness_reuses_the_czi_phases():
    """One implementation of the phases, or the two formats stop being comparable."""
    spec = importlib.util.spec_from_file_location(
        "bench_nd2_reader", Path(bench.__file__).resolve().parent / "bench_nd2_reader.py"
    )
    nd2 = importlib.util.module_from_spec(spec)
    sys.modules["bench_nd2_reader"] = nd2
    spec.loader.exec_module(nd2)

    # Loaded by path, so it is a distinct module object — what matters is that
    # it is the same source, not a second copy of the phases that could drift.
    assert nd2.bench.__file__ == bench.__file__
    assert nd2.bench.phase_steady.__code__.co_filename == bench.phase_steady.__code__.co_filename
    assert not hasattr(nd2, "phase_steady"), "ND2 must not define its own phases"


@pytest.mark.unit
def test_both_harnesses_expose_the_same_knobs():
    """Differing defaults would make the two runs incomparable."""
    czi = bench.build_parser("czi").parse_args(["a.czi"])
    nd2_parser = bench.build_parser("nd2")
    nd2_parser.set_defaults(cache_mb=0)
    nd2 = nd2_parser.parse_args(["a.nd2"])
    for field in ("phases", "repeats", "threads", "shapes", "streams"):
        assert getattr(czi, field) == getattr(nd2, field), field


@pytest.mark.unit
def test_unknown_phase_is_rejected(capsys):
    """A typo'd phase must fail loudly rather than silently measuring nothing.

    Validation runs before the reader import, so this needs no CZI backend.
    """
    with pytest.raises(SystemExit):
        czi_cli.main(["https://example.com/a.czi", "--phases", "bogus"])
    assert "unknown phase" in capsys.readouterr().err


@pytest.mark.unit
def test_malformed_shape_pair_is_rejected(capsys):
    """A one-sided --shapes would otherwise fail mid-run, inside the steady phase."""
    with pytest.raises(SystemExit):
        czi_cli.main(["https://example.com/a.czi", "--shapes", "4"])
    assert "--shapes expects" in capsys.readouterr().err


@pytest.mark.unit
@pytest.mark.parametrize("shape", ["4x", "x8", "4xz"])
def test_non_integer_shape_dimension_is_rejected(shape, capsys):
    """'4x' splits into two parts, so the arity check alone lets it through."""
    with pytest.raises(SystemExit):
        czi_cli.main(["https://example.com/a.czi", "--shapes", shape])
    assert "integer dimensions" in capsys.readouterr().err


@pytest.mark.unit
@pytest.mark.parametrize("shape", ["0x8", "8x0", "-1x8"])
def test_non_positive_shape_dimension_is_rejected(shape, capsys):
    """A zero width builds an empty executor and silently measures nothing.

    Passed as ``--shapes=<value>``: argparse reads a separate ``-1x8`` token as
    an option rather than a value, so the split form never reaches the guard.
    """
    with pytest.raises(SystemExit):
        czi_cli.main(["https://example.com/a.czi", f"--shapes={shape}"])
    assert "must be positive" in capsys.readouterr().err


# --- configured-shape mapping and the new phases -----------------------------


@pytest.mark.unit
@pytest.mark.parametrize("io_workers", [4, 8, 12, 32])
def test_pipeline_shape_reports_the_capped_remote_shapes(io_workers):
    """Both readers land on the same measured 4 x 8 shape, whatever io_workers says."""
    pytest.importorskip("psutil")  # raw_extraction imports the memory helpers
    assert bench.pipeline_shape(io_workers, "https://example.com/a.czi", is_nd2=False) == (4, 8)
    assert bench.pipeline_shape(io_workers, "https://example.com/a.nd2", is_nd2=True) == (4, 8)


@pytest.mark.unit
def test_pipeline_shape_leaves_local_paths_uncapped():
    """The caps are remote-only; a local path keeps the io_workers it was given."""
    pytest.importorskip("psutil")
    outer, inner = bench.pipeline_shape(12, "/data/a.czi", is_nd2=False)
    assert outer == 12
    assert inner == 8


@pytest.mark.unit
def test_fetch_phase_skips_when_the_adapter_has_no_transport_hook(capsys):
    """CZI fetches inside libCZI, so the phase must say so rather than pretend."""
    adapter = bench.ReaderAdapter(
        label="CZI", path="https://example.com/a.czi", make=lambda: None, shape=lambda r: (1, 1), reset=lambda: None
    )
    bench.phase_fetch(adapter, [1, 8], repeats=1)
    assert "fetches inside its native library" in capsys.readouterr().out


@pytest.mark.unit
def test_config_phase_skips_without_a_shape_mapping(capsys):
    """No mapping means no claim about what production would run."""
    adapter = bench.ReaderAdapter(
        label="ND2", path="https://example.com/a.nd2", make=lambda: None, shape=lambda r: (1, 1), reset=lambda: None
    )
    bench.phase_config(adapter, [4], repeats=1, raw_mbps=100.0)
    assert "supplied no mapping" in capsys.readouterr().out


@pytest.mark.unit
def test_fetch_phase_drives_the_adapter_transport(capsys, monkeypatch):
    """The phase must actually call raw_fetch, once per 16 MB chunk."""
    # phase_fetch sizes its chunk plan with a real HEAD request. Stub it so this
    # stays a unit test: otherwise the plan (and expected_chunks) depends on the
    # network, and an offline or DNS-hijacking environment changes the answer.
    monkeypatch.setattr(bench, "object_size", lambda _url: 0)
    calls: list[tuple[int, int]] = []

    def fake_fetch(offset: int, size: int) -> bytes:
        calls.append((offset, size))
        return b""

    adapter = bench.ReaderAdapter(
        label="ND2",
        path="https://example.com/a.nd2",
        make=lambda: None,
        shape=lambda r: (1, 1),
        reset=lambda: None,
        raw_fetches={"fake": fake_fetch},
    )
    bench.phase_fetch(adapter, [4], repeats=1)

    expected_chunks = bench.RAW_TOTAL_BYTES // bench.RAW_CHUNK_BYTES
    assert len(calls) == expected_chunks
    assert {size for _offset, size in calls} == {bench.RAW_CHUNK_BYTES}
    assert "streams=4" in capsys.readouterr().out


@pytest.mark.unit
def test_new_phases_are_registered_and_accepted():
    """Both phases must be selectable, or --phases would reject them."""
    assert "fetch" in bench.PHASES
    assert "config" in bench.PHASES
    args = bench.build_parser("d").parse_args(["p", "--phases", "fetch,config"])
    bench.validate_args(args)  # must not raise


@pytest.mark.unit
@pytest.mark.parametrize("bad", ["4,abc", "4,0", "0", "-2"])
def test_validate_args_rejects_malformed_outers(bad, capsys):
    """--outers gets the same up-front check as --shapes.

    Unvalidated, a non-integer raised a bare ValueError and a 0 reached
    ThreadPoolExecutor(max_workers=0) — both deep inside the scaling phase, after the
    earlier phases had already printed their tables.
    """
    args = bench.build_parser("d").parse_args(["p", "--outers", bad])
    with pytest.raises(SystemExit) as exc:
        bench.validate_args(args)
    assert exc.value.code == 2
    assert "--outers" in capsys.readouterr().err


@pytest.mark.unit
def test_validate_args_accepts_well_formed_outers():
    args = bench.build_parser("d").parse_args(["p", "--outers", "1,2,4,8"])
    bench.validate_args(args)  # must not raise


# --- Z bound keeps the sweeps affordable ------------------------------------


class _Probe:
    num_z = 153
    num_timepoints = 240

    class dtype:
        itemsize = 2


@pytest.mark.unit
def test_zcrop_bounds_z_and_keeps_frames_full_size():
    """Chunk size is part of what is measured, so only Z may shrink."""
    adapter = bench.ReaderAdapter(
        label="ND2", path="x.nd2", make=lambda: None, shape=lambda _r: (1952, 1952), reset=lambda: None
    )
    crop, mb = bench.zcrop(_Probe(), adapter, z_slices=48)
    assert crop == (0, 48, 0, 1952, 0, 1952)
    assert mb == pytest.approx(bench.stack_megabytes(48, 1952, 1952, 2))


@pytest.mark.unit
def test_zcrop_returns_no_crop_for_the_whole_stack():
    """z_slices=0 must read the full stack, not a zero-length one."""
    adapter = bench.ReaderAdapter(
        label="ND2", path="x.nd2", make=lambda: None, shape=lambda _r: (1952, 1952), reset=lambda: None
    )
    crop, mb = bench.zcrop(_Probe(), adapter, z_slices=0)
    assert crop is None
    assert mb == pytest.approx(bench.stack_megabytes(153, 1952, 1952, 2))


@pytest.mark.unit
def test_zcrop_never_extends_past_the_stack():
    """A bound larger than the file must not fabricate slices that do not exist."""
    adapter = bench.ReaderAdapter(
        label="CZI", path="x.czi", make=lambda: None, shape=lambda _r: (100, 100), reset=lambda: None
    )
    crop, mb = bench.zcrop(_Probe(), adapter, z_slices=10_000)
    assert crop is None
    assert mb == pytest.approx(bench.stack_megabytes(153, 100, 100, 2))


@pytest.mark.unit
def test_z_slices_default_is_at_least_the_widest_default_thread_count():
    """A bound below the widest row would starve it and fake a plateau."""
    args = bench.build_parser("d").parse_args(["p"])
    assert args.z_slices >= max(int(x) for x in args.threads.split(","))


# --- chunk plans scale with the stream width ---------------------------------
#
# A fixed byte span silently caps concurrency. 512 MB of 16 MB chunks is 32
# tasks, so a streams=64 row had only 32 to run and could never exceed 32-way
# — the apparent plateau past 32 streams was this bug, not the link.


@pytest.mark.unit
@pytest.mark.parametrize("width", [64, 96, 128])
def test_chunk_plan_gives_wide_rows_more_work_than_threads(width):
    """Every width must have strictly more requests than threads to saturate."""
    plan = bench.chunk_plan([width], size=64 << 30)
    assert plan[width] >= width * bench.RAW_CHUNKS_PER_STREAM
    assert plan[width] > width


@pytest.mark.unit
def test_chunk_plan_keeps_the_floor_for_narrow_rows():
    """Narrow widths keep the original 512 MB span so old numbers stay comparable."""
    floor = bench.RAW_TOTAL_BYTES // bench.RAW_CHUNK_BYTES
    plan = bench.chunk_plan([1, 8, 16], size=64 << 30)
    assert set(plan.values()) == {floor}


@pytest.mark.unit
def test_chunk_plan_clamps_to_the_object():
    """Ranges past the end return 416 and abort the phase — never plan past it."""
    size = 100 << 20  # 100 MB -> 6 whole 16 MB chunks
    plan = bench.chunk_plan([8, 128], size=size)
    assert set(plan.values()) == {size // bench.RAW_CHUNK_BYTES}


@pytest.mark.unit
def test_chunk_plan_never_plans_zero_chunks():
    """An object smaller than one chunk must still produce a runnable plan."""
    assert bench.chunk_plan([8], size=1024)[8] == 1


@pytest.mark.unit
def test_saturation_warning_names_the_starved_widths():
    """A row with fewer requests than threads looks like a plateau — say so."""
    message = bench.saturation_warning({8: 32, 128: 6})
    assert message is not None
    assert "128" in message
    assert "plateau" in message


@pytest.mark.unit
def test_saturation_warning_is_silent_when_every_row_saturates():
    assert bench.saturation_warning({8: 32, 64: 128}) is None


@pytest.mark.unit
def test_default_streams_probe_past_the_old_plateau():
    """The 32->64 plateau was a harness artefact; the default must look past it."""
    args = bench.build_parser("d").parse_args(["p"])
    widths = [int(x) for x in args.streams.split(",")]
    assert max(widths) >= 128


@pytest.mark.unit
def test_object_size_returns_zero_when_it_cannot_probe(monkeypatch):
    """A failed HEAD must degrade to the fixed span, not abort the phase."""

    def _boom(*_args, **_kwargs):
        raise OSError("no route to host")

    # Raise rather than relying on a real DNS failure: resolvers that hijack
    # NXDOMAIN would answer, and the 30s timeout would stall the suite.
    monkeypatch.setattr(bench.urllib.request, "urlopen", _boom)
    assert bench.object_size("https://invalid.invalid/nope") == 0


# --- the harness is shared, and neither CLI redefines it ---------------------


@pytest.mark.unit
def test_both_clis_wrap_the_same_harness():
    """One implementation of the phases, or the two formats stop being comparable."""
    nd2_cli = _load_cli("bench_nd2_reader.py")
    assert czi_cli.bench.__file__ == bench.__file__
    assert nd2_cli.bench.__file__ == bench.__file__
    for cli in (czi_cli, nd2_cli):
        assert not hasattr(cli, "phase_steady"), "a CLI must not define its own phases"


@pytest.mark.unit
def test_czi_supplies_no_transport_hook():
    """libCZI owns the CZI transport in C++, so there is nothing to A/B."""
    source = (_SCRIPT.parent / "bench_czi_reader.py").read_text()
    assert "raw_fetches" not in source.split('"""')[2], "CZI must not claim a Python-level transport"


# --- the scaling phase: does concurrency buy anything, and where -------------
#
# steady showed ND2 flat at ~260 MB/s local and ~55 remote across an 8x increase
# in outer workers, while CZI scaled nearly linearly. Each outer worker builds
# its own reader, so something shared serializes ND2. This phase runs the
# transport and the reader at the same concurrency so the two can be compared.


class _ScalingReader:
    num_z = 48
    num_timepoints = 240

    class dtype:
        itemsize = 2

    def __init__(self, log):
        self._log = log

    def read_zstack(self, t, c, s=0, max_workers=None, crop=None):
        import numpy as np

        self._log.append(("read", max_workers))
        return np.zeros((1, 1, 1), dtype="uint16")

    def close(self):
        pass


def _scaling_adapter(log, *, with_transport: bool):
    fetches = None
    if with_transport:

        def fetch(offset: int, size: int) -> bytes:
            log.append(("fetch", size))
            return b""

        fetches = {"stub": fetch}
    return bench.ReaderAdapter(
        label="ND2",
        path="https://example.com/a.nd2",
        make=lambda: _ScalingReader(log),
        shape=lambda _r: (256, 256),
        reset=lambda: None,
        raw_fetches=fetches,
    )


@pytest.mark.unit
def test_scaling_phase_runs_both_columns(capsys):
    """Reader and transport must be exercised at each outer count."""
    log: list[tuple[str, object]] = []
    bench.phase_scaling(_scaling_adapter(log, with_transport=True), [1, 2], inner=8, repeats=1, z_slices=8)

    out = capsys.readouterr().out
    assert "outer=1" in out and "outer=2" in out
    assert "transport" in out and "reader" in out
    assert any(kind == "fetch" for kind, _ in log)
    assert any(kind == "read" for kind, _ in log)


@pytest.mark.unit
def test_scaling_phase_passes_the_inner_width_to_the_reader():
    """The reader column must use the inner width, or the two columns differ."""
    log: list[tuple[str, object]] = []
    bench.phase_scaling(_scaling_adapter(log, with_transport=False), [1], inner=4, repeats=1, z_slices=8)
    assert ("read", 4) in log


@pytest.mark.unit
def test_scaling_phase_still_reports_the_reader_without_a_transport_hook(capsys):
    """CZI has no Python-level transport; the reader column must still run."""
    log: list[tuple[str, object]] = []
    bench.phase_scaling(_scaling_adapter(log, with_transport=False), [1], inner=8, repeats=1, z_slices=8)

    out = capsys.readouterr().out
    assert "no transport hook" in out
    assert "reader" in out
    assert not any(kind == "fetch" for kind, _ in log)


@pytest.mark.unit
def test_scaling_is_registered_and_selectable():
    assert "scaling" in bench.PHASES
    args = bench.build_parser("d").parse_args(["p", "--phases", "scaling"])
    bench.validate_args(args)
    assert [int(x) for x in args.outers.split(",")] == [1, 2, 4, 8]


@pytest.mark.unit
def test_scaling_phase_reports_wire_volume_when_a_counter_is_supplied(capsys):
    """Decoded MB/s cannot distinguish a slow reader from an over-fetching one."""
    import contextlib

    log: list[tuple[str, object]] = []
    adapter = _scaling_adapter(log, with_transport=False)

    @contextlib.contextmanager
    def counter():
        # 4x the returned bytes, the interleaved-amplification signature.
        stats = {"calls": 0, "bytes": 0}
        yield stats
        stats["calls"] = 12
        stats["bytes"] = 4 * int(bench.stack_megabytes(8, 256, 256, 2) * 1e6)

    adapter.fetch_counter = counter
    bench.phase_scaling(adapter, [1], inner=8, repeats=1, z_slices=8)

    out = capsys.readouterr().out
    assert "wire" in out
    assert "4.0x returned" in out
    assert "12 reqs" in out


@pytest.mark.unit
def test_scaling_phase_omits_wire_volume_without_a_counter(capsys):
    """CZI cannot be instrumented from Python; the row must not imply otherwise."""
    log: list[tuple[str, object]] = []
    bench.phase_scaling(_scaling_adapter(log, with_transport=False), [1], inner=8, repeats=1, z_slices=8)
    assert "wire" not in capsys.readouterr().out
