"""Progress of the network passes over one volume (bfs2.segmentation.network_progress).

A 3-D Cellpose evaluation of a (153, 596, 596) volume ran 5,876 tiles through the network in 12 minutes
on a busy machine (Dec 2026) and reported nothing until the last one: the job panel read "0/1 done" and
the log was silent, so a working run looked hung. The engine now counts its tiles through a tracker.

The engine tests run band_run3d through the fake ``cellpose`` package of test_band_run3d_ci.py (CI
installs neither torch nor Cellpose).
"""

from __future__ import annotations

import ast
import logging
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from bfs2.segmentation import band_run3d, network_progress
from bfs2.segmentation.band_run3d import Anchor, anchored_box, run_3D_banded, run_net_2d_anchored, run_net_3d
from bfs2.segmentation.network_progress import NetworkProgress
from tests.test_segmentation.test_band_run3d_ci import (  # noqa: F401 - fixtures
    _Net,
    _same,
    _volume,
    _yf_in_ram,
    fake_cellpose,
)
from tests.test_segmentation.test_tile_grid import BATCH, BSIZE, _anchored, _blobs, _model

pytestmark = pytest.mark.unit


class _Clock:
    """Stands in for the module's ``time``: the tests move it by hand."""

    def __init__(self) -> None:
        self.now = 1000.0

    def monotonic(self) -> float:
        return self.now


@pytest.fixture
def clock(monkeypatch):
    fake = _Clock()
    monkeypatch.setattr(network_progress, "time", fake)
    return fake


@pytest.fixture(autouse=True)
def _no_listener_left_behind():
    assert network_progress._listeners == []
    yield
    with network_progress._listeners_lock:
        network_progress._listeners.clear()


@pytest.fixture
def heard():
    """Every ``(key, progress)`` the listeners are told, in order."""
    events: list[tuple[object, NetworkProgress | None]] = []
    network_progress.add_listener(lambda key, progress: events.append((key, progress)))
    return events


def test_percent_rounds_down_so_100_means_every_tile_is_through():
    assert NetworkProgress("nuclei", 5875, 5876).percent == 99
    assert NetworkProgress("nuclei", 5876, 5876).percent == 100
    assert NetworkProgress("nuclei", 0, 0).percent == 100


def test_listeners_hear_the_start_then_at_most_one_report_a_second_and_always_the_last_tile(clock, heard):
    with network_progress.scope("nuclei"):
        tracker = network_progress.Tracker(10)
        for step, tiles in ((0.2, 1), (0.3, 1), (0.6, 1), (0.1, 1), (1.0, 2), (0.1, 4)):
            clock.now += step
            tracker.advance(tiles)
    progress = [p for _key, p in heard]
    assert progress == [
        NetworkProgress("nuclei", 0, 10),  # the tracker's creation: the panel shows the network has started
        NetworkProgress("nuclei", 3, 10),  # 1.1 s after it
        NetworkProgress("nuclei", 6, 10),  # 1.1 s after that
        NetworkProgress("nuclei", 10, 10),  # the last tile, 0.1 s later: never held back
        None,  # the scope ended
    ]
    assert len({key for key, _p in heard}) == 1, "one scope is one key"


def test_leaving_a_scope_by_exception_still_tells_the_listeners_it_ended(heard):
    with pytest.raises(RuntimeError, match="CUDA"), network_progress.scope("cells"):
        network_progress.Tracker(4).advance(1)
        raise RuntimeError("CUDA out of memory")
    assert [p for _key, p in heard] == [NetworkProgress("cells", 0, 4), None]


def test_a_tracker_outside_a_scope_tells_no_listener(heard):
    tracker = network_progress.Tracker(3)
    tracker.advance(3)
    assert heard == []


def test_with_no_listener_nothing_is_notified(monkeypatch, clock):
    """``bfs batch`` and the API register none: the hook is a time check per network batch."""

    def _must_not_run(*_a):
        raise AssertionError("no listener is registered")

    monkeypatch.setattr(network_progress, "_notify", _must_not_run)
    with network_progress.scope("nuclei"):
        tracker = network_progress.Tracker(2)
        clock.now += 5
        tracker.advance(2)


def test_a_listener_that_raises_is_dropped_and_the_segmentation_goes_on(heard, caplog):
    def _broken(_key, _progress):
        raise ValueError("display bug")

    network_progress.add_listener(_broken)
    with caplog.at_level(logging.WARNING, logger="bfs2.segmentation.network_progress"), network_progress.scope("n"):
        tracker = network_progress.Tracker(2)
        tracker.advance(2)
    assert _broken not in network_progress._listeners
    assert caplog.text.count("listener raised and was removed") == 1
    assert [p for _key, p in heard] == [NetworkProgress("n", 0, 2), NetworkProgress("n", 2, 2), None]


def test_each_thread_reports_under_its_own_scope(heard):
    """Nuclei and cells are evaluated on two pool threads at once."""
    both_inside = threading.Barrier(2)

    def evaluate(label: str) -> None:
        with network_progress.scope(label):
            both_inside.wait(5)
            network_progress.Tracker(1).advance(1)

    threads = [threading.Thread(target=evaluate, args=(label,)) for label in ("nuclei", "cells")]
    for t in threads:
        t.start()
    for t in threads:
        t.join(5)
    labels_by_key: dict[object, set[str]] = {}
    for key, progress in heard:
        if progress is not None:
            labels_by_key.setdefault(key, set()).add(progress.label)
    assert sorted(labels_by_key.values(), key=sorted) == [{"cells"}, {"nuclei"}]


def test_a_slow_volume_logs_every_interval_and_a_fast_one_not_at_all(clock, caplog):
    with caplog.at_level(logging.INFO, logger="bfs2.segmentation.network_progress"):
        with network_progress.scope("nuclei"):
            slow = network_progress.Tracker(5876)
            for _ in range(7):
                clock.now += 10
                slow.advance(32)
        fast = network_progress.Tracker(64)  # no scope: a caller that names no compartment
        clock.now += network_progress.LOG_INTERVAL_S - 1
        fast.advance(64)
        late = network_progress.Tracker(1000)
        clock.now += network_progress.LOG_INTERVAL_S
        late.advance(500)
    assert [r.getMessage() for r in caplog.records] == [
        "nuclei network passes: 96 of 5,876 tiles (1%), 0.5 min so far",
        "nuclei network passes: 192 of 5,876 tiles (3%), 1.0 min so far",
        "network passes: 500 of 1,000 tiles (50%), 0.5 min so far",
    ]


# --------------------------------------------------------------------------------------------------
# The engine: every path that runs tiles through the batcher counts them, and counts them exactly
# --------------------------------------------------------------------------------------------------


def _reported(monkeypatch, run):
    """``run()`` inside a scope with every network batch reported: ``(its result, the progress heard)``."""
    monkeypatch.setattr(network_progress, "NOTIFY_INTERVAL_S", 0.0)
    events: list[NetworkProgress | None] = []

    def listener(_key, progress):
        events.append(progress)

    network_progress.add_listener(listener)
    try:
        with network_progress.scope("nuclei"):
            result = run()
    finally:
        network_progress.remove_listener(listener)
    return result, events


def _assert_counts_every_tile(events, stats) -> None:
    assert len(events) > 1, "the engine reported no network pass"
    *progress, ended = events
    assert ended is None
    assert progress[0].done == 0, "the first report is the start"
    done = [p.done for p in progress]
    assert done == sorted(done) and len(set(done)) == len(done), "every batch moves the count forward"
    assert len(progress) == stats["forwards"] + 1, "one report per network batch"
    assert {p.total for p in progress} == {stats["tiles"]}, "the total is known before the first batch"
    assert progress[-1].done == stats["tiles"], "the count ends on the total"


@pytest.mark.parametrize("policy", ["pack", "same_size", "same_slot", "full"])
@pytest.mark.parametrize(
    "layout", [{}, {"band_rows": 7}, {"band_rows": BSIZE + 3, "block_cols": 9}], ids=["one-block", "bands", "blocks"]
)
def test_run_3d_banded_counts_every_tile_of_every_block(fake_cellpose, monkeypatch, policy, layout):
    imgs = _volume((19, 44, 37), 2)
    stats = band_run3d._new_stats()
    _out, events = _reported(
        monkeypatch,
        lambda: run_3D_banded(_Net(), imgs, 5, False, 0.1, BSIZE, batch_policy=policy, stats=stats, **layout),
    )
    _assert_counts_every_tile(events, stats)


def test_run_net_3d_counts_every_tile_through_a_z_resize_and_an_x_split(fake_cellpose, monkeypatch):
    x = _volume((6, 50, 41), 1, seed=2)
    model = SimpleNamespace(backbone="cpdino", net=_Net())
    stats = band_run3d._new_stats()
    blocks = [((0, 20), ((0, 18), (18, 41))), ((20, 50), ((0, 41),))]
    _out, events = _reported(
        monkeypatch,
        lambda: run_net_3d(model, x, batch_size=4, bsize=BSIZE, anisotropy=2.5, blocks=blocks, stats=stats),
    )
    _assert_counts_every_tile(events, stats)


@pytest.mark.parametrize("context", [False, True], ids=["base", "halo"])
@pytest.mark.parametrize("anisotropy", [1.0, 3.0])
@pytest.mark.parametrize("cuts", [{}, {"band_tile_rows": 1, "block_tile_cols": 1}], ids=["one-block", "blocks"])
def test_anchored_run_3d_counts_every_tile(fake_cellpose, monkeypatch, context, anisotropy, cuts):
    """The path a default project runs (``seg_tile_grid`` = anchored)."""
    x = _blobs((10, 70, 64), seed=17)
    box = (2, 8, 11, 52, 9, 47)
    if context:
        box = anchored_box(box, x.shape, anisotropy, halo=8)
    stats = band_run3d._new_stats()
    _yf, events = _reported(
        monkeypatch, lambda: _anchored(x, box, anisotropy=anisotropy, context=context, stats=stats, **cuts)
    )
    _assert_counts_every_tile(events, stats)
    assert all(p.label == "nuclei" for p in events[:-1])


@pytest.mark.parametrize("context", [False, True], ids=["base", "halo"])
def test_anchored_2d_stitched_counts_every_tile(fake_cellpose, monkeypatch, context):
    x = _blobs((5, 47, 52), seed=5)
    anchor = Anchor((0, 0, 0), (1, 4, 3, 40, 6, 49), x.shape[:3], context)
    stats = band_run3d._new_stats()
    _out, events = _reported(
        monkeypatch, lambda: run_net_2d_anchored(_model(), x, anchor, batch_size=BATCH, bsize=BSIZE, stats=stats)
    )
    _assert_counts_every_tile(events, stats)


def test_the_network_output_is_the_same_bytes_whether_or_not_anything_listens(fake_cellpose, monkeypatch):
    x = _blobs((7, 40, 37), seed=18)
    box = (1, 6, 3, 35, 4, 33)
    unheard = _anchored(x, box, context=False)
    heard_yf, events = _reported(monkeypatch, lambda: _anchored(x, box, context=False))
    assert len(events) > 2
    assert _same(unheard, heard_yf)


# --------------------------------------------------------------------------------------------------
# The orchestrator names the compartment
# --------------------------------------------------------------------------------------------------


def test_every_cellpose_inference_in_the_orchestrator_runs_inside_its_compartments_scope():
    """Without a scope the engine logs but tells no listener, and the job panel stands still again.

    Parsed, not imported and not grepped: each inference timer must share its ``with`` with the scope of
    the matching compartment (the two parallel closures and the two sequential sites).
    """
    source = Path(band_run3d.__file__).with_name("orchestrator.py").read_text(encoding="utf-8")
    found: list[tuple[str, list[str]]] = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.With):
            continue
        calls = [item.context_expr for item in node.items if isinstance(item.context_expr, ast.Call)]
        timed = [
            call.args[0].value
            for call in calls
            if ast.unparse(call.func) == "performance_timer" and call.args and isinstance(call.args[0], ast.Constant)
        ]
        if not any(str(name).endswith("_cellpose_inference") for name in timed):
            continue
        scopes = [ast.unparse(call) for call in calls if ast.unparse(call.func) == "network_progress.scope"]
        found.append((timed[0], scopes))
    assert sorted(found) == [
        ("cyto_cellpose_inference", ["network_progress.scope('cells')"]),
        ("cyto_cellpose_inference", ["network_progress.scope('cells')"]),
        ("nuclei_cellpose_inference", ["network_progress.scope('nuclei')"]),
        ("nuclei_cellpose_inference", ["network_progress.scope('nuclei')"]),
    ]


def test_the_out_of_core_lease_opens_the_scope_of_the_compartment_it_lends():
    """The out-of-core run borrows each compartment's model through ``lease`` for that compartment's eval.

    Its engine calls are the anchored ones the in-RAM path makes, so without a scope there the panel
    stands still and the log line names no compartment.
    """
    source = Path(band_run3d.__file__).with_name("orchestrator.py").read_text(encoding="utf-8")
    leases = [n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.FunctionDef) and n.name == "lease"]
    assert len(leases) == 1
    scopes = [
        ast.unparse(node)
        for node in ast.walk(leases[0])
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "network_progress.scope"
    ]
    assert scopes == ["network_progress.scope('cells' if role == 'cyto' else 'nuclei')"]
