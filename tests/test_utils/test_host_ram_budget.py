"""The shared host-RAM budget every preprocessing stage sizes its slabs and workers from."""

from __future__ import annotations

import threading
import time

import pytest

from bfs2.utils import memory


@pytest.mark.unit
def test_host_ram_budget_bytes_is_a_fraction_of_available_ram(monkeypatch):
    """Test that the budget is fraction x available RAM, and the fallback when psutil fails."""

    class _VM:
        available = 1000

    monkeypatch.setattr(memory.psutil, "virtual_memory", lambda: _VM())
    assert memory.host_ram_budget_bytes() == int(1000 * memory.HOST_RAM_SAFE_FRACTION)
    assert memory.host_ram_budget_bytes(0.25) == 250

    def _boom():
        raise OSError("no /proc")

    monkeypatch.setattr(memory.psutil, "virtual_memory", _boom)
    assert memory.host_ram_budget_bytes(0.5, fallback=77) == 77


@pytest.mark.unit
def test_extraction_tuning_uses_the_shared_safe_fraction():
    """Test that extraction concurrency is still tuned to the same 0.6 fraction, now the shared one."""
    import inspect

    from bfs2.preprocessing.raw_extraction import _auto_tune_extraction_concurrency

    default = inspect.signature(_auto_tune_extraction_concurrency).parameters["safe_fraction"].default
    assert default == memory.HOST_RAM_SAFE_FRACTION == 0.6


@pytest.mark.unit
@pytest.mark.parametrize(
    ("plane_bytes", "budget", "factor", "align", "max_planes", "expected"),
    [
        (100, 1000, 1.0, 1, None, 10),
        (100, 1000, 2.5, 1, None, 4),
        (100, 1000, 1.0, 3, None, 9),  # rounded down to whole groups
        (100, 50, 1.0, 4, None, 4),  # one group runs even over budget
        (100, 10_000, 1.0, 1, 7, 7),
        (100, 10_000, 1.0, 4, 7, 4),
        (100, 10_000, 1.0, 8, 7, 8),  # max below one group: still one group
    ],
)
def test_planes_per_slab_fits_the_budget_in_whole_groups(plane_bytes, budget, factor, align, max_planes, expected):
    """Test that the slab is the most whole groups whose working set fits, and never under one group."""
    got = memory.planes_per_slab(plane_bytes, budget, bytes_per_plane_byte=factor, align=align, max_planes=max_planes)
    assert got == expected


@pytest.mark.unit
def test_workers_for_budget_is_bounded_both_ways():
    """Test that worker counts fit the budget, never exceed the request, and never drop below one."""
    assert memory.workers_for_budget(100, 8, budget_bytes=1000) == 8
    assert memory.workers_for_budget(300, 8, budget_bytes=1000) == 3
    assert memory.workers_for_budget(5000, 8, budget_bytes=1000) == 1
    assert memory.workers_for_budget(0, 5, budget_bytes=1000) == 5


@pytest.mark.unit
def test_host_ram_budget_admits_what_fits_and_runs_an_oversized_reservation_alone(monkeypatch):
    """Test that reservations wait for room, and one larger than the budget runs alone instead of deadlocking."""
    monkeypatch.setattr(memory, "host_ram_budget_bytes", lambda fraction, fallback: 100)
    budget = memory.HostRamBudget()
    events: list[str] = []
    a_holds = threading.Event()

    def hold(name: str, nbytes: int, seconds: float) -> None:
        with budget.reserve(nbytes):
            events.append(f"+{name}")
            if name == "a":
                a_holds.set()
            time.sleep(seconds)
            events.append(f"-{name}")

    a = threading.Thread(target=hold, args=("a", 60, 0.2))
    a.start()
    assert a_holds.wait(5)
    b = threading.Thread(target=hold, args=("b", 60, 0.0))  # does not fit beside a
    b.start()
    b.join()
    a.join()
    assert events == ["+a", "-a", "+b", "-b"]

    events.clear()
    hold("huge", 10_000, 0.0)
    assert events == ["+huge", "-huge"]
    assert budget.total == 100


def _fake_cgroup(monkeypatch, tmp_path, limit: str, usage: int = 0, inactive_file: int = 0) -> None:
    """A cgroup v2 mount whose root carries ``memory.max = limit`` (a container with a cgroup namespace)."""
    root = tmp_path / "cgroup"
    root.mkdir()
    (root / "memory.max").write_text(limit)
    (root / "memory.current").write_text(str(usage))
    (root / "memory.stat").write_text(f"anon {usage}\ninactive_file {inactive_file}\n")
    proc = tmp_path / "proc_self_cgroup"
    proc.write_text("0::/\n")
    monkeypatch.setattr(memory, "CGROUP_ROOT", root)
    monkeypatch.setattr(memory, "PROC_SELF_CGROUP", proc)


_GIB = 1 << 30


@pytest.mark.unit
@pytest.mark.parametrize(
    ("limit", "usage", "inactive_file", "expected_gib"),
    [
        (str(200 * _GIB), 0, 0, 200),  # a 200 GiB Beaker job on a ~2 TB node
        (str(200 * _GIB), 150 * _GIB, 50 * _GIB, 100),  # page cache it can reclaim counts as free
        ("max", 0, 0, 1800),  # no limit: psutil's figure
    ],
)
def test_available_ram_bytes_is_capped_by_the_container_limit(
    monkeypatch, tmp_path, limit, usage, inactive_file, expected_gib
):
    """Test that available RAM is psutil's figure capped at the cgroup headroom, as a container sees it."""
    monkeypatch.setattr(memory.psutil, "virtual_memory", lambda: type("VM", (), {"available": 1800 * _GIB})())
    _fake_cgroup(monkeypatch, tmp_path, limit, usage, inactive_file)
    assert memory.available_ram_bytes() == expected_gib * _GIB


@pytest.mark.unit
def test_host_ram_budget_follows_the_container_limit_not_the_host(monkeypatch, tmp_path):
    """Test that every stage's budget comes from the container's headroom, not the host's free RAM.

    The Beaker failure this guards: psutil read the node's 1.8 TB inside a 200 GiB job, so a 2 TB volume's
    slabs were sized for a terabyte and the job was killed.
    """
    monkeypatch.setattr(memory.psutil, "virtual_memory", lambda: type("VM", (), {"available": 1800 * _GIB})())
    _fake_cgroup(monkeypatch, tmp_path, str(200 * _GIB))
    assert memory.host_ram_budget_bytes() == int(200 * _GIB * memory.HOST_RAM_SAFE_FRACTION)
    assert memory.get_available_memory(gpu=False) == 200 * _GIB
    assert memory.HostRamBudget().total == int(200 * _GIB * memory.HOST_RAM_SAFE_FRACTION)


@pytest.mark.unit
def test_no_ram_budget_reads_psutil_available_directly():
    """Test that bfs2 sizes RAM only through available_ram_bytes, so a container limit reaches every budget.

    The CP3 runner is the one exception: it cannot import bfs2, and its parent hands it the budget.
    """
    from pathlib import Path

    import bfs2

    root = Path(bfs2.__file__).parent
    allowed = {root / "utils" / "memory.py", root / "preprocessing" / "denoise_cp3_runner.py"}
    offenders = [
        str(p.relative_to(root))
        for p in root.rglob("*.py")
        if p not in allowed and "virtual_memory().available" in p.read_text(encoding="utf-8")
    ]
    assert offenders == []


@pytest.mark.unit
def test_available_ram_bytes_falls_back_to_psutil_when_the_cgroup_is_unreadable(monkeypatch):
    """Test that a cgroup read error leaves psutil's figure rather than failing the stage that sizes its RAM."""
    monkeypatch.setattr(memory.psutil, "virtual_memory", lambda: type("VM", (), {"available": 64 * _GIB})())

    def _denied():
        raise PermissionError("cgroup directory not readable")

    monkeypatch.setattr(memory, "cgroup_headroom", _denied)
    assert memory.available_ram_bytes() == 64 * _GIB
