"""Scratch storage and the RAM budget of the out-of-core segmentation path (seg_memfix ``ooc``).

Every volume-sized array of :mod:`bfs2.segmentation.ooc` lives in a memory-mapped file under one scratch
directory: the downsampled input, the network output ``yf`` (its flows smoothed in place), the
label volume. The files are anonymous (Linux ``O_TMPFILE`` / unlinked at once; Windows delete-on-close), so
they disappear with the last view of the map, or with the process if it dies.

Where the scratch goes: ``seg_ooc_dir`` (``$BFS_SEG_OOC_DIR`` wins), else the first local directory with
room -- in WSL / Linux the local filesystem (``$XDG_CACHE_HOME/bfs2/ooc``, then the temp directory), never a
WSL Windows-drive mount (9p, 0.1-0.3 GB/s) unless nothing else has room (WARNING); natively on Windows a
fixed, uncompressed NTFS drive, the output directory's first. Nothing fits: :class:`ScratchSpaceError`,
naming the space needed -- the out-of-core path never falls back to RAM.

On Windows the files are not short-lived (their writes must reach the disk) and a :class:`WorkingSetTrimmer`
keeps the mapped pages out of the process's working set, so the scratch does not take the machine's available
memory with it.

The RAM budget (``seg_ooc_ram_gb`` / ``$BFS_SEG_OOC_RAM_GB``; empty: a quarter of the available RAM, at least
:data:`DEFAULT_RAM_GB`) sizes every chunk, slab and batch buffer of the path; a smaller budget changes only those
sizes, never a value.
"""

from __future__ import annotations

import collections
import errno
import logging
import os
import queue
import tempfile
import threading
import time
import weakref
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from typing import Any

import numpy as np

from bfs2.segmentation import band_run3d, memfix

logger = logging.getLogger(__name__)

#: Least host RAM budget (GiB) of the out-of-core path when ``seg_ooc_ram_gb`` is empty: covers the plane-sized
#: network buffers of a 176 Gvox input (~4 GB for a 7760 x 8112 YX plane) with room for efficient chunks and slabs.
DEFAULT_RAM_GB = 16.0
DISK_HEADROOM = band_run3d.DISK_HEADROOM


class ScratchSpaceError(OSError):
    """No scratch directory has the room the out-of-core path needs."""


#: cgroup mount and this process's membership (``0::<path>`` on v2, ``<id>:memory:<path>`` on v1).
CGROUP_ROOT = Path("/sys/fs/cgroup")
PROC_SELF_CGROUP = Path("/proc/self/cgroup")
#: (subdirectory, limit, usage, reclaimable key of memory.stat) per cgroup version; v1's "no limit" is a huge number.
_CGROUP_FILES = (
    ("", "memory.max", "memory.current", "inactive_file"),
    ("memory", "memory.limit_in_bytes", "memory.usage_in_bytes", "total_inactive_file"),
)


def _read_int(path: Path) -> int | None:
    try:
        text = path.read_text().strip()
    except OSError:
        return None
    return int(text) if text.isdigit() and int(text) < 1 << 60 else None


def _cgroup_dirs(sub: str) -> list[Path]:
    """This process's cgroup directory and its ancestors up to the mount root, deepest first (the root alone when
    the membership is unreadable or names a path not visible here, as in a container without a cgroup namespace)."""
    root = CGROUP_ROOT / sub if sub else CGROUP_ROOT
    rel = ""
    try:
        for line in PROC_SELF_CGROUP.read_text().splitlines():
            _, controllers, path = line.split(":", 2)
            if (not sub and controllers == "") or (sub and sub in controllers.split(",")):
                rel = path.strip("/")
                break
    except (OSError, ValueError):
        rel = ""
    dirs = [root]
    for part in rel.split("/") if rel else []:
        dirs.append(dirs[-1] / part)
    return [d for d in reversed(dirs) if d.is_dir()]


def _cgroup_headroom() -> int | None:
    """Bytes this process's cgroups can still take (limit - usage + inactive page cache), the least over the
    process's cgroup and its ancestors; None when none of them sets a limit."""
    least = None
    for sub, limit_name, usage_name, reclaim_key in _CGROUP_FILES:
        for d in _cgroup_dirs(sub):
            limit = _read_int(d / limit_name)
            if limit is None:
                continue
            usage = _read_int(d / usage_name) or 0
            reclaimable = 0
            try:
                for line in (d / "memory.stat").read_text().splitlines():
                    key, _, value = line.partition(" ")
                    if key == reclaim_key and value.strip().isdigit():
                        reclaimable = int(value)
            except OSError:
                pass
            headroom = max(0, limit - max(0, usage - reclaimable))
            least = headroom if least is None else min(least, headroom)
        if least is not None:
            return least
    return None


def ram_budget() -> int:
    """Bytes the out-of-core path may use for its buffers: ``seg_ooc_ram_gb``, else a quarter of the available RAM
    (band_run3d's fraction), at least :data:`DEFAULT_RAM_GB`. Under a cgroup memory limit (a container, a systemd
    service) psutil reports the host's memory, so the available RAM is capped at the cgroup's headroom, and the floor
    at half of it."""
    gb = memfix.parse_ram_gb(memfix.setting("ooc_ram_gb"), "seg_ooc_ram_gb")
    if gb is not None:
        return max(1, int(gb * 2**30))
    import psutil

    available = psutil.virtual_memory().available
    floor = int(DEFAULT_RAM_GB * 2**30)
    headroom = _cgroup_headroom()
    if headroom is not None:
        available = min(available, headroom)
        floor = min(floor, headroom // 2)
    return max(1, floor, int(band_run3d.RAM_BUDGET_FRACTION * available))


@dataclass(frozen=True)
class ScratchChoice:
    directory: Path
    reason: str
    warn: bool = False


def _local_dirs() -> list[Path]:
    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "bfs2" / "ooc"
    return [cache, Path(tempfile.gettempdir()) / "bfs2_ooc"]


def choose_scratch_dir(need: int, *, prefer_dir: str | os.PathLike[str] | None = None) -> ScratchChoice:
    """Where ``need`` bytes of scratch go (see the module docstring); raises :class:`ScratchSpaceError`."""
    setting = memfix.setting("ooc_dir")
    if setting:
        d = Path(setting)
        free = band_run3d._free_bytes(d)
        if free < need * DISK_HEADROOM:
            raise ScratchSpaceError(
                f"{memfix.SETTINGS['ooc_dir'][1]}={setting} has {band_run3d._gib(free)} free; the out-of-core "
                f"segmentation needs {band_run3d._gib(int(need * DISK_HEADROOM))} (incl. 20 % headroom)"
            )
        return ScratchChoice(d, f"{memfix.SETTINGS['ooc_dir'][1]}={setting}")
    platform = band_run3d._platform()
    want = int(need * DISK_HEADROOM)
    skipped: list[str] = []
    if platform == "win32":  # pragma: no cover - Windows only
        roots = {r.upper() for r in band_run3d._windows_drives()}

        def drive(p: Path) -> str:
            return (PureWindowsPath(p).drive + "\\").upper()

        first = [Path(prefer_dir) / ".bfs2_ooc"] if prefer_dir else []
        first.append(Path(tempfile.gettempdir()) / "bfs2_ooc")
        others = sorted(
            (Path(r) / "bfs2_scratch" / "ooc" for r in roots if r not in {drive(p) for p in first}),
            key=band_run3d._free_bytes,
            reverse=True,
        )
        for d in [*first, *others]:
            if drive(d) not in roots:
                skipped.append(f"{d} is not on a fixed NTFS drive")
            elif band_run3d._is_compressed(d):
                skipped.append(f"{d} is NTFS-compressed")
            elif (free := band_run3d._free_bytes(d)) < want:
                skipped.append(f"{d}: {band_run3d._gib(free)} free")
            else:
                return ScratchChoice(d, f"local NTFS {drive(d)} with {band_run3d._gib(free)} free")
    else:
        wsl = platform == "wsl"
        for d in _local_dirs():
            fs = band_run3d._fs_type(d)
            if fs in band_run3d.SLOW_FILESYSTEMS or (wsl and str(band_run3d._existing(d)).startswith("/mnt/")):
                skipped.append(f"{d} is on {fs or 'a Windows drive'}")
                continue
            free = band_run3d._free_bytes(d)
            if free >= want:
                return ScratchChoice(d, f"local filesystem {fs or '?'} with {band_run3d._gib(free)} free")
            skipped.append(f"{d}: {band_run3d._gib(free)} free")
        if wsl:
            drives = sorted(band_run3d._wsl_drives(), key=band_run3d._free_bytes, reverse=True)
            if drives and band_run3d._free_bytes(drives[0]) >= want:
                return ScratchChoice(
                    drives[0] / "bfs2_scratch" / "ooc",
                    f"no local Linux disk has {band_run3d._gib(want)} free ({'; '.join(skipped)}): using the Windows "
                    f"drive {drives[0]} through WSL's 9p mount (0.1-0.3 GB/s, slow). Run BFS natively on Windows "
                    "for speed, set seg_ooc_dir, or free local disk space.",
                    warn=True,
                )
    raise ScratchSpaceError(
        f"out-of-core segmentation needs {band_run3d._gib(want)} of scratch (incl. 20 % headroom) and no "
        f"directory has it ({'; '.join(skipped)}). Set seg_ooc_dir to a local drive with room."
    )


class WorkingSetTrimmer:
    """Writes back and drops the scratch pages the loops are done with; holds back a writer that runs ahead.

    Windows keeps every page of a mapped file that the process touched in its working set until the machine runs
    short of memory (measured on D:, 80 GB written through a map: 81 GB less available). Dropping the pages from
    the working set (``VirtualUnlock`` on a range that is not locked) is not enough on its own: the dirty ones go
    to the modified list, and the mapped-page writer drained it far slower than the network's scattered yf updates
    filled it (187 GB modified at 176 Gvox). So the pages are first written back (``FlushViewOfFile``), then
    dropped: they land on the standby list, which counts as available.

    Which pages: the loops :meth:`release` each region when they are done with it (the same regions they prefetch),
    and the trimmer's thread writes back and drops exactly those byte runs, so its work follows the pages touched.
    (Passes over every whole map cost time in proportion to the maps' size -- ~400 GB of address space at 176 Gvox
    -- and stalled that run for hours with the disk idle.) Backpressure: :meth:`release` and :meth:`wait_if_behind`
    (via :func:`throttle`) block while more than ``cap`` released bytes wait to be written. A whole-map pass runs
    only as a safety net, when ``mapped()`` (the scratch pages in the working set) passes twice the cap. Without
    ``mapped`` (tests), a whole pass runs every ``interval`` and the work waits while no pass has finished for
    ``max_lag`` seconds. Linux needs none of this: mapped file pages are reclaimable page cache, and dirty pages are
    throttled.
    """

    def __init__(
        self,
        unlock: Callable[[int, int], Any],
        flush: Callable[[int, int], Any] | None = None,
        interval: float = 1.0,
        max_lag: float = 5.0,
        mapped: Callable[[], int] | None = None,
        cap: int = 8 << 30,
    ):
        self._unlock = unlock
        self._flush = flush
        self._mapped = mapped
        self.interval = interval
        self.max_lag = max_lag
        self.cap = cap
        self._maps: list[tuple[weakref.ref, int, int]] = []
        self._released: collections.deque[tuple[weakref.ref, int, np.ndarray, np.ndarray, int]] = collections.deque()
        self.pending = 0
        self._lock = threading.Lock()
        self._done = threading.Condition()
        self._wanted = threading.Event()
        self._pass_asked = threading.Event()  # a waiter needs a whole-map pass: it runs whatever the trimmer then sees
        self._thread: threading.Thread | None = None
        self._checked = 0.0
        self.passes = 0
        self.completed_at = time.monotonic()
        self.waited_s = self.flush_s = self.unlock_s = 0.0
        self.peak_mapped = 0
        self.released_bytes = 0

    def _start(self) -> None:
        if self._thread is None:
            self.completed_at = time.monotonic()
            self._thread = threading.Thread(target=self._run, name="ooc-working-set-trim", daemon=True)
            self._thread.start()

    def add(self, arr: np.memmap) -> None:
        m = getattr(arr, "_mmap", None)  # numpy's own mmap object: alive as long as any view of the map
        if m is None:
            return
        with self._lock:
            self._maps.append((weakref.ref(m), int(arr.ctypes.data), int(arr.nbytes)))
            self._start()

    def _write_back(self, address: int, nbytes: int) -> None:
        t = time.perf_counter()
        if self._flush is not None:
            self._flush(address, nbytes)
        t1 = time.perf_counter()
        self._unlock(address, nbytes)
        self.flush_s += t1 - t
        self.unlock_s += time.perf_counter() - t1

    def release(self, arr: Any, index: tuple[Any, ...]) -> None:
        """Queue ``arr[index]`` (a scratch map or a view of one) to be written back and dropped; wait past the cap."""
        m = getattr(arr, "_mmap", None)
        if m is None or not arr.flags.c_contiguous:
            return
        offs, lens = byte_runs(arr.shape, arr.itemsize, index, gap=0)
        n = int(lens.sum())
        if n == 0:
            return
        with self._done:
            self._released.append((weakref.ref(m), int(arr.ctypes.data), offs, lens, n))
            self.pending += n
            self.released_bytes += n
        with self._lock:
            self._start()
        self._wanted.set()
        if self.pending > self.cap:
            self._wait_for(lambda: self.pending <= self.cap // 2)

    def _wait_for(self, ready: Callable[[], bool]) -> None:
        t0 = time.monotonic()
        with self._done:
            while not ready():
                self._done.wait(1.0)
        self.waited_s += time.monotonic() - t0

    def drain(self) -> int:
        """Write back and drop every released region queued so far; returns how many."""
        done = 0
        while True:
            with self._done:
                if not self._released:
                    return done
                ref, base, offs, lens, n = self._released.popleft()
            m = ref()  # held through the calls: the map cannot be unmapped under them
            if m is not None:
                for o, length in zip(offs.tolist(), lens.tolist(), strict=True):
                    self._write_back(base + o, length)
            del m
            with self._done:
                self.pending -= n
                self._done.notify_all()
            done += 1

    def trim(self) -> int:
        """One pass over every whole live map (write back, then drop); returns how many it went through."""
        with self._lock:
            self._maps = [e for e in self._maps if e[0]() is not None]
            maps = list(self._maps)
        done = 0
        for ref, address, nbytes in maps:
            m = ref()
            if m is not None:
                self._write_back(address, nbytes)
                done += 1
            del m
        with self._done:
            self.passes += 1
            self.completed_at = time.monotonic()
            self._done.notify_all()
        return done

    def _over(self, limit: float) -> bool:
        assert self._mapped is not None
        m = int(self._mapped())
        self.peak_mapped = max(self.peak_mapped, m)
        return m > limit

    def wait_if_behind(self) -> None:
        """Block while the work runs ahead of the writer (see the class docstring)."""
        if self._thread is None:
            return
        now = time.monotonic()
        if self._mapped is None:
            if now - self.completed_at > self.max_lag:
                t0 = now
                self._wait_for(lambda: self.completed_at >= t0)
            return
        if self.pending > self.cap:
            self._wait_for(lambda: self.pending <= self.cap // 2)
        if now - self._checked < 0.5:  # the working-set look at most twice a second, however tight the loop
            return
        self._checked = now
        if self._over(2 * self.cap):  # pages nobody released: the safety pass
            t0 = time.monotonic()
            self._pass_asked.set()
            self._wanted.set()
            self._wait_for(lambda: self.completed_at >= t0)

    def _run(self) -> None:
        while True:
            if self._mapped is None:
                t = time.perf_counter()
                self.drain()
                self.trim()
                time.sleep(max(self.interval, 2 * (time.perf_counter() - t)))
                continue
            self._wanted.wait(self.interval)
            self._wanted.clear()
            self.drain()
            # a pass a waiter asked for runs unconditionally: re-checking the working set here could decline it (the
            # set moves) and leave the waiter blocked for good -- the 176 Gvox run deadlocked exactly so
            asked = self._pass_asked.is_set()
            if asked or self._over(2 * self.cap):
                self._pass_asked.clear()
                self.trim()


_TRIMMER: WorkingSetTrimmer | None = None


def throttle() -> None:
    """Hold the out-of-core work back while the scratch writer is behind (Windows; a no-op elsewhere)."""
    if _TRIMMER is not None:  # pragma: no cover - Windows only
        _TRIMMER.wait_if_behind()


def release(arr: Any, *index: Any) -> None:
    """The loop is done with ``arr[index]`` (a scratch map, unit-step basic index): write it back and drop it from
    the working set (Windows; a no-op elsewhere)."""
    if _TRIMMER is not None:  # pragma: no cover - Windows only
        _TRIMMER.release(arr, index)


def byte_runs(
    shape: Sequence[int], itemsize: int, index: tuple[Any, ...], gap: int = 1 << 16
) -> tuple[np.ndarray, np.ndarray]:
    """(offsets, lengths) of the bytes a unit-step basic index covers in a C-ordered array, ascending, runs less
    than ``gap`` bytes apart merged."""
    nd = len(shape)
    idx = tuple(index) + (slice(None),) * (nd - len(index))
    lo, hi = [], []
    for s, n in zip(idx, shape, strict=True):
        if isinstance(s, slice):
            a, b, step = s.indices(int(n))
            if step != 1:
                raise ValueError("byte_runs takes unit-step slices")
        else:
            a = int(s) % int(n)
            b = a + 1
        if b <= a:
            return np.empty(0, np.int64), np.empty(0, np.int64)
        lo.append(a)
        hi.append(b)
    strides = [int(itemsize * np.prod(shape[i + 1 :], dtype=np.int64)) for i in range(nd)]
    k = nd - 1
    while k > 0 and lo[k] == 0 and hi[k] == shape[k]:  # the trailing axes taken whole are part of one run
        k -= 1
    run = (hi[k] - lo[k]) * strides[k]
    offs = np.array([lo[k] * strides[k]], np.int64)
    for a in range(k - 1, -1, -1):
        offs = (np.arange(lo[a], hi[a], dtype=np.int64)[:, None] * strides[a] + offs[None, :]).ravel()
    ends = offs + run
    brk = np.flatnonzero(offs[1:] - ends[:-1] > gap) + 1
    first, last = np.r_[0, brk], np.r_[brk, offs.size] - 1
    return offs[first], ends[last] - offs[first]


class Prefetcher:
    """Asks the OS to read regions of scratch maps ahead of their use, from a thread of its own.

    A memory-mapped scratch larger than RAM is otherwise read by page faults: one 32 KB read at a time (measured
    on D: in the 176 Gvox run's smoothing: 0.16 cores busy, all in the kernel, 7,500-9,500 page reads/s, 240-300
    MB/s). ``PrefetchVirtualMemory`` issues the reads of a whole region at once. Regions queue at most
    ``depth`` deep; a region that finds the queue full is dropped (it is a hint: the faults still read it).
    """

    def __init__(self, fetch: Callable[[int, np.ndarray, np.ndarray], Any], depth: int = 8):
        self._fetch = fetch
        self._queue: queue.Queue = queue.Queue(maxsize=depth)
        self._thread: threading.Thread | None = None
        self.requested = self.dropped = 0
        self.bytes = 0

    def request(self, arr: Any, index: tuple[Any, ...]) -> None:
        m = getattr(arr, "_mmap", None)
        if m is None or not arr.flags.c_contiguous:
            return
        offs, lens = byte_runs(arr.shape, arr.itemsize, index)
        if offs.size == 0:
            return
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="ooc-prefetch", daemon=True)
            self._thread.start()
        try:
            self._queue.put_nowait((weakref.ref(m), int(arr.ctypes.data), offs, lens))
            self.requested += 1
            self.bytes += int(lens.sum())
        except queue.Full:
            self.dropped += 1

    def _run(self) -> None:
        while True:
            ref, base, offs, lens = self._queue.get()
            m = ref()  # held through the call: the map cannot be unmapped under it
            if m is not None:
                self._fetch(base, offs, lens)
            del m


_PREFETCHER: Prefetcher | None = None


def windows_stats() -> dict[str, Any] | None:
    """What the Windows scratch machinery did in this process so far (None elsewhere): the run's summary."""
    if _TRIMMER is None:
        return None
    t, pf = _TRIMMER, _PREFETCHER
    out: dict[str, Any] = {
        "trim_passes": t.passes, "throttle_wait_s": round(t.waited_s, 1),
        "flush_s": round(t.flush_s, 1), "unlock_s": round(t.unlock_s, 1),
        "peak_mapped_ws_gb": round(t.peak_mapped / 2**30, 2), "cap_gb": round(t.cap / 2**30, 2),
        "released_gb": round(t.released_bytes / 2**30, 1),
    }  # fmt: skip
    if pf is not None:
        out.update(prefetch_requests=pf.requested, prefetch_dropped=pf.dropped, prefetch_gb=round(pf.bytes / 2**30, 1))
    return out


def prefetch(arr: Any, *index: Any) -> None:
    """Read ``arr[index]`` (a scratch map, unit-step basic index) ahead of its use (Windows; a no-op elsewhere)."""
    if _PREFETCHER is not None:  # pragma: no cover - Windows only
        _PREFETCHER.request(arr, index)


def _mapped_working_set() -> Callable[[], int]:  # pragma: no cover - Windows only
    """Bytes of the process's working set that are not its private pages: the mapped scratch, essentially.

    GetProcessMemoryInfo with PROCESS_MEMORY_COUNTERS_EX2 (WorkingSetSize - PrivateWorkingSetSize); on a Windows
    without EX2, psutil's working set minus private commit (an underestimate when private pages are paged out).
    """
    import ctypes
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
            (n, ctypes.c_size_t)
            for n in (
                "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage",
                "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage",
                "PrivateUsage", "PrivateWorkingSetSize", "SharedCommitUsage",
            )
        ]  # fmt: skip

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    get = k32.K32GetProcessMemoryInfo
    get.argtypes = [ctypes.c_void_p, ctypes.c_void_p, wintypes.DWORD]
    process, c = k32.GetCurrentProcess(), Counters()
    c.cb = ctypes.sizeof(Counters)
    if get(process, ctypes.byref(c), c.cb):

        def ex2() -> int:
            get(process, ctypes.byref(c), c.cb)
            return max(0, int(c.WorkingSetSize) - int(c.PrivateWorkingSetSize))

        return ex2
    import psutil

    me = psutil.Process()

    def approx() -> int:
        mi = me.memory_info()
        return max(0, int(mi.wset) - int(mi.private))

    return approx


def _windows_trimmer() -> WorkingSetTrimmer | None:  # pragma: no cover - Windows only
    global _TRIMMER
    if os.name != "nt":
        return None
    if _TRIMMER is None:
        import ctypes

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
        k32.VirtualUnlock.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        k32.FlushViewOfFile.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        _TRIMMER = WorkingSetTrimmer(
            lambda address, nbytes: k32.VirtualUnlock(address, nbytes),
            flush=lambda address, nbytes: k32.FlushViewOfFile(address, nbytes),
            mapped=_mapped_working_set(),
            cap=min(8 << 30, max(1 << 30, ram_budget() // 2)),
            interval=1.0,
        )
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        k32.PrefetchVirtualMemory.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_ulong]
        process = k32.GetCurrentProcess()

        def fetch(base: int, offs: np.ndarray, lens: np.ndarray) -> None:
            for i in range(0, offs.size, 1 << 16):  # WIN32_MEMORY_RANGE_ENTRY {PVOID, SIZE_T} pairs
                entries = np.empty((min(1 << 16, offs.size - i), 2), np.uint64)
                entries[:, 0] = base + offs[i : i + entries.shape[0]]
                entries[:, 1] = lens[i : i + entries.shape[0]]
                k32.PrefetchVirtualMemory(process, entries.shape[0], entries.ctypes.data, 0)

        global _PREFETCHER
        _PREFETCHER = Prefetcher(fetch)
    return _TRIMMER


def tiled_yf() -> bool:
    """Whether the out-of-core ``yf`` lives in a :class:`ooc_tiled.TiledScratch` (explicit band I/O) rather than a
    memory map: on Windows, where a map larger than RAM is read by page faults and written back page by page
    (PLAN §16.12-13). ``$BFS_SEG_OOC_TILED`` = 1 / 0 forces it either way (tests, measurements)."""
    env = os.environ.get("BFS_SEG_OOC_TILED", "").strip()
    return env == "1" if env in ("0", "1") else os.name == "nt"


class Scratch:
    """Memory-mapped scratch arrays in one directory; each file goes away with its last view."""

    def __init__(self, directory: str | os.PathLike[str]):
        self.directory = Path(directory)
        self.allocated = 0  # bytes handed out (the scratch footprint recorded in the run's summary)

    @classmethod
    def for_need(cls, need: int, *, prefer_dir: str | os.PathLike[str] | None = None) -> Scratch:
        choice = choose_scratch_dir(need, prefer_dir=prefer_dir)
        (logger.warning if choice.warn else logger.info)(
            f"out-of-core segmentation: scratch ({band_run3d._gib(need)}) in {choice.directory}: {choice.reason}"
        )
        return cls(choice.directory)

    def tiled(self, shape: tuple[int, int, int, int], dtype: Any = np.float32) -> Any:
        """A :class:`ooc_tiled.TiledScratch` of ``shape`` / ``dtype`` in this directory (zero-filled)."""
        from bfs2.segmentation import ooc_tiled

        arr = ooc_tiled.TiledScratch(shape, dtype, self.directory)
        self.allocated += arr.nbytes
        return arr

    def array(self, shape: tuple[int, ...], dtype: Any) -> np.ndarray:
        """A zero-filled array of ``shape`` / ``dtype`` in a new scratch file (an empty shape stays in RAM).

        The file's blocks are allocated up front where the filesystem can (Linux ``fallocate``), so running out
        of disk raises :class:`ScratchSpaceError` here, not SIGBUS at a later write through the map.
        """
        shape = tuple(int(n) for n in shape)
        nbytes = int(np.prod(shape)) * np.dtype(dtype).itemsize
        if nbytes == 0:
            return np.zeros(shape, dtype)
        try:
            arr = band_run3d.scratch_array(shape, self.directory, dtype=dtype, reserve=True, cache_resident=False)
        except OSError as e:
            if e.errno not in (errno.ENOSPC, errno.EDQUOT):
                raise
            raise ScratchSpaceError(
                f"out-of-core segmentation: no room for a {band_run3d._gib(nbytes)} scratch array {shape} {np.dtype(dtype)} "
                f"in {self.directory} ({band_run3d._gib(band_run3d._free_bytes(self.directory))} free, "
                f"{band_run3d._gib(self.allocated)} allocated by this run so far). Free disk space or set seg_ooc_dir "
                "to a drive with room."
            ) from e
        self.allocated += nbytes
        trimmer = _windows_trimmer()
        if trimmer is not None:  # pragma: no cover - Windows only
            trimmer.add(arr)
        return arr
