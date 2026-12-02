"""Unit tests for ``bfs2.segmentation.fragment_merge``."""

from __future__ import annotations

import csv
import pickle
from concurrent import futures

import numpy as np
import pytest
import tifffile

from bfs2.segmentation.fragment_merge import (
    MergeAudit,
    _sphericity_scalar,
    merge_oversegmented_nuclei,
)


def _sphere(shape: tuple[int, int, int], center: tuple[float, float, float], radius: float) -> np.ndarray:
    z = np.arange(shape[0])[:, None, None]
    y = np.arange(shape[1])[None, :, None]
    x = np.arange(shape[2])[None, None, :]
    cz, cy, cx = center
    return (z - cz) ** 2 + (y - cy) ** 2 + (x - cx) ** 2 <= radius**2


@pytest.fixture
def split_sphere_95_5() -> np.ndarray:
    """One sphere split into a 95% main body and a 5% sliver along Y."""
    shape = (24, 60, 60)
    sphere = _sphere(shape, center=(12, 30, 30), radius=10)
    mask = np.zeros(shape, dtype=np.uint16)
    mask[sphere] = 1
    # Carve a thin sliver off the +Y face of the sphere as label 2.
    sliver = sphere & (np.arange(shape[1])[None, :, None] >= 38)
    mask[sliver] = 2
    return mask


@pytest.fixture
def mitotic_split_50_50() -> np.ndarray:
    """One large sphere split exactly in half across the Y midplane.

    Uses a radius-20 sphere so the discrete voxelation of the spherical
    surface doesn't dominate the sphericity gain measurement that
    distinguishes a real merge from noise.
    """
    shape = (48, 80, 80)
    sphere = _sphere(shape, center=(24, 40, 40), radius=20)
    mask = np.zeros(shape, dtype=np.uint16)
    y_idx = np.arange(shape[1])[None, :, None]
    mask[sphere & (y_idx < 40)] = 1
    mask[sphere & (y_idx >= 40)] = 2
    return mask


@pytest.fixture
def two_adjacent_distinct_nuclei() -> np.ndarray:
    """Two whole spheres touching at one small face (peanut shape if merged)."""
    shape = (48, 80, 100)
    # Center-to-center 38 with radius 20 each => overlap so the labels share
    # a non-trivial 3D boundary (otherwise the pair never reaches the merge
    # candidate loop and the test trivially passes).
    s1 = _sphere(shape, center=(24, 40, 31), radius=20)
    s2 = _sphere(shape, center=(24, 40, 69), radius=20)
    mask = np.zeros(shape, dtype=np.uint16)
    mask[s1] = 1
    mask[s2 & ~s1] = 2
    return mask


@pytest.fixture
def isolated_nucleus() -> np.ndarray:
    """One sphere, no neighbors anywhere."""
    shape = (24, 60, 60)
    mask = np.zeros(shape, dtype=np.uint16)
    mask[_sphere(shape, center=(12, 30, 30), radius=10)] = 1
    return mask


@pytest.fixture
def metaphase_oblate_3slabs() -> np.ndarray:
    """An oblate metaphase plate sliced into 3 thin slabs alongside
    several normal-sized neighbour nuclei. The slabs are flat discs
    with individual sphericity ~0.35-0.40 (fragment-like) and volumes
    well below the median (the median is anchored by the larger
    neighbour spheres). The merged plate recovers a moderate
    sphericity (~0.52) still below the Rule B floor of 0.60, so Rule C
    is the only path that can rejoin them.

    Matches the over-segmented metaphase signature in lattice light
    sheet imaging of lumenoids: a thick pancake split crosswise by the
    segmentor while surrounded by ordinary interphase nuclei that set
    the per-timepoint median volume reference.
    """
    shape = (60, 120, 80)
    z = np.arange(shape[0])[:, None, None]
    y = np.arange(shape[1])[None, :, None]
    x = np.arange(shape[2])[None, None, :]
    mask = np.zeros(shape, dtype=np.uint16)
    # Oblate disc fragments along Z (the 3 metaphase pieces).
    disc = ((y - 20) ** 2 + (x - 40) ** 2 <= 16**2) & (z >= 26) & (z < 35)
    mask[disc & (z < 29)] = 1
    mask[disc & (z >= 29) & (z < 32)] = 2
    mask[disc & (z >= 32)] = 3
    # Normal-sized neighbour spheres so the median volume is anchored
    # by intact nuclei rather than by the metaphase slabs themselves.
    # Sphere radius is sized so the slabs are clearly below the
    # fragment-volume guard threshold (max_pct * median).
    for label_id, (cz, cy, cx) in enumerate([(30, 60, 40), (30, 80, 40), (30, 100, 40)], start=4):
        mask[_sphere(shape, center=(cz, cy, cx), radius=12)] = label_id
    return mask


@pytest.mark.unit
def test_merges_small_sliver_into_parent(split_sphere_95_5):
    merged, audit = merge_oversegmented_nuclei(split_sphere_95_5, use_gpu=False)
    surviving = np.unique(merged)
    surviving = surviving[surviving > 0]
    assert surviving.size == 1, f"expected 1 surviving label, got {surviving.tolist()}"
    assert audit.rule_a_merges == 1
    assert audit.labels_in == 2
    assert audit.labels_out == 1


@pytest.mark.unit
def test_merges_mitotic_50_50_split(mitotic_split_50_50):
    merged, audit = merge_oversegmented_nuclei(mitotic_split_50_50, use_gpu=False)
    surviving = np.unique(merged)
    surviving = surviving[surviving > 0]
    assert surviving.size == 1, f"expected 1 surviving label, got {surviving.tolist()}"
    assert audit.rule_b_merges == 1


@pytest.mark.unit
def test_rejects_two_adjacent_distinct_nuclei(two_adjacent_distinct_nuclei):
    merged, audit = merge_oversegmented_nuclei(two_adjacent_distinct_nuclei, use_gpu=False)
    surviving = np.unique(merged)
    surviving = surviving[surviving > 0]
    assert surviving.size == 2, "two distinct nuclei must NOT be merged"
    assert audit.rule_a_merges == 0
    assert audit.rule_b_merges == 0


@pytest.mark.unit
def test_isolated_nucleus_unchanged(isolated_nucleus):
    merged, audit = merge_oversegmented_nuclei(isolated_nucleus, use_gpu=False)
    np.testing.assert_array_equal(merged, isolated_nucleus)
    assert audit.rule_a_merges == 0
    assert audit.rule_b_merges == 0
    assert audit.labels_in == 1
    assert audit.labels_out == 1


@pytest.mark.unit
def test_empty_mask_returns_empty():
    empty = np.zeros((4, 4, 4), dtype=np.uint16)
    merged, audit = merge_oversegmented_nuclei(empty, use_gpu=False)
    np.testing.assert_array_equal(merged, empty)
    assert audit.labels_in == 0
    assert audit.labels_out == 0


@pytest.mark.unit
def test_none_mask_returns_empty_array_not_none():
    """``masks=None`` must return a real np.ndarray to honour the
    declared ``tuple[np.ndarray, MergeAudit]`` return type; callers
    expect to be able to introspect ``.shape`` / ``.dtype`` on the result."""
    merged, audit = merge_oversegmented_nuclei(None, use_gpu=False)  # type: ignore[arg-type]
    assert isinstance(merged, np.ndarray)
    assert merged.size == 0
    assert audit.labels_in == 0
    assert audit.labels_out == 0


@pytest.mark.unit
def test_lut_remap_is_vectorized(monkeypatch, split_sphere_95_5):
    """Surrogate for "single-pass remap": the indexed remap is called
    exactly once, not per-label. We patch ``numpy.bincount`` (used to
    compute volumes and the per-shift surface bincount) and assert the
    function still completes via a vectorized code path."""
    call_log = {"count": 0}
    real_bincount = np.bincount

    def counting_bincount(*args, **kwargs):
        call_log["count"] += 1
        return real_bincount(*args, **kwargs)

    monkeypatch.setattr(np, "bincount", counting_bincount)
    merged, audit = merge_oversegmented_nuclei(split_sphere_95_5, use_gpu=False)
    assert audit.labels_in == 2 and audit.labels_out == 1
    # 1 volume bincount + 6 shift surface bincounts (at most) — well under
    # the per-label loop count a non-vectorized implementation would need.
    assert call_log["count"] <= 10, f"bincount invoked {call_log['count']} times — looks per-label"


@pytest.mark.unit
def test_sphericity_scalar_sphere_is_close_to_one():
    """A 3D voxelized sphere has finite stair-step surface, so its
    isoperimetric sphericity is below 1 but should be substantially
    higher than a thin slab of equal volume."""
    sphere = _sphere((24, 24, 24), center=(12, 12, 12), radius=8).astype(np.uint16)
    slab = np.zeros((24, 24, 24), dtype=np.uint16)
    n = int(sphere.sum())
    flat = slab.ravel()
    flat[:n] = 1
    slab = flat.reshape(slab.shape)

    def surface_of(arr):
        boundary = 0
        for axis in range(3):
            shifted = np.roll(arr, 1, axis=axis)
            if axis == 0:
                shifted[0] = 0
            elif axis == 1:
                shifted[:, 0] = 0
            else:
                shifted[:, :, 0] = 0
            boundary += int(((arr > 0) & (arr != shifted)).sum())
            shifted = np.roll(arr, -1, axis=axis)
            if axis == 0:
                shifted[-1] = 0
            elif axis == 1:
                shifted[:, -1] = 0
            else:
                shifted[:, :, -1] = 0
            boundary += int(((arr > 0) & (arr != shifted)).sum())
        return boundary

    psi_sphere = _sphericity_scalar(int(sphere.sum()), surface_of(sphere))
    psi_slab = _sphericity_scalar(int(slab.sum()), surface_of(slab))
    assert psi_sphere > psi_slab
    assert psi_sphere > 0.65


@pytest.mark.unit
def test_cli_writes_merged_tiff_and_audit(tmp_path, split_sphere_95_5):
    """Exercise the BFS2CLI.merge_fragments method directly.

    Avoids the cli_entry router (which transitively imports heavy deps
    like requests/pandas) so the test runs in any environment that has
    the fragment-merge module + tifffile.
    """
    from bfs2.cli import BFS2CLI

    in_path = tmp_path / "tp_001.tif"
    out_path = tmp_path / "tp_001_merged.tif"
    tifffile.imwrite(str(in_path), split_sphere_95_5.astype(np.uint32))

    exit_code = BFS2CLI().merge_fragments(
        input_path=str(in_path),
        audit_csv=True,
        gpu=False,
    )
    assert exit_code == 0
    assert out_path.exists(), "merged TIFF was not written"

    merged = tifffile.imread(str(out_path))
    surviving = np.unique(merged)
    surviving = surviving[surviving > 0]
    assert surviving.size == 1

    audit_path = tmp_path / "tp_001_merged_audit.csv"
    assert audit_path.exists(), "audit CSV was not written"
    with audit_path.open() as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) >= 1
    assert {"a", "b", "shared_faces", "rule"}.issubset(rows[0].keys())


@pytest.mark.unit
def test_cli_output_dir_keeps_original_filenames(tmp_path, split_sphere_95_5, isolated_nucleus):
    """When --output is a directory, filenames are preserved (no suffix)."""
    from bfs2.cli import BFS2CLI

    in_dir = tmp_path / "masks"
    in_dir.mkdir()
    tifffile.imwrite(str(in_dir / "tp_000.tif"), split_sphere_95_5.astype(np.uint32))
    tifffile.imwrite(str(in_dir / "tp_001.tif"), isolated_nucleus.astype(np.uint32))

    out_dir = tmp_path / "merged"
    exit_code = BFS2CLI().merge_fragments(
        input_path=str(in_dir),
        output=str(out_dir),
        gpu=False,
    )
    assert exit_code == 0
    # Original filenames preserved -- no _merged suffix when --output is a dir.
    assert (out_dir / "tp_000.tif").exists()
    assert (out_dir / "tp_001.tif").exists()
    assert not (out_dir / "tp_000_merged.tif").exists()
    # Originals untouched.
    assert (in_dir / "tp_000.tif").exists()


@pytest.mark.unit
def test_cli_in_place_keeps_suffix(tmp_path, split_sphere_95_5):
    """Without --output, the suffix protects against overwriting the input."""
    from bfs2.cli import BFS2CLI

    in_dir = tmp_path / "masks"
    in_dir.mkdir()
    in_path = in_dir / "tp_000.tif"
    tifffile.imwrite(str(in_path), split_sphere_95_5.astype(np.uint32))

    exit_code = BFS2CLI().merge_fragments(input_path=str(in_dir), gpu=False)
    assert exit_code == 0
    assert (in_dir / "tp_000_merged.tif").exists()
    assert in_path.exists()


@pytest.mark.unit
def test_cli_inplace_rerun_skips_existing_merged_outputs(tmp_path, split_sphere_95_5):
    """Re-running in-place must not produce *_merged_merged.tif."""
    from bfs2.cli import BFS2CLI

    in_dir = tmp_path / "masks"
    in_dir.mkdir()
    tifffile.imwrite(str(in_dir / "tp_000.tif"), split_sphere_95_5.astype(np.uint16))

    # First run: writes tp_000_merged.tif alongside tp_000.tif.
    assert BFS2CLI().merge_fragments(input_path=str(in_dir), gpu=False) == 0
    assert (in_dir / "tp_000_merged.tif").exists()

    # Second run: should re-process tp_000.tif but SKIP tp_000_merged.tif,
    # which would otherwise produce tp_000_merged_merged.tif.
    assert BFS2CLI().merge_fragments(input_path=str(in_dir), gpu=False) == 0
    assert not (in_dir / "tp_000_merged_merged.tif").exists()
    assert sorted(p.name for p in in_dir.glob("*.tif")) == ["tp_000.tif", "tp_000_merged.tif"]


@pytest.mark.unit
def test_cli_refuses_to_overwrite_input(tmp_path, split_sphere_95_5):
    """Empty --suffix without --output would map output==input; must error."""
    from bfs2.cli import BFS2CLI

    in_path = tmp_path / "tp.tif"
    tifffile.imwrite(str(in_path), split_sphere_95_5.astype(np.uint32))

    exit_code = BFS2CLI().merge_fragments(input_path=str(in_path), suffix="", gpu=False)
    assert exit_code == 1
    # Original file untouched (the contract: we refuse before writing).
    after = tifffile.imread(str(in_path))
    assert after.shape == split_sphere_95_5.shape


class _InlineExecutor:
    """ProcessPoolExecutor's interface, run inline in this process.

    Records what was submitted so a test can assert the parallel branch hands
    the pool the same work item the serial branch calls directly.
    """

    instances: list[_InlineExecutor] = []

    def __init__(self, max_workers=None, **kwargs):
        self.max_workers = max_workers
        self.submitted: list[tuple] = []
        type(self).instances.append(self)

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False

    def submit(self, fn, *args, **kwargs):
        self.submitted.append((fn, args, kwargs))
        future: futures.Future = futures.Future()
        try:
            future.set_result(fn(*args, **kwargs))
        except BaseException as exc:  # noqa: BLE001 - mirrors the pool's own behaviour
            future.set_exception(exc)
        return future


@pytest.mark.unit
def test_cli_parallel_workers_matches_serial_and_submits_picklable_work(
    tmp_path, monkeypatch, split_sphere_95_5, isolated_nucleus, mitotic_split_50_50
):
    """workers>1 submits the serial work item to a pool and yields identical output.

    This drives the parallel branch with an inline executor instead of a real
    one. Spawning OS processes here exercised the platform rather than BFS2: on
    Windows every worker re-imports the CLI module tree, and the pool
    intermittently died with BrokenProcessPool or deadlocked until the job's
    45-minute budget expired (it hit main at 1b25fc6f and PR #783).

    What can actually regress is that the parallel branch drifts from the serial
    one -- a new argument threaded into one call site and not the other -- or
    that it submits something a real pool could not pickle. Both are asserted
    directly, which the process-spawning version never did: it only checked the
    exit code and that the files existed.
    """
    from bfs2 import cli as bfs2_cli

    fixtures = {
        "tp_000.tif": split_sphere_95_5,
        "tp_001.tif": isolated_nucleus,
        "tp_002.tif": mitotic_split_50_50,
    }
    in_dir = tmp_path / "masks"
    in_dir.mkdir()
    for name, arr in fixtures.items():
        tifffile.imwrite(str(in_dir / name), arr.astype(np.uint32))

    serial_dir = tmp_path / "serial"
    assert bfs2_cli.BFS2CLI().merge_fragments(input_path=str(in_dir), output=str(serial_dir), gpu=False, workers=1) == 0

    _InlineExecutor.instances.clear()
    monkeypatch.setattr(futures, "ProcessPoolExecutor", _InlineExecutor)

    parallel_dir = tmp_path / "parallel"
    assert (
        bfs2_cli.BFS2CLI().merge_fragments(input_path=str(in_dir), output=str(parallel_dir), gpu=False, workers=2) == 0
    )

    (executor,) = _InlineExecutor.instances
    assert executor.max_workers == 2
    assert len(executor.submitted) == len(fixtures)

    for fn, args, kwargs in executor.submitted:
        assert fn is bfs2_cli._merge_fragments_worker
        assert not kwargs, "the pool is given positional arguments only"
        # A real pool pickles the callable by qualified name and the arguments
        # by value; this is the failure that made BrokenProcessPool the symptom.
        pickle.loads(pickle.dumps((fn, args)))

    for name in fixtures:
        assert (parallel_dir / name).exists(), f"missing {name}"
        assert (parallel_dir / name).read_bytes() == (serial_dir / name).read_bytes(), (
            f"{name} differs between the serial and parallel paths"
        )


@pytest.mark.unit
def test_cli_preserves_uint16_dtype(tmp_path, split_sphere_95_5):
    """uint16 input must round-trip to uint16 output -- merging only
    reduces label count, so an in-range source dtype always survives."""
    from bfs2.cli import BFS2CLI

    in_path = tmp_path / "tp.tif"
    # Source is uint16 (matches real lattice light sheet mask data).
    tifffile.imwrite(str(in_path), split_sphere_95_5.astype(np.uint16))

    exit_code = BFS2CLI().merge_fragments(input_path=str(in_path), gpu=False)
    assert exit_code == 0

    out_arr = tifffile.imread(str(tmp_path / "tp_merged.tif"))
    assert out_arr.dtype == np.uint16, f"expected uint16, got {out_arr.dtype}"


@pytest.mark.unit
def test_cli_output_dtype_override(tmp_path, split_sphere_95_5):
    """--output-dtype lets the user force a wider/narrower output dtype."""
    from bfs2.cli import BFS2CLI

    in_path = tmp_path / "tp.tif"
    tifffile.imwrite(str(in_path), split_sphere_95_5.astype(np.uint16))

    exit_code = BFS2CLI().merge_fragments(
        input_path=str(in_path),
        gpu=False,
        output_dtype="uint32",
    )
    assert exit_code == 0
    out_arr = tifffile.imread(str(tmp_path / "tp_merged.tif"))
    assert out_arr.dtype == np.uint32


@pytest.mark.unit
def test_cli_compression_writes_smaller_decodable_tiff(tmp_path, split_sphere_95_5):
    """``--compression`` must produce a smaller file that round-trips to
    the same array as the uncompressed write. Regression for the
    compression-via-tifffile wiring: ``compression=`` + ``compressionargs=``
    must both reach ``tifffile.imwrite`` so the codec actually engages.

    Uses ``zlib`` rather than ``zstd`` to avoid the ``imagecodecs`` (or
    Python 3.14+ ``compression.zstd``) backend dependency that is only
    installed in the production conda env. The CLI codepath is identical
    for both codecs; this test exercises the wiring without an extra
    test-dep on imagecodecs.
    """
    from bfs2.cli import BFS2CLI

    in_path = tmp_path / "tp.tif"
    tifffile.imwrite(str(in_path), split_sphere_95_5.astype(np.uint16))

    out_plain = tmp_path / "plain.tif"
    rc_plain = BFS2CLI().merge_fragments(
        input_path=str(in_path),
        output=str(out_plain),
        gpu=False,
    )
    assert rc_plain == 0

    out_compressed = tmp_path / "zlib.tif"
    rc_compressed = BFS2CLI().merge_fragments(
        input_path=str(in_path),
        output=str(out_compressed),
        gpu=False,
        compression="zlib",
        compression_level=6,
    )
    assert rc_compressed == 0

    arr_plain = tifffile.imread(str(out_plain))
    arr_compressed = tifffile.imread(str(out_compressed))
    assert np.array_equal(arr_plain, arr_compressed), "compressed output must round-trip identically"
    assert out_compressed.stat().st_size < out_plain.stat().st_size, (
        f"compressed output {out_compressed.stat().st_size} should be smaller than "
        f"uncompressed {out_plain.stat().st_size}"
    )


@pytest.mark.unit
def test_cli_rejects_malformed_gpu_devices(tmp_path, split_sphere_95_5):
    """--gpu-devices must parse cleanly into ints."""
    from bfs2.cli import BFS2CLI

    in_path = tmp_path / "tp.tif"
    tifffile.imwrite(str(in_path), split_sphere_95_5.astype(np.uint32))

    # Note: gpu=True here means the device-list parser runs even though
    # the test container has no real GPU -- because the path returns
    # before any CuPy work (the malformed-list check is at parse time).
    exit_code = BFS2CLI().merge_fragments(
        input_path=str(in_path),
        gpu=True,
        gpu_devices="not,a,list",
    )
    assert exit_code == 1


@pytest.mark.unit
def test_worker_passes_through_device_id_arg(tmp_path, split_sphere_95_5):
    """The worker accepts the gpu_device_id arg even on CPU-only systems
    (it is only consulted when use_gpu=True). Guards against a regression
    where adding/removing the parameter breaks the worker signature."""
    from bfs2.cli import _merge_fragments_worker

    in_path = tmp_path / "tp.tif"
    out_path = tmp_path / "tp_merged.tif"
    tifffile.imwrite(str(in_path), split_sphere_95_5.astype(np.uint32))

    in_str, info, elapsed, dev, err = _merge_fragments_worker(
        str(in_path),
        str(out_path),
        {"use_gpu": False},
        False,
        gpu_device_id=0,
    )
    assert err is None, err
    assert info.get("rule_a_merges", 0) >= 1
    assert dev == 0
    assert out_path.exists()


@pytest.mark.unit
def test_rule_c_merges_oblate_metaphase_slabs(metaphase_oblate_3slabs):
    """Three thin slabs of an oblate metaphase plate: each piece is
    individually flat (psi ~0.35), merged plate psi ~0.52 stays below
    Rule B's 0.60 floor, so only Rule C can rejoin them. The sphericity
    guards introduced for Rule C should still accept this case because
    pieces are below cross_contact_psi_max and the merge improves shape.
    """
    merged, audit = merge_oversegmented_nuclei(metaphase_oblate_3slabs, use_gpu=False)
    surviving = np.unique(merged)
    surviving = surviving[surviving > 0]
    # Fixture has 3 metaphase slabs + 3 isolated neighbour spheres; the
    # slabs must merge into a single label, neighbours stay untouched.
    assert surviving.size == 4, f"expected 4 surviving labels (1 merged + 3 neighbours), got {surviving.tolist()}"
    assert audit.rule_c_merges >= 1
    # Merged plate stays below Rule B's psi floor -> Rule B should NOT fire.
    assert audit.rule_b_merges == 0


@pytest.mark.unit
def test_rule_c_still_rejects_distinct_neighbors(two_adjacent_distinct_nuclei):
    """High-contact override must not collapse genuinely-distinct nuclei
    that happen to overlap a small fraction."""
    merged, audit = merge_oversegmented_nuclei(two_adjacent_distinct_nuclei, use_gpu=False)
    surviving = np.unique(merged)
    surviving = surviving[surviving > 0]
    assert surviving.size == 2
    assert audit.rule_c_merges == 0


@pytest.mark.unit
def test_rule_c_psi_guard_rejects_pressed_intact_neighbors():
    """Two large intact spheres pressed together with high cross-section overlap.

    Without the sphericity guards, ``cross_contact = shared / min(cs_a, cs_b)``
    can clear an aggressive threshold (e.g. 0.30) on two distinct neighbours
    whose contact face approaches the smaller piece's cross-section. The
    ``cross_contact_psi_max`` precondition (at least one piece must be
    non-spherical) keeps Rule C confined to actual fragment cases.

    Regression for the F:\\Lattice_20260220 T0001 over-merge, where
    Rule C produced ~60 spurious merges of pressed-together intact nuclei
    (per-pair psi_a, psi_b ~0.55-0.64, psi_merged dropping to ~0.50).
    """
    shape = (60, 100, 140)
    # Centers 35 apart, radius 22 each => deep overlap, large shared face,
    # cross_contact well above 0.30 (mimics the lumenoid contact geometry).
    s1 = _sphere(shape, center=(30, 50, 50), radius=22)
    s2 = _sphere(shape, center=(30, 50, 85), radius=22)
    mask = np.zeros(shape, dtype=np.uint16)
    mask[s1] = 1
    mask[s2 & ~s1] = 2

    # Aggressive cross_contact_min that would have over-merged before the
    # sphericity guards; defaults for psi guards must still reject.
    merged, audit = merge_oversegmented_nuclei(mask, cross_contact_min=0.30, use_gpu=False)
    surviving = np.unique(merged)
    surviving = surviving[surviving > 0]
    assert surviving.size == 2, f"Rule C psi guards must reject pressed intact neighbours; audit pairs: {audit.pairs}"
    assert audit.rule_c_merges == 0


@pytest.mark.unit
def test_rule_c_vol_guard_rejects_borderline_psi_intact_pair():
    """Two intact full-size nuclei where one happens to have psi just
    below the cross_contact_psi_max guard threshold (segmentation noise,
    edge clipping, or non-convex protrusion can push individual psi
    below 0.50 without the nucleus actually being a fragment).

    Regression for F:\\Lattice_20260220 T0001 pair (127, 141): both
    pieces at-or-above median volume (375k, 324k vs median ~319k) but
    min(psi)=0.494 narrowly passed the psi_max guard, causing an
    intact-neighbour peanut merge. The vol_max_pct guard catches this:
    both pieces above 0.70 * median means it cannot be a fragment.
    """
    # Two large spheres pressed together with enough contact to clear
    # cross_contact_min and a deliberately-roughened surface on one
    # piece to push individual psi just under 0.50.
    shape = (60, 120, 160)
    s1 = _sphere(shape, center=(30, 60, 60), radius=24)
    s2 = _sphere(shape, center=(30, 60, 100), radius=24)
    mask = np.zeros(shape, dtype=np.uint16)
    mask[s1] = 1
    mask[s2 & ~s1] = 2

    # Force the merger pre-condition (cross_contact + psi-min) by
    # passing aggressive thresholds; the vol-max guard is the only
    # one that should reject this pair.
    merged, audit = merge_oversegmented_nuclei(
        mask,
        cross_contact_min=0.30,
        cross_contact_psi_max=0.65,
        cross_contact_psi_drop_max=0.30,
        cross_contact_vol_max_pct=0.70,
        use_gpu=False,
    )
    surviving = np.unique(merged)
    surviving = surviving[surviving > 0]
    assert surviving.size == 2, (
        f"Rule C vol_max_pct guard must reject pairs of at-or-above-median nuclei; audit pairs: {audit.pairs}"
    )
    assert audit.rule_c_merges == 0


@pytest.mark.unit
def test_post_merge_volume_filter_strips_isolated_debris():
    """A scene with two normal nuclei and one tiny isolated debris piece.

    With ``min_volume_rel=0.15`` the debris is dropped from the output
    (no neighbour to merge into; falls below 15 % of the post-merge
    median). The two normal nuclei survive untouched. The audit records
    the filter count.
    """
    shape = (60, 100, 100)
    n1 = _sphere(shape, center=(30, 30, 30), radius=14)
    n2 = _sphere(shape, center=(30, 30, 70), radius=14)
    # Tiny debris far from anything so no merge candidate exists.
    debris = _sphere(shape, center=(30, 75, 50), radius=5)
    mask = np.zeros(shape, dtype=np.uint16)
    mask[n1] = 1
    mask[n2] = 2
    mask[debris] = 3

    # No filter: debris survives as a separate label.
    _, audit_off = merge_oversegmented_nuclei(mask, use_gpu=False)
    assert audit_off.labels_out == 3
    assert audit_off.labels_filtered == 0

    # Relative filter at 0.15 * median: debris is <15 % of nucleus volume.
    merged_rel, audit_rel = merge_oversegmented_nuclei(mask, min_volume_rel=0.15, use_gpu=False)
    surviving = np.unique(merged_rel)
    surviving = surviving[surviving > 0]
    assert surviving.size == 2, f"debris should be filtered; got {surviving.tolist()}"
    assert audit_rel.labels_filtered == 1
    assert audit_rel.labels_out == 2

    # The dropped label appears in the audit pairs list with rule="filtered"
    # so the CSV writer surfaces which label was removed and at what volume.
    filtered_rows = [p for p in audit_rel.pairs if p["rule"] == "filtered"]
    assert len(filtered_rows) == 1
    assert filtered_rows[0]["a"] == 3
    assert filtered_rows[0]["vol_a"] == int((mask == 3).sum())

    # Absolute filter set well above debris size also strips it.
    _, audit_abs = merge_oversegmented_nuclei(mask, min_volume_abs=1000, use_gpu=False)
    assert audit_abs.labels_filtered == 1
    assert audit_abs.labels_out == 2
    assert any(p["rule"] == "filtered" for p in audit_abs.pairs)


@pytest.mark.unit
def test_post_merge_filter_uses_post_merge_median():
    """The filter's relative threshold uses the median *after* fragments
    merge, so reunited pieces contribute their final size, not their
    pre-merge debris-sized fragments.

    Regression: a metaphase trio (3 small pieces) plus 3 normal nuclei.
    Pre-merge median = (slab + sphere)/2 = small. Post-merge median =
    sphere (since slabs merge into one full plate). With
    min_volume_rel=0.30 the threshold sits between the two medians:
    pre-merge median * 0.30 would let the slab through, but post-merge
    median * 0.30 should be just below the merged plate volume.
    """
    fixture_shape = (60, 120, 80)
    z = np.arange(fixture_shape[0])[:, None, None]
    y = np.arange(fixture_shape[1])[None, :, None]
    x = np.arange(fixture_shape[2])[None, None, :]
    mask = np.zeros(fixture_shape, dtype=np.uint16)
    disc = ((y - 20) ** 2 + (x - 40) ** 2 <= 16**2) & (z >= 26) & (z < 35)
    mask[disc & (z < 29)] = 1
    mask[disc & (z >= 29) & (z < 32)] = 2
    mask[disc & (z >= 32)] = 3
    for label_id, (cz, cy, cx) in enumerate([(30, 60, 40), (30, 80, 40), (30, 100, 40)], start=4):
        mask[_sphere(fixture_shape, center=(cz, cy, cx), radius=12)] = label_id

    # min_volume_rel=0.30 with merge: slab pieces should merge first, then
    # the merged plate (~3x slab volume) is measured against the post-
    # merge median (now driven by the 4 surviving full-size labels).
    merged, audit = merge_oversegmented_nuclei(mask, min_volume_rel=0.30, use_gpu=False)
    surviving = np.unique(merged)
    surviving = surviving[surviving > 0]
    # The merged plate + 3 neighbour spheres should all survive.
    assert surviving.size == 4, f"merged plate must clear post-merge median threshold; got {surviving.tolist()}"
    assert audit.labels_filtered == 0


@pytest.mark.unit
def test_audit_misses_records_rule_c_rejected_pairs():
    """When ``audit_misses=True`` is set, pairs that passed the contact
    threshold but were rejected by a sphericity guard appear in the
    audit with ``rule="C-miss"``. Lets the user see exactly which
    threshold to nudge for borderline metaphases. With
    ``audit_misses=False`` (default) those rejected pairs stay silent.
    """
    # Two intact spheres pressed together: clears cross_contact_min=0.30
    # but min(psi) > 0.50 so the psi_max guard rejects.
    shape = (60, 100, 140)
    s1 = _sphere(shape, center=(30, 50, 50), radius=22)
    s2 = _sphere(shape, center=(30, 50, 85), radius=22)
    mask = np.zeros(shape, dtype=np.uint16)
    mask[s1] = 1
    mask[s2 & ~s1] = 2

    # audit_misses=False (default): no row recorded for the rejection.
    _, audit_silent = merge_oversegmented_nuclei(mask, cross_contact_min=0.30, use_gpu=False)
    c_miss_silent = [p for p in audit_silent.pairs if p["rule"] == "C-miss"]
    assert c_miss_silent == [], f"audit_misses=False should not record rejected pairs; got {c_miss_silent}"

    # audit_misses=True: rejection appears with rule="C-miss" and the
    # full per-pair geometry so the user can see which guard failed.
    _, audit_verbose = merge_oversegmented_nuclei(mask, cross_contact_min=0.30, audit_misses=True, use_gpu=False)
    c_misses = [p for p in audit_verbose.pairs if p["rule"] == "C-miss"]
    assert len(c_misses) == 1, f"expected 1 C-miss row, got {audit_verbose.pairs}"
    miss = c_misses[0]
    assert miss["cross_contact"] >= 0.30  # passed contact threshold
    assert min(miss["psi_a"], miss["psi_b"]) >= 0.50  # failed psi_max guard


@pytest.mark.unit
def test_console_exposes_merge_fragments_to_fire():
    """Fire enumerates commands from the composed console class only.

    Regression guard for the case where the method exists on BFS2CLI but
    Fire dispatch reports ``Could not consume arg: merge-fragments``
    because the wrapper is missing from CSVParityBFS2CLI.
    """
    from bfs2.cli_parity import CSVParityBFS2CLI

    assert "merge_fragments" in dir(CSVParityBFS2CLI), (
        "merge_fragments must be explicitly defined on CSVParityBFS2CLI; "
        "__getattr__ delegation is not enough for Fire to discover it"
    )
    assert callable(CSVParityBFS2CLI.merge_fragments)


@pytest.mark.unit
def test_merge_audit_as_dict_roundtrip():
    audit = MergeAudit(rule_a_merges=2, rule_b_merges=1, labels_in=10, labels_out=7, median_volume=1234.0)
    audit.pairs.append({"a": 1, "b": 2, "rule": "A"})
    d = audit.as_dict()
    assert d["rule_a_merges"] == 2
    assert d["pairs"][0]["rule"] == "A"


@pytest.mark.unit
@pytest.mark.parametrize(
    "raw_devices, expected_device_id",
    [
        (1, 1),  # Fire coerces ``--gpu-devices 1`` to int
        ((1, 1), 1),  # Fire coerces ``--gpu-devices 1,1`` to tuple
        ([0, 1], 0),  # list shape (defensive); round-robin picks index 0 for 1 file
        ("0,1", 0),  # explicit string (matches PowerShell quoting)
        ("1", 1),  # explicit single-token string
    ],
    ids=["int", "tuple", "list", "str_multi", "str_single"],
)
def test_merge_fragments_accepts_fire_coerced_gpu_devices(tmp_path, monkeypatch, raw_devices, expected_device_id):
    """Fire coerces ``--gpu-devices N`` to int and ``--gpu-devices N,M`` to tuple.

    Regression for ``AttributeError: 'int'/'tuple' object has no attribute
    'split'`` — the parser must accept all four shapes Fire might hand it
    (int, tuple, list, str) and round-robin the first task onto the first
    device in the list.
    """
    import numpy as np
    import tifffile

    import bfs2.cli as cli_mod
    from bfs2.cli import BFS2CLI

    masks = np.zeros((4, 8, 8), dtype=np.uint16)
    masks[1:3, 1:4, 1:4] = 1
    in_path = tmp_path / "T0001.tif"
    tifffile.imwrite(str(in_path), masks)

    captured: dict = {}

    def fake_worker(in_p, out_p, params, audit_csv, gpu_device_id, output_dtype, *args, **kwargs):
        captured["gpu_device_id"] = gpu_device_id
        return in_p, {"labels_in": 1, "labels_out": 1, "median_volume": 0.0}, 0.0, gpu_device_id, None

    monkeypatch.setattr(cli_mod, "_merge_fragments_worker", fake_worker)

    rc = BFS2CLI().merge_fragments(
        input_path=str(in_path),
        output=str(tmp_path / "out.tif"),
        gpu=True,
        gpu_devices=raw_devices,
    )

    assert rc == 0
    assert captured["gpu_device_id"] == expected_device_id
