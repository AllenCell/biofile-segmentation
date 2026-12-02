"""
Regression tests for Phase 2 / 2C GPU-correctness remediation.

Covers code-review findings:
- F19/F20: the 3D full-GPU size/shape path computes the TRUE euler_number fully
  vectorized (matching skimage connectivity=3), while convex_area / solidity use
  the fast bbox proxy (no batched/GPU 3D convex hull exists).
- F21: standard contingency-based Rand/Adjusted-Rand index (no random
  subsampling, no non-standard formula).
- F25: per-process serialization of CuPy work across channel threads.
- F28: majority/overlap-based structure-instance -> compartment assignment.

GPU code paths cannot execute in this CPU-only environment; where a finding's
fix lives in a CuPy-only branch we test the shared backend-agnostic logic on
CPU (numpy) and treat the GPU branch as parity-by-construction.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import skimage.measure
import tifffile
from sklearn.metrics import adjusted_rand_score, rand_score

from bfs2.features.cp_measure_gpu.measureobjectsizeshape import (
    _euler_number_3d_vectorized,
    get_sizeshape_gpu,
)
from bfs2.features.cp_measure_gpu.multimask.measureobjectoverlap import (
    _rand_scores_from_labels,
)
from bfs2.features.measurement_pipeline import process_timepoint
from bfs2.features.structure_features import measure_structure_for_scene


@pytest.mark.unit
class TestF21RandIndex:
    """F21: standard pair-counting Rand / Adjusted Rand index."""

    @pytest.mark.parametrize("seed", [0, 1, 2, 7])
    def test_matches_sklearn(self, seed):
        rng = np.random.default_rng(seed)
        gt = rng.integers(0, 6, size=500)
        test = rng.integers(0, 5, size=500)

        ri, ari = _rand_scores_from_labels(gt, test, np)

        assert ri == pytest.approx(rand_score(gt, test), abs=1e-9)
        assert ari == pytest.approx(adjusted_rand_score(gt, test), abs=1e-9)

    def test_identical_labelings_give_one(self):
        labels = np.array([0, 0, 1, 1, 2, 2, 3])
        ri, ari = _rand_scores_from_labels(labels, labels.copy(), np)
        assert ri == pytest.approx(1.0)
        assert ari == pytest.approx(1.0)

    def test_deterministic_no_subsampling(self):
        # Large input: old code randomly subsampled (non-deterministic). The
        # standard implementation must be exactly reproducible.
        rng = np.random.default_rng(123)
        gt = rng.integers(0, 8, size=50_000)
        test = rng.integers(0, 8, size=50_000)
        first = _rand_scores_from_labels(gt, test, np)
        second = _rand_scores_from_labels(gt, test, np)
        assert first == second
        assert first[0] == pytest.approx(rand_score(gt, test), abs=1e-9)

    def test_single_pixel_returns_perfect(self):
        assert _rand_scores_from_labels(np.array([3]), np.array([9]), np) == (1.0, 1.0)


def _block_3d():
    img = np.zeros((8, 8, 8), dtype=np.int32)
    img[2:6, 2:6, 2:6] = 1
    return img


def _cavity_3d():
    # Solid block with a hollow interior cavity -> 3D Euler number 2.
    img = _block_3d()
    img[3:5, 3:5, 3:5] = 0
    return img


def _tunnel_3d():
    # Slab with a through-hole (tunnel/loop) -> 3D Euler number 0.
    img = np.zeros((10, 12, 12), dtype=np.int32)
    img[3:6, 2:10, 2:10] = 1
    img[3:6, 5:7, 5:7] = 0
    return img


def _l_shape_3d():
    # Strongly non-convex L so convex_area > volume and solidity < 1.
    img = np.zeros((6, 10, 10), dtype=np.int32)
    img[1:4, 1:9, 1:4] = 1
    img[1:4, 1:4, 1:9] = 1
    return img


@pytest.mark.unit
class TestF19F20Metrics:
    """F19/F20: the 3D full-GPU path computes a TRUE, fully-vectorized euler.

    The full-GPU branch (``_compute_sizeshape_3d_gpu``) cannot execute in this
    CPU-only environment, but its euler_number now comes from the shared,
    backend-agnostic ``_euler_number_3d_vectorized`` helper. We test that helper
    on numpy (the GPU branch calls the *same* code with ``xp=cupy`` so the GPU
    result is identical by construction) and assert exact parity with
    ``skimage.measure.euler_number(connectivity=3)``. convex_area / solidity are
    fast bbox proxies computed inline in the cupy-only path (no batched/GPU 3D
    convex hull exists), so they are not separately unit-testable here; the CPU
    fallback still emits the real columns (see ``test_cpu_path_keeps_real_columns``).
    """

    SHAPES = {
        "block": _block_3d(),
        "cavity_hole": _cavity_3d(),
        "tunnel_loop": _tunnel_3d(),
        "l_shape_nonconvex": _l_shape_3d(),
    }

    @staticmethod
    def _euler_single(img: np.ndarray) -> int:
        """Vectorized euler of a single binary shape (labelled as 1)."""
        m = (img > 0).astype(np.int32)
        euler = _euler_number_3d_vectorized(m, np.array([1], dtype=np.int64), 1, np)
        return int(round(float(euler[0])))

    @pytest.mark.parametrize("name", list(SHAPES))
    def test_euler_number_matches_skimage(self, name):
        img = self.SHAPES[name]
        got = self._euler_single(img)
        # skimage regionprops uses connectivity = ndim (=3) for 3D euler.
        expected = skimage.measure.euler_number(img > 0, connectivity=3)
        assert got == expected

    def test_euler_distinguishes_topology(self):
        # Sanity: solid=1, cavity=2, tunnel=0 — the old stub hardcoded all to 1.
        assert self._euler_single(_block_3d()) == 1
        assert self._euler_single(_cavity_3d()) == 2
        assert self._euler_single(_tunnel_3d()) == 0

    def test_multilabel_euler_parity(self):
        # Multi-label volume: each label's euler must match the per-object
        # skimage reference, all computed in a single vectorized sweep.
        m = np.zeros((10, 18, 18), dtype=np.int32)
        m[2:6, 2:6, 2:6] = 1  # solid block
        m[2:6, 9:13, 9:13] = 2
        m[3:5, 10:12, 10:12] = 0  # label 2 has an internal cavity
        m[1:5, 1:9, 14:17] = 3  # thin slab

        labels = np.array([1, 2, 3], dtype=np.int64)
        euler = _euler_number_3d_vectorized(m, labels, int(m.max()), np)

        for i, label in enumerate(labels):
            expected = skimage.measure.euler_number(m == label, connectivity=3)
            assert int(round(float(euler[i]))) == expected

    def test_cpu_path_keeps_real_columns(self):
        # The correct (skimage-backed) CPU/2D path emits the real column names
        # and must NOT emit any ``*_proxy`` names.
        mask = np.zeros((14, 14), dtype=np.int32)
        mask[2:9, 2:10] = 1
        mask[2:5, 10:12] = 1  # concave-ish so convex area != bbox
        pixels = np.random.default_rng(0).random((14, 14)).astype(np.float32)

        result = get_sizeshape_gpu(mask, pixels, use_gpu=False)

        assert "ConvexArea" in result
        assert "EulerNumber" in result
        assert "Solidity" in result
        assert not any(str(k).endswith("_proxy") for k in result)


@pytest.mark.unit
class TestF25GpuSerialization:
    """F25: CuPy work serialized across channel threads within a process."""

    def test_gpu_compute_is_serialized_across_channel_threads(self):
        import sys

        from bfs2.features.image_readers import ArrayZSlabSource
        from bfs2.features.slab_reductions import GpuStyleReducer

        mask = np.zeros((4, 8, 8), dtype=np.int32)
        mask[2, 4, 4] = 1
        img = np.ones((4, 8, 8), dtype=np.float32)

        mask_reader = MagicMock()
        mask_reader.slab_source.side_effect = lambda t: ArrayZSlabSource(mask)
        raw_reader = MagicMock()
        raw_reader.slab_source.side_effect = lambda t, ch: ArrayZSlabSource(img)

        state = {"current": 0, "max": 0}
        state_lock = threading.Lock()

        def fake_add_slab(self, *args, **kwargs):
            with state_lock:
                state["current"] += 1
                state["max"] = max(state["max"], state["current"])
            try:
                time.sleep(0.02)
            finally:
                with state_lock:
                    state["current"] -= 1

        def one_timepoint():
            process_timepoint(
                t=0,
                raw_args=("/fake/raw", "T{t:03d}.tif", "none", 0.0, 100.0),
                mask_args=("/fake/masks", "mask_T{t:03d}.tif"),
                channels=[0, 1, 2, 3],
                gpu_metrics=["voxels"],
                gpu=True,
                channel_threads=4,
                gpu_sema=None,
                free_gpu_between_tp=False,
                gpu_device=None,
            )

        with (
            patch("bfs2.features.measurement_pipeline.RawReader", return_value=raw_reader),
            patch("bfs2.features.measurement_pipeline.MaskReader", return_value=mask_reader),
            patch("bfs2.features.measurement_pipeline._init_cupy"),
            # This test is about GPU serialization, so state its precondition:
            # the GPU branch also requires a usable CuPy (NumPy stands in for it here).
            patch("bfs2.features.measurement_pipeline._CUPY_AVAILABLE", True),
            patch.dict(sys.modules, {"cupy": np}),
            patch.object(GpuStyleReducer, "add_slab", fake_add_slab),
        ):
            # Two timepoints in threads of one process, each with 4 channel reader threads.
            # A thread's exception would otherwise only be printed, and the test would pass.
            errors: list[BaseException] = []

            def run() -> None:
                try:
                    one_timepoint()
                except BaseException as exc:  # noqa: BLE001 - pytest.fail raises an outcome, not an Exception
                    errors.append(exc)

            workers = [threading.Thread(target=run) for _ in range(2)]
            for w in workers:
                w.start()
            for w in workers:
                w.join()
            if errors:
                raise errors[0]

        # Never more than one concurrent GPU call in the process.
        assert state["max"] == 1


@pytest.mark.unit
class TestF28StructureAssignment:
    """F28: majority/overlap-based instance -> compartment assignment."""

    def _write_scene(self, tmp_path: Path):
        struct_dir = tmp_path / "struct"
        comp_dir = tmp_path / "cell"
        raw_dir = tmp_path / "raw"
        for d in (struct_dir, comp_dir, raw_dir):
            d.mkdir()

        # Two compartment objects separated by a background gap:
        #   label 1 occupies a single column (x=0); label 2 occupies x=5..7.
        comp = np.zeros((1, 3, 8), dtype=np.uint16)
        comp[0, :, 0] = 1
        comp[0, :, 5:8] = 2

        # One connected structure instance spanning x=0..7 at y=1. It touches
        # compartment 1 with 1 voxel and compartment 2 with 3 voxels, and its
        # centroid (x~3.5) lands in the background gap.
        struct = np.zeros((1, 3, 8), dtype=np.uint16)
        struct[0, 1, 0:8] = 1

        tifffile.imwrite(struct_dir / "scene_C2_T000_megaseg_masks.tif", struct)
        tifffile.imwrite(comp_dir / "scene_T000_cp_masks.tif", comp)
        return struct_dir, comp_dir, raw_dir

    def test_instance_assigned_by_majority_overlap(self, tmp_path):
        struct_dir, comp_dir, raw_dir = self._write_scene(tmp_path)

        df = measure_structure_for_scene(
            scene_id="scene",
            scene_struct_dir=struct_dir,
            compartment_dirs={"cell": comp_dir},
            compartment_patterns={"cell": "*_cp_masks*.tif"},
            scene_raw_dir=raw_dir,
            measure_volume=True,
            measure_intensity=False,
            measure_instances=True,
        ).compartments

        assert not df.empty
        col = "struct_megaseg_C2_n_objects_cell"
        assert col in df.columns
        by_obj = df.set_index("object_id")[col].to_dict()

        # Majority overlap -> compartment object 2 owns the instance.
        # Old centroid-based logic would drop it (centroid is in background).
        assert by_obj[2] == 1
        assert by_obj[1] == 0
