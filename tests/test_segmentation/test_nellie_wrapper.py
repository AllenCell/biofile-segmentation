"""Tests for the Nellie organelle segmentation wrapper.

The mocked tests run without Nellie installed (CI has none): a fake ``FileInfo``
names the working OME-TIFF the way Nellie's does, a fake ``ImInfo`` records what
it was handed, and ``Label``/``Network``/tracking steps return label stacks.
``test_real_nellie_*`` runs the installed Nellie end to end and is skipped without it.
"""

import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

# Loaded before any test fakes Nellie with patch.dict(sys.modules): a compiled module first imported inside
# that context is removed on exit and cannot be loaded twice in one process.
import skimage.morphology.convex_hull  # noqa: F401
import tifffile

import bfs2.utils.xp  # noqa: F401

SHAPE = (1, 5, 10, 10)  # T, Z, Y, X


class _FakeFileInfo:
    instances: list["_FakeFileInfo"] = []

    def __init__(self, filepath, output_dir, output_naming="detailed"):
        self.filepath = filepath
        self.output_dir = output_dir
        self.output_naming = output_naming
        self.dim_res = None
        self.axes: str | None = None
        self.t_start = self.t_end = None
        _FakeFileInfo.instances.append(self)

    def find_metadata(self):  # the probe used when voxel sizes are missing
        pass

    def load_metadata(self):
        pass

    def _get_output_path(self):
        stem = Path(self.filepath).stem
        self.ome_output_path = str(Path(self.output_dir) / "nellie_necessities" / f"{stem}.ome.tif")


def _make_nellie(tmp_path, shape=SHAPE):
    """Fake nellie modules; organelle label 1 at voxel (1, 1, 1), branch 10 at (2, 2, 2)."""
    _FakeFileInfo.instances = []
    organelle = np.zeros(shape, np.int32)
    branch = np.zeros(shape, np.uint32)
    for t in range(shape[0]):
        organelle[t, 1, 1, 1] = t + 1
        branch[t, 2, 2, 2] = 10 + t
    tracks = {"im_obj_label_reassigned": organelle * 7, "im_branch_label_reassigned": branch * 3}

    seen: dict = {}

    def _iminfo(file_info):
        with tifffile.TiffFile(file_info.ome_output_path) as tif:
            seen["input"] = (file_info.ome_output_path, tif.series[0].axes, tif.series[0].shape, tif.ome_metadata)
            seen["input_data"] = tif.asarray()
            seen["compression"] = tif.pages[0].compression
        im_info = MagicMock()
        im_info.pipeline_paths = {
            **{k: k for k in tracks},
            **{f"features_{lvl}": str(tmp_path / f"nellie_{lvl}.csv") for lvl in ("organelles", "branches", "image")},
        }
        im_info.get_memmap.side_effect = lambda key: tracks[key]
        return im_info

    label_cls, network_cls = MagicMock(), MagicMock()
    label_cls.return_value.instance_label_memmap = organelle
    network_cls.return_value.skel_relabelled_memmap = branch
    hierarchy_cls = MagicMock()

    def _hierarchy_run():
        for lvl in ("organelles", "branches", "image"):
            pd.DataFrame({"t": [0, 0], "label": [1, 2], f"{lvl}_metric": [0.5, 1.5]}).to_csv(
                tmp_path / f"nellie_{lvl}.csv", index=False
            )

    hierarchy_cls.return_value.run.side_effect = _hierarchy_run
    classes = {
        "FileInfo": _FakeFileInfo,
        "ImInfo": MagicMock(side_effect=_iminfo),
        "Filter": MagicMock(),
        "Label": label_cls,
        "Network": network_cls,
        "Markers": MagicMock(),
        "HuMomentTracking": MagicMock(),
        "VoxelReassigner": MagicMock(),
        "Hierarchy": hierarchy_cls,
    }
    layout = {
        "nellie.im_info.verifier": ("FileInfo", "ImInfo"),
        "nellie.segmentation.filtering": ("Filter",),
        "nellie.segmentation.labelling": ("Label",),
        "nellie.segmentation.networking": ("Network",),
        "nellie.segmentation.mocap_marking": ("Markers",),
        "nellie.tracking.hu_tracking": ("HuMomentTracking",),
        "nellie.tracking.voxel_reassignment": ("VoxelReassigner",),
        "nellie.feature_extraction.hierarchical": ("Hierarchy",),
    }
    modules = {
        name: ModuleType(name)
        for name in ("nellie", "nellie.im_info", "nellie.segmentation", "nellie.tracking", "nellie.feature_extraction")
    }
    for mod_name, names in layout.items():
        mod = ModuleType(mod_name)
        for n in names:
            setattr(mod, n, classes[n])
        modules[mod_name] = mod
    return modules, classes, seen


def _inputs(tmp_path, n=SHAPE[0]):
    src = tmp_path / "pre" / "S0"
    src.mkdir(parents=True)
    files = []
    for t in range(n):
        f = src / f"S0_C1_T{t + 1:04d}.tif"
        tifffile.imwrite(f, np.full(SHAPE[1:], 100 + t, np.uint16), metadata={"axes": "ZYX"})
        files.append(f)
    return files


def _run(tmp_path, files, modules, **kw):
    kw.setdefault("voxel_xy_um", 0.1625)
    kw.setdefault("voxel_z_um", 0.3)
    with patch.dict(sys.modules, modules):
        from bfs2.segmentation.nellie_wrapper import run_nellie_segmentation

        return run_nellie_segmentation(files, tmp_path / "org", tmp_path / "br", **kw)


@pytest.mark.unit
class TestRunNellieSegmentation:
    def test_writes_organelle_and_branch_masks_to_their_folders(self, tmp_path):
        modules, classes, _ = _make_nellie(tmp_path)
        files = _inputs(tmp_path, n=1)

        result = _run(tmp_path, files[0], modules, min_volume_um3=0)  # the fixture's objects are single voxels

        assert [p.name for p in result["organelle"]] == ["S0_C1_T0001_nellie_organelle_masks.tif"]
        assert [p.name for p in result["branch"]] == ["S0_C1_T0001_nellie_branch_masks.tif"]
        assert result["organelle"][0].parent == tmp_path / "org"
        assert result["branch"][0].parent == tmp_path / "br"
        assert result["features"] == []
        assert int(tifffile.imread(result["organelle"][0])[1, 1, 1]) == 1
        assert int(tifffile.imread(result["branch"][0])[2, 2, 2]) == 10
        for path in (*result["organelle"], *result["branch"]):
            with tifffile.TiffFile(path) as tif:
                assert tif.pages[0].compression == tifffile.COMPRESSION.ZSTD
                assert tif.series[0].dtype == np.uint16
                assert tif.series[0].axes == "ZYX"
        classes["Markers"].assert_not_called()
        classes["Hierarchy"].assert_not_called()

    def test_a_2d_image_is_not_volume_filtered_and_says_so(self, tmp_path, caplog):
        """An area is not a volume: a YX image keeps its small objects, and the log names why."""
        import logging

        modules, classes, _ = _make_nellie(tmp_path)  # its default 3-D arrays are replaced below
        tiny = np.zeros((1, 10, 10), np.int32)
        tiny[0, 1, 1] = 1
        classes["Label"].return_value.instance_label_memmap = tiny
        classes["Network"].return_value.skel_relabelled_memmap = tiny.astype(np.uint32)
        src = tmp_path / "pre" / "S0"
        src.mkdir(parents=True)
        f = src / "S0_C1_T0001.tif"
        tifffile.imwrite(f, np.full((10, 10), 100, np.uint16), metadata={"axes": "YX"})

        with caplog.at_level(logging.INFO, logger="bfs2.segmentation.nellie_wrapper"):
            result = _run(tmp_path, f, modules)

        assert int(tifffile.imread(result["organelle"][0])[1, 1]) == 1
        assert "not applied to the 2-D image" in caplog.text

    def test_the_floor_and_debris_filter_run_before_nellies_network_and_features(self, tmp_path):
        """Branches, skeletons and every Nellie feature must come from the kept organelles only.

        Organelle 1 is a speck, 2 is kept, 3 lies outside the compartment. By the time Network runs, Nellie's
        own label array holds only the kept organelle, renumbered 1 (its feature step fails on label gaps).
        """
        modules, classes, _ = _make_nellie(tmp_path)
        organelle = np.zeros((1, *SHAPE[1:]), np.int32)
        organelle[0, 0, 0:2, 0:2] = 1  # 4 voxels = 0.032 um3 at 0.1625 x 0.1625 x 0.3
        organelle[0, 1:4, 0:5, 3:8] = 2  # 75 voxels, inside
        organelle[0, 1:4, 6:10, 6:10] = 3  # 48 voxels, outside
        classes["Label"].return_value.instance_label_memmap = organelle
        seen_by_network = {}

        def network(*args, **kwargs):
            seen_by_network["labels"] = organelle.copy()
            net = MagicMock()
            net.skel_relabelled_memmap = np.zeros_like(organelle, dtype=np.uint32)
            return net

        classes["Network"].side_effect = network
        inside = np.zeros(SHAPE[1:], bool)
        inside[:, 0:5, :] = True

        result = _run(tmp_path, _inputs(tmp_path, n=1)[0], modules, inside=inside, extract_features=True)

        assert set(np.unique(seen_by_network["labels"])) == {0, 1}
        assert (seen_by_network["labels"][0, 1:4, 0:5, 3:8] == 1).all()
        assert set(np.unique(tifffile.imread(result["organelle"][0]))) == {0, 1}

    def test_small_branches_leave_the_branch_mask_and_nellies_branch_table(self, tmp_path):
        modules, classes, _ = _make_nellie(tmp_path)
        organelle = np.zeros((1, *SHAPE[1:]), np.int32)
        organelle[0, 1:4, 3:8, 3:8] = 1
        branch = np.zeros((1, *SHAPE[1:]), np.uint32)
        branch[0, 1:4, 3:8, 3:6] = 1  # 45 voxels = 0.36 um3
        branch[0, 1, 3, 7] = 2  # 1 voxel
        classes["Label"].return_value.instance_label_memmap = organelle
        classes["Network"].return_value.skel_relabelled_memmap = branch

        result = _run(tmp_path, _inputs(tmp_path, n=1)[0], modules, extract_features=True)

        assert set(np.unique(tifffile.imread(result["branch"][0]))) == {0, 1}
        tables = {p.stem.rsplit("_", 1)[-1]: pd.read_csv(p) for p in result["features"]}
        assert list(tables["branches"]["label"]) == [1]

    def test_input_is_written_once_straight_to_nellies_ome_path(self, tmp_path):
        """The timepoint goes straight into the OME-TIFF Nellie maps: uncompressed, TZYX, calibrated."""
        modules, _, seen = _make_nellie(tmp_path)
        files = _inputs(tmp_path, n=1)

        _run(tmp_path, files[0], modules, time_increment_s=60.0)

        path, axes, shape, ome = seen["input"]
        assert path == _FakeFileInfo.instances[0].ome_output_path
        # tifffile squeezes the length-1 T axis; the OME metadata keeps it and Nellie restores it.
        assert (axes, shape) == ("ZYX", SHAPE[1:])
        assert 'SizeT="1"' in ome and 'SizeZ="5"' in ome
        assert seen["compression"] == tifffile.COMPRESSION.NONE, "Nellie memory-maps its input"
        assert int(seen["input_data"].flat[0]) == 100
        assert 'PhysicalSizeX="0.1625"' in ome and 'PhysicalSizeZ="0.3"' in ome and 'TimeIncrement="60.0"' in ome
        info = _FakeFileInfo.instances[0]
        assert (info.axes, info.t_start, info.t_end, info.output_naming) == ("TZYX", 0, 0, "stable")
        assert not Path(path).exists(), "the working copy lives in a temp dir that is removed"

    def test_features_run_markers_then_hierarchy_without_motility(self, tmp_path):
        """Hierarchy reads the distance map Markers writes; motility needs Nellie tracking, which BFS2 does not run."""
        modules, classes, _ = _make_nellie(tmp_path)
        files = _inputs(tmp_path, n=1)

        result = _run(tmp_path, files[0], modules, extract_features=True)

        classes["Markers"].return_value.run.assert_called_once()
        assert classes["Hierarchy"].call_args.kwargs["enable_motility"] is False
        names = sorted(p.name for p in result["features"])
        assert names == [f"S0_C1_T0001_nellie_features_{lvl}.csv" for lvl in ("branches", "image", "organelles")]
        table = pd.read_csv(tmp_path / "org" / "S0_C1_T0001_nellie_features_organelles.csv")
        assert set(table["timepoint"]) == {1}, "the file's _T token, not Nellie's t index"

    def test_missing_voxel_size_raises_actionable_error(self, tmp_path):
        modules, _, _ = _make_nellie(tmp_path)
        files = _inputs(tmp_path, n=1)

        with pytest.raises(ValueError, match="voxel_xy_um and voxel_z_um"):
            _run(tmp_path, files[0], modules, voxel_xy_um=None, voxel_z_um=None)

    def test_missing_input_raises(self, tmp_path):
        modules, _, _ = _make_nellie(tmp_path)

        with pytest.raises(FileNotFoundError, match="Input TIFF not found"):
            _run(tmp_path, tmp_path / "nope.tif", modules)

    def test_tuning_parameters_are_forwarded(self, tmp_path):
        modules, classes, _ = _make_nellie(tmp_path)
        files = _inputs(tmp_path, n=1)

        _run(
            tmp_path,
            files[0],
            modules,
            device="cpu",
            low_memory=True,
            max_chunk_voxels=123456,
            filter_remove_edges=True,
            filter_min_radius_um=0.4,
            filter_max_radius_um=1.8,
            filter_alpha_sq=0.7,
            filter_beta_sq=0.9,
            filter_frob_thresh=0.12,
            filter_frob_thresh_division=3.0,
            filter_max_threshold_samples=654321,
            label_threshold=0.33,
            label_otsu_thresh_intensity=True,
            label_chunk_z=7,
            label_flush_interval=2,
            label_min_radius_um=0.5,
            label_threshold_sampling_pixels=765432,
            label_histogram_nbins=128,
            network_min_radius_um=0.35,
            network_max_radius_um=1.7,
        )

        im_info = classes["Filter"].call_args.args[0]
        classes["Filter"].assert_called_once_with(
            im_info,
            remove_edges=True,
            min_radius_um=0.4,
            max_radius_um=1.8,
            alpha_sq=0.7,
            beta_sq=0.9,
            frob_thresh=0.12,
            frob_thresh_division=3.0,
            device="cpu",
            low_memory=True,
            max_chunk_voxels=123456,
            max_threshold_samples=654321,
        )
        classes["Label"].assert_called_once_with(
            im_info,
            threshold=0.33,
            otsu_thresh_intensity=True,
            chunk_z=7,
            flush_interval=2,
            min_radius_um=0.5,
            threshold_sampling_pixels=765432,
            histogram_nbins=128,
            device="cpu",
            low_memory=True,
            max_chunk_voxels=123456,
        )
        classes["Network"].assert_called_once_with(
            im_info,
            min_radius_um=0.35,
            max_radius_um=1.7,
            device="cpu",
            low_memory=True,
            max_chunk_voxels=123456,
        )


@pytest.mark.integration
def test_real_nellie_segments_and_exports_features(tmp_path):
    """The installed Nellie accepts the written input and runs every step (skipped without Nellie)."""
    pytest.importorskip("nellie")
    from bfs2.segmentation.nellie_wrapper import run_nellie_segmentation

    rng = np.random.default_rng(0)
    v = rng.normal(100, 5, (12, 64, 64)).astype(np.float32)
    for y, x0 in ((15, 5), (35, 10), (50, 20)):
        v[4:8, y - 1 : y + 2, x0 : x0 + 25] += 800  # a tubule
    f = tmp_path / "S0_C1_T0001.tif"
    tifffile.imwrite(f, v.astype(np.uint16), metadata={"axes": "ZYX"})

    result = run_nellie_segmentation(
        f, tmp_path / "org", tmp_path / "br", extract_features=True, voxel_xy_um=0.1625, voxel_z_um=0.3, device="cpu"
    )

    assert int(tifffile.imread(result["organelle"][0]).max()) == 3
    organelles = pd.read_csv(tmp_path / "org" / "S0_C1_T0001_nellie_features_organelles.csv")
    assert len(organelles) == 3 and set(organelles["timepoint"]) == {1}


@pytest.mark.unit
def test_a_failing_nellie_step_still_releases_its_working_files(tmp_path):
    """Nellie memory-maps its working files; a step that raises must drop them before the temp dir goes.

    Windows cannot delete a mapped file, so a reference kept alive by the failing frame
    strands the temp dir (GBs per failed timepoint). Linux deletes it anyway, so assert the
    release itself: nothing may still hold the labeller once the error has propagated.
    """
    import gc
    import weakref

    class _Labeller:
        instance_label_memmap = np.zeros((1, 5, 10, 10), np.int32)

        def run(self):
            raise RuntimeError("labelling broke")

    modules, classes, _ = _make_nellie(tmp_path)
    made: list = []
    classes["Label"].side_effect = lambda *a, **k: made.append(_Labeller()) or made[-1]
    files = _inputs(tmp_path, n=1)

    with pytest.raises(RuntimeError, match="labelling broke") as excinfo:
        _run(tmp_path, files[0], modules)

    ref = weakref.ref(made.pop())
    classes["Label"].reset_mock()  # the mock remembers its last return value
    gc.collect()
    assert ref() is None, "the failing frame still holds Nellie's labeller (and its memmaps)"
    del excinfo


@pytest.mark.unit
def test_matrix_convex_hull_test_matches_skimage_exactly(monkeypatch):
    """Nellie's organelle solidity must not change: the chunked hull test returns skimage's exact masks."""
    import skimage.morphology.convex_hull as convex_hull

    from bfs2.segmentation import nellie_wrapper

    rng = np.random.default_rng(0)
    shapes = []
    for _ in range(6):
        img = np.zeros((6, 14, 12), bool)
        pts = rng.integers(0, [6, 14, 12], size=(9, 3))
        img[tuple(pts.T)] = True
        shapes.append(ndi_dilate(img))
    reference = [convex_hull.convex_hull_image(im) for im in shapes]
    monkeypatch.setattr(nellie_wrapper, "_HULL_CHUNK_ELEMENTS", 257)  # force several chunks
    with nellie_wrapper._fast_convex_hull("cpu"):
        patched = [convex_hull.convex_hull_image(im) for im in shapes]
    assert all(np.array_equal(r, p) for r, p in zip(reference, patched, strict=True))
    assert convex_hull._check_coords_in_hull.__module__ == "skimage.morphology.convex_hull", "restored afterwards"


def ndi_dilate(img):
    from scipy import ndimage

    return ndimage.binary_dilation(img, iterations=1)


@pytest.mark.gpu
def test_gpu_convex_hull_test_matches_skimage_exactly():
    cupy = pytest.importorskip("cupy")
    try:
        cupy.zeros(1).sum().get()
    except Exception:  # noqa: BLE001
        pytest.skip("CuPy installed but no usable GPU device")
    import skimage.morphology.convex_hull as convex_hull

    from bfs2.segmentation import nellie_wrapper

    img = np.zeros((6, 14, 12), bool)
    img[1:5, 2:12, 3:9] = True
    img[2, 1, 1] = True
    reference = convex_hull.convex_hull_image(img)
    with nellie_wrapper._fast_convex_hull("gpu"):
        patched = convex_hull.convex_hull_image(img)
    assert np.array_equal(reference, patched)
