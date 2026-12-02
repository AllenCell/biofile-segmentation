"""SubCellSeg structure-segmentation engine: weights resolution, network loading, predictor and batch plumbing.

The torch-free parts (engine registry, volume floor, parameter parsing, mask discovery,
weights resolution and download) run everywhere, including the torch-free CI job; the
predictor tests need torch + MONAI (``pytest.importorskip``) and use randomly
initialised weights on the CPU, never the 65 MB release.
"""

from __future__ import annotations

import hashlib
import io
import logging
from pathlib import Path

import numpy as np
import pytest
import tifffile

from bfs2.segmentation.structure_segmentation import (
    STRUCTURE_OUTPUTS,
    _float_param,
    _min_volume_voxels,
    is_structure_tracked_path,
    structure_output_dirs,
)


@pytest.mark.unit
def test_structure_output_dirs_subcellseg_writes_one_folder_named_after_the_input():
    src = Path("/proj/preprocessed/BROffsetCorrected_Denoised_Crop/S0")
    dirs = structure_output_dirs(src, "SubCellSeg")
    assert dirs == {"subcellseg": Path("/proj/segmented/BROffsetCorrected_Denoised_Crop_subcellseg/S0")}
    assert "subcellseg" in STRUCTURE_OUTPUTS
    assert is_structure_tracked_path(Path("/proj/tracked/Raw_subcellseg_tracked/S0_C1/x.csv"))


@pytest.mark.unit
def test_min_volume_voxels_subcellseg_keeps_everything_by_default(caplog):
    vox = {"voxel_xy_um": "1", "voxel_z_um": "1"}
    assert _min_volume_voxels(vox, "subcellseg") == 0
    assert _min_volume_voxels({}, "subcellseg") == 0
    assert "not set" not in caplog.text, "a zero floor needs no voxel size, so nothing to warn about"
    assert _min_volume_voxels({**vox, "subcellseg_min_volume_um3": "2.5"}, "subcellseg") == 3


@pytest.mark.unit
def test_float_param_zero_is_a_value_and_blank_or_junk_is_the_default(caplog):
    assert _float_param({"k": "0"}, "k", 0.3) == 0.0
    assert _float_param({"k": ""}, "k", 0.3) == 0.3
    assert _float_param({}, "k", 0.3) == 0.3
    assert _float_param({"k": "abc"}, "k", 0.3) == 0.3 and "not a number" in caplog.text


@pytest.mark.unit
def test_discover_structure_masks_finds_subcellseg_masks_apart_from_megaseg(tmp_path):
    from bfs2.features.structure_features import discover_structure_masks, structure_scene_dirs

    seg = tmp_path / "segmented"
    for engine in ("subcellseg", "megaseg"):
        scene = seg / f"Raw_{engine}" / "S0"
        scene.mkdir(parents=True)
        tifffile.imwrite(scene / f"S0_C2_T0003_{engine}_masks.tif", np.ones((2, 4, 4), np.uint8))

    found = discover_structure_masks(structure_scene_dirs(seg, "S0"))

    assert set(found["subcellseg"]) == {(2, 3)} and set(found["megaseg"]) == {(2, 3)}
    assert found["subcellseg"][(2, 3)].parent.parent.name == "Raw_subcellseg"


@pytest.mark.unit
def test_segmentation_params_from_csv_accepts_subcellseg_engine():
    from bfs2.adapters.params_adapter import segmentation_params_from_csv

    kwargs = segmentation_params_from_csv({"seg_structure_model": "subcellseg", "subcellseg_overlap": "0.5"})
    assert kwargs["seg_structure_model"] == "subcellseg" and kwargs["subcellseg_overlap"] == 0.5


# --- weights resolution and download (torch-free) -----------------------------------------------------------


@pytest.fixture
def scw():
    from bfs2.segmentation import subcellseg_weights

    return subcellseg_weights


@pytest.fixture
def scs():
    pytest.importorskip("torch")
    from bfs2.segmentation import subcellseg_prediction

    return subcellseg_prediction


@pytest.mark.unit
def test_resolve_subcellseg_weights_prefers_released_file_then_finetune_checkpoint(tmp_path, scw, monkeypatch):
    monkeypatch.setattr(scw, "download_subcellseg_weights", lambda d: pytest.fail("must not download"))
    (tmp_path / "checkpoints").mkdir()
    (tmp_path / "checkpoints" / "best.ckpt").write_bytes(b"x")
    assert scw.resolve_subcellseg_weights(tmp_path) == tmp_path / "checkpoints" / "best.ckpt"
    (tmp_path / "subcellseg_v1.pt").write_bytes(b"x")
    assert scw.resolve_subcellseg_weights(tmp_path) == tmp_path / "subcellseg_v1.pt"
    assert scw.resolve_subcellseg_weights(tmp_path / "checkpoints" / "best.ckpt").name == "best.ckpt"


@pytest.mark.unit
def test_resolve_subcellseg_weights_missing_file_raises_and_empty_folder_downloads(tmp_path, scw, monkeypatch):
    with pytest.raises(FileNotFoundError, match="subcellseg_model_path"):
        scw.resolve_subcellseg_weights(tmp_path / "typo.pt")

    calls = []
    monkeypatch.setattr(scw, "download_subcellseg_weights", lambda d: calls.append(d) or d / "subcellseg_v1.pt")
    assert scw.resolve_subcellseg_weights(tmp_path / "new") == tmp_path / "new" / "subcellseg_v1.pt"
    assert calls == [tmp_path / "new"]


@pytest.mark.unit
def test_resolve_subcellseg_weights_uses_a_sole_custom_file_and_rejects_several(tmp_path, scw, monkeypatch):
    # A folder holding custom weights must never be silently swapped for a fresh release download.
    monkeypatch.setattr(scw, "download_subcellseg_weights", lambda d: pytest.fail("must not download"))
    (tmp_path / "notes.txt").write_text("not weights")
    (tmp_path / "custom.pt").write_bytes(b"x")
    assert scw.resolve_subcellseg_weights(tmp_path) == tmp_path / "custom.pt"

    (tmp_path / "other.ckpt").write_bytes(b"x")
    with pytest.raises(ValueError, match=r"several weights files \(custom\.pt, other\.ckpt\)"):
        scw.resolve_subcellseg_weights(tmp_path)


@pytest.mark.unit
def test_resolve_subcellseg_weights_rebases_models_prefix_onto_bfs2_models_dir(tmp_path, scw, monkeypatch):
    (tmp_path / "subcellseg").mkdir()
    (tmp_path / "subcellseg" / "subcellseg_v1.pt").write_bytes(b"x")
    monkeypatch.setenv("BFS2_MODELS_DIR", str(tmp_path))
    assert scw.resolve_subcellseg_weights("models\\subcellseg") == tmp_path / "subcellseg" / "subcellseg_v1.pt"


class _FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


@pytest.mark.unit
def test_download_subcellseg_weights_verifies_sha256(tmp_path, scw, monkeypatch):
    payload = b"subcellseg weights"
    monkeypatch.setattr(scw.urllib.request, "urlopen", lambda url, timeout: _FakeResponse(payload))
    monkeypatch.setattr(scw, "SUBCELLSEG_WEIGHTS_SHA256", hashlib.sha256(payload).hexdigest())

    path = scw.download_subcellseg_weights(tmp_path / "w")

    assert path.read_bytes() == payload and [p.name for p in path.parent.iterdir()] == ["subcellseg_v1.pt"]


@pytest.mark.unit
def test_download_subcellseg_weights_overlapping_downloads_use_separate_partial_files(tmp_path, scw, monkeypatch):
    # A second download that starts while the first is mid-transfer (two jobs in one process)
    # must not share the first one's partial file; both finish with verified weights.
    payload = b"subcellseg weights"
    monkeypatch.setattr(scw, "SUBCELLSEG_WEIGHTS_SHA256", hashlib.sha256(payload).hexdigest())
    dest_dir = tmp_path / "w"
    nested: list = []

    class _Overlapping(_FakeResponse):
        def read(self, *args):
            if not nested:
                nested.append(scw.download_subcellseg_weights(dest_dir))
            return super().read(*args)

    responses = iter([_Overlapping(payload), _FakeResponse(payload)])
    monkeypatch.setattr(scw.urllib.request, "urlopen", lambda url, timeout: next(responses))

    path = scw.download_subcellseg_weights(dest_dir)

    assert nested == [path] and path.read_bytes() == payload
    assert [p.name for p in dest_dir.iterdir()] == ["subcellseg_v1.pt"]


@pytest.mark.unit
def test_download_subcellseg_weights_rejects_corrupt_download_and_leaves_nothing(tmp_path, scw, monkeypatch):
    monkeypatch.setattr(scw.urllib.request, "urlopen", lambda url, timeout: _FakeResponse(b"truncated"))
    with pytest.raises(RuntimeError, match="SHA-256"):
        scw.download_subcellseg_weights(tmp_path)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.unit
def test_download_subcellseg_weights_network_error_says_how_to_fix(tmp_path, scw, monkeypatch):
    def _offline(url, timeout):
        raise OSError("no network")

    monkeypatch.setattr(scw.urllib.request, "urlopen", _offline)
    with pytest.raises(RuntimeError, match="save it as"):
        scw.download_subcellseg_weights(tmp_path)
    assert list(tmp_path.iterdir()) == []


# --- network loading and inference (torch + MONAI) ---------------------------------------------------------


@pytest.fixture
def random_weights(tmp_path, scs):
    """A finetune-style checkpoint: random SubCellSeg weights under ``state_dict`` with the ``backbone.`` prefix."""
    pytest.importorskip("monai")
    import torch
    from monai.networks.nets import DynUNet

    torch.manual_seed(0)
    net = DynUNet(**scs.SUBCELLSEG_ARCHITECTURE)
    path = tmp_path / "best.ckpt"
    torch.save({"state_dict": {f"backbone.{k}": v for k, v in net.state_dict().items()}}, path)
    return path, net


@pytest.mark.unit
def test_load_subcellseg_network_strips_backbone_prefix(random_weights, scs):
    import torch

    path, net = random_weights
    loaded = scs.load_subcellseg_network(path)
    for (k, a), b in zip(loaded.state_dict().items(), net.state_dict().values(), strict=True):
        assert torch.equal(a, b), k


@pytest.mark.unit
def test_load_subcellseg_network_rejects_other_architectures_and_pickled_objects(tmp_path, scs):
    pytest.importorskip("monai")
    import torch
    from monai.networks.nets import DynUNet

    other = DynUNet(3, 1, 2, kernel_size=[3, 3, 3], strides=[1, 2, 2], upsample_kernel_size=[2, 2])
    torch.save(other.state_dict(), tmp_path / "other.pt")
    with pytest.raises(ValueError, match="does not match the SubCellSeg architecture"):
        scs.load_subcellseg_network(tmp_path / "other.pt")

    torch.save({"hyper_parameters": Path("x")}, tmp_path / "megaseg.ckpt")  # not loadable weights-only
    with pytest.raises(ValueError, match="megaseg engine"):
        scs.load_subcellseg_network(tmp_path / "megaseg.ckpt")


@pytest.mark.unit
def test_subcellseg_predictor_matches_monai_reference_on_a_small_stack(random_weights, scs):
    """A stack smaller than one patch is padded by MONAI; mask = prob >= threshold, uint8 0/1, input shape."""
    import torch
    from monai.inferers import sliding_window_inference

    path, net = random_weights
    predictor = scs.SubCellSegPredictor(path, device="cpu", threshold=0.5)
    volume = np.random.default_rng(0).integers(100, 4000, size=(5, 40, 36)).astype(np.uint16)

    prob = predictor.predict_prob(volume)

    x = torch.from_numpy(volume.astype(np.float32))
    x = ((x - x.mean()) / x.std(unbiased=False))[None, None]
    with torch.inference_mode():
        ref = sliding_window_inference(x, (32, 128, 128), 4, net.eval(), overlap=0.3, mode="constant")
    np.testing.assert_allclose(prob, torch.sigmoid(ref[0, 0]).numpy(), atol=1e-6)

    mask = predictor.predict(volume, threshold=float(np.median(prob)))
    assert mask.dtype == np.uint8 and mask.shape == volume.shape and set(np.unique(mask)) == {0, 1}
    assert mask.sum() == (prob >= np.median(prob)).sum(), "threshold is inclusive"
    predictor.close()
    with pytest.raises(RuntimeError, match="closed"):
        predictor.predict(volume)


@pytest.mark.unit
def test_subcellseg_predictor_rejects_non_3d_input(random_weights, scs):
    predictor = scs.SubCellSegPredictor(random_weights[0], device="cpu")
    with pytest.raises(ValueError, match=r"\(Z, Y, X\)"):
        predictor.predict_prob(np.zeros((8, 8), np.float32))


@pytest.mark.unit
def test_preload_subcellseg_models_resolves_weights_once_for_every_slot(random_weights, scs, monkeypatch):
    calls = []
    real = scs.resolve_subcellseg_weights
    monkeypatch.setattr(scs, "resolve_subcellseg_weights", lambda p: calls.append(p) or real(p))

    pool = scs.preload_subcellseg_models(random_weights[0], None, slots_per_device=2, overlap=0.5)

    assert len(calls) == 1 and list(pool) == [-1] and pool[-1].qsize() == 2
    assert pool[-1].get().overlap == 0.5


# --- shared pool builder -----------------------------------------------------------------------------------


@pytest.mark.unit
def test_preload_predictor_pool_builds_slots_per_device_and_fails_when_every_build_fails(monkeypatch):
    pytest.importorskip("torch")
    from bfs2.segmentation.megaseg_prediction import preload_predictor_pool

    pool = preload_predictor_pool(lambda dev: dev, [0, 1], slots_per_device=2, label="X")
    assert {k: sorted(q.queue) for k, q in pool.items()} == {0: ["cuda:0", "cuda:0"], 1: ["cuda:1", "cuda:1"]}

    def _boom(dev):
        raise RuntimeError("bad weights")

    with pytest.raises(RuntimeError, match="SubCellSeg model pool is empty"):
        preload_predictor_pool(_boom, [0, 1], label="SubCellSeg")


@pytest.mark.unit
def test_preload_predictor_pool_leaves_out_a_device_whose_builds_all_failed(caplog):
    pytest.importorskip("torch")
    from bfs2.segmentation.megaseg_prediction import preload_predictor_pool

    def _build(dev):
        if dev == "cuda:1":
            raise RuntimeError("out of memory")
        return dev

    pool = preload_predictor_pool(_build, [0, 1], slots_per_device=2, label="SubCellSeg")

    assert list(pool) == [0] and pool[0].qsize() == 2 and pool.capacity == {0: 2}
    assert "no model loaded on cuda:1" in caplog.text


@pytest.mark.unit
def test_preload_predictor_pool_records_a_partial_load(caplog):
    # One of GPU 1's two builds fails: its capacity is 1, recorded apart from the queue size,
    # which drops whenever a predictor is borrowed.
    pytest.importorskip("torch")
    import threading

    from bfs2.segmentation.megaseg_prediction import preload_predictor_pool

    lock, calls = threading.Lock(), {"cuda:1": 0}

    def _build(dev):
        if dev == "cuda:1":
            with lock:
                calls[dev] += 1
                if calls[dev] == 1:
                    raise RuntimeError("out of memory")
        return dev

    pool = preload_predictor_pool(_build, [0, 1], slots_per_device=2, label="SubCellSeg")

    assert pool.capacity == {0: 2, 1: 1}
    pool[1].get()
    assert pool.capacity[1] == 1, "borrowing does not change the recorded capacity"
    assert "1 of 2 model(s) loaded on cuda:1" in caplog.text


# --- batch -------------------------------------------------------------------------------------------------


@pytest.mark.unit
def test_batch_subcellseg_writes_masks_with_its_own_settings(tmp_path, monkeypatch, caplog):
    pytest.importorskip("torch")
    from bfs2.segmentation import megaseg_prediction, subcellseg_prediction
    from bfs2.segmentation.structure_segmentation import run_structure_segmentation_batch

    src = tmp_path / "preprocessed" / "Raw" / "S0"
    src.mkdir(parents=True)
    tifffile.imwrite(src / "S0_C1_T0001.tif", np.zeros((2, 8, 8), np.uint16))
    tifffile.imwrite(src / "S0_C1_T0002.tif", np.zeros((2, 8, 8), np.uint16))

    seen: dict = {}

    class FakePredictor:
        def predict(self, volume, threshold=None):
            seen["threshold"] = threshold
            m = np.zeros(volume.shape, np.uint8)
            m[0, 0:2, 0:2] = 1
            m[1, 7, 7] = 1  # a one-voxel object: kept, the default floor is 0
            return m

    def _preload(model_path, devices, **kw):
        seen.update(kw, model_path=model_path)
        return {}

    monkeypatch.setattr(subcellseg_prediction, "preload_subcellseg_models", _preload)
    monkeypatch.setattr(megaseg_prediction, "preload_megaseg_models", lambda *a, **k: pytest.fail("megaseg"))
    monkeypatch.setattr(megaseg_prediction, "borrow_megaseg_model", lambda pool, dev: FakePredictor())
    monkeypatch.setattr(megaseg_prediction, "return_megaseg_model", lambda pool, p: None)
    monkeypatch.setattr(megaseg_prediction, "close_megaseg_pool", lambda pool: None)
    params = {
        "voxel_xy_um": "1",
        "voxel_z_um": "1",
        "subcellseg_model_path": "",
        "subcellseg_threshold": "0.35",
        "subcellseg_overlap": "0",
        "megaseg_threshold": "0.9",
        "seg_structure_debris_filter": "none",
    }

    with caplog.at_level(logging.INFO):
        res = run_structure_segmentation_batch(src, "subcellseg", channels=[1], params=params, use_gpu=False)

    assert res["processed"] == 2 and res["failed"] == 0
    assert seen["model_path"] == "models/subcellseg", "a blank path falls back to the default folder"
    assert seen["threshold"] == 0.35 and seen["overlap"] == 0.0 and seen["sw_batch_size"] == 4
    out = tmp_path / "segmented" / "Raw_subcellseg" / "S0"
    assert sorted(p.name for p in out.iterdir()) == [
        "S0_C1_T0001_subcellseg_masks.tif",
        "S0_C1_T0002_subcellseg_masks.tif",
    ]
    mask = tifffile.imread(res["mask_paths"][0])
    assert mask.dtype == np.uint8 and mask.sum() == 5
    assert "subcellseg structure mask saved" in caplog.text


@pytest.mark.unit
def test_batch_schedules_only_gpus_that_hold_a_model(tmp_path, monkeypatch, caplog):
    # GPU 1 failed to load: no item may be sent there to wait out the borrow timeout.
    pytest.importorskip("torch")
    from queue import Queue

    from bfs2.segmentation import megaseg_prediction, subcellseg_prediction
    from bfs2.segmentation.structure_segmentation import run_structure_segmentation_batch
    from bfs2.utils import gpu_scheduler

    src = tmp_path / "preprocessed" / "Raw" / "S0"
    src.mkdir(parents=True)
    for t in range(1, 5):
        tifffile.imwrite(src / f"S0_C1_T{t:04d}.tif", np.zeros((2, 8, 8), np.uint16))

    class FakePredictor:
        def predict(self, volume, threshold=None):
            return np.ones(volume.shape, np.uint8)

    borrowed_on: list = []

    def _borrow(pool, dev):
        borrowed_on.append(dev)
        return FakePredictor()

    monkeypatch.setattr(gpu_scheduler, "resolve_gpu_devices", lambda *a, **k: [0, 1])
    monkeypatch.setattr(gpu_scheduler, "normalize_gpu_devices", lambda devices, **k: list(devices))
    monkeypatch.setattr(subcellseg_prediction, "preload_subcellseg_models", lambda *a, **k: {0: Queue()})
    monkeypatch.setattr(megaseg_prediction, "borrow_megaseg_model", _borrow)
    monkeypatch.setattr(megaseg_prediction, "return_megaseg_model", lambda pool, p: None)
    monkeypatch.setattr(megaseg_prediction, "close_megaseg_pool", lambda pool: None)
    params = {"voxel_xy_um": "1", "voxel_z_um": "1", "seg_structure_debris_filter": "none"}

    res = run_structure_segmentation_batch(
        src, "subcellseg", channels=[1], params=params, use_gpu=True, gpu_devices=[0, 1]
    )

    assert res["processed"] == 4 and res["failed"] == 0
    assert borrowed_on == [0, 0, 0, 0]
    assert "no model on GPU(s) [1]" in caplog.text


@pytest.mark.unit
def test_batch_gives_a_partly_loaded_gpu_only_the_slots_it_has_models_for(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from queue import Queue

    from bfs2.segmentation import megaseg_prediction, subcellseg_prediction
    from bfs2.segmentation.structure_segmentation import run_structure_segmentation_batch
    from bfs2.utils import gpu_scheduler

    src = tmp_path / "preprocessed" / "Raw" / "S0"
    src.mkdir(parents=True)
    for t in range(1, 4):
        tifffile.imwrite(src / f"S0_C1_T{t:04d}.tif", np.zeros((2, 8, 8), np.uint16))

    pool = megaseg_prediction.PredictorPool({0: Queue(), 1: Queue()})
    pool.capacity = {0: 2, 1: 1}
    schedulers: list = []

    class _Recording(gpu_scheduler.GPUDeviceScheduler):
        def __post_init__(self):
            super().__post_init__()
            schedulers.append(self)

    class FakePredictor:
        def predict(self, volume, threshold=None):
            return np.ones(volume.shape, np.uint8)

    monkeypatch.setattr(gpu_scheduler, "GPUDeviceScheduler", _Recording)
    monkeypatch.setattr(gpu_scheduler, "resolve_gpu_devices", lambda *a, **k: [0, 1])
    monkeypatch.setattr(subcellseg_prediction, "preload_subcellseg_models", lambda *a, **k: pool)
    monkeypatch.setattr(megaseg_prediction, "borrow_megaseg_model", lambda pool, dev: FakePredictor())
    monkeypatch.setattr(megaseg_prediction, "return_megaseg_model", lambda pool, p: None)
    monkeypatch.setattr(megaseg_prediction, "close_megaseg_pool", lambda pool: None)
    params = {"voxel_xy_um": "1", "voxel_z_um": "1", "seg_structure_debris_filter": "none"}

    res = run_structure_segmentation_batch(
        src, "subcellseg", channels=[1], params=params, use_gpu=True, gpu_devices=[0, 1], slots_per_device=2
    )

    assert res["processed"] == 3 and res["failed"] == 0
    (scheduler,) = schedulers
    assert scheduler.device_slots == {0: 2, 1: 1} and scheduler.total_slots == 3


@pytest.mark.unit
def test_batch_rejects_unknown_engine(tmp_path):
    from bfs2.segmentation.structure_segmentation import run_structure_segmentation_batch

    with pytest.raises(ValueError, match="subcellseg"):
        run_structure_segmentation_batch(tmp_path / "preprocessed" / "Raw", "cellseg", [1], {})
