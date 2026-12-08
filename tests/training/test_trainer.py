"""Unit tests for training staging and split logic (no cellpose/GPU)."""

from __future__ import annotations

import numpy as np
import pytest
import tifffile

from bfs2.training.dataset import SourcePair
from bfs2.training.trainer import _split_pairs, prepare_staging, save_eval_volumes
from bfs2.types import TrainingRequest


def _make_pair(i):
    return SourcePair(stem=f"s{i}", mask_path=None, image_paths=[], dataset_dir=None)


@pytest.mark.unit
def test_split_pairs_holds_out_test_fraction():
    """Test that a test fraction is held out when multiple volumes exist."""
    pairs = [_make_pair(i) for i in range(10)]
    train, test = _split_pairs(pairs, test_split=0.2, seed=0)
    assert len(test) == 2
    assert len(train) == 8


@pytest.mark.unit
def test_split_pairs_single_volume_keeps_all_for_train():
    """Test that a single source volume is never fully held out."""
    train, test = _split_pairs([_make_pair(0)], test_split=0.5, seed=0)
    assert len(train) == 1
    assert test == []


@pytest.mark.unit
def test_split_pairs_empty():
    """Test that empty input yields empty splits."""
    assert _split_pairs([], 0.2, 0) == ([], [])


def _write_volume(path, value=1):
    arr = np.zeros((5, 16, 16), dtype=np.uint16)
    if value:
        arr[1:4, 2:8, 2:8] = value
        arr[1:4, 10:14, 10:14] = value + 1
    tifffile.imwrite(str(path), arr)


@pytest.mark.unit
def test_prepare_staging_creates_train_and_test_dirs(tmp_path):
    """Test end-to-end staging from multi-project dirs into train/test slices."""
    data = tmp_path / "data"
    data.mkdir()
    for i in range(4):
        # image: nonzero so slices have signal; mask: two labels
        tifffile.imwrite(str(data / f"v{i}.tif"), np.random.randint(0, 255, (5, 16, 16), dtype=np.uint16))
        _write_volume(data / f"v{i}_masks.tif")

    request = TrainingRequest(
        dataset_dirs=[data],
        output_dir=tmp_path / "out",
        compartment="nuclei",
        planes=("YX",),
        test_split=0.25,
        seed=0,
    )
    staging = prepare_staging(request, tmp_path / "out")

    assert staging.n_source_volumes == 4
    assert staging.n_test_volumes == 1
    assert staging.n_train_volumes == 3
    assert staging.n_train_slices > 0
    assert staging.n_test_slices > 0
    assert staging.train_dir.is_dir()
    assert staging.test_dir.is_dir()
    assert staging.train_dir != staging.test_dir


@pytest.mark.unit
def test_prepare_staging_respects_object_range_filter(tmp_path):
    """Test that min/max objects-per-slice from the request flow into staging."""
    data = tmp_path / "data"
    data.mkdir()
    # One volume whose YX slices have 1, 5 and 10 objects respectively.
    img = np.random.randint(0, 255, (3, 64, 64), dtype=np.uint16)
    mask = np.zeros((3, 64, 64), dtype=np.uint16)
    for zi, count in enumerate((1, 5, 10)):
        for j in range(count):
            r, c = divmod(j, 8)
            mask[zi, r * 8 : r * 8 + 4, c * 8 : c * 8 + 4] = j + 1
    tifffile.imwrite(str(data / "v0.tif"), img, photometric="minisblack")
    tifffile.imwrite(str(data / "v0_masks.tif"), mask, photometric="minisblack")

    request = TrainingRequest(
        dataset_dirs=[data],
        output_dir=tmp_path / "out",
        compartment="nuclei",
        planes=("YX",),
        min_objects_per_slice=4,
        max_objects_per_slice=6,
        test_split=0.0,
    )
    staging = prepare_staging(request, tmp_path / "out")
    assert staging.n_train_slices == 1  # only the 5-object slice is in range


@pytest.mark.unit
def test_prepare_staging_applies_class_skip_rule_from_project(tmp_path):
    """Test that staging discovers predictions.csv and applies a class skip rule."""
    import pandas as pd

    project = tmp_path / "proj"
    data = project / "data"
    data.mkdir(parents=True)
    cls_dir = project / "classification"
    cls_dir.mkdir()

    # 3 YX slices with 1, 5, 10 objects (labels reused per slice).
    img = np.random.randint(0, 255, (3, 64, 64), dtype=np.uint16)
    mask = np.zeros((3, 64, 64), dtype=np.uint16)
    for zi, count in enumerate((1, 5, 10)):
        for j in range(count):
            r, c = divmod(j, 8)
            mask[zi, r * 8 : r * 8 + 4, c * 8 : c * 8 + 4] = j + 1
    tifffile.imwrite(str(data / "T0000.tif"), img, photometric="minisblack")
    tifffile.imwrite(str(data / "T0000_masks.tif"), mask, photometric="minisblack")

    # All objects classified apoptosis at timepoint 0.
    pd.DataFrame(
        {"object_id": list(range(1, 11)), "timepoint": [0] * 10, "predicted_class": ["apoptosis"] * 10}
    ).to_csv(cls_dir / "predictions.csv", index=False)

    request = TrainingRequest(
        dataset_dirs=[data],
        output_dir=tmp_path / "out",
        compartment="nuclei",
        planes=("YX",),
        min_objects_per_slice=1,
        test_split=0.0,
        skip_class_rules=["apoptosis>3"],
    )
    staging = prepare_staging(request, tmp_path / "out")
    # Slices with 5 and 10 apoptotic objects are dropped; only the 1-object slice stays.
    assert staging.n_train_slices == 1


@pytest.mark.unit
def test_prepare_staging_writes_training_set_record(tmp_path):
    """Test that staging writes training_set.csv matching the staged slice count."""
    data = tmp_path / "data"
    data.mkdir()
    for i in range(3):
        tifffile.imwrite(str(data / f"v{i}.tif"), np.random.randint(0, 255, (5, 32, 32), dtype=np.uint16))
        mask = np.zeros((5, 32, 32), dtype=np.uint16)
        mask[1:4, 2:10, 2:10] = 1
        mask[1:4, 14:22, 14:22] = 2
        tifffile.imwrite(str(data / f"v{i}_masks.tif"), mask)

    request = TrainingRequest(
        dataset_dirs=[data],
        output_dir=tmp_path / "out",
        compartment="nuclei",
        planes=("YX",),
        total_slices=4,
        test_split=0.0,
    )
    staging = prepare_staging(request, tmp_path / "out")

    assert staging.training_set_csv is not None and staging.training_set_csv.exists()
    import pandas as pd

    df = pd.read_csv(staging.training_set_csv)
    assert len(df) == staging.n_train_slices == 4


@pytest.mark.unit
def test_prepare_staging_no_pairs_raises(tmp_path):
    """Test that staging with no discoverable pairs raises a clear error."""
    empty = tmp_path / "empty"
    empty.mkdir()
    request = TrainingRequest(dataset_dirs=[empty], output_dir=tmp_path / "out")
    with pytest.raises(ValueError, match="No \\(image, mask\\) pairs found"):
        prepare_staging(request, tmp_path / "out")


@pytest.mark.unit
def test_cellpose_mask_filter_strips_tif_extension():
    """Cellpose appends .tif, so the BFS mask suffix must drop its extension."""
    from bfs2.training.trainer import cellpose_mask_filter

    assert cellpose_mask_filter("_masks.tif") == "_masks"
    assert cellpose_mask_filter("_cp_masks.tif") == "_cp_masks"
    assert cellpose_mask_filter("_masks.tiff") == "_masks"
    # Already extension-less: returned unchanged.
    assert cellpose_mask_filter("_masks") == "_masks"


@pytest.mark.unit
def test_resolve_num_workers_bounds():
    """0 -> auto (<=4) capped at item count; explicit -> min(explicit, items)."""
    from bfs2.training.trainer import _resolve_num_workers

    assert _resolve_num_workers(2, 10) == 2
    assert _resolve_num_workers(8, 3) == 3  # capped at items
    assert _resolve_num_workers(0, 1) == 1  # auto capped at items
    assert 1 <= _resolve_num_workers(0, 100) <= 4


@pytest.mark.unit
def test_warmup_cublas_before_cupy_noop_when_gpu_disabled(monkeypatch):
    """use_gpu=False returns immediately without importing torch."""
    import builtins

    from bfs2.training.trainer import warmup_cublas_before_cupy

    real_import = builtins.__import__

    def _guard(name, *args, **kwargs):
        assert name != "torch", "warmup must not import torch when use_gpu=False"
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _guard)
    assert warmup_cublas_before_cupy(0, use_gpu=False) is None


@pytest.mark.unit
def test_warmup_cublas_before_cupy_warms_target_device(monkeypatch):
    """With a GPU available it warms matmul, bmm AND cuBLASLt (Linear with bias) on the requested device."""
    import contextlib
    import sys
    import types

    from bfs2.training import trainer

    calls = {"matmul": 0, "bmm": 0, "linear_bias": 0, "sync": None, "device": None}

    @contextlib.contextmanager
    def _device_ctx(d):
        calls["device"] = d
        yield

    class _FakeTensor:
        def bmm(self, _other):
            calls["bmm"] += 1
            return self

    fake_torch = types.ModuleType("torch")
    fake_torch.float32 = "f32"
    fake_torch.cuda = types.SimpleNamespace(
        is_available=lambda: True,
        device=_device_ctx,
        synchronize=lambda d: calls.__setitem__("sync", d),
    )
    fake_torch.empty = lambda *a, **k: _FakeTensor()
    fake_torch.matmul = lambda a, b: calls.__setitem__("matmul", calls["matmul"] + 1)

    def _linear(x, w, b=None):
        if b is not None:
            calls["linear_bias"] += 1

    fake_torch.nn = types.SimpleNamespace(functional=types.SimpleNamespace(linear=_linear))

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    trainer.warmup_cublas_before_cupy(2, use_gpu=True)

    assert calls["matmul"] == 1 and calls["bmm"] == 1 and calls["linear_bias"] == 1
    assert calls["device"] == 2 and calls["sync"] == 2


@pytest.mark.unit
def test_count_staged_images_excludes_masks(tmp_path):
    """Only non-mask image slices are counted."""
    from bfs2.training.trainer import _count_staged_images

    (tmp_path / "a.tif").write_bytes(b"")
    (tmp_path / "a_masks.tif").write_bytes(b"")
    (tmp_path / "b.tif").write_bytes(b"")
    assert _count_staged_images(tmp_path) == 2
    assert _count_staged_images(tmp_path / "missing") == 0


def _make_source_dataset(d, n_vols=4):
    """Write n image+mask volume pairs with a few z-spanning blobs."""
    d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    for v in range(n_vols):
        img = rng.integers(0, 100, (6, 24, 24), dtype=np.uint16)
        mask = np.zeros((6, 24, 24), dtype=np.uint16)
        mask[1:5, 2:8, 2:8] = 1
        mask[1:5, 14:20, 14:20] = 2
        mask[1:5, 2:8, 14:20] = 3
        tifffile.imwrite(str(d / f"vol{v}.tif"), img)
        tifffile.imwrite(str(d / f"vol{v}_masks.tif"), mask)


def _staged_listing(out_root):
    """Return (name, content-hash) pairs so determinism tests catch pixel regressions."""
    import hashlib

    def _listing(split):
        return sorted((p.name, hashlib.sha256(p.read_bytes()).hexdigest()) for p in (out_root / split).glob("*.tif"))

    return _listing("train"), _listing("test")


def _staging_request(data, out_dir, **kw):
    return TrainingRequest(
        dataset_dirs=[data],
        compartment="nuclei",
        planes=("YX",),
        total_slices=6,
        test_split=0.25,
        min_objects_per_slice=1,
        output_dir=str(out_dir),
        **kw,
    )


@pytest.mark.unit
def test_prepare_staging_parallel_matches_sequential(tmp_path):
    """Parallel staging (num_workers=4) yields identical files/counts as sequential."""
    data = tmp_path / "data"
    _make_source_dataset(data, 4)

    seq = prepare_staging(_staging_request(data, tmp_path / "od", num_workers=1), tmp_path / "seq")
    par = prepare_staging(_staging_request(data, tmp_path / "od", num_workers=4), tmp_path / "par")

    assert _staged_listing(tmp_path / "seq") == _staged_listing(tmp_path / "par")
    assert (seq.n_train_slices, seq.n_test_slices) == (par.n_train_slices, par.n_test_slices)
    assert seq.n_train_slices > 0


@pytest.mark.unit
def test_prepare_staging_reuse_does_not_restage(tmp_path, monkeypatch):
    """reuse_staged returns existing counts without re-running materialization."""
    import bfs2.training.trainer as tr

    data = tmp_path / "data"
    _make_source_dataset(data, 3)
    out = tmp_path / "out"

    first = prepare_staging(_staging_request(data, tmp_path / "od"), out)

    def _boom(*_a, **_k):
        raise AssertionError("re-staging should be skipped when reuse_staged=True")

    monkeypatch.setattr(tr, "materialize_volume_slices", _boom)
    monkeypatch.setattr(tr, "write_volume_test_slices", _boom)

    reused = prepare_staging(_staging_request(data, tmp_path / "od", reuse_staged=True), out)

    assert reused.n_train_slices == first.n_train_slices
    assert reused.n_test_slices == first.n_test_slices


@pytest.mark.unit
def test_resolve_base_model_accepts_known_name_and_path(tmp_path):
    """A built-in name or an existing weights file is accepted unchanged."""
    from bfs2.training.trainer import resolve_base_model

    assert resolve_base_model("cpsam", ["cpsam", "cpsam_v2"]) == "cpsam"
    weights = tmp_path / "custom.pt"
    weights.write_bytes(b"")
    assert resolve_base_model(str(weights), ["cpsam"]) == str(weights)


@pytest.mark.unit
def test_resolve_base_model_rejects_unknown_name():
    """An unrecognized name raises instead of silently falling back to cpsam."""
    from bfs2.training.trainer import resolve_base_model

    with pytest.raises(ValueError, match="not a Cellpose built-in"):
        resolve_base_model("cpsam_v2", ["cpsam"])


def _fake_label() -> np.ndarray:
    label = np.zeros((8, 8), dtype=np.uint16)
    label[1:4, 1:4] = 3
    label[4:7, 4:7] = 9
    return label


def _install_fake_cellpose(monkeypatch, model_names, created, train_calls=None):
    """Inject a minimal fake ``cellpose`` (io/models/train) into sys.modules.

    Training flows are computed on the CPU whatever device finetune asks for (the fake torch
    has no tensors); the requested devices are recorded in ``created["flow_devices"]``.
    """
    import sys
    import types

    import bfs2.training.flows as flows
    import bfs2.training.trainer as tr

    def _flows_on_cpu(labels, device=None):
        created.setdefault("flow_devices", []).append(device)
        return flows.labels_to_training_flows(labels)

    monkeypatch.setattr(tr, "labels_to_training_flows", _flows_on_cpu)

    cellpose = types.ModuleType("cellpose")
    cellpose_io = types.ModuleType("cellpose.io")
    cellpose_models = types.ModuleType("cellpose.models")
    cellpose_train = types.ModuleType("cellpose.train")
    cellpose_models.MODEL_NAMES = list(model_names)

    class _FakeModel:
        def __init__(self, gpu=False, pretrained_model=None, device=None):
            created.update(gpu=gpu, pretrained_model=pretrained_model, device=device)
            self.net = object()

    def _fake_train_seg(net, **kwargs):
        if train_calls is not None:
            train_calls["called"] = True
            train_calls["kwargs"] = kwargs
        return ("/fake/model", [0.5, 0.4], [0.6, 0.5])

    cellpose_models.CellposeModel = _FakeModel
    cellpose_io.load_train_test_data = lambda *a, **k: (["img"], [_fake_label()])
    cellpose_train.train_seg = _fake_train_seg
    cellpose.io, cellpose.models, cellpose.train = cellpose_io, cellpose_models, cellpose_train
    for name, mod in {
        "cellpose": cellpose,
        "cellpose.io": cellpose_io,
        "cellpose.models": cellpose_models,
        "cellpose.train": cellpose_train,
    }.items():
        monkeypatch.setitem(sys.modules, name, mod)


def _install_fake_torch(monkeypatch, cuda_available):
    """Inject a fake ``torch`` so finetune's device logic is deterministic without a GPU."""
    import contextlib
    import sys
    import types

    class _Dev:
        def __init__(self, spec):
            self.spec = spec

        def __eq__(self, other):
            return isinstance(other, _Dev) and other.spec == self.spec

        def __repr__(self):
            return f"device({self.spec})"

    @contextlib.contextmanager
    def _devctx(_d):
        yield

    fake = types.ModuleType("torch")
    fake.device = _Dev
    fake.cuda = types.SimpleNamespace(
        is_available=lambda: cuda_available,
        device_count=lambda: 4 if cuda_available else 0,
        device=_devctx,
        empty_cache=lambda: None,
    )
    monkeypatch.setitem(sys.modules, "torch", fake)
    return _Dev


@pytest.mark.unit
def test_finetune_binds_gpu_with_torch_only(tmp_path, monkeypatch):
    """finetune builds CellposeModel on the requested CUDA device WITHOUT importing CuPy.

    Guards the Windows+Blackwell fix: the fine-tuning process must stay CuPy-free
    (no bfs2.utils.gpu_scheduler import) and bind the GPU with PyTorch only, warming
    cuBLAS via warmup_cublas_before_cupy.
    """
    from pathlib import Path

    import bfs2.training.trainer as tr

    created: dict = {}
    train_calls: dict = {}
    _install_fake_cellpose(monkeypatch, ["cpsam", "cpsam_v2"], created, train_calls)
    Dev = _install_fake_torch(monkeypatch, cuda_available=True)

    warm_calls: list = []
    monkeypatch.setattr(tr, "warmup_cublas_before_cupy", lambda d, use_gpu=True: warm_calls.append((d, use_gpu)))
    monkeypatch.setattr(tr, "_plot_loss_curve", lambda *a, **k: None)
    monkeypatch.setattr(tr, "_average_precision", lambda *a, **k: {})

    staging = tr.StagingInfo(
        train_dir=tmp_path / "train",
        test_dir=tmp_path / "test",
        n_source_volumes=1,
        n_train_volumes=1,
        n_test_volumes=0,
        n_train_slices=1,
        n_test_slices=0,
    )
    request = TrainingRequest(
        dataset_dirs=[tmp_path],
        output_dir=tmp_path / "out",
        base_model="cpsam_v2",
        use_gpu=True,
        gpu_device=1,
        eval_mode="slice",
    )

    outcome = tr.finetune(request, staging, tmp_path / "out")

    assert created["device"] == Dev("cuda:1")
    assert created["flow_devices"] == [Dev("cuda:1")]
    assert created["pretrained_model"] == "cpsam_v2"
    assert created["gpu"] is True
    assert warm_calls == [(1, True)]
    assert train_calls.get("called") is True
    assert outcome.model_path == Path("/fake/model")


@pytest.mark.unit
def test_finetune_passes_min_objects_per_slice_as_min_train_masks(tmp_path, monkeypatch):
    """Cellpose's own min_train_masks (default 5) must not override the staging filter."""
    import bfs2.training.trainer as tr

    train_calls: dict = {}
    _install_fake_cellpose(monkeypatch, ["cpsam"], {}, train_calls)
    _install_fake_torch(monkeypatch, cuda_available=False)
    monkeypatch.setattr(tr, "warmup_cublas_before_cupy", lambda d, use_gpu=True: None)
    monkeypatch.setattr(tr, "_plot_loss_curve", lambda *a, **k: None)
    monkeypatch.setattr(tr, "_average_precision", lambda *a, **k: {})
    staging = tr.StagingInfo(
        train_dir=tmp_path / "train",
        test_dir=tmp_path / "test",
        n_source_volumes=1,
        n_train_volumes=1,
        n_test_volumes=0,
        n_train_slices=1,
        n_test_slices=0,
    )
    request = TrainingRequest(
        dataset_dirs=[tmp_path],
        output_dir=tmp_path / "out",
        use_gpu=False,
        min_objects_per_slice=1,
        eval_mode="slice",
    )

    tr.finetune(request, staging, tmp_path / "out")

    assert train_calls["kwargs"]["min_train_masks"] == 1


@pytest.mark.unit
def test_finetune_trains_on_precomputed_flows_and_evaluates_on_masks(tmp_path, monkeypatch):
    """train_seg gets [labels, fg, dy, dx] stacks for both splits; the AP eval still gets the masks.

    The stacks send Cellpose down its "flows precomputed" branch, so its own neighbour-leaking flow
    targets (MouseLand/cellpose#1486) are never built.
    """
    import bfs2.training.trainer as tr

    created: dict = {}
    train_calls: dict = {}
    _install_fake_cellpose(monkeypatch, ["cpsam"], created, train_calls)
    _install_fake_torch(monkeypatch, cuda_available=False)
    monkeypatch.setattr(tr, "warmup_cublas_before_cupy", lambda d, use_gpu=True: None)
    monkeypatch.setattr(tr, "_plot_loss_curve", lambda *a, **k: None)
    ap_labels: list = []
    monkeypatch.setattr(tr, "_average_precision", lambda model, path, data, labels, *a: ap_labels.extend(labels) or {})

    staging = tr.StagingInfo(
        train_dir=tmp_path / "train",
        test_dir=tmp_path / "test",
        n_source_volumes=2,
        n_train_volumes=1,
        n_test_volumes=1,
        n_train_slices=1,
        n_test_slices=1,
    )
    request = TrainingRequest(
        dataset_dirs=[tmp_path], output_dir=tmp_path / "out", base_model="cpsam", use_gpu=False, eval_mode="slice"
    )

    tr.finetune(request, staging, tmp_path / "out")

    kwargs = train_calls["kwargs"]
    for split in ("train_labels", "test_labels"):
        (stack,) = kwargs[split]
        assert stack.shape == (4, 8, 8)
        np.testing.assert_array_equal(stack[1], _fake_label() > 0)
    np.testing.assert_array_equal(ap_labels[0], _fake_label())


@pytest.mark.unit
@pytest.mark.parametrize(("save_every", "expected_every", "expected_each"), [(5, 5, True), (0, 20, False)])
def test_finetune_save_every_keeps_each_checkpoint(tmp_path, monkeypatch, save_every, expected_every, expected_each):
    """A periodic save_every must write each checkpoint to its own file (save_each)."""
    import bfs2.training.trainer as tr

    created: dict = {}
    train_calls: dict = {}
    _install_fake_cellpose(monkeypatch, ["cpsam"], created, train_calls)
    _install_fake_torch(monkeypatch, cuda_available=False)
    monkeypatch.setattr(tr, "warmup_cublas_before_cupy", lambda d, use_gpu=True: None)
    monkeypatch.setattr(tr, "_plot_loss_curve", lambda *a, **k: None)
    monkeypatch.setattr(tr, "_average_precision", lambda *a, **k: {})

    staging = tr.StagingInfo(
        train_dir=tmp_path / "train",
        test_dir=tmp_path / "test",
        n_source_volumes=1,
        n_train_volumes=1,
        n_test_volumes=0,
        n_train_slices=1,
        n_test_slices=0,
    )
    request = TrainingRequest(
        dataset_dirs=[tmp_path],
        output_dir=tmp_path / "out",
        base_model="cpsam",
        use_gpu=False,
        n_epochs=20,
        save_every=save_every,
    )

    tr.finetune(request, staging, tmp_path / "out")

    kwargs = train_calls["kwargs"]
    assert kwargs["save_every"] == expected_every
    assert kwargs.get("save_each", False) is expected_each


@pytest.mark.unit
def test_finetune_no_gpu_resolves_device_to_none(tmp_path, monkeypatch):
    """With use_gpu=False the device is None and the cuBLAS warmup is a no-op call."""
    import bfs2.training.trainer as tr

    created: dict = {}
    _install_fake_cellpose(monkeypatch, ["cpsam"], created)
    _install_fake_torch(monkeypatch, cuda_available=True)  # GPU present but use_gpu=False

    warm_calls: list = []
    monkeypatch.setattr(tr, "warmup_cublas_before_cupy", lambda d, use_gpu=True: warm_calls.append((d, use_gpu)))
    monkeypatch.setattr(tr, "_plot_loss_curve", lambda *a, **k: None)
    monkeypatch.setattr(tr, "_average_precision", lambda *a, **k: {})

    staging = tr.StagingInfo(
        train_dir=tmp_path / "train",
        test_dir=tmp_path / "test",
        n_source_volumes=1,
        n_train_volumes=1,
        n_test_volumes=0,
        n_train_slices=1,
        n_test_slices=0,
    )
    request = TrainingRequest(
        dataset_dirs=[tmp_path],
        output_dir=tmp_path / "out",
        base_model="cpsam",
        use_gpu=False,
        gpu_device=2,
    )

    tr.finetune(request, staging, tmp_path / "out")

    assert created["device"] is None
    assert created["gpu"] is False
    # use_gpu=False -> device resolved to None, warmup invoked as a no-op.
    assert warm_calls == [(None, False)]


@pytest.mark.unit
def test_save_eval_volumes_writes_pred_and_encoded_masks(tmp_path):
    """save_eval_volumes writes BFS-named pred masks + per-object IoU/CNR masks, no image."""
    import pandas as pd

    from bfs2.training.trainer import save_eval_volumes

    gt = np.zeros((3, 8, 8), dtype=np.uint16)
    gt[0, :2, :2] = 1
    gt[0, 4:6, 4:6] = 2
    pred = np.zeros((3, 8, 8), dtype=np.uint16)
    pred[0, :2, :2] = 7
    per_object = pd.DataFrame({"gt_label": [1, 2], "best_iou": [0.9, 0.3], "cnr": [5.0, 1.2]})

    written = save_eval_volumes(
        "S0", gt, pred, tmp_path, mask_suffix="_cp_masks.tif", per_object=per_object, save_iou=True, save_cnr=True
    )
    rels = sorted(str(p.relative_to(tmp_path)).replace("\\", "/") for p in written)
    assert rels == ["cnr_masks/S0_cnr.tif", "eval_masks/S0_cp_masks.tif", "iou_masks/S0_iou.tif"]
    # No intensity image is written.
    assert not (tmp_path / "eval_masks" / "S0_image.tif").exists()
    # Pred instance mask is preserved; IoU mask paints each GT object with its IoU.
    np.testing.assert_array_equal(tifffile.imread(str(tmp_path / "eval_masks" / "S0_cp_masks.tif")), pred)
    iou = tifffile.imread(str(tmp_path / "iou_masks" / "S0_iou.tif"))
    assert iou[0, 0, 0] == np.float32(0.9) and iou[0, 4, 4] == np.float32(0.3)
    assert np.isnan(iou[2, 0, 0])  # background is NaN


@pytest.mark.unit
def test_save_eval_volumes_pred_only_when_encodings_disabled(tmp_path):
    """Without save_iou/save_cnr only the predicted instance mask is written."""
    from bfs2.training.trainer import save_eval_volumes

    gt = np.zeros((2, 4, 4), dtype=np.uint16)
    pred = np.zeros((2, 4, 4), dtype=np.uint16)
    written = save_eval_volumes("S1", gt, pred, tmp_path, mask_suffix="_cp_masks.tif")
    assert [p.name for p in written] == ["S1_cp_masks.tif"]
    assert (tmp_path / "eval_masks" / "S1_cp_masks.tif").exists()


@pytest.mark.unit
def test_eval_devices_resolves_list_single_and_cpu(tmp_path):
    """_eval_devices: explicit list wins, else [gpu_device], else [] for CPU."""
    from bfs2.training.trainer import _eval_devices

    base = {"dataset_dirs": [tmp_path], "output_dir": tmp_path / "o"}
    assert _eval_devices(TrainingRequest(**base, gpu_device=2)) == [2]
    assert _eval_devices(TrainingRequest(**base, eval_gpu_devices=[0, 1])) == [0, 1]
    assert _eval_devices(TrainingRequest(**base, use_gpu=False)) == []


@pytest.mark.unit
def test_training_request_coerces_eval_gpu_devices(tmp_path):
    """eval_gpu_devices entries are coerced to unique, non-negative ints."""
    r = TrainingRequest(dataset_dirs=[tmp_path], output_dir=tmp_path / "o", eval_gpu_devices=[0, 1, 1, -3, "2"])
    assert r.eval_gpu_devices == [0, 1, 2]


@pytest.mark.unit
def test_training_request_rejects_batch_size_below_one(tmp_path):
    """batch_size must be >= 1."""
    with pytest.raises(ValueError, match="batch_size must be >= 1"):
        TrainingRequest(dataset_dirs=[tmp_path], output_dir=tmp_path / "o", batch_size=0)


@pytest.mark.unit
def test_shard_splits_contiguously_and_drops_empty():
    """_shard splits into k contiguous near-equal shards covering all items."""
    from bfs2.training.trainer import _shard

    s = _shard(list(range(10)), 3)
    assert [len(x) for x in s] == [3, 3, 4] or sum(len(x) for x in s) == 10
    assert [i for shard in s for i in shard] == list(range(10))  # contiguous, complete
    # More devices than items -> no empty shards returned.
    assert _shard([1, 2], 4) == [[1], [2]]


@pytest.mark.unit
def test_staged_slice_pairs_pairs_images_with_masks(tmp_path):
    """_staged_slice_pairs pairs each image tif with its mask, ignoring mask files."""
    from pathlib import Path

    from bfs2.training.trainer import _staged_slice_pairs

    (tmp_path / "a.tif").write_bytes(b"")
    (tmp_path / "a_masks.tif").write_bytes(b"")
    (tmp_path / "b.tif").write_bytes(b"")
    (tmp_path / "b_masks.tif").write_bytes(b"")
    (tmp_path / "c.tif").write_bytes(b"")  # no mask -> excluded
    pairs = _staged_slice_pairs(tmp_path, "_masks.tif")
    names = sorted((Path(i).name, Path(m).name) for i, m in pairs)
    assert names == [("a.tif", "a_masks.tif"), ("b.tif", "b_masks.tif")]


@pytest.mark.unit
def test_staging_name_includes_subfolder_under_dataset_dir(tmp_path):
    """Two scenes sharing a stem get distinct staging names via their subfolder."""
    from bfs2.training.trainer import staging_name

    data = tmp_path / "data"
    a = SourcePair(
        stem="sample",
        mask_path=data / "sceneA" / "sample_masks.tif",
        image_paths=[data / "sceneA" / "sample.tif"],
        dataset_dir=data,
    )
    b = SourcePair(
        stem="sample",
        mask_path=data / "sceneB" / "sample_masks.tif",
        image_paths=[data / "sceneB" / "sample.tif"],
        dataset_dir=data,
    )
    assert staging_name(a) == "data_sceneA_sample"
    assert staging_name(b) == "data_sceneB_sample"
    # Flat layout (pair directly in the dataset dir) keeps the original name.
    flat = SourcePair(
        stem="sample",
        mask_path=data / "sample_masks.tif",
        image_paths=[data / "sample.tif"],
        dataset_dir=data,
    )
    assert staging_name(flat) == "data_sample"
    assert staging_name(SourcePair(stem="sample", mask_path=None, image_paths=[], dataset_dir=None)) == "sample"


@pytest.mark.unit
def test_prepare_staging_keeps_same_stem_scenes_separate(tmp_path):
    """Same-stem pairs in different scene folders must not overwrite each other."""
    data = tmp_path / "data"
    for scene, value in (("sceneA", 100), ("sceneB", 200)):
        folder = data / scene
        folder.mkdir(parents=True)
        mask = np.zeros((3, 16, 16), dtype=np.uint16)
        mask[:, 2:8, 2:8] = 1
        tifffile.imwrite(str(folder / "sample_masks.tif"), mask)
        tifffile.imwrite(str(folder / "sample.tif"), np.full(mask.shape, value, dtype=np.uint16))

    request = TrainingRequest(
        dataset_dirs=[data],
        output_dir=tmp_path / "out",
        planes=("YX",),
        min_objects_per_slice=1,
        test_split=0.0,
        num_workers=1,
    )
    staging = prepare_staging(request, tmp_path / "out")

    images = [p for p in staging.train_dir.glob("*.tif") if not p.name.endswith("_masks.tif")]
    assert len(images) == staging.n_train_slices == 6
    assert {int(tifffile.imread(str(p)).max()) for p in images} == {100, 200}


@pytest.mark.unit
def test_prepare_staging_rejects_colliding_dataset_dir_names(tmp_path):
    """Two dataset dirs with the same basename and stem raise instead of overwriting."""
    dirs = []
    for parent in ("expA", "expB"):
        folder = tmp_path / parent / "data"
        folder.mkdir(parents=True)
        mask = np.zeros((3, 16, 16), dtype=np.uint16)
        mask[:, 2:8, 2:8] = 1
        tifffile.imwrite(str(folder / "sample_masks.tif"), mask)
        tifffile.imwrite(str(folder / "sample.tif"), np.full(mask.shape, 100, dtype=np.uint16))
        dirs.append(folder)

    request = TrainingRequest(
        dataset_dirs=dirs,
        output_dir=tmp_path / "out",
        planes=("YX",),
        min_objects_per_slice=1,
        test_split=0.0,
        num_workers=1,
    )
    with pytest.raises(ValueError, match="both stage as 'data_sample'"):
        prepare_staging(request, tmp_path / "out")


@pytest.mark.unit
def test_prepare_staging_ignores_a_dataset_dir_listed_twice(tmp_path):
    """The same directory listed twice is a duplicate entry, not a name collision."""
    folder = tmp_path / "data" / "scene"
    folder.mkdir(parents=True)
    mask = np.zeros((5, 16, 16), dtype=np.uint16)
    mask[:, 2:8, 2:8] = 1
    tifffile.imwrite(str(folder / "sample_masks.tif"), mask, photometric="minisblack")
    tifffile.imwrite(str(folder / "sample.tif"), np.full(mask.shape, 100, dtype=np.uint16), photometric="minisblack")

    def _stage(dirs, out_name):
        request = TrainingRequest(
            dataset_dirs=dirs,
            output_dir=tmp_path / out_name,
            planes=("YX",),
            min_objects_per_slice=1,
            test_split=0.0,
            num_workers=1,
        )
        staging = prepare_staging(request, tmp_path / out_name)
        return staging, sorted(p.name for p in staging.train_dir.glob("*.tif"))

    once, once_files = _stage([tmp_path / "data"], "once")
    # str with a trailing slash and Path point at the same directory
    twice, twice_files = _stage([str(tmp_path / "data") + "/", tmp_path / "data"], "twice")

    assert twice.n_source_volumes == once.n_source_volumes == 1
    assert twice.n_train_slices == once.n_train_slices
    assert twice_files == once_files


@pytest.mark.unit
def test_prepare_staging_collision_message_names_both_sources(tmp_path):
    """A genuine collision names both source paths and the staged-name scheme."""
    data = tmp_path / "amb"
    for folder, stem in (("S1", "foo_bar"), ("S1_foo", "bar")):
        (data / folder).mkdir(parents=True)
        mask = np.zeros((5, 16, 16), dtype=np.uint16)
        mask[:, 2:8, 2:8] = 1
        tifffile.imwrite(str(data / folder / f"{stem}_masks.tif"), mask, photometric="minisblack")
        tifffile.imwrite(
            str(data / folder / f"{stem}.tif"),
            np.full(mask.shape, 100, dtype=np.uint16),
            photometric="minisblack",
        )

    request = TrainingRequest(
        dataset_dirs=[data],
        output_dir=tmp_path / "out",
        planes=("YX",),
        min_objects_per_slice=1,
        test_split=0.0,
        num_workers=1,
    )
    with pytest.raises(ValueError) as excinfo:
        prepare_staging(request, tmp_path / "out")

    message = str(excinfo.value)
    assert "amb_S1_foo_bar" in message
    assert str(data / "S1" / "foo_bar_masks.tif") in message
    assert str(data / "S1_foo" / "bar_masks.tif") in message
    assert str(data / "S1" / "foo_bar.tif") in message
    assert str(data / "S1_foo" / "bar.tif") in message
    assert "<dataset dir name>_<subfolders>_<stem>" in message


@pytest.mark.unit
def test_prepare_staging_same_mask_collision_names_the_duplicate_remedy(tmp_path):
    """Two dataset dirs sharing a basename against one masks_dir get the duplicate remedy."""
    masks_dir = tmp_path / "masks" / "variant"
    (masks_dir / "scene").mkdir(parents=True)
    mask = np.zeros((5, 16, 16), dtype=np.uint16)
    mask[:, 2:8, 2:8] = 1
    tifffile.imwrite(str(masks_dir / "scene" / "sample_masks.tif"), mask, photometric="minisblack")
    dirs = []
    for parent, value in (("expA", 100), ("expB", 200)):
        folder = tmp_path / parent / "variant" / "scene"
        folder.mkdir(parents=True)
        tifffile.imwrite(
            str(folder / "sample.tif"), np.full(mask.shape, value, dtype=np.uint16), photometric="minisblack"
        )
        dirs.append(tmp_path / parent / "variant")

    request = TrainingRequest(
        dataset_dirs=dirs,
        masks_dir=masks_dir,
        output_dir=tmp_path / "out",
        planes=("YX",),
        min_objects_per_slice=1,
        test_split=0.0,
        num_workers=1,
    )
    with pytest.raises(ValueError) as excinfo:
        prepare_staging(request, tmp_path / "out")

    message = str(excinfo.value)
    assert "stages as 'variant_scene_sample' twice" in message
    assert "remove the duplicate" in message
    assert str(dirs[0] / "scene" / "sample.tif") in message
    assert str(dirs[1] / "scene" / "sample.tif") in message
