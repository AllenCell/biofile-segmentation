"""The celldino3d embedding backend with a fake ``celldino3d.inference.api`` in sys.modules."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from bfs2.features import embeddings as emb

pytestmark = pytest.mark.unit

DIM = 6
CANONICAL = (8, 16, 16)
NAME = "celldino3d_mitotic_v1"

# The model-directory contract (WORKSTREAMS_phase3.md), as write_bfs_model_dir writes it.
CONTRACT = {
    "name": NAME,
    "backend": "celldino3d",
    "weights": "checkpoint.pt",
    "embed_dim": DIM,
    "canonical_size": list(CANONICAL),
    "target_spacing_um": [0.5, 0.5, 0.5],
    "bbox_margin": 0.25,
    "zero_outside_mask": True,
    "normalization": {"percentiles": [1.0, 99.0]},
    "channels": 1,
    "license": "internal",
}


def _install(model_dir: Path, **overrides) -> Path:
    config = {**CONTRACT, **overrides}
    config = {k: v for k, v in config.items() if v is not None}
    folder = model_dir / str(config.get("name", NAME))
    folder.mkdir(parents=True)
    if config.get("weights"):
        (folder / config["weights"]).write_bytes(b"state dict")
    (folder / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    return folder


@pytest.fixture
def fake_api(monkeypatch):
    """A fake celldino3d.inference.api that records what BFS hands it.

    prepare_object_volumes fills each object's canonical volume with the object's mean
    normalised intensity; embed_volumes returns [mean, fraction nonzero, ...] per volume.
    """
    calls: dict[str, list] = {"load": [], "normalize": [], "prepare": [], "embed": []}

    def load_backbone(checkpoint, model_config=None, *, seed=0):
        calls["load"].append((checkpoint, dict(model_config), seed))
        return "model"

    def normalize_volume(image, mask, percentiles=(1.0, 99.8), region="foreground"):
        calls["normalize"].append((image.shape, mask.shape, tuple(percentiles)))
        fg = image[mask > 0].astype(np.float32)
        lo, hi = np.percentile(fg, percentiles)
        return np.clip((image.astype(np.float32) - lo) / max(hi - lo, 1e-6), 0, 1)

    def prepare_object_volumes(
        image,
        mask,
        labels,
        voxel_size_um,
        canonical_size,
        target_spacing_um,
        bbox_margin,
        zero_outside_mask,
        *,
        mask_channel=False,
    ):
        calls["prepare"].append(
            {
                "labels": list(labels),
                "voxel_size_um": tuple(voxel_size_um),
                "canonical_size": tuple(canonical_size),
                "target_spacing_um": tuple(target_spacing_um),
                "bbox_margin": bbox_margin,
                "zero_outside_mask": zero_outside_mask,
                "mask_channel": mask_channel,
            }
        )
        out = np.zeros((len(labels), *canonical_size), np.float32)
        for i, label in enumerate(labels):
            out[i, 1:-1, 2:-2, 2:-2] = image[mask == label].mean()
        return np.stack([out, (out > 0).astype(np.float32)], axis=1) if mask_channel else out

    def embed_volumes(model, volumes, batch_size=64, device=None, *, precision="bf16"):
        calls["embed"].append((volumes.shape, batch_size, device, precision))
        flat = volumes.reshape(len(volumes), -1)
        feats = np.stack([flat.max(axis=1), (flat > 0).mean(axis=1)], axis=1)
        return np.tile(feats, (1, DIM // 2)).astype(np.float32)

    pkg = types.ModuleType("celldino3d")
    inference = types.ModuleType("celldino3d.inference")
    api = types.ModuleType("celldino3d.inference.api")
    api.load_backbone = load_backbone
    api.normalize_volume = normalize_volume
    api.prepare_object_volumes = prepare_object_volumes
    api.embed_volumes = embed_volumes
    inference.api = api
    pkg.inference = inference
    for name, module in {"celldino3d": pkg, "celldino3d.inference": inference, "celldino3d.inference.api": api}.items():
        monkeypatch.setitem(sys.modules, name, module)
    return calls


def _params(model_dir: Path, **extra) -> dict:
    return {
        "emb_enabled": True,
        "emb_model_dir": str(model_dir),
        "emb_level": "object",
        "voxel_z_um": "1.0",
        "voxel_xy_um": "0.25",
        **extra,
    }


# --- Config parsing --------------------------------------------------------------------------


def test_contract_config_parses_with_its_own_key_names(tmp_path):
    folder = _install(tmp_path)
    config = emb.load_embedding_config(folder)
    assert (config.backend, config.embedding_dim, config.column_prefix) == ("celldino3d", DIM, NAME)
    assert config.weights_path == folder / "checkpoint.pt"
    assert config.canonical_size == CANONICAL
    assert config.target_spacing_um == (0.5, 0.5, 0.5)
    assert (config.bbox_margin, config.zero_outside_mask, config.mask_channel) == (0.25, True, False)
    assert (config.low_percentile, config.high_percentile) == (1.0, 99.0)
    assert config.channels == ("intensity",)
    assert config.volumetric
    assert config.columns()[:2] == [f"emb_{NAME}_0", f"emb_{NAME}_1"] and len(config.columns()) == DIM
    assert config.options["embed_dim"] == DIM  # the loader gets the config.yaml as written


def test_contract_defaults_when_optional_keys_are_absent(tmp_path):
    folder = _install(
        tmp_path, weights=None, normalization=None, bbox_margin=None, zero_outside_mask=None, channels=2, seed=7
    )
    config = emb.load_embedding_config(folder)
    assert config.weights_path is None  # random initialisation
    assert (config.low_percentile, config.high_percentile) == (1.0, 99.8)  # celldino3d's own default
    assert (config.bbox_margin, config.zero_outside_mask) == (0.25, True)
    assert config.mask_channel and config.channels == ("intensity",)  # 2 model inputs, 1 image channel
    assert config.seed == 7


def test_a_config_without_a_backend_is_deepcellmorpho(tmp_path):
    folder = tmp_path / "dcm"
    folder.mkdir()
    (folder / "w.pth").write_bytes(b"w")
    config = {
        "architecture": "dinov2_vitb16",
        "weights": "w.pth",
        "column_prefix": "dino",
        "embedding_dim": 4,
        "channels": ["DNA"],
        "crop_size": 16,
    }
    (folder / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    parsed = emb.load_embedding_config(folder)
    assert parsed.backend == "deepcellmorpho" and not parsed.volumetric
    assert (parsed.low_percentile, parsed.high_percentile, parsed.canonical_size) == (0.01, 99.9, None)


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"canonical_size": None}, "missing \\['canonical_size'\\]"),
        ({"canonical_size": [8, 16]}, "three numbers"),
        ({"target_spacing_um": [0.5, 0.0, 0.5]}, "positive"),
        ({"channels": 3}, "channels must be 1"),
        ({"channels": None}, r"missing \['channels'\]"),
        ({"backend": "celldino4d"}, "unknown backend"),
        # int() would truncate 0.5 to 0, past the positivity check, and 48.5 to 48.
        ({"canonical_size": [0.5, 64, 64]}, r"canonical_size must be whole voxel counts .*0\.5"),
        ({"canonical_size": [48.5, 64, 64]}, r"canonical_size must be whole voxel counts .*48\.5"),
        # A boolean that is neither true nor false must not silently read as false.
        ({"zero_outside_mask": "maybe"}, r"zero_outside_mask must be true or false, got 'maybe'"),
    ],
)
def test_bad_contract_configs_are_refused_by_name(tmp_path, overrides, match):
    with pytest.raises(ValueError, match=match):
        emb.load_embedding_config(_install(tmp_path, **overrides))


def test_a_bad_contract_value_names_the_model(tmp_path):
    with pytest.raises(ValueError, match=f"Embedding model '{NAME}'"):
        emb.load_embedding_config(_install(tmp_path, zero_outside_mask="maybe"))


@pytest.mark.parametrize(("value", "expected"), [("false", False), ("off", False), (0, False), ("yes", True)])
def test_zero_outside_mask_reads_the_usual_boolean_spellings(tmp_path, value, expected):
    assert emb.load_embedding_config(_install(tmp_path, zero_outside_mask=value)).zero_outside_mask is expected


def test_a_whole_float_canonical_size_is_accepted(tmp_path):
    assert emb.load_embedding_config(_install(tmp_path, canonical_size=[48.0, 64, 64])).canonical_size == (48, 64, 64)


def test_the_loader_gets_embed_dim_whichever_spelling_the_config_used(tmp_path):
    config = emb.load_embedding_config(_install(tmp_path, embed_dim=None, embedding_dim=768))
    assert config.embedding_dim == 768 and config.options["embed_dim"] == 768


@pytest.mark.parametrize("weights", [None, ""])
def test_a_deepcellmorpho_config_without_weights_fails_at_load(tmp_path, weights):
    """Only celldino3d may leave `weights` out; DeepCellMorpho would fail later on a file named 'None'."""
    folder = tmp_path / "dcm"
    folder.mkdir()
    config = {"architecture": "a", "weights": weights, "column_prefix": "d", "embedding_dim": 4, "channels": ["DNA"]}
    (folder / "config.yaml").write_text(yaml.safe_dump({**config, "crop_size": 16}), encoding="utf-8")
    with pytest.raises(ValueError, match="`weights` is empty, but backend 'deepcellmorpho'"):
        emb.load_embedding_config(folder)


def test_missing_checkpoint_suggests_random_init_not_the_fetch_command(tmp_path):
    (_install(tmp_path) / "checkpoint.pt").unlink()
    with pytest.raises(FileNotFoundError, match="remove `weights`"):
        emb.load_embedding_config(tmp_path / NAME)


# --- Settings --------------------------------------------------------------------------------


def test_settings_resolve_the_voxel_size_and_read_the_mask_channel(tmp_path):
    _install(tmp_path)
    settings = emb.parse_embedding_settings(_params(tmp_path))
    assert settings is not None and settings.volumetric
    assert settings.voxel_size_um == (1.0, 0.25, 0.25)
    # The channel segmentation ran on is the mask's _C<n>_ token, read per job.
    assert settings.channel_order is None
    assert emb._job_channel_order(settings, Path("S0_C2_T0001_cp_masks.tif")) == (2,)
    with pytest.raises(ValueError, match="emb_channel_order"):
        emb._job_channel_order(settings, Path("S0_T0001_cp_masks.tif"))
    explicit = emb.parse_embedding_settings(_params(tmp_path, emb_channel_order="3"))
    assert explicit is not None and emb._job_channel_order(explicit, Path("S0_C2_T0001_cp_masks.tif")) == (3,)


def test_settings_derive_voxel_z_from_the_anisotropy_ratio_like_every_other_stage(tmp_path):
    _install(tmp_path)
    settings = emb.parse_embedding_settings(_params(tmp_path, voxel_z_um="", anisotropy_ratio="4"))
    assert settings is not None and settings.voxel_size_um == (1.0, 0.25, 0.25)


@pytest.mark.parametrize(
    ("extra", "match"),
    [
        ({"emb_level": "fov"}, "emb_level=object"),
        ({"voxel_z_um": ""}, "Pixel sampling is undefined"),
        ({"voxel_xy_um": "0"}, "Pixel sampling is undefined"),
        ({"voxel_z_um": "inf"}, "Pixel sampling is undefined"),
        ({"emb_channel_order": "0,1"}, "lists 2 channels"),
    ],
)
def test_settings_refuse_what_a_3d_model_cannot_run(tmp_path, extra, match):
    _install(tmp_path)
    with pytest.raises(ValueError, match=match):
        emb.parse_embedding_settings(_params(tmp_path, **extra))


def test_settings_refuse_mixing_2d_and_3d_models(tmp_path):
    _install(tmp_path)
    folder = tmp_path / "dcm"
    folder.mkdir()
    (folder / "w.pth").write_bytes(b"w")
    dcm = {"architecture": "a", "weights": "w.pth", "column_prefix": "d", "embedding_dim": 4, "channels": ["DNA"]}
    (folder / "config.yaml").write_text(yaml.safe_dump({**dcm, "crop_size": 16}), encoding="utf-8")
    with pytest.raises(ValueError, match="mix 2-D and 3-D"):
        emb.parse_embedding_settings(_params(tmp_path))


# --- Dispatch and the backend ----------------------------------------------------------------


def test_create_backend_dispatches_celldino3d_and_loads_through_the_api(tmp_path, fake_api):
    from bfs2.features.embedding_backends.celldino3d import CellDINO3DBackend

    config = emb.load_embedding_config(_install(tmp_path, seed=3))
    backend = emb.create_backend(config, "cuda:1", 16)
    assert isinstance(backend, CellDINO3DBackend)
    checkpoint, model_config, seed = fake_api["load"][0]
    assert checkpoint == str(tmp_path / NAME / "checkpoint.pt")
    assert model_config["canonical_size"] == list(CANONICAL) and seed == 3

    random = emb.load_embedding_config(_install(tmp_path, name="celldino3d_random", weights=None))
    emb.create_backend(random, "cpu", 16)
    assert fake_api["load"][1][0] is None


def test_backend_without_the_package_names_the_extra(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "celldino3d", None)
    config = emb.load_embedding_config(_install(tmp_path))
    with pytest.raises(ImportError, match=r"bfs2\[celldino3d\]"):
        emb.create_backend(config, "cpu", 8)


def test_backend_refuses_fov_crops_and_a_missing_mask(tmp_path, fake_api):
    backend = emb.create_backend(emb.load_embedding_config(_install(tmp_path)), "cpu", 8)
    volume = np.ones((1, 4, 8, 8), np.float32)
    with pytest.raises(ValueError, match="emb_level=object"):
        backend.fov_crops(volume)
    with pytest.raises(ValueError, match="emb_level=object"):
        backend.normalize(volume, None)
    with pytest.raises(ValueError, match="one 3-D channel"):
        backend.normalize(np.ones((2, 4, 8, 8)), np.ones((4, 8, 8), np.int32))
    with pytest.raises(ValueError, match="voxel size"):
        backend.object_crops(volume, np.ones((4, 8, 8), np.int32), [1], 0, None)


def test_backend_passes_the_protocol_to_prepare_and_embed(tmp_path, fake_api):
    config = emb.load_embedding_config(_install(tmp_path, channels=2, bbox_margin=0.5, zero_outside_mask=False))
    backend = emb.create_backend(config, "cuda:0", 32)
    image = np.zeros((1, 6, 12, 12), np.float32)
    mask = np.zeros((6, 12, 12), np.int32)
    mask[1:4, 2:6, 2:6] = 1
    image[0][mask == 1] = 100.0
    crops = backend.object_crops(backend.normalize(image, mask), mask, [1], 0, (1.0, 0.25, 0.25))
    assert crops.shape == (1, 2, *CANONICAL)  # a mask-channel model keeps its two inputs
    prepare = fake_api["prepare"][0]
    assert prepare["voxel_size_um"] == (1.0, 0.25, 0.25)
    assert (prepare["bbox_margin"], prepare["zero_outside_mask"], prepare["mask_channel"]) == (0.5, False, True)
    assert backend.embed(crops).shape == (1, DIM)
    assert fake_api["embed"][0] == ((1, 2, *CANONICAL), 32, "cuda:0", "bf16")


# --- Through the real features stage ---------------------------------------------------------


def _project(tmp_path: Path) -> tuple[Path, Path]:
    """Two 3-D scenes, channels C0 and C1, three nuclei each; segmentation ran on C1."""
    tifffile = pytest.importorskip("tifffile")
    raw, masks = tmp_path / "preprocessed" / "Raw", tmp_path / "segmented" / "Raw_3d_flows"
    rng = np.random.default_rng(0)
    for scene in ("S0", "S1"):
        mask = np.zeros((6, 32, 32), np.uint16)
        mask[1:4, 2:8, 2:8] = 1
        mask[2:5, 12:20, 12:22] = 2
        mask[0:6, 24:30, 3:9] = 3
        c1 = rng.integers(100, 200, mask.shape).astype(np.uint16)
        for label, level in ((1, 1000), (2, 2000), (3, 4000)):
            c1[mask == label] = level + rng.integers(0, 50, int((mask == label).sum()))
        (raw / scene).mkdir(parents=True)
        (masks / scene).mkdir(parents=True)
        tifffile.imwrite(raw / scene / f"{scene}_C0_T0001.tif", np.full(mask.shape, 7, np.uint16))
        tifffile.imwrite(raw / scene / f"{scene}_C1_T0001.tif", c1)
        tifffile.imwrite(masks / scene / f"{scene}_C1_T0001_cp_masks.tif", mask)
    return raw, masks


def _run(tmp_path: Path, raw: Path, masks: Path, extra: dict) -> pd.DataFrame:
    """The features stage the way `bfs batch` runs it: project params -> FeatureRequest -> api.run_features."""
    from bfs2.adapters.params_adapter import params_to_feature_request
    from bfs2.api import run_features

    params = {
        "feat_basic_metrics": "voxels,int_mean",
        "feat_position_metrics": "centroid",
        "feat_cp_enabled": "False",
        "feat_io_workers": "1",
        "feat_compute_workers": "1",
        **{k: str(v) for k, v in extra.items()},
    }
    request = params_to_feature_request(params, masks, raw, tmp_path, ["0", "1"], use_gpu_flag=False)
    result = run_features(request)
    assert result.success, result.error_message
    return pd.read_parquet(result.features_path)


def test_feature_stage_writes_one_celldino3d_vector_per_3d_object(tmp_path, fake_api):
    raw, masks = _project(tmp_path)
    _install(tmp_path / "models")
    table = _run(tmp_path, raw, masks, _params(tmp_path / "models"))

    cols = [f"emb_{NAME}_{i}" for i in range(DIM)]
    assert len(table) == 6 and set(cols) <= set(table.columns)
    assert not table[cols].isna().any().any()
    # Per object, not per FOV: three distinct vectors in each scene, ordered by brightness.
    assert table.groupby("scene_id")[cols[0]].nunique().tolist() == [3, 3]
    s0 = table[table["scene_id"] == "S0"].sort_values("object_id")
    assert s0[cols[0]].is_monotonic_increasing  # C1 levels 1000 < 2000 < 4000, so C1 was read
    assert not (tmp_path / "features" / "embeddings").exists()  # object level: no FOV sidecar

    assert len(fake_api["load"]) == 1  # one backbone for the CPU device, reused for both scenes
    assert {n[0] for n in fake_api["normalize"]} == {(6, 32, 32)}
    assert {n[2] for n in fake_api["normalize"]} == {(1.0, 99.0)}
    assert len(fake_api["prepare"]) == 2
    for call in fake_api["prepare"]:
        assert call["labels"] == [1, 2, 3]
        assert call["voxel_size_um"] == (1.0, 0.25, 0.25)
        assert call["canonical_size"] == CANONICAL and call["target_spacing_um"] == (0.5, 0.5, 0.5)
    assert [e[0] for e in fake_api["embed"]] == [(3, 1, *CANONICAL)] * 2


def test_object_crops_are_built_and_embedded_one_batch_at_a_time(tmp_path, fake_api):
    """A scene's crops never exist all at once: emb_batch_size labels per object_crops call."""
    tables = {}
    for batch in (2, 64):
        root = tmp_path / f"batch{batch}"
        raw, masks = _project(root)
        _install(root / "models")
        fake_api["prepare"].clear()
        tables[batch] = _run(root, raw, masks, _params(root / "models", emb_batch_size=batch))
        if batch == 2:
            # Two scenes on parallel workers, so their calls interleave.
            assert sorted(c["labels"] for c in fake_api["prepare"]) == [[1, 2], [1, 2], [3], [3]]
            assert sorted(e[0][0] for e in fake_api["embed"]) == [1, 1, 2, 2]
    cols = [f"emb_{NAME}_{i}" for i in range(DIM)]
    keys = ["scene_id", "timepoint", "object_id"]
    chunked, whole = (tables[b].sort_values(keys).reset_index(drop=True) for b in (2, 64))
    pd.testing.assert_frame_equal(chunked[keys + cols], whole[keys + cols])


def test_feature_stage_refuses_fov_level_before_measuring(tmp_path, fake_api):
    raw, masks = _project(tmp_path)
    _install(tmp_path / "models")
    with pytest.raises(AssertionError, match="emb_level=object"):  # a failed FeatureResult, with the reason
        _run(tmp_path, raw, masks, _params(tmp_path / "models", emb_level="fov"))
    assert fake_api["load"] == [] and not list((tmp_path / "features").glob("features*"))


# --- The real package (random-init backbone) -------------------------------------------------


@pytest.mark.gpu
def test_real_random_init_backbone_embeds_one_synthetic_object(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("celldino3d.inference.api")
    folder = _install(tmp_path, weights=None, embed_dim=384, canonical_size=[48, 64, 64])
    config = emb.load_embedding_config(folder)
    backend = emb.create_backend(config, "cuda:0" if torch.cuda.is_available() else "cpu", 4)
    mask = np.zeros((20, 80, 80), np.int32)
    mask[5:15, 20:50, 25:55] = 1
    image = np.where(mask > 0, 3000, 120).astype(np.uint16)[None]
    normalized = backend.normalize(image, mask)
    crops = backend.object_crops(normalized, mask, [1], 0, (1.0, 0.1625, 0.1625))
    vectors = backend.embed(crops)
    assert vectors.shape == (1, 384) and np.isfinite(vectors).all()
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-3)
