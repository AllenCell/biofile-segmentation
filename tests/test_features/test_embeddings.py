"""The embedding feature family (bfs2.features.embeddings) with a fake deepcellmorpho in sys.modules."""

from __future__ import annotations

import hashlib
import sys
import types
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import yaml

from bfs2.adapters.params_adapter import params_to_feature_request
from bfs2.config._default_params import DEFAULT_PARAMS
from bfs2.config.parameter_schema import BFS2Configuration
from bfs2.features import embeddings as emb
from bfs2.types.requests import FeatureRequest

pytestmark = pytest.mark.unit

EMB_DEFAULTS = {
    "emb_enabled": False,
    "emb_model_dir": "models/embeddings",
    "emb_models": "",
    "emb_level": "fov",
    "emb_batch_size": 64,
    "emb_crop_size": 0,
    "emb_channel_order": "",
}
_NON_DEFAULT = {
    "emb_enabled": "TRUE",
    "emb_model_dir": "D:/models/emb",
    "emb_models": "dinov2_vitb16_jump",
    "emb_level": "object",
    "emb_batch_size": "16.0",
    "emb_crop_size": "96",
    "emb_channel_order": "0,1,2,3,4",
}
_NON_DEFAULT_PARSED = {
    "emb_enabled": True,
    "emb_model_dir": "D:/models/emb",
    "emb_models": "dinov2_vitb16_jump",
    "emb_level": "object",
    "emb_batch_size": 16,
    "emb_crop_size": 96,
    "emb_channel_order": "0,1,2,3,4",
}
DIM = 4


def _adapt(params, root: Path):
    return params_to_feature_request(params, root / "masks", root / "raw", root, ["0"])


# --- Params at every layer -------------------------------------------------------------------


def test_emb_params_default_off_and_agree_at_every_layer(tmp_path):
    registry = {r["Parameter"]: r for r in DEFAULT_PARAMS}
    config = BFS2Configuration().features
    fields = FeatureRequest.__dataclass_fields__
    adapted = _adapt({}, tmp_path)
    for key, default in EMB_DEFAULTS.items():
        assert registry[key]["Stage"] == "features", key
        assert registry[key]["Value"] == str(default), key
        assert getattr(config, key) == default, key
        assert fields[key].default == default, key
        assert getattr(adapted, key) == default, key


def test_fixture_sets_every_emb_param_to_a_non_default_value():
    assert set(_NON_DEFAULT) == set(EMB_DEFAULTS) == set(_NON_DEFAULT_PARSED)
    assert all(_NON_DEFAULT_PARSED[k] != EMB_DEFAULTS[k] for k in EMB_DEFAULTS)


def test_adapter_and_api_forward_every_emb_param(tmp_path):
    from bfs2.api import run_features

    request = _adapt(_NON_DEFAULT, tmp_path)
    for key, value in _NON_DEFAULT_PARSED.items():
        assert getattr(request, key) == value, key

    (tmp_path / "masks").mkdir()
    (tmp_path / "raw").mkdir()
    request.use_gpu = False
    with patch("bfs2.features.batch_processor.run_feature_extraction_pipeline") as mock_feat:
        mock_feat.return_value = {"num_objects": 0, "num_features": 0, "feature_names": []}
        run_features(request)
    passed = mock_feat.call_args.kwargs["params"]
    for key, value in _NON_DEFAULT_PARSED.items():
        assert passed[key] == value, key


def test_feature_request_rejects_an_unknown_level(tmp_path):
    with pytest.raises(ValueError, match="emb_level"):
        FeatureRequest(masks_dir=tmp_path, raw_dir=tmp_path, output_dir=tmp_path, emb_level="tile")  # type: ignore[arg-type]


def test_disabled_family_parses_to_none_and_never_reads_models():
    assert emb.parse_embedding_settings({}) is None
    assert emb.parse_embedding_settings({"emb_enabled": "FALSE", "emb_model_dir": "/no/such/dir"}) is None


# --- Fake model ------------------------------------------------------------------------------


@pytest.fixture
def fake_dcm(monkeypatch):
    """A fake deepcellmorpho: per-crop channel means repeated to DIM features."""
    calls = {"loaded": [], "embedded": 0}

    def normalize_fov(image, lo, hi, mode):
        image = image.astype(np.float32)
        return image / max(float(image.max()), 1.0)

    def tile_fov(image, crop_size, max_crops):
        origins = emb.fov_crop_origins(image.shape[1], image.shape[2], crop_size, max_crops)
        crops = np.stack([image[:, t : t + crop_size, left : left + crop_size] for t, left in origins])
        return crops, origins

    def embed_crops(model, crops, device, batch_size, precision):
        calls["embedded"] += len(crops)
        means = crops.reshape(len(crops), crops.shape[1], -1).mean(axis=2)
        return np.tile(means, (1, DIM // crops.shape[1] + 1))[:, :DIM].astype(np.float32)

    def load_dinov2_model(path, device=None):
        calls["loaded"].append((path, device))
        return object()

    pkg = types.ModuleType("deepcellmorpho")
    inference = types.ModuleType("deepcellmorpho.inference")
    inference.normalize_fov = normalize_fov
    inference.tile_fov = tile_fov
    inference.embed_crops = embed_crops
    models = types.ModuleType("deepcellmorpho.models")
    load_model = types.ModuleType("deepcellmorpho.models.load_model")
    load_model.load_dinov2_model = load_dinov2_model
    models.load_model = load_model
    for name, module in {
        "deepcellmorpho": pkg,
        "deepcellmorpho.inference": inference,
        "deepcellmorpho.models": models,
        "deepcellmorpho.models.load_model": load_model,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    return calls


def _install_model(model_dir: Path, name="fake_dinov2", prefix="fake", channels=("DNA", "ER"), crop=16) -> Path:
    folder = model_dir / name
    folder.mkdir(parents=True)
    (folder / "w.pth").write_bytes(b"weights")
    config = {
        "backend": "deepcellmorpho",
        "architecture": "dinov2_vitb16",
        "weights": "w.pth",
        "column_prefix": prefix,
        "embedding_dim": DIM,
        "channels": list(channels),
        "crop_size": crop,
        "max_crops_per_fov": 4,
    }
    (folder / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    return folder


def _plate(tmp_path: Path):
    """Two 32x32 two-channel sites with two nuclei each, laid out as BFS plate scenes."""
    tifffile = pytest.importorskip("tifffile")
    from bfs2.io.cellpainting_plates import scan_site_folder, write_plate_scenes

    images = tmp_path / "images"
    images.mkdir()
    rng = np.random.default_rng(0)
    for well in ("A01", "A02"):
        for ch in (1, 2):
            image = rng.integers(100, 4000, (32, 32)).astype(np.uint16)
            tifffile.imwrite(images / f"P1_{well}_T0001F001L01A01Z01C{ch:02d}.tif", image)
    sites = scan_site_folder(images, channel_names=["DNA", "ER"], source="s6", batch="b1")
    raw = tmp_path / "preprocessed" / "Raw"
    sites_csv = write_plate_scenes(sites, raw)
    masks = tmp_path / "segmented" / "Raw_masks"
    for scene in sites.scene_ids():
        mask = np.zeros((1, 32, 32), np.uint16)
        mask[0, 2:9, 2:9] = 1
        mask[0, 15:25, 12:22] = 2
        (masks / scene).mkdir(parents=True)
        tifffile.imwrite(masks / scene / f"{scene}_C0_T0001_cp_masks.tif", mask)
    return raw, masks, sites_csv


def _run(tmp_path, raw, masks, extra):
    from bfs2.features.batch_processor import run_feature_extraction_pipeline

    params = {
        "basic_metrics": "voxels,int_mean",
        "position_metrics": "centroid",
        "output_format": "parquet",
        "feat_io_workers": 1,
        "feat_compute_workers": 1,
        **extra,
    }
    result = run_feature_extraction_pipeline(
        masks, raw, tmp_path / "features", channels=["0", "1"], use_gpu=False, params=params
    )
    out = Path(result["output_path"])
    return pd.read_parquet(out) if out.suffix == ".parquet" else pd.read_csv(out, dtype={"scene_id": str})


# --- Through the real features stage ---------------------------------------------------------


def test_fov_level_replicates_one_vector_per_fov_and_writes_sidecars(tmp_path, fake_dcm):
    raw, masks, sites_csv = _plate(tmp_path)
    _install_model(tmp_path / "models")
    table = _run(
        tmp_path,
        raw,
        masks,
        {
            "emb_enabled": "TRUE",
            "emb_model_dir": str(tmp_path / "models"),
            "feat_plate_metadata_csv": str(sites_csv),
        },
    )
    cols = [f"emb_fake_{i}" for i in range(DIM)]
    assert len(table) == 4 and set(cols) <= set(table.columns)
    assert not table[cols].isna().any().any()
    per_scene = table.groupby("scene_id")[cols].nunique()
    assert (per_scene == 1).all().all()  # every object of a FOV carries the FOV vector
    assert fake_dcm["embedded"] == 2 * 4  # 32 px FOV -> 2 x 2 crops of 16 px

    fov = pd.read_parquet(tmp_path / "features" / "embeddings" / "features_fake_dinov2_fov_embeddings.parquet")
    crop = pd.read_parquet(tmp_path / "features" / "embeddings" / "features_fake_dinov2_crop_embeddings.parquet")
    assert list(fov.columns[:2]) == ["scene_id", "timepoint"]
    assert {"Metadata_Plate", "Metadata_Well", "Metadata_Site", "emb_n_crops"} <= set(fov.columns)
    assert sorted(fov["Metadata_Well"]) == ["A01", "A02"]
    assert fov["emb_n_crops"].tolist() == [4, 4]
    assert len(crop) == 8 and crop["crop_top"].tolist()[:4] == [0, 0, 16, 16]
    # The FOV vector is the median of its crops, and matches the main table.
    for scene, group in crop.groupby("scene_id"):
        expected = np.median(group[cols].to_numpy(), axis=0)
        np.testing.assert_allclose(fov.loc[fov["scene_id"] == scene, cols].to_numpy()[0], expected, rtol=1e-6)
        np.testing.assert_allclose(table.loc[table["scene_id"] == scene, cols].to_numpy()[0], expected, rtol=1e-6)


def test_object_level_gives_each_object_its_own_masked_vector(tmp_path, fake_dcm):
    raw, masks, _sites = _plate(tmp_path)
    _install_model(tmp_path / "models")
    table = _run(
        tmp_path,
        raw,
        masks,
        {"emb_enabled": "TRUE", "emb_model_dir": str(tmp_path / "models"), "emb_level": "object", "emb_crop_size": 16},
    )
    cols = [f"emb_fake_{i}" for i in range(DIM)]
    assert not table[cols].isna().any().any()
    assert table.groupby("scene_id")[cols[0]].nunique().tolist() == [2, 2]
    assert fake_dcm["embedded"] == 4
    assert not (tmp_path / "features" / "embeddings").exists()


def test_disabled_family_adds_no_columns_and_loads_no_model(tmp_path, fake_dcm):
    raw, masks, _sites = _plate(tmp_path)
    table = _run(tmp_path, raw, masks, {"emb_model_dir": "/no/such/dir"})
    assert not [c for c in table.columns if c.startswith("emb_")]
    assert fake_dcm["loaded"] == []


def test_a_failing_model_aborts_the_run(tmp_path, fake_dcm, monkeypatch):
    raw, masks, _sites = _plate(tmp_path)
    _install_model(tmp_path / "models")

    def broken(*args, **kwargs):
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(sys.modules["deepcellmorpho.inference"], "embed_crops", broken)
    with pytest.raises(RuntimeError, match="2 embedding task"):
        _run(tmp_path, raw, masks, {"emb_enabled": "TRUE", "emb_model_dir": str(tmp_path / "models")})


# --- Settings and discovery ------------------------------------------------------------------


def test_settings_resolve_every_model_when_none_is_named(tmp_path):
    _install_model(tmp_path, "a", prefix="a")
    _install_model(tmp_path, "b", prefix="b")
    settings = emb.parse_embedding_settings({"emb_enabled": True, "emb_model_dir": str(tmp_path)})
    assert settings is not None
    assert [m.name for m in settings.models] == ["a", "b"]
    assert settings.models[0].columns()[:2] == ["emb_a_0", "emb_a_1"]


@pytest.mark.parametrize(
    ("extra", "match"),
    [
        ({"emb_models": "missing"}, "names no model"),
        ({"emb_channel_order": "0,1,2"}, "lists 3 channels"),
        ({"emb_channel_order": "DNA,ER"}, "channel indices"),
        ({"emb_level": "tile"}, "emb_level"),
    ],
)
def test_settings_reject_what_cannot_run(tmp_path, extra, match):
    _install_model(tmp_path, "a")
    with pytest.raises(ValueError, match=match):
        emb.parse_embedding_settings({"emb_enabled": True, "emb_model_dir": str(tmp_path), **extra})


def test_settings_refuse_two_models_writing_the_same_columns(tmp_path):
    _install_model(tmp_path, "a", prefix="same")
    _install_model(tmp_path, "b", prefix="same")
    with pytest.raises(ValueError, match="column_prefix"):
        emb.parse_embedding_settings({"emb_enabled": True, "emb_model_dir": str(tmp_path)})


def test_config_without_its_weights_names_the_fetch_command(tmp_path):
    (_install_model(tmp_path, "a") / "w.pth").unlink()
    with pytest.raises(FileNotFoundError, match="bfs models fetch-embedding a"):
        emb.parse_embedding_settings({"emb_enabled": True, "emb_model_dir": str(tmp_path)})


def test_missing_model_dir_lists_where_it_looked(tmp_path):
    with pytest.raises(FileNotFoundError, match="emb_model_dir"):
        emb.resolve_embedding_model_dir("no/such/models", [tmp_path])


def test_discover_skips_folders_without_a_config(tmp_path):
    _install_model(tmp_path, "a")
    (tmp_path / "notes").mkdir()
    assert list(emb.discover_embedding_models(tmp_path)) == ["a"]
    assert emb.discover_embedding_models(tmp_path / "absent") == {}


def test_object_crops_centre_each_object_and_zero_everything_else():
    pytest.importorskip("scipy")
    image = np.ones((2, 20, 20), np.float32)
    mask = np.zeros((20, 20), np.int32)
    mask[0:3, 0:3] = 1  # at the corner: the crop is zero-padded
    mask[10:14, 10:14] = 2
    crops = emb.object_crops(image, mask, [1, 2], 8)
    assert crops.shape == (2, 2, 8, 8)
    assert crops[0].sum() == 2 * 9 and crops[1].sum() == 2 * 16
    assert crops[1, 0, 4, 4] == 1.0  # the centre pixel is the object's
    with pytest.raises(ValueError, match="Object 7"):
        emb.object_crops(image, mask, [7], 8)


def test_load_fov_channels_refuses_a_z_stack(tmp_path):
    tifffile = pytest.importorskip("tifffile")
    tifffile.imwrite(tmp_path / "s_C0_T0001.tif", np.zeros((3, 8, 8), np.uint16))
    with pytest.raises(ValueError, match="2-D for now"):
        emb.load_fov_channels(tmp_path, 1, [0])
    with pytest.raises(FileNotFoundError, match="channel 1"):
        emb.load_fov_channels(tmp_path, 1, [1])


def test_unknown_backend_and_architecture_are_named(tmp_path, fake_dcm):
    config = emb.load_embedding_config(_install_model(tmp_path))
    with pytest.raises(ValueError, match="unknown backend"):
        emb.create_backend(emb.EmbeddingModelConfig(**{**config.__dict__, "backend": "x"}), "cpu", 8)
    with pytest.raises(ValueError, match="architecture"):
        emb.create_backend(emb.EmbeddingModelConfig(**{**config.__dict__, "architecture": "dino_vitb16"}), "cpu", 8)


# --- bfs models fetch-embedding --------------------------------------------------------------


@pytest.fixture
def tiny_catalog(tmp_path, monkeypatch):
    weights = tmp_path / "src" / "models" / "weights" / "tiny.pth"
    weights.parent.mkdir(parents=True)
    weights.write_bytes(b"tiny weights")
    entry = emb.CatalogEntry(
        weights="tiny.pth",
        url="https://example.invalid/tiny.pth",
        sha256=hashlib.sha256(b"tiny weights").hexdigest(),
        size=12,
        config={**emb.EMBEDDING_CATALOG["dinov2_vitb16_jump"].config, "name": "tiny", "weights": "tiny.pth"},
    )
    monkeypatch.setitem(emb.EMBEDDING_CATALOG, "tiny", entry)
    return tmp_path / "src"


def test_fetch_copies_from_a_checkout_and_writes_a_discoverable_model(tmp_path, tiny_catalog):
    dest = emb.fetch_embedding_model("tiny", tmp_path / "models", source=str(tiny_catalog))
    assert (dest / "tiny.pth").read_bytes() == b"tiny weights"
    assert "CC BY-NC-SA 4.0" in (dest / "LICENSE_WEIGHTS.txt").read_text(encoding="utf-8")
    config = emb.load_embedding_config(dest)
    assert (config.column_prefix, config.embedding_dim, config.crop_size) == ("dinov2", 768, 480)
    assert list(emb.discover_embedding_models(tmp_path / "models")) == ["tiny"]


def test_fetch_refuses_weights_with_the_wrong_checksum(tmp_path, tiny_catalog):
    bad = tmp_path / "bad.pth"
    bad.write_bytes(b"version https://git-lfs.github.com/spec/v1")
    with pytest.raises(ValueError, match="Git LFS pointer"):
        emb.fetch_embedding_model("tiny", tmp_path / "models", source=str(bad))
    assert not list((tmp_path / "models" / "tiny").glob("*.pth*"))


def test_fetch_embedding_is_reachable_through_the_console(tmp_path, tiny_catalog, capsys):
    """`bfs models fetch-embedding` routes through BFS2Console, as Fire sees it."""
    fire = pytest.importorskip("fire")
    from bfs2.cli_entry import BFS2Console

    models = tmp_path / "models"
    argv = ["models", "fetch-embedding", "tiny", "--source", str(tiny_catalog), "--model-dir", str(models)]
    assert fire.Fire(BFS2Console(), command=argv) == 1  # the licence must be accepted first
    assert not models.exists()
    assert "CC BY-NC-SA 4.0" in capsys.readouterr().out
    assert fire.Fire(BFS2Console(), command=[*argv, "--accept-license"]) == 0
    assert (models / "tiny" / "tiny.pth").is_file()


def test_settings_refuse_models_with_different_channel_counts(tmp_path):
    """One image is loaded per field of view, so every model must take the same channels."""
    _install_model(tmp_path, "two", prefix="two", channels=("DNA", "ER"))
    _install_model(tmp_path, "three", prefix="three", channels=("DNA", "ER", "Mito"))
    with pytest.raises(ValueError, match="different channel counts"):
        emb.parse_embedding_settings({"emb_enabled": True, "emb_model_dir": str(tmp_path)})
    # An explicit order is checked per model instead and names the one that does not fit.
    with pytest.raises(ValueError, match="model 'two'"):
        emb.parse_embedding_settings(
            {"emb_enabled": True, "emb_model_dir": str(tmp_path), "emb_channel_order": "0,1,2"}
        )


def test_fetch_downloads_with_a_socket_timeout(tmp_path, tiny_catalog, monkeypatch):
    """A stalled connection must fail instead of hanging ``bfs models fetch-embedding`` forever."""
    import io

    calls: list[dict] = []

    def fake_urlopen(url, **kwargs):
        calls.append({"url": url, **kwargs})
        return io.BytesIO(b"tiny weights")

    monkeypatch.setattr(emb.urllib.request, "urlopen", fake_urlopen)
    dest = emb.fetch_embedding_model("tiny", tmp_path / "models", source="https://example.invalid/tiny.pth")
    assert calls == [{"url": "https://example.invalid/tiny.pth", "timeout": 60}]
    assert (dest / "tiny.pth").read_bytes() == b"tiny weights"
