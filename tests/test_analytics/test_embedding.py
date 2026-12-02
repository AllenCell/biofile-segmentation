"""Tests for the Data Viewer embedding compute core (bfs2.analytics.embedding)."""

from __future__ import annotations

import sys
import types
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
import pytest

from bfs2.analytics import embedding as emb
from bfs2.analytics.embedding import EmbeddingConfig

CHAIN = "BROffsetCorrected_AttenuationCorrected_Denoised_Crop"


@pytest.fixture(autouse=True)
def _cold_numba(monkeypatch):
    """Every test starts with no method marked compiled in this process."""
    monkeypatch.setattr(emb, "_WARM", set())


def _fake_umap(calls: list):
    module = types.ModuleType("umap")

    class UMAP:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            calls.append(("init", kwargs))

        def fit_transform(self, X):
            calls.append(("fit", X.shape))
            return np.asarray(X)[:, :2] * 2.0

    module.UMAP = UMAP  # type: ignore[attr-defined]
    return module


def _fake_pacmap(calls: list):
    module = types.ModuleType("pacmap")

    class PaCMAP:
        def __init__(self, **kwargs):
            calls.append(("init", kwargs))

        def fit_transform(self, X, init=None):
            calls.append(("fit", X.shape, init))
            return np.asarray(X)[:, :2]

    module.PaCMAP = PaCMAP  # type: ignore[attr-defined]
    return module


def _frame(n: int = 400, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    size = rng.normal(size=n)
    return pd.DataFrame(
        {
            "scene_key": np.repeat([f"S{i}" for i in range(4)], n // 4),
            "timepoint": 0,
            "object_id": np.arange(n),
            f"gpu_volume_um3_C0_nuclei_{CHAIN}": 100 + 10 * size,
            "cp_MajorAxisLength_C0_nuclei": 5 + size + rng.normal(scale=0.5, size=n),
            f"gpu_int_mean_C1_nuclei_{CHAIN}": rng.normal(1000, 50, size=n),
            "cp_Extent_C0_cell": rng.uniform(0.3, 0.9, size=n),
            "cp_Contrast_3_00_64_C1_cell": rng.gamma(2.0, size=n),
            f"gpu_centroid_x_um_C0_nuclei_{CHAIN}": rng.uniform(0, 500, size=n),
            "predicted_class": "interphase",
            "confidence": rng.uniform(size=n),
        }
    )


# ---------------------------------------------------------------------------
# Taxonomy
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize(
    ("column", "category"),
    [
        (f"gpu_int_mean_C0_nuclei_{CHAIN}", "Intensity"),
        ("cp_Intensity_MeanIntensity_C1_cell", "Intensity"),
        ("cp_Correlation_3_00_64_C1_nuclei", "Texture"),
        ("cp_InfoMeas1_3_01_64_C0_nuclei", "Texture"),
        ("cp_Correlation_Pearson_C0xC1_cell", "Colocalization"),
        ("cp_Zernike_4_2_XY_C0_cell", "Zernike"),
        (f"gpu_volume_um3_C0_nuclei_{CHAIN}", "Size"),
        ("gpu_area_um2_C0_nuclei", "Size"),
        ("cp_Volume_um3_C0_nuclei", "Size"),
        ("cp_MaxFeretDiameter_XY_C0_cell", "Size"),
        ("cp_BoundingBoxVolume_voxel_C0_cell", "Size"),
        ("cp_Sphericity_unitless_C0_nuclei", "Shape"),
        ("cp_EulerNumber_C0_cell", "Shape"),
        ("cp_PercentTouching_C0_cell", "Neighbors"),
        ("cp_SecondClosestDistance_C0_nuclei", "Neighbors"),
        ("cp_Granularity_3_C0_cell", "Granularity"),
        ("cp_RadialDistribution_FracAtD_1of4_C0_nuclei", "Radial"),
        ("nuclei_C0_C1_log2ratio", "Intensity"),
        ("emb_celldino3d_12", "Embedding"),
        ("trk_displacement", "Motility"),
        ("cp_Center_X_um_C0_cell", "Position"),
        (f"gpu_bbox_zmin_um_C0_nuclei_{CHAIN}", "Position"),
        ("cp_Location_CenterMassIntensity_X_C0_nuclei", "Position"),
        ("something_else", "Other"),
        ("gpu_weird_C0_nuclei", "Other"),
    ],
)
def test_feature_category_real_column_grammar_maps_to_category(column, category):
    assert emb.feature_category(column) == category


@pytest.mark.unit
def test_feature_channel_and_compartment_read_the_first_channel_token():
    assert emb.feature_channel(f"gpu_int_mean_C1_nuclei_{CHAIN}") == "C1"
    assert emb.feature_compartment(f"gpu_int_mean_C1_nuclei_{CHAIN}") == "nuclei"
    assert emb.feature_channel("cp_Correlation_Pearson_C0xC1_cell") == "C0"
    assert emb.feature_compartment("nuclei_C0_C1_ratio") == "nuclei"
    assert emb.feature_channel("emb_model_3") is None
    assert emb.feature_compartment("trk_speed") is None


@pytest.mark.unit
def test_select_embedding_columns_reports_every_reason():
    cols = [
        "object_id",
        "confidence",
        "Metadata_Well",
        "class__run2",
        "trk_parent_object_number",
        "trk_speed",
        "cp_Center_X_um_C0_cell",
        f"gpu_int_mean_C0_nuclei_{CHAIN}",
        f"gpu_int_mean_C1_cell_{CHAIN}",
        "cp_Zernike_0_0_XY_C1_nuclei",
        "emb_dino_0",
    ]
    cfg = EmbeddingConfig(feature_families=("gpu", "cp"), categories=("intensity", "Zernike"), channels=("C0", "C1"))
    kept, dropped = emb.select_embedding_columns(cols, cfg)
    assert kept == [f"gpu_int_mean_C0_nuclei_{CHAIN}", f"gpu_int_mean_C1_cell_{CHAIN}", "cp_Zernike_0_0_XY_C1_nuclei"]
    assert dropped["identifier"] == [
        "object_id",
        "confidence",
        "Metadata_Well",
        "class__run2",
        "trk_parent_object_number",
    ]
    assert dropped["tracking"] == ["trk_speed"]
    assert dropped["position"] == ["cp_Center_X_um_C0_cell"]
    assert dropped["family"] == ["emb_dino_0"]

    kept, dropped = emb.select_embedding_columns(cols, replace(cfg, compartments=("nuclei",), channels=("C0",)))
    assert kept == [f"gpu_int_mean_C0_nuclei_{CHAIN}"]
    assert dropped["channel"] == [f"gpu_int_mean_C1_cell_{CHAIN}", "cp_Zernike_0_0_XY_C1_nuclei"]

    kept, dropped = emb.select_embedding_columns(cols, EmbeddingConfig(unit="track", exclude_position=False))
    assert "trk_speed" in kept and "cp_Center_X_um_C0_cell" in kept and "trk_parent_object_number" not in kept


@pytest.mark.unit
def test_select_embedding_columns_compartment_and_category_filters():
    cols = ["cp_Extent_C0_cell", "cp_Extent_C0_nuclei", "gpu_int_mean_C0_cell"]
    kept, dropped = emb.select_embedding_columns(cols, EmbeddingConfig(compartments=("cell",), categories=("Shape",)))
    assert kept == ["cp_Extent_C0_cell"]
    assert dropped == {"compartment": ["cp_Extent_C0_nuclei"], "category": ["gpu_int_mean_C0_cell"]}


@pytest.mark.unit
def test_select_embedding_columns_unknown_family_raises():
    with pytest.raises(ValueError, match="matches no feature column"):
        emb.select_embedding_columns(["gpu_int_mean_C0_cell"], EmbeddingConfig(feature_families=("emb",)))


@pytest.mark.unit
def test_numeric_feature_columns_skips_text_and_bool():
    frame = pd.DataFrame({"a": [1.0], "b": ["x"], "c": [True], "d": pd.array([1], dtype="Int64")})
    assert emb.numeric_feature_columns(frame) == ["a", "d"]


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"method": "umapp"}, "method="),
        ({"nan_policy": "drop"}, "nan_policy="),
        ({"scaling": "minmax"}, "scaling="),
        ({"unit": "well"}, "unit="),
        ({"max_nan_frac": 1.5}, "max_nan_frac"),
        ({"corr_threshold": 0.0}, "corr_threshold"),
        ({"clip": 0}, "clip"),
        ({"n_neighbors": 1}, "n_neighbors"),
        ({"method": "tsne", "max_objects": 60_000}, "max_objects"),
        # PCA has no upper limit (None): the message must not format it as a number.
        ({"method": "pca", "max_objects": 0}, "max_objects=0 must be at least 1"),
        ({"method": "umap", "max_objects": 0}, "max_objects=0 must be at least 1"),
        ({"filtered_only": True}, "filter_spec"),
    ],
)
def test_embedding_config_rejects_invalid_values(kwargs, match):
    with pytest.raises(ValueError, match=match):
        EmbeddingConfig(**kwargs)


@pytest.mark.unit
def test_embedding_config_normalizes_strings_and_blanks():
    cfg = EmbeddingConfig(categories="Size", scene="", batch_column="", stratify_by=["scene_key"])
    assert cfg.categories == ("Size",) and cfg.scene is None and cfg.batch_column is None
    assert cfg.stratify_by == ("scene_key",)


@pytest.mark.unit
def test_as_config_copies_request_like_objects_and_mappings():
    @dataclass
    class FakeRequest:
        method: str = "tsne"
        perplexity: float = 12.0
        output_dir: str = "elsewhere"

    cfg = emb.as_config(FakeRequest())
    assert cfg.method == "tsne" and cfg.perplexity == 12.0 and cfg.n_neighbors == 15
    assert emb.as_config({"method": "umap", "seed": 3}).seed == 3
    same = EmbeddingConfig()
    assert emb.as_config(same) is same


@pytest.mark.unit
def test_object_cap_uses_method_default_unless_set():
    assert emb.object_cap(EmbeddingConfig(method="umap")) == 100_000
    assert emb.object_cap(EmbeddingConfig(method="tsne", max_objects=500)) == 500


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_stratified_quota_keeps_small_strata_and_hits_the_cap():
    quota = emb.stratified_quota({"a": 1000, "b": 1000, "c": 20}, cap=300)
    assert quota["c"] == 20
    assert sum(quota.values()) == 300
    assert quota["a"] == quota["b"] == 140


@pytest.mark.unit
def test_stratified_quota_under_cap_and_floors_over_cap():
    assert emb.stratified_quota({"a": 5, "b": 7}, cap=100) == {"a": 5, "b": 7}
    quota = emb.stratified_quota(dict.fromkeys("abcde", 500), cap=600, floor=200)
    assert sum(quota.values()) == 600 and set(quota.values()) == {120}
    assert emb.stratified_quota({"a": 0}, cap=0) == {"a": 0}
    assert emb.stratified_quota({"a": 1000, "b": 1000, "c": 1000}, cap=301) == {"a": 101, "b": 100, "c": 100}
    assert emb._largest_remainder({"a": 0}, 5) == {"a": 0}


@pytest.mark.unit
def test_sample_ranks_depend_on_keys_not_row_order_and_seed_changes_them():
    frame = _frame(100)
    ranks = emb.sample_ranks(frame, seed=1)
    shuffled = frame.sample(frac=1.0, random_state=0)
    ranks_shuffled = emb.sample_ranks(shuffled, seed=1)
    by_object = dict(zip(frame["object_id"], ranks, strict=True))
    assert all(by_object[o] == r for o, r in zip(shuffled["object_id"], ranks_shuffled, strict=True))
    assert sorted(ranks) == list(range(100))
    assert not np.array_equal(ranks, emb.sample_ranks(frame, seed=2))
    no_keys = emb.sample_ranks(pd.DataFrame({"v": range(10)}), seed=0)
    assert sorted(no_keys) == list(range(10))


@pytest.mark.unit
def test_stratified_sample_is_capped_reproducible_and_nested():
    frame = pd.DataFrame(
        {"scene_key": ["A"] * 1000 + ["B"] * 1000 + ["C"] * 20, "object_id": np.arange(2020), "timepoint": 0}
    )
    ranks = emb.sample_ranks(frame, seed=0)
    picked = emb.stratified_sample(frame, 300, ("scene_key",), ranks)
    assert len(picked) == 300 and np.all(np.diff(picked) > 0)
    assert (frame.iloc[picked]["scene_key"] == "C").sum() == 20
    assert np.array_equal(picked, emb.stratified_sample(frame, 300, ("scene_key",), ranks))
    small = emb.stratified_sample(frame, 100, (), ranks)
    large = emb.stratified_sample(frame, 200, ("missing_column",), ranks)
    assert set(small) <= set(large)
    assert np.array_equal(emb.stratified_sample(frame, 5000, ("scene_key",), ranks), np.arange(2020))


@pytest.mark.unit
def test_stratified_sample_breaks_quota_ties_the_same_way_whatever_the_row_order():
    """Follow-up 20: three equal strata share a cap of 4, so one keeps two rows; that went to the
    stratum whose rows came first, so the same rows in another order gave another sample."""
    frame = pd.DataFrame(
        {
            "scene_key": ["A"] * 10 + ["B"] * 10 + ["C"] * 10 + [None] * 10,
            "object_id": np.arange(40),
            "timepoint": 0,
        }
    )

    def picked(rows: pd.DataFrame) -> list[int]:
        positions = emb.stratified_sample(rows, 5, ("scene_key",), emb.sample_ranks(rows, seed=0), floor=10)
        return sorted(rows.iloc[positions]["object_id"].tolist())

    expected = picked(frame)
    for order in ([3, 2, 1, 0], [2, 0, 3, 1], [1, 3, 0, 2]):
        reordered = pd.concat([frame.iloc[i * 10 : (i + 1) * 10] for i in order], ignore_index=True)
        assert picked(reordered) == expected, order
    # Strata in sorted order, missing last (as the store's SQL sample orders them): A keeps the extra row.
    kept = frame.set_index("object_id").loc[expected, "scene_key"].fillna("<missing>")
    assert kept.value_counts().to_dict() == {"A": 2, "B": 1, "C": 1, "<missing>": 1}


# ---------------------------------------------------------------------------
# Matrix preparation
# ---------------------------------------------------------------------------


def _blocks(n: int = 500, nan_frac: float = 0.16, seed: int = 0) -> tuple[pd.DataFrame, list[str]]:
    """A cell block always measured and a nuclei block missing together for ``nan_frac`` of rows."""
    rng = np.random.default_rng(seed)
    data = {f"cp_Extent_C{i}_cell": rng.normal(size=n) for i in range(3)}
    nuclei = {f"gpu_int_mean_C{i}_nuclei": rng.normal(size=n) for i in range(3)}
    missing = np.zeros(n, dtype=bool)
    missing[: int(round(nan_frac * n))] = True
    for values in nuclei.values():
        values[missing] = np.nan
    frame = pd.DataFrame({**data, **nuclei})
    return frame, list(frame.columns)


@pytest.mark.unit
def test_prepare_matrix_auto_keeps_structured_missing_block_and_drops_rows():
    frame, cols = _blocks(nan_frac=0.16)
    prepared = emb.prepare_matrix(frame, cols, EmbeddingConfig(corr_threshold=1.0))
    rep = prepared.report
    assert prepared.features == cols
    assert rep.nan_action == "dropped_rows" and rep.rows_dropped == 80 and rep.rows_kept == 420
    assert rep.rows_missing_by_block == {"nuclei": 80}
    assert prepared.X.shape == (420, 6) and prepared.X.dtype == np.float32
    assert np.array_equal(prepared.rows, np.arange(80, 500))


@pytest.mark.unit
def test_prepare_matrix_auto_imputes_when_dropping_would_lose_too_many_rows():
    frame, cols = _blocks(nan_frac=0.18)
    frame.loc[200:290, "cp_Extent_C0_cell"] = np.nan  # 91 more (18%, kept): 181/500 incomplete > 25%
    prepared = emb.prepare_matrix(frame, cols, EmbeddingConfig(corr_threshold=1.0))
    assert prepared.report.nan_action == "imputed"
    assert prepared.report.rows_imputed == 181 and prepared.report.rows_kept == 500
    assert not np.isnan(prepared.X).any()


@pytest.mark.unit
def test_prepare_matrix_policies_drop_columns_drop_rows_impute():
    frame, cols = _blocks(nan_frac=0.4)
    base = EmbeddingConfig(corr_threshold=1.0)
    auto = emb.prepare_matrix(frame, cols, base)
    assert auto.report.dropped["missing_values"] == cols[3:]  # 40% > max_nan_frac 20%
    drop_cols = emb.prepare_matrix(frame, cols, replace(base, nan_policy="drop_columns"))
    assert drop_cols.features == cols[:3] and drop_cols.report.rows_kept == 500
    drop_rows = emb.prepare_matrix(frame, cols, replace(base, nan_policy="drop_rows", max_nan_frac=0.5))
    assert drop_rows.report.rows_kept == 300
    impute = emb.prepare_matrix(frame, cols, replace(base, nan_policy="impute_median", max_nan_frac=0.5))
    assert impute.report.rows_kept == 500 and impute.report.nan_action == "imputed"


@pytest.mark.unit
def test_prepare_matrix_treats_inf_as_missing():
    frame, cols = _blocks(nan_frac=0.0)
    frame.loc[0, cols[0]] = np.inf
    prepared = emb.prepare_matrix(frame, cols, EmbeddingConfig(corr_threshold=1.0))
    assert prepared.report.rows_dropped == 1


@pytest.mark.unit
def test_prepare_matrix_drops_constant_and_correlated_and_keeps_zero_inflated():
    rng = np.random.default_rng(1)
    n = 1000
    base = rng.normal(size=n)
    zero_inflated = np.where(rng.uniform(size=n) < 0.6, 0.0, rng.exponential(size=n))
    frame = pd.DataFrame(
        {
            "cp_Volume_um3_C0_cell": base,
            "cp_MajorAxisLength_C0_cell": base + rng.normal(scale=0.05, size=n),  # |r| ~ 0.99
            "cp_Extent_C0_cell": rng.normal(size=n),
            "cp_EulerNumber_C0_cell": np.ones(n),
            "cp_NumberOfNeighbors_C0_cell": np.where(np.arange(n) < 900, 3.0, 4.0),  # MAD and IQR both 0
            "cp_PercentTouching_C0_cell": zero_inflated,
        }
    )
    prepared = emb.prepare_matrix(frame, list(frame.columns), EmbeddingConfig())
    rep = prepared.report
    assert rep.dropped["constant"] == ["cp_EulerNumber_C0_cell", "cp_NumberOfNeighbors_C0_cell"]
    assert rep.dropped["correlated"] == ["cp_MajorAxisLength_C0_cell"]
    assert rep.correlated_with == {"cp_MajorAxisLength_C0_cell": "cp_Volume_um3_C0_cell"}
    assert "cp_PercentTouching_C0_cell" in prepared.features
    col = prepared.X[:, prepared.features.index("cp_PercentTouching_C0_cell")]
    assert np.isfinite(col).all() and col.std() > 0


@pytest.mark.unit
def test_prepare_matrix_robust_z_clips_to_five():
    rng = np.random.default_rng(2)
    values = rng.normal(size=500)
    values[:3] = [1e6, -1e6, 50.0]
    frame = pd.DataFrame({"cp_Extent_C0_cell": values, "cp_Solidity_C0_cell": rng.normal(size=500)})
    prepared = emb.prepare_matrix(frame, list(frame.columns), EmbeddingConfig(balance_categories=False))
    col = prepared.X[:, 0]
    assert col.max() == pytest.approx(5.0) and col.min() == pytest.approx(-5.0)
    assert abs(float(np.median(col))) < 0.1
    wide = emb.prepare_matrix(frame, list(frame.columns), EmbeddingConfig(balance_categories=False, clip=50.0))
    assert wide.X[:, 0].max() == pytest.approx(50.0)


@pytest.mark.unit
def test_prepare_matrix_zscore_and_none_scaling():
    rng = np.random.default_rng(3)
    frame = pd.DataFrame({"cp_Extent_C0_cell": rng.normal(10, 2, size=300), "cp_Solidity_C0_cell": np.ones(300)})
    z = emb.prepare_matrix(frame, list(frame.columns), EmbeddingConfig(scaling="zscore"))
    assert z.features == ["cp_Extent_C0_cell"]
    assert z.X[:, 0].mean() == pytest.approx(0.0, abs=1e-5) and z.X[:, 0].std() == pytest.approx(1.0, abs=1e-4)
    raw = emb.prepare_matrix(frame, list(frame.columns), EmbeddingConfig(scaling="none", balance_categories=False))
    assert raw.X[:, 0].mean() == pytest.approx(10.0, abs=0.5)


@pytest.mark.unit
def test_prepare_matrix_balances_categories_by_inverse_sqrt_count():
    rng = np.random.default_rng(4)
    frame = pd.DataFrame(
        {
            **{f"cp_Zernike_{i}_0_XY_C0_cell": rng.normal(size=200) for i in range(4)},
            "cp_Extent_C0_cell": rng.normal(size=200),
        }
    )
    prepared = emb.prepare_matrix(frame, list(frame.columns), EmbeddingConfig(corr_threshold=1.0))
    assert prepared.report.category_counts == {"Zernike": 4, "Shape": 1}
    assert prepared.weights.tolist() == pytest.approx([0.5, 0.5, 0.5, 0.5, 1.0])


@pytest.mark.unit
def test_category_balancing_moves_pc1_off_a_large_correlated_block():
    """84 moderately correlated 'Zernike' columns dominate unweighted PC1; balanced, a Size column leads."""
    rng = np.random.default_rng(5)
    n = 3000
    shape_factor, size_factor = rng.normal(size=n), rng.normal(size=n)
    columns = {f"cp_Zernike_{i}_0_XY_C0_cell": 0.6 * shape_factor + 0.8 * rng.normal(size=n) for i in range(84)}
    for name in ("Volume", "SurfaceArea", "MajorAxisLength", "MinorAxisLength", "EquivalentDiameter"):
        columns[f"cp_{name}_C0_nuclei"] = 0.9 * size_factor + 0.44 * rng.normal(size=n)
    frame = pd.DataFrame(columns)

    def top_category(balance: bool) -> str:
        cfg = EmbeddingConfig(balance_categories=balance)
        prepared = emb.prepare_matrix(frame, list(frame.columns), cfg)
        out = emb.run_embedding(prepared.X, cfg)
        return prepared.categories[int(np.argmax(np.abs(out.components[0])))]

    assert top_category(False) == "Zernike"
    assert top_category(True) == "Size"


@pytest.mark.unit
def test_prepare_matrix_per_batch_normalization_removes_offsets():
    rng = np.random.default_rng(6)
    n = 400
    batch = np.repeat(["p1", "p2"], n // 2)
    offset = np.where(batch == "p1", 0.0, 10.0)
    frame = pd.DataFrame(
        {
            "cp_Extent_C0_cell": rng.normal(size=n) + offset,
            "cp_Solidity_C0_cell": rng.normal(size=n) + offset,
            "Metadata_Plate": batch,
        }
    )
    cfg = EmbeddingConfig(batch_column="Metadata_Plate", corr_threshold=1.0, balance_categories=False)
    prepared = emb.prepare_matrix(frame, ["cp_Extent_C0_cell", "cp_Solidity_C0_cell"], cfg)
    assert prepared.report.batch["batches_normalized"] == ["p1", "p2"]
    means = [prepared.X[batch == b, 0].mean() for b in ("p1", "p2")]
    assert abs(means[0] - means[1]) < 0.5
    with pytest.raises(ValueError, match="batch_column"):
        emb.prepare_matrix(frame, ["cp_Extent_C0_cell"], replace(cfg, batch_column="Metadata_Batch"))


@pytest.mark.unit
def test_prepare_matrix_refuses_when_nothing_survives():
    frame = pd.DataFrame({"cp_Extent_C0_cell": [np.nan] * 10, "cp_Solidity_C0_cell": np.ones(10)})
    with pytest.raises(ValueError, match="No feature columns to embed"):
        emb.prepare_matrix(frame, [], EmbeddingConfig(), dropped={"position": ["x"]})
    with pytest.raises(ValueError, match="missing in more than"):
        emb.prepare_matrix(frame, ["cp_Extent_C0_cell"], EmbeddingConfig())
    with pytest.raises(ValueError, match="constant"):
        emb.prepare_matrix(frame, ["cp_Solidity_C0_cell"], EmbeddingConfig())
    sparse = pd.DataFrame({"cp_Extent_C0_cell": [1.0, np.nan, np.nan, np.nan, np.nan] * 2})
    with pytest.raises(ValueError, match="rows have every selected feature"):
        emb.prepare_matrix(sparse, ["cp_Extent_C0_cell"], EmbeddingConfig(nan_policy="drop_rows", max_nan_frac=1.0))


@pytest.mark.unit
def test_prune_correlated_subsamples_large_inputs(monkeypatch):
    monkeypatch.setattr(emb, "CORR_SAMPLE_ROWS", 50)
    rng = np.random.default_rng(7)
    a = rng.normal(size=(200, 1))
    X = np.hstack([a, a * 2 + 0.001 * rng.normal(size=(200, 1)), rng.normal(size=(200, 1))]).astype(np.float32)
    kept, partners = emb._prune_correlated(X, 0.9, seed=0)
    assert kept == [0, 2] and partners == {1: 0}


# ---------------------------------------------------------------------------
# Methods
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_run_embedding_pca_shape_variance_and_determinism():
    X = np.random.default_rng(8).normal(size=(300, 12)).astype(np.float32)
    stages: list[str] = []
    out = emb.run_embedding(X, EmbeddingConfig(), progress=stages.append)
    assert out.coords.shape == (300, 2) and out.coords.dtype == np.float32
    assert len(out.explained_variance_ratio) == 12 and sum(out.explained_variance_ratio) <= 1.0 + 1e-6
    assert out.components.shape == (12, 12)
    assert stages == [emb.STAGE_PCA]
    again = emb.run_embedding(X, EmbeddingConfig())
    assert np.array_equal(out.coords, again.coords)


@pytest.mark.unit
def test_run_embedding_refuses_tiny_inputs():
    with pytest.raises(ValueError, match="at least 4 points"):
        emb.run_embedding(np.zeros((3, 5), dtype=np.float32), EmbeddingConfig())
    with pytest.raises(ValueError, match="at least 2 features"):
        emb.run_embedding(np.zeros((10, 1), dtype=np.float32), EmbeddingConfig())


@pytest.mark.unit
def test_run_embedding_tsne_lowers_perplexity_for_small_n():
    from threadpoolctl import threadpool_limits

    X = np.random.default_rng(9).normal(size=(40, 8)).astype(np.float32)
    # One OpenMP thread: sklearn's Barnes-Hut step otherwise takes every core, and under CI's xdist
    # workers that oversubscription stretched this 40-point fit to almost four minutes.
    with threadpool_limits(1, user_api="openmp"):
        out = emb.run_embedding(X, EmbeddingConfig(method="tsne", perplexity=30.0))
    assert out.coords.shape == (40, 2)
    assert out.params["perplexity"] == pytest.approx(13.0) and out.params["init"] == "pca"


@pytest.mark.unit
def test_run_embedding_umap_wiring_compiles_once_and_seeds_only_when_deterministic(monkeypatch):
    calls: list = []
    monkeypatch.setitem(sys.modules, "umap", _fake_umap(calls))
    X = np.random.default_rng(10).normal(size=(50, 6)).astype(np.float32)
    stages: list[str] = []
    out = emb.run_embedding(X, EmbeddingConfig(method="umap"), progress=stages.append)
    assert stages == [emb.STAGE_PCA, "compiling UMAP (first run this session)", emb.STAGE_LAYOUT]
    warm_init, fit_init = calls[0][1], calls[2][1]
    assert calls[1] == ("fit", emb.WARMUP_SHAPE)
    assert "random_state" not in warm_init and warm_init["n_epochs"] == emb.WARMUP_EPOCHS
    assert fit_init == {"n_components": 2, "n_neighbors": 15, "min_dist": 0.1, "low_memory": True}
    assert out.coords.shape == (50, 2) and "compile" in out.timings and "layout" in out.timings

    calls.clear()
    stages.clear()
    emb.run_embedding(X, EmbeddingConfig(method="umap", min_dist=0.3), progress=stages.append)
    assert stages == [emb.STAGE_PCA, emb.STAGE_LAYOUT] and len(calls) == 2

    calls.clear()
    emb.run_embedding(X[:10], EmbeddingConfig(method="umap", deterministic=True, seed=7))
    seeded = [c[1] for c in calls if c[0] == "init"]
    assert seeded[0]["random_state"] == 0  # the seeded (single-threaded) kernel needs its own warm-up
    assert seeded[1]["random_state"] == 7 and seeded[1]["n_neighbors"] == 9


@pytest.mark.unit
def test_run_embedding_pacmap_wiring_passes_pca_init(monkeypatch):
    calls: list = []
    monkeypatch.setitem(sys.modules, "pacmap", _fake_pacmap(calls))
    X = np.random.default_rng(11).normal(size=(30, 5)).astype(np.float32)
    out = emb.run_embedding(X, EmbeddingConfig(method="pacmap"))
    assert out.coords.shape == (30, 2)
    assert calls[-1] == ("fit", (30, 5), "pca") and "random_state" not in calls[-2][1]
    assert out.params["init"] == "pca"


@pytest.mark.unit
def test_missing_library_names_the_extra(monkeypatch):
    monkeypatch.setitem(sys.modules, "umap", None)
    monkeypatch.setitem(sys.modules, "pacmap", None)
    assert emb.method_available("umap") == (False, 'UMAP needs umap-learn: pip install "bfs2[analytics]"')
    assert emb.method_available("pacmap")[1] == 'PaCMAP needs pacmap: pip install "bfs2[pacmap]"'
    assert emb.method_available("pca") == (True, "")
    X = np.random.default_rng(12).normal(size=(20, 4)).astype(np.float32)
    with pytest.raises(ImportError, match=r"bfs2\[analytics\]"):
        emb.run_embedding(X, EmbeddingConfig(method="umap"))
    with pytest.raises(ImportError, match=r"bfs2\[pacmap\]"):
        emb.warm_up("pacmap")


@pytest.mark.unit
def test_method_available_accepts_a_module_without_spec(monkeypatch):
    monkeypatch.setitem(sys.modules, "pacmap", _fake_pacmap([]))
    assert emb.method_available("pacmap") == (True, "")


@pytest.mark.unit
def test_warm_up_is_idempotent(monkeypatch):
    calls: list = []
    monkeypatch.setitem(sys.modules, "umap", _fake_umap(calls))
    assert not emb.is_warm("umap")
    emb.warm_up("umap")
    assert emb.warm_up("umap") == 0.0
    assert [c[0] for c in calls] == ["init", "fit"]
    assert emb.is_warm("umap") and not emb.is_warm("umap", deterministic=True)
    assert emb.is_warm("pca") and emb.warm_up("tsne") == 0.0


# ---------------------------------------------------------------------------
# Whole pipeline
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_compute_embedding_returns_keyed_coords_and_report():
    frame = _frame(400)
    stages: list[str] = []
    out = emb.compute_embedding(frame, EmbeddingConfig(), progress=stages.append)
    assert list(out.coords.columns) == ["scene_key", "timepoint", "object_id", "x", "y", "sample_rank"]
    assert len(out.coords) == 400 and out.n_total == 400 and not out.sampled
    assert stages[0].startswith("preparing 400 x ")
    assert "predicted_class" not in out.features and "confidence" in out.report.dropped["identifier"]
    assert any("centroid" in c for c in out.report.dropped["position"])
    assert set(out.timings) >= {"preparing", "pca"}


@pytest.mark.unit
def test_compute_embedding_samples_to_max_objects_and_respects_columns():
    frame = _frame(400)
    out = emb.compute_embedding(frame, EmbeddingConfig(max_objects=100), n_total=1000)
    assert len(out.coords) == 100 and out.sampled and out.n_total == 1000
    assert out.coords["scene_key"].value_counts().to_dict() == {f"S{i}": 25 for i in range(4)}
    cols = ["cp_Extent_C0_cell", "cp_Contrast_3_00_64_C1_cell"]
    only = emb.compute_embedding(frame, EmbeddingConfig(), columns=cols)
    assert only.features == cols


@pytest.mark.unit
def test_prepared_input_is_reused_for_another_layout(monkeypatch):
    calls: list = []
    monkeypatch.setitem(sys.modules, "umap", _fake_umap(calls))
    frame = _frame(200)
    stages: list[str] = []
    prepared = emb.prepare_input(frame, EmbeddingConfig(), progress=stages.append)
    assert stages == ["preparing 200 x 5", emb.STAGE_PCA]
    assert set(prepared.timings) == {"preparing", "pca"} and prepared.pcs.shape[0] == 200
    pca = emb.embed_prepared(prepared, EmbeddingConfig())
    umap = emb.embed_prepared(prepared, EmbeddingConfig(method="umap"))
    assert np.array_equal(pca.coords[["x", "y"]].to_numpy(), prepared.pcs[:, :2])
    assert list(umap.coords.columns) == ["scene_key", "timepoint", "object_id", "x", "y", "sample_rank"]
    assert umap.explained_variance_ratio == pca.explained_variance_ratio
    assert {"layout", "compile", "preparing", "pca"} <= set(umap.timings)
    assert umap.params["pca_components"] == prepared.components.shape[0]


@pytest.mark.unit
def test_prepared_input_fits_only_the_same_rows():
    frame = _frame(200)
    full = emb.prepare_input(frame, EmbeddingConfig())
    assert full.cap == 1_000_000 and not full.sampled
    assert emb.prepared_input_fits(full, EmbeddingConfig(method="tsne"))  # 200 rows fit both caps
    assert not emb.prepared_input_fits(full, EmbeddingConfig(max_objects=100))
    sampled = emb.prepare_input(frame, EmbeddingConfig(max_objects=100))
    assert sampled.sampled and sampled.cap == 100
    assert emb.prepared_input_fits(sampled, EmbeddingConfig(method="tsne", max_objects=100))
    assert not emb.prepared_input_fits(sampled, EmbeddingConfig())


@pytest.mark.unit
def test_prepare_input_fails_fast_without_the_method_library(monkeypatch):
    monkeypatch.setitem(sys.modules, "umap", None)
    with pytest.raises(ImportError, match="umap-learn"):
        emb.prepare_input(_frame(40), EmbeddingConfig(method="umap"))


@pytest.mark.unit
def test_column_stats_single_thread_path_matches_threaded(monkeypatch):
    values = np.random.default_rng(15).normal(size=(500, 70)).astype(np.float32)
    threaded = emb._column_stats(values, "robust_z")
    monkeypatch.setattr(emb, "_STAT_THREADS", 1)
    single = emb._column_stats(values, "robust_z")
    for a, b in zip(threaded, single, strict=True):
        assert np.array_equal(a, b)


# ---------------------------------------------------------------------------
# Cache key
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Spec:
    scene: str = "S0"
    classes: tuple[str, ...] = ()


@pytest.mark.unit
def test_cache_key_is_stable_and_changes_with_inputs():
    versions = {"numpy": "2.0", "scikit-learn": "1.9"}
    cfg = EmbeddingConfig()
    key = emb.embedding_cache_key([("f.csv", 1)], cfg, versions=versions)
    assert key == emb.embedding_cache_key([("f.csv", 1)], EmbeddingConfig(), versions=dict(versions))
    assert len(key) == 64
    assert key != emb.embedding_cache_key([("f.csv", 2)], cfg, versions=versions)
    assert key != emb.embedding_cache_key([("f.csv", 1)], replace(cfg, min_dist=0.2), versions=versions)
    assert key != emb.embedding_cache_key([("f.csv", 1)], cfg, versions={**versions, "numpy": "2.1"})
    assert key != emb.embedding_cache_key([("f.csv", 1)], cfg, columns=["a"], versions=versions)
    # Filters only count when the map is restricted to them.
    assert key == emb.embedding_cache_key([("f.csv", 1)], replace(cfg, filter_spec=_Spec()), versions=versions)
    a = emb.embedding_cache_key(
        [("f.csv", 1)], replace(cfg, filter_spec=_Spec(), filtered_only=True), versions=versions
    )
    b = emb.embedding_cache_key(
        [("f.csv", 1)], replace(cfg, filter_spec=_Spec("S1"), filtered_only=True), versions=versions
    )
    assert len({key, a, b}) == 3
    assert emb.embedding_cache_key(None, cfg)  # library versions read from the environment


@pytest.mark.unit
def test_library_versions_include_the_method_library_only_when_needed():
    assert set(emb.library_versions("pca")) == {"numpy", "scikit-learn"}
    assert set(emb.library_versions("umap")) == {"numpy", "scikit-learn", "umap-learn"}
    assert set(emb.library_versions("pacmap")) == {"numpy", "scikit-learn", "pacmap"}


@pytest.mark.unit
def test_preparation_key_ignores_layout_fields_only():
    cfg = EmbeddingConfig()
    key = emb.preparation_key("sig", cfg)
    assert key == emb.preparation_key("sig", replace(cfg, method="umap", min_dist=0.5, n_neighbors=30))
    assert key == emb.preparation_key("sig", replace(cfg, method="tsne", perplexity=10.0, deterministic=True))
    assert key != emb.preparation_key("sig", replace(cfg, corr_threshold=0.8))
    assert key == emb.preparation_key("sig", replace(cfg, method="tsne", max_objects=500))  # see fits
    assert key != emb.preparation_key("other", cfg)
    assert key != emb.preparation_key("sig", cfg, columns=["a"])


@pytest.mark.unit
def test_jsonable_handles_containers_and_odd_values(tmp_path):
    out = emb.jsonable({"b": (1, 2), "a": {3, 1}, "p": tmp_path, "n": np.int64(4), "o": object, "s": _Spec()})
    assert list(out) == ["a", "b", "n", "o", "p", "s"]
    assert out["a"] == [1, 3] and out["b"] == [1, 2] and out["n"] == 4 and out["p"] == str(tmp_path)
    assert out["s"] == {"classes": [], "scene": "S0"} and isinstance(out["o"], str)


# ---------------------------------------------------------------------------
# Real libraries (slow: numba compile)
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_real_umap_on_5000_points():
    pytest.importorskip("umap")
    X = np.random.default_rng(13).normal(size=(5000, 10)).astype(np.float32)
    out = emb.run_embedding(X, EmbeddingConfig(method="umap"))
    assert out.coords.shape == (5000, 2) and np.isfinite(out.coords).all()


@pytest.mark.slow
def test_real_pacmap_on_5000_points():
    pytest.importorskip("pacmap")
    X = np.random.default_rng(14).normal(size=(5000, 10)).astype(np.float32)
    out = emb.run_embedding(X, EmbeddingConfig(method="pacmap"))
    assert out.coords.shape == (5000, 2) and np.isfinite(out.coords).all()
