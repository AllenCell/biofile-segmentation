"""The Data Viewer's embedding panel (``bfs2.ui.dashboard.embedding_panel``).

Pure helpers and the callback logic (``EmbeddingPanelRuntime``) run without Dash; the layout
and the registered callbacks are exercised only when dash and dash-mantine-components are
installed. PCA runs for real on a tiny project; t-SNE is stubbed (``_InstantTSNE``) and UMAP is never
imported.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("duckdb")

from bfs2.analytics import embedding as emb
from bfs2.analytics.embedding_jobs import EmbeddingJobManager
from bfs2.analytics.track_data import FilterSpec, TrackDataStore, discover_sources
from bfs2.ui.dashboard import embedding_panel as ep

_HAS_DASH = all(importlib.util.find_spec(m) is not None for m in ("dash", "dash_mantine_components"))
needs_dash = pytest.mark.skipif(not _HAS_DASH, reason="dash / dash-mantine-components not installed")
CLASSES = ("interphase", "mitotic", "apoptotic")


def _project(
    root: Path, *, tracked: bool = False, scenes: int = 3, per_scene: int = 40, track_ids_per_scene: bool = False
) -> Path:
    rng = np.random.default_rng(0)
    rows, preds, lut = [], [], []
    for s in range(scenes):
        for i in range(per_scene):
            group = i % 3
            rows.append(
                {
                    "scene_id": f"S{s}",
                    "timepoint": 0,
                    "object_id": i + 1,
                    "gpu_volume_um3_C0_nuclei": float(rng.normal(500 + 200 * group, 30)),
                    "gpu_int_mean_C0_nuclei": float(rng.normal(1 + group, 0.1)),
                    "gpu_int_max_C1_nuclei": float(rng.normal(3, 0.5)),
                    "cp_Extent_C0_nuclei": float(rng.uniform(0.4, 0.9)),
                    "cp_Center_X_C0_nuclei": float(i),
                }
            )
            preds.append({"scene_id": f"S{s}", "object_id": i + 1, "timepoint": 0, "predicted_class": CLASSES[group]})
            # A real tracked project numbers its tracks per scene (track_ids_per_scene).
            track_id = i + 1 if track_ids_per_scene else 100 * s + i + 1
            lut.append({"scene_id": f"S{s}", "timepoint": 0, "object_id": i + 1, "track_id": track_id, "parent_id": -1})
    feat = root / "features"
    feat.mkdir(parents=True)
    pd.DataFrame(rows).to_parquet(feat / "features.parquet")
    run = root / "classifier_predictions" / "run1"
    run.mkdir(parents=True)
    pd.DataFrame(preds).to_csv(run / "predictions.csv", index=False)
    if tracked:
        for s in range(scenes):
            folder = root / "tracked" / f"S{s}"
            folder.mkdir(parents=True)
            frame = pd.DataFrame([r for r in lut if r["scene_id"] == f"S{s}"])
            frame.to_csv(folder / "object_id_to_track_id.csv", index=False)
    return root


@pytest.fixture
def store(tmp_path):
    s = TrackDataStore(discover_sources(_project(tmp_path / "proj")), use_cache=False)
    yield s
    s.close()


@pytest.fixture
def runtime(store, tmp_path):
    pushes: list[tuple] = []

    def push(scene, track_ids, timepoint=None, zoom=False, select_cell=False, object_id=None):
        pushes.append((scene, list(track_ids), timepoint, zoom, select_cell, object_id))

    wiring = ep.EmbeddingWiring(
        store=store,
        project_root=str(tmp_path / "proj"),
        color_map_fn=lambda column: {"interphase": "#111111"},
        push_to_napari=push,
    )
    rt = ep.EmbeddingPanelRuntime(wiring)
    rt.pushes = pushes  # type: ignore[attr-defined]
    yield rt
    rt.jobs.close(timeout=30)


def _wait(rt: ep.EmbeddingPanelRuntime, job: dict) -> dict:
    rt.jobs.wait(job["key"], timeout=120)
    return rt.poll(job)


# ---------------------------------------------------------------------------- pure helpers


@pytest.mark.unit
def test_panel_ids_and_types():
    assert ep.panel_id_for("graph", "p1") == {"type": "dv-embed-graph", "panel": "p1"}
    assert ep.panel_types() == ("embedding",)
    assert ep.SELECTION_STORE.startswith("dv-embed-") and ep.FOCUS_STORE.startswith("dv-embed-")


@pytest.mark.unit
def test_method_options_disable_a_missing_library(monkeypatch):
    monkeypatch.setattr(emb, "method_available", lambda m: (m != "umap", "" if m != "umap" else "UMAP needs umap"))
    options = {o["value"]: o for o in ep.method_options()}
    assert list(options) == ["pca", "umap", "pacmap", "tsne"]
    assert options["umap"]["disabled"] and options["umap"]["hint"] == "UMAP needs umap"
    assert not options["pca"]["disabled"]


@pytest.mark.unit
def test_normalize_settings_fills_and_repairs_values():
    out = ep.normalize_settings(
        {
            "method": "umapp",
            "features": "weird",
            "families": "texture",
            "custom": "cp_Extent_C0_nuclei",
            "scope": "nowhere",
            "unit": "cell",
            "max_objects": "2500",
            "n_neighbors": "1",
            "min_dist": float("nan"),
            "perplexity": 500,
            "hide_filtered": "yes",
            "balance_categories": None,
            "tab": "nope",
            "loadings_pc": "x",
        }
    )
    assert out["method"] == "pca" and out["features"] == "all" and out["scope"] == "all" and out["unit"] == "object"
    assert out["families"] == ["texture"]
    assert out["custom"] == ["cp_Extent_C0_nuclei"]
    assert out["max_objects"] == 2500
    assert out["n_neighbors"] == 2
    assert out["min_dist"] == ep.DEFAULT_SETTINGS["min_dist"]
    assert out["perplexity"] == 100.0
    assert out["hide_filtered"] is True and out["balance_categories"] is True
    assert out["tab"] == "map" and out["loadings_pc"] == 1
    assert set(out) == set(ep.DEFAULT_SETTINGS)


@pytest.mark.unit
def test_normalize_settings_clamps_the_cap_to_the_method_maximum():
    assert ep.normalize_settings({"method": "tsne", "max_objects": 10**7})["max_objects"] == 50_000
    assert ep.normalize_settings({"method": "pca", "max_objects": ""})["max_objects"] is None
    assert ep.normalize_settings({"families": ["texture", "bogus"]})["families"] == ["texture"]
    assert ep.normalize_settings({"families": []})["families"] == list(ep.fsem.PROFILE_FAMILIES)
    assert ep.normalize_settings(None, {"scope": "current"})["scope"] == "current"


@pytest.mark.unit
def test_default_config_and_unit_options_follow_the_dataset(store, tmp_path):
    defaults = ep.default_embedding_config(store)
    assert defaults["scope"] == "all" and defaults["color"] == "predicted_class"
    assert [o["value"] for o in ep.unit_options(store)] == ["object", "site"]
    tracked = TrackDataStore(discover_sources(_project(tmp_path / "tracked", tracked=True)), use_cache=False)
    try:
        assert ep.default_embedding_config(tracked)["scope"] == "current"
        assert [o["value"] for o in ep.unit_options(tracked)] == ["object", "track", "site"]
    finally:
        tracked.close()
    single = SimpleNamespace(sources=SimpleNamespace(lut_globs=[]), scenes=lambda: ["S0"], has_predictions=False)
    assert ep.default_embedding_config(single)["color"] is None
    assert [o["value"] for o in ep.unit_options(single)] == ["object"]


@pytest.mark.unit
def test_feature_columns_for_each_feature_mode(store):
    numeric = store.numeric_feature_columns()
    assert ep.feature_columns_for(store, {"features": "all"}) == numeric
    intensity = ep.feature_columns_for(store, {"features": "families", "families": ["intensity"]})
    assert intensity == ["gpu_int_mean_C0_nuclei", "gpu_int_max_C1_nuclei"]
    custom = ep.feature_columns_for(store, {"features": "custom", "custom": ["cp_Extent_C0_nuclei", "nope"]})
    assert custom == ["cp_Extent_C0_nuclei"]


@pytest.mark.unit
def test_highlight_spec_drops_tracks_and_the_scene_of_an_all_scenes_map():
    spec = FilterSpec(scene="S1", track_ids=(3,), classes=("a",))
    assert ep.highlight_spec(spec, "all") == FilterSpec(classes=("a",))
    assert ep.highlight_spec(spec, "current") == FilterSpec(scene="S1", classes=("a",))
    assert ep.highlight_spec(None, "all") == FilterSpec()


@pytest.mark.unit
def test_build_embedding_config_maps_scope_and_filtered_only():
    spec = FilterSpec(scene="S2", track_ids=(1,), classes=("a",))
    cfg = ep.build_embedding_config({"scope": "current", "method": "tsne", "perplexity": 12}, spec)
    assert cfg.scene == "S2" and cfg.method == "tsne" and cfg.perplexity == 12
    assert not cfg.filtered_only and cfg.filter_spec is None
    filtered = ep.build_embedding_config({"filtered_only": True}, spec)
    assert filtered.scene is None and filtered.filtered_only
    assert filtered.filter_spec == FilterSpec(classes=("a",))
    assert not ep.build_embedding_config({"filtered_only": True}, None).filtered_only


@pytest.mark.unit
@pytest.mark.parametrize(
    ("status", "expected"),
    [
        ({"state": "pending", "method": "tsne"}, "Press Compute to run t-SNE."),
        ({"state": "queued", "method": "pca"}, "PCA: queued…"),
        ({"state": "running", "method": "pca", "stage": "PCA", "elapsed_s": 2.4}, "PCA: PCA… 2 s"),
        (
            {"state": "running", "method": "umap", "stage": "compiling UMAP (first run)", "elapsed_s": 14},
            "Compiling UMAP (first run this session, ~20-30 s)… 14 s",
        ),
        (
            {"state": "done", "method": "pca", "n_embedded": 9815, "unit": "object", "timings": {"a": 1.0, "b": 0.25}},
            "PCA · 9,815 objects · 1.2 s",
        ),
        (
            {"state": "done", "method": "umap", "n_embedded": 5, "unit": "track", "cache_hit": True},
            "UMAP · 5 tracks · cached",
        ),
        ({"state": "error", "method": "pca", "message": "boom"}, "PCA failed: boom"),
        ({"state": "superseded", "method": "pca"}, "PCA: replaced by a newer request."),
        ({"state": "unknown"}, ""),
    ],
)
def test_status_text(status, expected):
    assert ep.status_text(status) == expected


@pytest.mark.unit
def test_status_text_names_the_first_run_compile_only_when_cold(monkeypatch):
    monkeypatch.setattr(emb, "is_warm", lambda method, deterministic=False: False)
    assert "first run compiles" in ep.status_text({"state": "pending", "method": "umap"})
    monkeypatch.setattr(emb, "is_warm", lambda method, deterministic=False: True)
    assert ep.status_text({"state": "pending", "method": "umap"}) == "Press Compute to run UMAP."


@pytest.mark.unit
def test_status_progress():
    assert ep.status_progress({"state": "running"}) == (100, True, "indigo")
    assert ep.status_progress({"state": "done"}) == (100, False, "teal")
    assert ep.status_progress({"state": "error"}) == (100, False, "red")
    assert ep.status_progress({"state": "pending"}) == (0, False, "gray")


@pytest.mark.unit
def test_selection_payload_object_and_track_units():
    rows = pd.DataFrame(
        {
            "scene_key": ["S10", "S2", "S2"],
            "timepoint": [0.0, 1.0, 1.0],
            "object_id": [5, 6, 7],
            "track_id": [np.nan, 4.0, 4.0],
        }
    )
    payload = ep.selection_payload("p1", "object", rows, "abc" * 10)
    assert payload["key_columns"] == ["scene_key", "timepoint", "object_id"]
    assert payload["object_keys"] == [["S10", 0, 5], ["S2", 1, 6], ["S2", 1, 7]]
    assert payload["track_ids"] == [4]
    assert payload["scenes"] == ["S2", "S10"]
    assert payload["map"] == ("abc" * 10)[:16] and payload["n"] == 3
    json.dumps(payload)  # JSON-safe: numpy scalars and NaN are converted
    track = ep.selection_payload("p1", "track", rows[["scene_key", "track_id"]].iloc[1:])
    assert track["object_keys"] == [] and track["key_columns"] == [] and track["track_ids"] == [4]


@pytest.mark.unit
def test_selection_payload_caps_the_keys_it_sends_and_counts_them_all():
    # Regression: every key was sent (69,438 keys on the lattice, several MB through four
    # callback payloads) although the object selection keeps only OBJECT_KEYS_MAX of them.
    from bfs2.ui.dashboard.selection import OBJECT_KEYS_MAX

    n = OBJECT_KEYS_MAX + 7
    rows = pd.DataFrame({"scene_key": ["S1"] * n, "timepoint": [0] * n, "object_id": np.arange(n)})
    payload = ep.selection_payload("p1", "object", rows)
    assert len(payload["object_keys"]) == OBJECT_KEYS_MAX and payload["object_keys"][-1] == ["S1", 0, n - 8]
    assert payload["n_keys"] == n and payload["n"] == n
    small = ep.selection_payload("p1", "object", rows.iloc[:3], max_keys=2)
    assert small["object_keys"] == [["S1", 0, 0], ["S1", 0, 1]] and small["n_keys"] == 3
    assert ep.selection_payload("p1", "track", rows.iloc[:3])["n_keys"] == 0


@pytest.mark.unit
def test_selection_payload_and_focus_name_a_comparisons_composite_scene():
    rows = pd.DataFrame(
        {
            "dataset_id": ["L3", "L25", "L25"],
            "scene_key": ["S1", "S1", "S0"],
            "timepoint": [0, 0, 0],
            "object_id": [5, 6, 7],
        }
    )
    payload = ep.selection_payload("p1", "object", rows)
    assert payload["key_columns"] == ["dataset_id", "scene_key", "timepoint", "object_id"]
    assert payload["scenes"] == ["L3::S1", "L25::S0", "L25::S1"]
    assert ep.selection_payload("p1", "object", rows.drop(columns="dataset_id"))["scenes"] == ["S0", "S1"]
    focus = ep.focus_payload("p1", {"dataset_id": "L25", "scene_key": "S0", "timepoint": 0, "object_id": 7})
    assert ep.focus_scene(focus) == "L25::S0" and ep.focus_text(focus) == "Clicked: L25::S0 · t 0 · object 7"
    assert ep.focus_scene({"scene_key": "S3", "dataset_id": None}) == "S3"
    assert ep.focus_scene({"dataset_id": "L3"}) is None and ep.focus_scene(None) is None


@pytest.mark.unit
def test_python_scalar_conversion():
    assert ep._python(np.int64(3)) == 3 and isinstance(ep._python(np.float64(2.0)), int)
    assert ep._python(float("nan")) is None and ep._python(None) is None and ep._python(pd.NA) is None
    assert ep._python(2.5) == 2.5 and ep._python("S1") == "S1"
    assert ep._as_bool(0, True) is False and ep._as_bool(1, False) is True and ep._as_bool(None, True) is True


@pytest.mark.unit
def test_focus_payload_and_texts():
    focus = ep.focus_payload("p1", {"scene_key": "S3", "timepoint": 2.0, "object_id": np.int64(9), "track_id": np.nan})
    assert focus == {
        "source": "embedding",
        "panel": "p1",
        "dataset_id": None,
        "scene_key": "S3",
        "timepoint": 2,
        "object_id": 9,
        "track_id": None,
    }
    assert ep.focus_text(focus) == "Clicked: S3 · t 2 · object 9"
    assert ep.focus_text({"scene_key": "S1", "track_id": 4}) == "Clicked: S1 · track 4"
    assert ep.focus_text(None) == ""
    assert ep.selection_text(None) == ""
    assert ep.selection_text({"n": 1200, "unit": "object", "track_ids": [1, 2], "scenes": ["S0", "S1"]}) == (
        "1,200 objects selected (2 tracks) in 2 scenes"
    )


@pytest.mark.unit
def test_merge_embedding_settings_writes_each_panels_live_settings():
    panels = [{"id": "chart", "type": "chart"}, {"id": "e1", "type": "embedding"}, {"id": "e2", "type": "embedding"}]
    ids = [{"type": "dv-embed-config", "panel": "e1"}, {"type": "dv-embed-config", "panel": "e2"}, "junk"]
    out = ep.merge_embedding_settings(panels, ids, [{"method": "tsne"}, None, {"method": "umap"}])
    assert "embedding" not in out[0] and "embedding" not in out[2]
    assert out[1]["embedding"]["method"] == "tsne" and out[1]["embedding"] == ep.normalize_settings({"method": "tsne"})
    assert panels[1] == {"id": "e1", "type": "embedding"}  # inputs untouched


@pytest.mark.unit
def test_css_safe_uids_rewrites_only_unsafe_uids():
    fig = SimpleNamespace(
        data=[SimpleNamespace(uid="group:apoptotic"), SimpleNamespace(uid="highlight"), SimpleNamespace(uid=None)]
    )
    ep.css_safe_uids(fig)
    first = fig.data[0].uid
    assert first.startswith("u") and ep._CSS_SAFE.fullmatch(first)
    assert fig.data[1].uid == "highlight" and fig.data[2].uid is None
    again = SimpleNamespace(data=[SimpleNamespace(uid="group:apoptotic")])
    assert ep.css_safe_uids(again).data[0].uid == first  # stable across redraws


@pytest.mark.unit
def test_wiring_from_ctx_reads_only_documented_attributes(store):
    bare = ep.wiring_from_ctx(SimpleNamespace(store=store))
    assert bare.project_root == store.sources.project_root
    assert bare.filter_inputs == () and bare.push_to_napari is None and bare.manager is None
    assert bare.spec({"anything": 1}) == FilterSpec()
    fn = lambda values: FilterSpec(scene=values["scene"])  # noqa: E731
    full = ep.wiring_from_ctx(
        SimpleNamespace(
            store=store,
            cfg=SimpleNamespace(project_root="X:/proj"),
            filter_inputs=(("scene", "input"),),
            filter_spec_fn=fn,
            push_to_napari=print,
            embedding_manager="mgr",
        )
    )
    assert full.project_root == "X:/proj" and full.manager == "mgr" and full.push_to_napari is print
    assert full.spec({"scene": "S4"}) == FilterSpec(scene="S4")


@pytest.mark.unit
def test_wiring_spec_survives_a_failing_or_empty_filter_function(store, caplog):
    def broken(values):
        raise KeyError("scene")

    with caplog.at_level(logging.ERROR):
        assert ep.EmbeddingWiring(store=store, filter_spec_fn=broken).spec({}) == FilterSpec()
    assert "filter function failed" in caplog.text
    assert ep.EmbeddingWiring(store=store, filter_spec_fn=lambda v: None).spec({}) == FilterSpec()


# ---------------------------------------------------------------------------- runtime


@pytest.mark.unit
def test_runtime_pca_submit_poll_render_and_tabs(runtime, store):
    settings = ep.default_embedding_config(store)
    job = runtime.submit("p1", settings, FilterSpec())
    assert job is not None and not job["pending"] and job["method"] == "pca"
    status = _wait(runtime, job)
    assert status["state"] == "done" and status["unit"] == "object"
    assert ep.status_text(status).startswith("PCA · 120 objects")
    assert runtime.submit("p1", settings, FilterSpec(), current=job) is None  # nothing changed

    rendered = runtime.render_map("p1", {"key": job["key"]}, settings, FilterSpec(classes=("mitotic",), track_ids=(1,)))
    names = [t.name for t in rendered.figure.data]
    assert names[0] == "Filtered out" and "mitotic" in names
    assert rendered.badge == "120 objects · 3 scenes · 3 features · 39 in filter"
    assert rendered.rev and rendered.caption == ""
    assert rendered.figure.layout.xaxis.title.text.startswith("PC1 (")
    assert all(ep._CSS_SAFE.fullmatch(t.uid) for t in rendered.figure.data if t.uid)
    assert runtime.view("p1", rendered.rev) is not None and runtime.view("p1", None) is None

    variance = runtime.tab_content({"key": job["key"]}, "variance")
    assert variance["caption"].startswith("PC1+PC2 = ")
    loadings = runtime.tab_content({"key": job["key"]}, "loadings", pc=9)
    assert [p["value"] for p in loadings["pcs"]] == ["1", "2", "3"]
    features = runtime.tab_content({"key": job["key"]}, "features")
    assert features["report"]["rows_total"] == 120 and features["n_features"] == 3
    assert runtime.tab_content({"key": job["key"]}, "map") == {}
    assert runtime.tab_content(None, "variance") == {}


@pytest.mark.unit
def test_the_loadings_pc_is_clamped_to_the_pcs_its_select_lists(runtime, monkeypatch):
    # Regression (RV-embedding_panel-13): a saved PC7 against a 3-PC result drew PC3 while the
    # Select kept "7", which its new options no longer listed, so it showed blank.
    job = runtime.submit("p1", {}, FilterSpec())
    _wait(runtime, job)
    loadings = runtime.tab_content({"key": job["key"]}, "loadings", pc=7)
    assert [p["value"] for p in loadings["pcs"]] == ["1", "2", "3"] and loadings["pc"] == "3"
    assert runtime.tab_content({"key": job["key"]}, "loadings", pc=2)["pc"] == "2"
    # The Select lists ten PCs at most: a saved PC12 of a 12-PC map draws (and shows) PC10.
    features = [f"gpu_int_mean_C{i}_nuclei" for i in range(12)]
    wide = SimpleNamespace(
        meta={"config": {"method": "pca"}, "features_used": features, "components": np.eye(12).tolist()}
    )
    monkeypatch.setattr(runtime.jobs, "result", lambda key: wide)
    twelve = runtime.tab_content({"key": "wide"}, "loadings", pc=12)
    assert len(twelve["pcs"]) == 10 and twelve["pc"] == "10"
    assert twelve["loadings"].layout.xaxis.title.text == "PC10 loading"


@pytest.mark.unit
def test_runtime_render_without_a_result_or_with_a_numeric_colour(runtime, store):
    empty = runtime.render_map("p1", None, {}, None)
    assert empty.rev is None and empty.badge == ""
    pending = runtime.render_map("p1", {"key": "0" * 64}, {}, None)
    assert pending.rev is None
    job = runtime.submit("p1", {"color": "gpu_volume_um3_C0_nuclei"}, None)
    _wait(runtime, job)
    numeric = runtime.render_map("p1", {"key": job["key"]}, {"color": "gpu_volume_um3_C0_nuclei"}, None)
    assert len(numeric.figure.data) == 1 and numeric.figure.layout.coloraxis.colorscale
    unknown = runtime.render_map("p1", {"key": job["key"]}, {"color": "no_such_column", "hide_filtered": True}, None)
    assert unknown.badge.startswith("120 objects")


@pytest.mark.unit
def test_runtime_colour_map_failure_falls_back_to_the_palette(runtime, store, caplog):
    def broken(column):
        raise RuntimeError("no colours")

    runtime.wiring.color_map_fn = broken
    job = runtime.submit("p1", {}, None)
    _wait(runtime, job)
    with caplog.at_level(logging.ERROR):
        rendered = runtime.render_map("p1", {"key": job["key"]}, {"color": "predicted_class"}, None)
    assert len(rendered.figure.data) == 3 and "colour map" in caplog.text


class _InstantTSNE:
    """Stands in for sklearn's TSNE: its Barnes-Hut step takes every core through OpenMP, and under
    CI's 16 xdist workers that oversubscription stalled a 120-point map past the 120 s wait."""

    def __init__(self, **kwargs):
        pass

    def fit_transform(self, x):
        return np.asarray(x)[:, :2]


@pytest.mark.unit
def test_runtime_nonlinear_methods_wait_for_compute_then_reuse_the_cache(runtime, store, monkeypatch):
    import sklearn.manifold

    monkeypatch.setattr(sklearn.manifold, "TSNE", _InstantTSNE)
    pca = runtime.submit("p1", {}, FilterSpec())
    _wait(runtime, pca)
    settings = {"method": "tsne", "perplexity": 10}
    pending = runtime.submit("p1", settings, FilterSpec(), current=pca)
    assert pending["pending"] and runtime.poll(pending)["state"] == "pending"
    assert runtime.submit("p1", settings, FilterSpec(), current=pending) is None
    computed = runtime.submit("p1", settings, FilterSpec(), current=pending, force=True)
    assert not computed["pending"]
    status = _wait(runtime, computed)
    assert status["state"] == "done"
    rendered = runtime.render_map("p1", {"key": computed["key"]}, {}, None)
    assert rendered.caption.startswith("UMAP, PaCMAP and t-SNE keep neighbourhoods")
    assert runtime.tab_content({"key": computed["key"]}, "variance")["caption"].startswith("PCA before t-SNE")
    # Back to PCA and then t-SNE again: the cached map is submitted at once, no Compute needed.
    back = runtime.submit("p1", {}, FilterSpec(), current=computed)
    again = runtime.submit("p1", settings, FilterSpec(), current=back)
    assert not again["pending"] and runtime.poll(again)["state"] == "done"


@pytest.mark.unit
def test_runtime_refuses_unavailable_methods_and_too_few_features(runtime, monkeypatch):
    monkeypatch.setattr(emb, "method_available", lambda m: (m == "pca", "UMAP needs umap-learn"))
    job = runtime.submit("p1", {"method": "umap"}, None)
    assert job["error"] == "UMAP needs umap-learn" and job["key"] is None
    assert runtime.poll(job) == {"state": "error", "message": "UMAP needs umap-learn", "method": "umap"}
    assert runtime.submit("p1", {"method": "umap"}, None, current=job) is None
    few = runtime.submit("p1", {"features": "custom", "custom": ["cp_Extent_C0_nuclei"]}, None)
    assert "pick at least two" in few["error"]
    assert runtime.poll(None) == {"state": "unknown"} and runtime.poll({"key": None}) == {"state": "unknown"}


@pytest.mark.unit
def test_too_few_features_with_every_feature_selected_names_the_project(runtime, store):
    # Regression: the "all numeric" mode blamed the "selected feature families" and asked the
    # user to pick two of them, though no family was selected.
    runtime.wiring.store = SimpleNamespace(numeric_feature_columns=lambda: ["cp_Extent_C0_nuclei"])
    error = runtime.config_for({"features": "all"}, None)[2]
    assert error == "The project has 1 numeric feature(s); an embedding needs at least two."
    families = runtime.config_for({"features": "families", "families": ["texture"]}, None)[2]
    assert families.startswith("The selected feature families has 0 usable")


@pytest.mark.unit
@needs_dash
def test_default_config_queries_the_store_only_under_the_viewer_lock(store):
    """``has_predictions`` is a property that queries on first use, and the viewer's store proxy
    locks method calls but evaluates a property unlocked: reading it there collided with another
    callback's query on the shared DuckDB connection (an HTTP 500)."""
    from bfs2.ui.dashboard.launch import _StoreProxy

    proxy = _StoreProxy(store)
    real = store._con
    unlocked: list[str] = []

    class _Recording:
        def execute(self, sql, *args):
            if not proxy._lock._is_owned():
                unlocked.append(sql)
            return real.execute(sql, *args)

        def __getattr__(self, name):
            return getattr(real, name)

    store._con = _Recording()
    try:
        assert ep.default_embedding_config(proxy)["color"] == "predicted_class"
    finally:
        store._con = real
    assert unlocked == []


@pytest.mark.unit
def test_the_badge_counts_a_comparisons_scenes_per_project(tmp_path):
    # Regression: S0 of one project and S0 of another are two scenes, but the badge counted
    # distinct scene_key values and said "2 scenes" for a map of four.
    from bfs2.analytics.multi_store import MultiProjectDataStore
    from bfs2.analytics.workspace import project_entries

    roots = [_project(tmp_path / name, scenes=2, per_scene=20) for name in ("A", "B")]
    store = MultiProjectDataStore(project_entries(roots))
    rt = ep.EmbeddingPanelRuntime(ep.EmbeddingWiring(store=store, project_root=str(tmp_path / "cache")))
    try:
        job = rt.submit("p1", {}, FilterSpec())
        assert _wait(rt, job)["state"] == "done"
        assert rt.render_map("p1", {"key": job["key"]}, {}, None).badge == "80 objects · 4 scenes · 3 features"
    finally:
        rt.jobs.close(timeout=30)
        store.close()


def _second_classifier_run(root: Path) -> None:
    """``run2``: run1's predictions with interphase and apoptotic swapped."""
    calls = pd.read_csv(root / "classifier_predictions" / "run1" / "predictions.csv")
    swap = {"interphase": "apoptotic", "apoptotic": "interphase", "mitotic": "mitotic"}
    calls["predicted_class"] = calls["predicted_class"].map(swap)
    folder = root / "classifier_predictions" / "run2"
    folder.mkdir(parents=True)
    calls.to_csv(folder / "predictions.csv", index=False)


@pytest.mark.unit
def test_a_classifier_switch_keeps_a_computed_map_and_recolours_it(tmp_path, monkeypatch):
    # Follow-up 22: the map key covered the prediction files, so switching the classifier (or
    # comparing another run) dropped every computed UMAP, PaCMAP and t-SNE map back to "Press
    # Compute", although a map's coordinates depend only on the feature values and the rows.
    import sklearn.manifold

    monkeypatch.setattr(sklearn.manifold, "TSNE", _InstantTSNE)
    root = _project(tmp_path / "proj")
    _second_classifier_run(root)

    def opened(**kwargs):
        return TrackDataStore(discover_sources(root, **kwargs), use_cache=False)

    run1 = opened(predictions_name="classifier_predictions/run1")
    run2 = opened(predictions_name="classifier_predictions/run2")
    compared = opened(
        predictions_name="classifier_predictions/run2", extra_predictions_names=["classifier_predictions/run1"]
    )
    rt = ep.EmbeddingPanelRuntime(ep.EmbeddingWiring(store=run1, project_root=str(root)))
    try:
        settings = {"method": "tsne", "perplexity": 10, "color": "predicted_class"}
        job = rt.submit("p1", settings, FilterSpec(), force=True)
        assert _wait(rt, job)["state"] == "done"
        before = rt.view("p1", rt.render_map("p1", {"key": job["key"]}, settings, None).rev).frame
        for store in (run2, compared):
            rt.wiring.store = store
            assert rt.submit("p1", settings, FilterSpec(), current=job) is None  # the same map
            again = rt.submit("p1", settings, FilterSpec())
            assert again["key"] == job["key"] and not again["pending"] and rt.poll(again)["cache_hit"]
        after = rt.view("p1", rt.render_map("p1", {"key": job["key"]}, settings, None).rev).frame
        pd.testing.assert_frame_equal(after[["x", "y"]], before[["x", "y"]])
        swap = {"interphase": "apoptotic", "apoptotic": "interphase", "mitotic": "mitotic"}
        assert after["predicted_class"].tolist() == before["predicted_class"].map(swap).tolist()
    finally:
        rt.jobs.close(timeout=30)
        for store in (run1, run2, compared):
            store.close()


@pytest.mark.unit
def test_a_map_of_the_filtered_classes_is_recomputed_after_a_classifier_switch(tmp_path):
    # The other side of follow-up 22: "Embed filtered objects only" with a class filter embeds
    # rows the classifier chose, so that map must not survive a classifier switch.
    root = _project(tmp_path / "proj")
    _second_classifier_run(root)
    stores = [
        TrackDataStore(discover_sources(root, predictions_name=f"classifier_predictions/{run}"), use_cache=False)
        for run in ("run1", "run2")
    ]
    rt = ep.EmbeddingPanelRuntime(ep.EmbeddingWiring(store=stores[0], project_root=str(root)))
    try:
        spec = FilterSpec(classes=("interphase",))
        keys = {}
        for filtered in (False, True):
            for store in stores:
                rt.wiring.store = store
                cfg, columns, _ = rt.config_for({"filtered_only": filtered}, spec)
                keys[filtered, store.sources.predictions_name] = rt.jobs.key_for(cfg, columns)
        assert keys[False, "classifier_predictions/run1"] == keys[False, "classifier_predictions/run2"]
        assert keys[True, "classifier_predictions/run1"] != keys[True, "classifier_predictions/run2"]
    finally:
        rt.jobs.close(timeout=30)
        for store in stores:
            store.close()


@pytest.mark.unit
def test_two_comparisons_with_the_same_first_project_never_share_a_map(tmp_path):
    # Regression: the map key read the store's sources, which in a comparison are the FIRST
    # project's, so the map of projects A+B was served for A+C, with B's points on it.
    from bfs2.analytics.multi_store import MultiProjectDataStore
    from bfs2.analytics.workspace import project_entries

    roots = {name: _project(tmp_path / name, scenes=2, per_scene=20) for name in ("A", "B", "C")}
    ab = MultiProjectDataStore(project_entries([roots["A"], roots["B"]]))
    ac = MultiProjectDataStore(project_entries([roots["A"], roots["C"]]))
    rt = ep.EmbeddingPanelRuntime(ep.EmbeddingWiring(store=ab, project_root=str(tmp_path / "cache")))
    try:
        keys = []
        for store in (ab, ac):
            rt.wiring.store = store
            cfg, columns, _ = rt.config_for({}, FilterSpec())
            keys.append(rt.jobs.key_for(cfg, columns))
        assert keys[0] != keys[1]
    finally:
        rt.jobs.close(timeout=30)
        ab.close()
        ac.close()


@pytest.mark.unit
def test_runtime_config_errors_become_job_errors(runtime, monkeypatch):
    def bad_config(settings, spec):
        raise ValueError("bad config")

    monkeypatch.setattr(ep, "build_embedding_config", bad_config)
    assert runtime.config_for({}, None)[2] == "bad config"


@pytest.mark.unit
def test_runtime_supplies_only_the_requested_columns(runtime, store):
    seen = {}
    real = store.embedding_frame_for

    def spy(config, columns=None):
        seen["columns"] = columns
        return real(config, columns=columns)

    runtime.wiring.store = SimpleNamespace(
        embedding_frame_for=spy,
        numeric_feature_columns=store.numeric_feature_columns,
        sources=store.sources,
    )
    settings = {"features": "families", "families": ["intensity"]}
    job = runtime.submit("p1", settings, None)
    assert _wait(runtime, job)["state"] == "done"
    assert seen["columns"] == ["gpu_int_max_C1_nuclei", "gpu_int_mean_C0_nuclei"]
    cfg, columns, _ = runtime.config_for(settings, None)
    assert runtime._supply(cfg)[1] == 120


@pytest.mark.unit
def test_runtime_selection_focus_napari_and_export(runtime, store):
    job = runtime.submit("p1", {"color": "predicted_class"}, None)
    _wait(runtime, job)
    rendered = runtime.render_map("p1", {"key": job["key"]}, {"color": "predicted_class"}, None)
    view = runtime.view("p1", rendered.rev)
    picked = {"points": [{"curveNumber": 0, "pointIndex": 0}, {"curveNumber": 1, "pointIndex": 2}]}
    payload = runtime.select("p1", rendered.rev, picked)
    expected = view.frame.iloc[np.sort(view.slices.order[[0, view.slices.bounds[1][0] + 2]])]
    keys = {(r.scene_key, int(r.timepoint), int(r.object_id)) for r in expected.itertuples()}
    assert {tuple(k) for k in payload["object_keys"]} == keys
    assert len(runtime.selection_frame("p1")) == 2
    assert runtime.select("p1", "stale-rev", picked) is None and runtime.selection_frame("p1") is None

    focus = runtime.focus("p1", rendered.rev, {"points": [{"curveNumber": 0, "pointIndex": 1}]})
    assert focus["scene_key"] in {"S0", "S1", "S2"} and focus["track_id"] is None
    assert runtime.focus("p1", rendered.rev, None) is None
    assert runtime.push_focus(focus).startswith("Sent to napari: ")
    # An untracked point is focused by its label (P1-13).
    assert runtime.pushes == [(focus["scene_key"], [], 0, True, True, focus["object_id"])]
    assert runtime.push_focus(None) == ""
    runtime.wiring.push_to_napari = None
    assert runtime.push_focus(focus) == "napari is not available in this viewer."


@pytest.mark.unit
def test_runtime_push_focus_reports_a_napari_failure(runtime):
    def broken(*args, **kwargs):
        raise OSError("ipc down")

    runtime.wiring.push_to_napari = broken
    assert runtime.push_focus({"scene_key": "S0", "track_id": 3, "timepoint": 1}) == "napari: OSError: ipc down"


@pytest.mark.unit
def test_runtime_push_focus_sends_a_comparisons_composite_scene(runtime):
    # Regression: the plain scene_key reached the multi-project router, which needs
    # <dataset_id>::<scene> to pick the project, so "Show in napari" was dropped.
    focus = {"dataset_id": "L25", "scene_key": "S0", "track_id": None, "timepoint": 0, "object_id": 7}
    assert runtime.push_focus(focus) == "Sent to napari: L25::S0 · t 0 · object 7"
    assert runtime.pushes[-1] == ("L25::S0", [], 0, True, True, 7)


@pytest.mark.unit
def test_runtime_tracked_project_highlights_and_selects_tracks(tmp_path):
    root = _project(tmp_path / "tracked", tracked=True)
    store = TrackDataStore(discover_sources(root), use_cache=False)
    rt = ep.EmbeddingPanelRuntime(ep.EmbeddingWiring(store=store, project_root=str(root)))
    try:
        job = rt.submit("p1", {"unit": "track"}, None)
        assert _wait(rt, job)["state"] == "done"
        rendered = rt.render_map("p1", {"key": job["key"]}, {"color": "predicted_class"}, FilterSpec(track_ids=(1, 2)))
        assert rendered.figure.data[-1].name == "Selected"
        assert rendered.badge.startswith("120 tracks")
        payload = rt.select("p1", rendered.rev, {"points": [{"curveNumber": 0, "pointIndex": 0}]})
        assert payload["unit"] == "track" and len(payload["track_ids"]) == 1 and payload["object_keys"] == []
        # An object map of a tracked project still knows each object's track.
        objects = rt.submit("p1", {}, None)
        assert _wait(rt, objects)["state"] == "done"
        drawn = rt.render_map("p1", {"key": objects["key"]}, {}, FilterSpec(track_ids=(1,)))
        assert drawn.figure.data[-1].name == "Selected" and len(drawn.figure.data[-1].x) == 1
        picked = rt.select("p1", drawn.rev, {"points": [{"curveNumber": 0, "pointIndex": i} for i in range(5)]})
        assert len(picked["object_keys"]) == 5 and len(picked["track_ids"]) == 5
        focus = rt.focus("p1", drawn.rev, {"points": [{"curveNumber": 0, "pointIndex": 0}]})
        assert focus["track_id"] is not None
    finally:
        rt.jobs.close(timeout=30)
        store.close()


@pytest.mark.unit
def test_all_scenes_map_highlights_the_selected_track_of_its_own_scene_only(tmp_path):
    """Track ids are numbered per scene: track 1 of S0 is not track 1 of S1 or S2.

    An all-scenes map highlighted every scene's track 1 when track 1 of S0 was selected.
    """
    root = _project(tmp_path / "tracked", tracked=True, track_ids_per_scene=True)
    store = TrackDataStore(discover_sources(root), use_cache=False)
    rt = ep.EmbeddingPanelRuntime(ep.EmbeddingWiring(store=store, project_root=str(root)))
    try:
        job = rt.submit("p1", {"scope": "all"}, None)
        assert _wait(rt, job)["state"] == "done"
        drawn = rt.render_map("p1", {"key": job["key"]}, {}, FilterSpec(scene="S0", track_ids=(1,)))
        selected = drawn.figure.data[-1]
        assert selected.name == "Selected" and len(selected.x) == 1
        # With no scene picked the selection is every scene's track, as the store filters it.
        every = rt.render_map("p1", {"key": job["key"]}, {}, FilterSpec(track_ids=(1,)))
        assert len(every.figure.data[-1].x) == 3
    finally:
        rt.jobs.close(timeout=30)
        store.close()


@pytest.mark.unit
def test_runtime_view_cache_is_bounded(runtime):
    frame = pd.DataFrame({"x": [0.0], "y": [0.0]})
    slices = ep.eplots.EmbeddingSlices(np.zeros(1, dtype=np.int64), ((0, 1),), ("group",), 1)
    revs = [runtime._remember_view("p", ep._MapView("k", "object", frame, slices)) for _ in range(ep._VIEW_CACHE + 3)]
    assert runtime.view("p", revs[0]) is None and runtime.view("p", revs[-1]) is not None


@pytest.mark.unit
def test_runtime_view_cache_keeps_every_panels_current_map(runtime):
    """Redrawing one panel (colour, tab, hide) must not evict the map another panel shows.

    Its rev is what that panel's next lasso maps back through: once evicted, the lasso
    selected nothing and cleared the viewer's selection.
    """
    frame = pd.DataFrame({"x": [0.0], "y": [0.0]})
    slices = ep.eplots.EmbeddingSlices(np.zeros(1, dtype=np.int64), ((0, 1),), ("group",), 1)

    def remember(panel):
        return runtime._remember_view(panel, ep._MapView("k", "object", frame, slices))

    shown = remember("a")
    revs = [remember("b") for _ in range(ep._VIEW_CACHE + 3)]
    assert runtime.view("a", shown) is not None and runtime.view("b", revs[-1]) is not None
    assert runtime.view("b", revs[0]) is None and len(runtime._views) == ep._VIEW_CACHE
    selection = runtime.select("a", shown, {"points": [{"curveNumber": 0, "pointIndex": 0}]})
    assert selection is not None and selection["n"] == 1


@pytest.mark.unit
def test_runtime_reuses_a_manager_from_the_ctx(store, tmp_path):
    manager = EmbeddingJobManager(tmp_path / "cache", lambda cfg: (pd.DataFrame(), 0))
    rt = ep.EmbeddingPanelRuntime(ep.EmbeddingWiring(store=store, manager=manager))
    assert rt.jobs is manager
    manager.close()


@pytest.mark.unit
def test_warm_imports_loads_pca_and_plotly():
    ep.warm_imports()
    import sys

    assert "sklearn.decomposition" in sys.modules and "plotly.graph_objects" in sys.modules


# ---------------------------------------------------------------------------- Dash layout + callbacks


def _walk(component):
    yield component
    children = getattr(component, "children", None)
    if children is None:
        return
    for child in children if isinstance(children, (list, tuple)) else [children]:
        if hasattr(child, "_prop_names"):
            yield from _walk(child)


def _by_id(component) -> dict:
    out = {}
    for node in _walk(component):
        cid = getattr(node, "id", None)
        if isinstance(cid, dict):
            out[cid["type"].removeprefix("dv-embed-")] = node
        elif isinstance(cid, str):
            out[cid] = node
    return out


@pytest.mark.unit
@needs_dash
def test_panel_body_restores_saved_settings(store):
    ctx = SimpleNamespace(store=store)
    saved = {
        "method": "tsne",
        "color": "predicted_class",
        "tab": "loadings",
        "features": "custom",
        "settings_open": True,
    }
    body = ep.embedding_panel_body("e1", saved, ctx, header_extra=["MAX"])
    ids = _by_id(body)
    assert ids["method"].value == "tsne" and ids["color"].value == "predicted_class"
    assert ids["tabs"].value == "loadings" and ids["settings"].opened is True
    assert ids["custom-wrap"].style == {} and ids["families-wrap"].style == {"display": "none"}
    assert ids["tsne-wrap"].style == {} and ids["umap-wrap"].style == {"display": "none"}
    assert ids["config"].data == ep.normalize_settings(saved)
    assert [o["value"] for o in ids["unit"].data] == ["object", "site"]
    assert all(node.id["panel"] == "e1" for node in _walk(body) if isinstance(getattr(node, "id", None), dict))


@pytest.mark.unit
@needs_dash
def test_panel_body_without_ctx_uses_defaults_and_drops_unknown_values():
    body = ep.embedding_panel_body("e2", {"unit": "track", "color": "gone"})
    ids = _by_id(body)
    assert ids["unit"].value == "object" and ids["color"].value is None
    assert ids["method"].value == "pca"


@pytest.mark.unit
@needs_dash
def test_components_and_features_report():
    from dash import dcc

    comps = ep.components(None)
    assert [c.id for c in comps] == [ep.SELECTION_STORE, ep.FOCUS_STORE]
    assert all(isinstance(c, dcc.Store) for c in comps)
    report = {
        "kept": ["a", "b"],
        "n_candidates": 5,
        "rows_total": 100,
        "rows_kept": 80,
        "rows_dropped": 20,
        "rows_imputed": 3,
        "rows_missing_by_block": {"nuclei": 20},
        "category_counts": {"Size": 1, "Intensity": 1},
        "dropped": {"correlated": ["c"], "position": ["d"] * 501, "empty": []},
        "correlated_with": {"c": "a"},
    }
    text = json.dumps(ep.features_report(report).to_plotly_json(), default=str)
    assert "2 features kept of 5 candidates" in text and "20 rows (20.0%)" in text
    assert "c (~ a)" in text and "and 1 more" in text and "no nuclei features" in text
    assert "No feature report yet" in json.dumps(ep.features_report({}).to_plotly_json(), default=str)


@pytest.fixture
def dash_app(store, tmp_path):
    pytest.importorskip("dash")
    from dash import Dash, Input

    pushes: list = []
    ctx = SimpleNamespace(
        store=store,
        cfg=SimpleNamespace(project_root=str(tmp_path / "proj")),
        filter_inputs=(("classes", Input("dv-classes", "value")),),
        filter_spec_fn=lambda values: FilterSpec(classes=tuple(values.get("classes") or ())),
        push_to_napari=lambda *a, **k: pushes.append((a, k)),
    )
    app = Dash(__name__)
    assert ep.register(app, ctx) is None
    app.pushes = pushes
    yield app
    app._bfs_embedding_runtime.jobs.close(timeout=30)


def _callback(app, output_type: str, prop: str):
    """The registered closure whose FIRST output is ``output_type``'s ``prop`` (MATCH id or plain id)."""
    wanted = {f'{{"panel":["MATCH"],"type":"{output_type}"}}.{prop}', f"{output_type}.{prop}"}
    for key, spec in app.callback_map.items():
        first = key.strip(".").split("...")[0].split("@")[0]
        if first in wanted:
            return spec["callback"].__wrapped__
    raise KeyError(f"No callback writes {output_type}.{prop}; keys: {list(app.callback_map)}")


def _in(classes) -> dict:
    """A panel's input store as the clientside fan-out fills it (the fixture's one filter input)."""
    return {"ready": True, "values": {"classes": classes}}


@pytest.mark.unit
@needs_dash
def test_compute_and_map_take_only_per_panel_inputs_and_wait_for_their_store(dash_app):
    # Regression (wiring merge): _submit and _render took the app's filter Input
    # (dv-filter-state in the viewer) beside their MATCH inputs, which brings back the
    # mode-switch race ("A nonexistent object was used in an Input") for embedding panels.
    from dash import no_update

    for key, spec in dash_app.callback_map.items():
        if key.split("...")[0].strip(".") in (
            '{"panel":["MATCH"],"type":"dv-embed-job"}.data',
            '{"panel":["MATCH"],"type":"dv-embed-graph"}.figure',
        ):
            ids = [json.loads(d["id"]) for d in spec["inputs"]]
            assert all(i["panel"] == ["MATCH"] for i in ids), (key, ids)
            assert {"type": "dv-embed-in", "panel": ["MATCH"]} in ids
    fanout = dash_app.callback_map['{"panel":["ALL"],"type":"dv-embed-in"}.data']
    assert [(d["id"], d["property"]) for d in fanout["inputs"]] == [("dv-classes", "value")]
    submit = _callback(dash_app, "dv-embed-job", "data")
    settings = [ep.DEFAULT_SETTINGS[key] for key, _, _ in ep._COMPUTE_CONTROLS]
    assert _run(submit, *settings, 0, {}, None, None, ep.DEFAULT_SETTINGS) == (no_update,) * 3
    render = _callback(dash_app, "dv-embed-graph", "figure")
    assert _run(render, None, None, False, "map", {}, {}) == (no_update,) * 4


@pytest.mark.unit
def test_the_highlight_and_filtered_embedding_ignore_the_object_selection():
    # A lasso on the map writes dv-object-keys; it must not grey (or re-embed) the map it was drawn on.
    spec = FilterSpec(classes=("M",), track_ids=(3,), object_keys=(("S0", 1, 2),))
    assert ep.highlight_spec(spec, "current") == FilterSpec(classes=("M",))
    config = ep.build_embedding_config({**ep.DEFAULT_SETTINGS, "filtered_only": True}, spec)
    assert config.filter_spec == FilterSpec(classes=("M",))


def _run(fn, *args, panel="p1", trigger=None, inputs_list=None):
    from dash._callback_context import context_value
    from dash._utils import AttributeDict

    triggered = []
    if trigger is not None:
        prop_id = (
            json.dumps(trigger[0], separators=(",", ":"), sort_keys=True)
            if isinstance(trigger[0], dict)
            else trigger[0]
        )
        triggered = [{"prop_id": f"{prop_id}.{trigger[1]}", "value": 1}]
    token = context_value.set(
        AttributeDict(
            triggered_inputs=triggered,
            outputs_list=[{"id": {"type": "dv-embed-x", "panel": panel}, "property": "data"}],
            inputs_list=inputs_list or [],
        )
    )
    try:
        return fn(*args)
    finally:
        context_value.reset(token)


@pytest.mark.unit
@needs_dash
def test_register_wires_every_callback(dash_app):
    keys = " ".join(dash_app.callback_map)
    for part in ("job", "status", "graph", "scree", "selected", "download", "clicked", "settings", "config"):
        assert f'"type":"dv-embed-{part}"' in keys
    assert ep.SELECTION_STORE in keys and ep.FOCUS_STORE in keys


@pytest.mark.unit
@needs_dash
def test_registered_callbacks_compute_render_and_select(dash_app, monkeypatch):
    import sklearn.manifold
    from dash import no_update

    monkeypatch.setattr(sklearn.manifold, "TSNE", _InstantTSNE)
    rt = dash_app._bfs_embedding_runtime
    submit = _callback(dash_app, "dv-embed-job", "data")
    settings = [ep.DEFAULT_SETTINGS[key] for key, _, _ in ep._COMPUTE_CONTROLS]
    job, result, disabled = _run(submit, *settings, 0, _in([]), None, None, ep.DEFAULT_SETTINGS)
    rt.jobs.wait(job["key"], timeout=120)
    assert _run(submit, *settings, 0, _in([]), job, None, ep.DEFAULT_SETTINGS) == (no_update, no_update, no_update)
    tsne = list(settings)
    tsne[0] = "tsne"
    pending, _, stopped = _run(submit, *tsne, 0, _in([]), job, {"key": job["key"]}, ep.DEFAULT_SETTINGS)
    assert pending["pending"] and stopped is True
    compute = ({"panel": "p1", "type": "dv-embed-compute"}, "n_clicks")
    forced = _run(submit, *tsne, 1, _in([]), pending, {"key": job["key"]}, ep.DEFAULT_SETTINGS, trigger=compute)
    assert not forced[0]["pending"] and forced[0]["key"] == pending["key"]
    rt.jobs.wait(forced[0]["key"], timeout=120)
    # The PCA map again: cached, so the result is published by the submit itself.
    again = _run(submit, *settings, 0, _in([]), forced[0], {"key": forced[0]["key"]}, ep.DEFAULT_SETTINGS)
    assert again[1] == {"key": job["key"]} and again[2] is True

    poll = _callback(dash_app, "dv-embed-status", "children")
    text, value, animated, color, new_result, stop = _run(poll, 1, job, None)
    assert text.startswith("PCA · 120 objects") and new_result == {"key": job["key"]} and stop is True
    assert _run(poll, 2, job, {"key": job["key"]})[4] is no_update

    render = _callback(dash_app, "dv-embed-graph", "figure")
    fig, badge, rev, caption = _run(
        render, {"key": job["key"]}, "predicted_class", False, "map", _in(["mitotic"]), ep.DEFAULT_SETTINGS
    )
    assert badge.endswith("39 in filter") and rev
    assert _run(render, {"key": job["key"]}, None, False, "loadings", _in([]), {}) == (no_update,) * 4

    def broken(*args, **kwargs):
        raise RuntimeError("draw failed")

    real_render = rt.render_map
    rt.render_map = broken
    failed = _run(render, {"key": job["key"]}, None, False, "map", _in([]), {})
    rt.render_map = real_render
    assert failed[1:] == ("", None, "") and "draw failed" in failed[0].layout.annotations[0].text

    tabs = _callback(dash_app, "dv-embed-scree", "figure")
    out = _run(tabs, {"key": job["key"]}, "variance", "1")
    assert out[1].startswith("PC1+PC2") and out[2] is no_update
    out = _run(tabs, {"key": job["key"]}, "loadings", "2")
    assert out[0] is no_update and out[4][0]["label"] == "PC1"
    assert _run(tabs, {"key": job["key"]}, "features", None)[5] is not no_update

    select = _callback(dash_app, "dv-embed-selected", "data")
    box = {"x": [-1e9, 1e9], "y": [-1e9, 1e9]}
    payload, info, untouched = _run(select, {"points": [{"curveNumber": 1, "pointIndex": 0}], "range": box}, 0, rev)
    assert payload["n"] == 1 and info == "1 objects selected" and untouched is no_update
    # A redraw (a filter greying points) re-emits selectedData without the drawn range, often
    # empty: the user's selection stands (it used to be cleared, which emptied dv-object-keys).
    assert _run(select, {"points": []}, 0, rev) == (no_update, no_update, no_update)
    cleared = _run(select, None, 1, rev, trigger=({"panel": "p1", "type": "dv-embed-clear"}, "n_clicks"))
    assert cleared[:2] == (None, "")
    locations = [op["location"] for op in cleared[2].to_plotly_json()["operations"]]
    assert locations[:2] == [["layout", "selections"], ["layout", "selectionrevision"]]
    assert ["data", 0, "selectedpoints"] in locations

    _run(select, {"points": [{"curveNumber": 1, "pointIndex": 0}], "lassoPoints": {"x": [0], "y": [0]}}, 0, rev)
    export = _callback(dash_app, "dv-embed-download", "data")
    sent = _run(export, 1)
    assert sent["filename"] == "embedding_selection.csv" and "object_id" in sent["content"]
    assert _run(export, 0) is no_update

    focus_cb = _callback(dash_app, "dv-embed-clicked", "data")
    focus, focus_line, napari_disabled = _run(focus_cb, {"points": [{"curveNumber": 1, "pointIndex": 0}]}, rev)
    assert focus_line.startswith("Clicked: ") and napari_disabled is False
    assert _run(focus_cb, None, rev) == (no_update, no_update, no_update)
    napari = _callback(dash_app, "dv-embed-clicked-text", "children")
    assert _run(napari, 1, focus).startswith("Sent to napari") and len(dash_app.pushes) == 1
    assert _run(napari, 0, focus) is no_update


@pytest.mark.unit
@needs_dash
def test_the_loadings_callback_shows_the_clamped_pc_in_its_select(dash_app):
    # Regression (RV-embedding_panel-13): the callback replaced the PC options but never the
    # value, so a saved PC7 sat blank in a Select listing PC1-PC3 beside a PC3 chart.
    from dash import no_update

    rt = dash_app._bfs_embedding_runtime
    submit = _callback(dash_app, "dv-embed-job", "data")
    settings = [ep.DEFAULT_SETTINGS[key] for key, _, _ in ep._COMPUTE_CONTROLS]
    job, _, _ = _run(submit, *settings, 0, _in([]), None, None, ep.DEFAULT_SETTINGS)
    rt.jobs.wait(job["key"], timeout=120)
    tabs = _callback(dash_app, "dv-embed-scree", "figure")
    out = _run(tabs, {"key": job["key"]}, "loadings", "7")
    assert [p["value"] for p in out[4]] == ["1", "2", "3"] and out[6] == "3"
    assert out[2].layout.xaxis.title.text == "PC3 loading"
    assert _run(tabs, {"key": job["key"]}, "loadings", "2")[6] is no_update
    assert _run(tabs, {"key": job["key"]}, "variance", "7")[6] is no_update


@pytest.mark.unit
@needs_dash
def test_compute_retries_a_map_whose_job_failed(dash_app, store):
    """Compute after a failed job re-ran it, but the panel got no new job: the poll interval stayed
    off, so the status kept the error and the finished map was never drawn.

    The retry's load waits on ``gate`` until the poll state is asserted (W5-16): a retry that
    finished first made Compute report the map done, which is right but not what is asserted.
    """
    from dash import no_update

    rt = dash_app._bfs_embedding_runtime
    calls: list[int] = []
    gate = threading.Event()

    def flaky(config, columns=None):
        calls.append(1)
        if len(calls) == 1:
            raise OSError("the share is unavailable")
        if len(calls) == 2:
            gate.wait(timeout=60)
        return store.embedding_frame_for(config, columns=columns)

    rt.wiring.store = SimpleNamespace(
        embedding_frame_for=flaky, numeric_feature_columns=store.numeric_feature_columns, sources=store.sources
    )
    submit = _callback(dash_app, "dv-embed-job", "data")
    settings = [ep.DEFAULT_SETTINGS[key] for key, _, _ in ep._COMPUTE_CONTROLS]
    job, _, _ = _run(submit, *settings, 0, _in([]), None, None, ep.DEFAULT_SETTINGS)
    assert rt.jobs.wait(job["key"], timeout=120)["state"] == "error"
    compute = ({"panel": "p1", "type": "dv-embed-compute"}, "n_clicks")
    try:
        retry, result, interval_off = _run(
            submit, *settings, 1, _in([]), job, None, ep.DEFAULT_SETTINGS, trigger=compute
        )
        assert retry == job and result is no_update and interval_off is False
    finally:
        gate.set()
    assert rt.jobs.wait(job["key"], timeout=120)["state"] == "done" and len(calls) == 2
    poll = _callback(dash_app, "dv-embed-status", "children")
    assert _run(poll, 1, retry, None)[4] == {"key": job["key"]}
    # Without Compute, the same settings still submit nothing.
    assert _run(submit, *settings, 1, _in([]), retry, None, ep.DEFAULT_SETTINGS) == (no_update,) * 3


@pytest.mark.unit
@needs_dash
def test_panel_stores_that_feed_a_callback_start_without_data(dash_app, store):
    """A dcc.Store created with ``data=None`` writes ``data`` back when it mounts, which runs every
    callback taking it as an Input: adding a panel published its empty ``selected`` store and
    cleared the object selection another embedding panel had made."""
    from dash import dcc

    input_types = set()
    for spec in dash_app.callback_map.values():
        for dep in spec["inputs"]:
            cid = dep["id"]
            if dep["property"] == "data" and cid.startswith("{"):
                input_types.add(json.loads(cid)["type"])
    assert {"dv-embed-selected", "dv-embed-clicked", "dv-embed-job", "dv-embed-result"} <= input_types
    body = ep.embedding_panel_body("e1", None, SimpleNamespace(store=store))
    offenders = sorted(
        _id_type(c)
        for c in _components(body)
        if isinstance(c, dcc.Store)
        and _id_type(c) in input_types
        and "data" in (props := c.to_plotly_json()["props"])
        and props["data"] is None
    )
    assert offenders == []


@pytest.mark.unit
@needs_dash
def test_clearing_one_panel_keeps_the_selection_another_panel_published(dash_app):
    """Two maps side by side: a lasso on B, then Clear (or a deselect) on A, published None and
    cleared B's objects from the viewer while B still said they were selected."""
    from dash import no_update

    spec = dash_app.callback_map[f"{ep.SELECTION_STORE}.data"]
    assert [(d["id"], d["property"]) for d in spec["state"]] == [(ep.SELECTION_STORE, "data")]
    publish = _callback(dash_app, ep.SELECTION_STORE, "data")
    ids = [{"id": {"type": "dv-embed-selected", "panel": p}, "property": "data"} for p in ("a", "b")]
    from_b = {"source": "embedding", "panel": "b", "n": 2}
    clear_a = ({"panel": "a", "type": "dv-embed-selected"}, "data")
    clear_b = ({"panel": "b", "type": "dv-embed-selected"}, "data")
    assert _run(publish, [None, from_b], from_b, trigger=clear_a, inputs_list=[ids]) is no_update
    assert _run(publish, [None, None], from_b, trigger=clear_b, inputs_list=[ids]) is None
    assert _run(publish, [None, None], None, trigger=clear_a, inputs_list=[ids]) is None


@pytest.mark.unit
@needs_dash
def test_registered_ui_callbacks_visibility_toggle_persist_and_publish(dash_app):
    from dash import no_update

    visibility = _callback(dash_app, "dv-embed-families-wrap", "style")
    assert _run(visibility, "families", "umap") == (
        {},
        {"display": "none"},
        {},
        {"display": "none"},
        {},
        "auto (100,000)",
    )
    assert _run(visibility, "custom", "bogus")[5] == "auto (1,000,000)"
    toggle = _callback(dash_app, "dv-embed-settings", "opened")
    assert _run(toggle, 1, False) is True and _run(toggle, 0, True) is no_update
    persist = _callback(dash_app, "dv-embed-config", "data")
    compute = [ep.DEFAULT_SETTINGS[k] for k, _, _ in ep._COMPUTE_CONTROLS]
    display = [ep.DEFAULT_SETTINGS[k] for k, _, _ in ep._DISPLAY_CONTROLS]
    assert _run(persist, *compute, *display, ep.DEFAULT_SETTINGS) is no_update
    display[0] = "predicted_class"
    assert _run(persist, *compute, *display, ep.DEFAULT_SETTINGS)["color"] == "predicted_class"

    focus_publish = _callback(dash_app, ep.FOCUS_STORE, "data")
    focus_ids = [{"id": {"type": "dv-embed-clicked", "panel": "a"}, "property": "data"}]
    clicked = ({"panel": "a", "type": "dv-embed-clicked"}, "data")
    assert _run(focus_publish, [{"scene_key": "S1"}], trigger=clicked, inputs_list=[focus_ids]) == {"scene_key": "S1"}

    publish = _callback(dash_app, ep.SELECTION_STORE, "data")
    ids = [{"id": {"type": "dv-embed-selected", "panel": p}, "property": "data"} for p in ("a", "b")]
    trigger = ({"panel": "b", "type": "dv-embed-selected"}, "data")
    assert _run(publish, [{"n": 1}, {"n": 2}], None, trigger=trigger, inputs_list=[ids]) == {"n": 2}
    assert _run(publish, [{"n": 1}], None, inputs_list=[ids]) is no_update
    other = ({"panel": "z", "type": "dv-embed-selected"}, "data")
    assert _run(publish, [{"n": 1}, {"n": 2}], None, trigger=other, inputs_list=[ids]) is no_update


# --------------------------------------------------------------------------- viewer integration (P2-14)
@pytest.mark.unit
def test_is_drawn_selection_ignores_a_redraw_reselection():
    assert ep.is_drawn_selection(None)  # a deselect clears
    assert ep.is_drawn_selection({"points": [], "range": {"x": [0, 1], "y": [0, 1]}})
    assert ep.is_drawn_selection({"points": [], "lassoPoints": {"x": [0], "y": [0]}})
    # plotly's re-emission after a redraw carries no drawn range or lasso path.
    assert not ep.is_drawn_selection({"points": []})
    assert not ep.is_drawn_selection({"points": [{"curveNumber": 0, "pointIndex": 1}]})
    assert not ep.is_drawn_selection("junk")


@needs_dash
@pytest.mark.unit
def test_wiring_from_the_viewer_context_reads_the_filter_state(tmp_path):
    """The viewer's ctx has no filter_inputs: the panel takes the one dv-filter-state store (and dv-store-rev)."""
    from bfs2.ui.dashboard.filter_state import FILTER_STATE_ID, FilterState
    from tests.test_ui.test_dashboard_split import _context

    vctx = _context(tmp_path)
    wiring = ep.wiring_from_ctx(vctx)
    (name, dep), _store_rev = wiring.filter_inputs
    assert (name, dep.component_id, dep.component_property) == ("filter_state", FILTER_STATE_ID, "data")
    state = FilterState.from_controls(scene="S0", tracks=["100"], classes=["G1"])
    assert wiring.spec({"filter_state": state.to_store()}) == vctx.filter_spec(state)
    # Before the collector's first run the map is drawn unfiltered.
    assert wiring.spec({"filter_state": None}) == FilterSpec()
    assert wiring.project_root == str(tmp_path) and wiring.push_to_napari is vctx.push_to_napari


@needs_dash
@pytest.mark.unit
def test_the_viewer_wiring_redraws_the_panel_when_the_store_is_rebuilt(tmp_path):
    """A classifier change, a saved plate map or a compare-projects update swaps the store and
    bumps dv-store-rev without touching dv-filter-state. The panel took only the filter state, so
    it kept the old map, coloured from the old store, until a filter or a setting changed."""
    from dash import Dash

    from bfs2.ui.dashboard.plate_map_panel import STORE_REV_ID
    from tests.test_ui.test_dashboard_split import _context

    vctx = _context(tmp_path)
    inputs = {name: (dep.component_id, dep.component_property) for name, dep in ep.wiring_from_ctx(vctx).filter_inputs}
    assert inputs["store_rev"] == (STORE_REV_ID, "data")
    app = Dash(__name__)
    ep.register(app, vctx)
    try:
        fanout = app.callback_map['{"panel":["ALL"],"type":"dv-embed-in"}.data']
        assert (STORE_REV_ID, "data") in [(d["id"], d["property"]) for d in fanout["inputs"]]
    finally:
        app._bfs_embedding_runtime.jobs.close(timeout=30)


@needs_dash
@pytest.mark.unit
def test_the_viewer_offers_and_builds_an_embedding_panel(tmp_path):
    from bfs2.ui.dashboard.mode_state import addable_panel_types
    from bfs2.ui.dashboard.modes import VIEW_MODES
    from bfs2.ui.dashboard.panels import PANEL_TYPES, VALID_PANEL_MODEL_TYPES, add_panel, make_panel_wrapper
    from tests.test_ui.test_dashboard_split import _context, _layout_ids, _norm_id

    vctx = _context(tmp_path)
    assert ep.PANEL_TYPE in PANEL_TYPES and ep.PANEL_TYPE in VALID_PANEL_MODEL_TYPES
    for mode in VIEW_MODES:
        assert ep.PANEL_TYPE in addable_panel_types(mode, vctx.traits, PANEL_TYPES)
    panels, _layout = add_panel([], [], ep.PANEL_TYPE, "panel-5")
    item = make_panel_wrapper(vctx)(panels[0])
    ids = _layout_ids(item, set())
    # A non-graph body: the shared renderer, context menu and selection callbacks skip it.
    assert _norm_id({"type": "dv-embed-graph", "panel": "panel-5"}) in ids
    assert _norm_id({"type": "dv-panel-graph", "panel": "panel-5"}) not in ids
    assert _norm_id({"type": "dv-maximize", "panel": "panel-5"}) in ids
    # A saved panel restores its settings.
    saved = {**panels[0], "embedding": {"method": "tsne", "color": "predicted_class"}}
    config = next(c for c in _components(make_panel_wrapper(vctx)(saved)) if _id_type(c) == "dv-embed-config")
    assert config.data["method"] == "tsne" and config.data["color"] == "predicted_class"


def _components(node):
    """Every Dash component in a layout tree."""
    from dash.development.base_component import Component

    if isinstance(node, (list, tuple)):
        for child in node:
            yield from _components(child)
        return
    if not isinstance(node, Component):
        return
    yield node
    for prop in node._prop_names:
        value = getattr(node, prop, None)
        if isinstance(value, (Component, list, tuple)):
            yield from _components(value)


def _id_type(component) -> str | None:
    cid = getattr(component, "id", None)
    return cid.get("type") if isinstance(cid, dict) else None
