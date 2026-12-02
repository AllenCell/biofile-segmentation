"""Tests for per-compartment TRT engine channel derivation.

Kept out of test_trt_backbone_shapes.py deliberately: that module is gated on
``pytest.importorskip("torch")`` (trt_compile imports torch at module load),
which skips it entirely in CI. ``_trt_in_channels`` lives in the orchestrator,
which imports fine in the torch-less CI environment.
"""

from __future__ import annotations

import pytest

from bfs2.segmentation.orchestrator import _trt_in_channels


@pytest.mark.unit
def test_trt_in_channels_cyto_dino_is_two():
    """BFS cyto always evals the 2-channel (nuclei, cyto) composite on dino."""
    assert _trt_in_channels("cyto", "dino_vitl") == 2


@pytest.mark.unit
def test_trt_in_channels_derived_for_nuclei_and_cpsam():
    """Nuclei (any backbone) and cpsam cyto defer to the backbone default."""
    assert _trt_in_channels("nuclei", "dino_vitl") is None
    assert _trt_in_channels("nuclei", "sam_vitl") is None
    assert _trt_in_channels("cyto", "sam_vitl") is None
    assert _trt_in_channels("cyto", None) is None


@pytest.mark.unit
def test_trt_cache_for_builtin_is_under_project_root(tmp_path):
    """Built-in engines must cache under the project, not the working directory.

    `preload_segmentation_models` used to pass `Path.cwd()`, so the same
    built-in model re-built its engine (~40-60 s) whenever the pipeline was
    launched from a different directory, scattering ~600 MB .plan files.
    """
    from bfs2.segmentation.orchestrator import _trt_cache_for

    assert _trt_cache_for("cpdino", is_custom=False, project_root=tmp_path) == tmp_path / ".trt_cache"


@pytest.mark.unit
def test_trt_cache_for_relative_project_root_is_anchored(monkeypatch, tmp_path):
    """An empty/relative project_root must not yield a CWD-relative cache path."""
    from bfs2.segmentation.orchestrator import _trt_cache_for

    monkeypatch.chdir(tmp_path)
    cache = _trt_cache_for("cpdino", is_custom=False, project_root="")
    assert cache.is_absolute()
    assert cache == tmp_path.resolve() / ".trt_cache"


@pytest.mark.unit
def test_trt_cache_for_custom_model_sits_beside_its_weights(tmp_path):
    """Custom models keep their engine next to the weights so bundles stay self-contained."""
    from bfs2.segmentation.orchestrator import _trt_cache_for

    weights = tmp_path / "models" / "nuclei" / "my_model.ckpt"
    assert _trt_cache_for(str(weights), is_custom=True, project_root=tmp_path) == weights.parent / ".trt_cache"


@pytest.mark.unit
def test_trt_in_channels_cpsam_3d_cyto_is_two():
    """cpsam 3D cyto sees the 2-channel composite: Cellpose 4.2's 3D path never pads to 3.

    A 3-channel engine failed every cpsam 3d_flows cell segmentation under TensorRT.
    """
    assert _trt_in_channels("cyto", "sam_vitl", "3d_flows") == 2
    assert _trt_in_channels("cyto", "sam_vitl", "2d_stitched") is None


@pytest.mark.unit
def test_trt_cache_for_builtin_uses_bfs2_trt_cache_dir(monkeypatch, tmp_path):
    """In the container BFS2_TRT_CACHE_DIR (a mountable volume) replaces <project>/.trt_cache."""
    from bfs2.segmentation.orchestrator import _trt_cache_for

    monkeypatch.setenv("BFS2_TRT_CACHE_DIR", str(tmp_path / "trt"))
    cache = _trt_cache_for("cpsam", is_custom=False, project_root=tmp_path / "project")
    assert cache == tmp_path / "trt" / "segmentation"


@pytest.mark.unit
def test_trt_cache_for_custom_model_uses_a_per_weights_folder_under_bfs2_trt_cache_dir(monkeypatch, tmp_path):
    """Custom weights usually sit on the read-only models mount; their engines go to the shared cache."""
    from bfs2.segmentation.orchestrator import _trt_cache_for

    monkeypatch.setenv("BFS2_TRT_CACHE_DIR", str(tmp_path / "trt"))
    weights = tmp_path / "models" / "nuclei" / "my_model"
    weights.parent.mkdir(parents=True)
    weights.write_bytes(b"weights")
    cache = _trt_cache_for(str(weights), is_custom=True, project_root=tmp_path)
    assert cache.parent == tmp_path / "trt" / "segmentation"
    assert cache.name.startswith("my_model-")
