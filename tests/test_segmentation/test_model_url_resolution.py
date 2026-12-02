"""Every place that turns seg_model_nuc / seg_model_cyto into Cellpose weights accepts a URL.

Imports only modules that predate URL support, so on a tree without it these fail on behaviour,
not on a missing import. The local weights server is in tests/test_segmentation/conftest.py.
"""

from __future__ import annotations

import sys
import threading
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import pytest

import bfs2.segmentation.orchestrator as orchestrator
from bfs2.config.preflight import preflight

pytestmark = pytest.mark.unit


def _segment_input(tmp_path: Path) -> Path:
    folder = tmp_path / "in"
    folder.mkdir()
    (folder / "a.tif").write_bytes(b"")
    return folder


def test_the_orchestrator_resolves_a_url_to_its_verified_local_copy(model_cache, weights_server):
    resolved, is_custom = orchestrator._resolve_model_path(weights_server.url)
    assert is_custom and Path(resolved).is_relative_to(model_cache)
    assert Path(resolved).read_bytes() == weights_server.weights
    # Cellpose reports the file it loaded; the check compares it with the local copy, not the URL.
    orchestrator._assert_loaded_model_matches("nuclei", resolved, types.SimpleNamespace(pretrained_model=resolved))
    with pytest.raises(orchestrator.ModelDependencyError):
        orchestrator._assert_loaded_model_matches("nuclei", resolved, types.SimpleNamespace(pretrained_model="cpsam"))


def test_a_url_that_cannot_load_fails_the_run_rather_than_each_file(model_cache, weights_server):
    """A ModelDependencyError is fatal in the GUI and bfs batch; any other error retries per file,
    which for a bad pin would download the whole file again for every file."""
    with pytest.raises(orchestrator.ModelDependencyError, match="pins"):
        orchestrator._resolve_model_path(f"{weights_server.base}/models/H2B_3D_compare_cpdino#sha256={'0' * 64}")
    assert not any(model_cache.rglob("H2B_3D_compare_cpdino")), "a file that failed its pin is never cached"


def test_a_model_cache_that_cannot_be_written_fails_the_run_rather_than_each_file(model_cache, weights_server):
    """A raw OSError would read as a generic pre-load failure, and per-file loading would repeat it."""
    model_cache.parent.mkdir(parents=True)
    model_cache.write_text("a file where the cache folder goes", encoding="utf-8")
    with pytest.raises(orchestrator.ModelDependencyError, match="Cannot cache Cellpose weights"):
        orchestrator._resolve_model_path(weights_server.url)


def _csv_batch(tmp_path: Path, n: int) -> tuple[pd.DataFrame, Path]:
    """``n`` preprocessed inputs of one scene each, laid out as segment_batch_from_csv looks for them."""
    input_base = tmp_path / "preprocessed" / "Denoised"
    for i in range(n):
        (input_base / f"plate{i}_S0").mkdir(parents=True)
    return pd.DataFrame({"path": [str(tmp_path / f"plate{i}.nd2") for i in range(n)], "valid": [True] * n}), input_base


def _csv_batch_params(tmp_path: Path, **overrides: str) -> dict[str, str]:
    return {"seg_use_gpu": "False", "seg_nuclei_method": "3d_flows", "project_root": str(tmp_path), **overrides}


def test_a_csv_batch_with_nothing_left_to_segment_finishes_when_the_model_cannot_be_cached(
    model_cache, weights_server, tmp_path, monkeypatch
):
    """The model is only needed by an input that still has masks to write: an input whose masks all exist
    returns before loading one, so a pre-load that cannot cache the weights must not stop that run."""
    model_cache.parent.mkdir(parents=True)
    model_cache.write_text("a file where the cache folder goes", encoding="utf-8")
    fake_cellpose = types.SimpleNamespace(models=types.SimpleNamespace(CellposeModel=None))
    monkeypatch.setitem(sys.modules, "cellpose", fake_cellpose)
    inputs: list[str] = []

    def masks_already_written(**kwargs):
        inputs.append(kwargs["raw_path"])
        return 1

    monkeypatch.setattr(orchestrator, "run_segmentation_batch", masks_already_written)
    dataset, input_base = _csv_batch(tmp_path, 3)
    orchestrator.segment_batch_from_csv(
        dataset,
        output_base_dir=tmp_path / "segmented" / "out",
        input_base_dir=input_base,
        params=_csv_batch_params(tmp_path, seg_model_nuc=weights_server.url),
    )
    assert len(inputs) == 3


@pytest.mark.parametrize("workers", [1, 2])
def test_a_model_that_fails_to_load_for_one_csv_input_stops_the_batch(tmp_path, monkeypatch, workers):
    """A pre-load that fails for another reason falls back to loading per input. A ModelDependencyError
    there used to be filed as that input's failure, and the next input loaded the model again."""
    calls: list[str] = []
    lock = threading.Lock()
    released = threading.Event()

    class _Executor(ThreadPoolExecutor):
        def shutdown(self, wait=True, *, cancel_futures=False):
            super().shutdown(wait=False, cancel_futures=cancel_futures)
            released.set()  # the queued inputs are cancelled, or not, by now
            super().shutdown(wait=wait)

    def preload_fails(**kwargs):
        raise RuntimeError("CUDA out of memory")

    def load_fails(**kwargs):
        with lock:
            calls.append(kwargs["raw_path"])
            first = len(calls) == 1
        if workers > 1 and not first:
            released.wait(timeout=10)  # hold every worker until the run has reacted to the first failure
        raise orchestrator.ModelDependencyError("Cannot cache Cellpose weights in /models")

    monkeypatch.setattr(orchestrator, "preload_segmentation_models", preload_fails)
    monkeypatch.setattr(orchestrator, "run_segmentation_batch", load_fails)
    monkeypatch.setattr(orchestrator, "ThreadPoolExecutor", _Executor)
    dataset, input_base = _csv_batch(tmp_path, 6)
    with pytest.raises(orchestrator.ModelDependencyError, match="Cannot cache Cellpose weights"):
        orchestrator.segment_batch_from_csv(
            dataset,
            output_base_dir=tmp_path / "segmented" / "out",
            input_base_dir=input_base,
            params=_csv_batch_params(tmp_path, seg_batch_workers=str(workers)),
        )
    # Sequentially only the first input loads; in parallel each worker holds at most one more.
    assert len(calls) <= (1 if workers == 1 else workers + 1), calls


def test_built_in_names_and_local_paths_resolve_exactly_as_before(model_cache, tmp_path, monkeypatch):
    def no_fetch(value):
        raise AssertionError(f"{value!r} is not a URL")

    monkeypatch.setattr(orchestrator, "fetch_model_url", no_fetch, raising=False)
    weights = tmp_path / "nuclei" / "H2B.pth"
    weights.parent.mkdir()
    weights.write_bytes(b"w")
    missing = tmp_path / "gone.pth"
    assert orchestrator._resolve_model_path("cpsam") == ("cpsam", False)
    assert orchestrator._resolve_model_path("cpdino-vitb") == ("cpdino-vitb", False)
    assert orchestrator._resolve_model_path("") == ("", False)
    assert orchestrator._resolve_model_path(str(weights)) == (str(weights.resolve()), True)
    assert orchestrator._resolve_model_path(str(weights.parent)) == (str(weights.resolve()), True)
    assert orchestrator._resolve_model_path(str(missing)) == (str(missing.resolve()), True)
    assert orchestrator._resolve_model_path("sub/model.pt") == ("sub/model.pt", True)
    problems: list[str] = []
    for value in ("", "cpsam", "cpdino", str(weights)):
        orchestrator._validate_seg_model("nuclei", value, problems)
    assert problems == []
    orchestrator._validate_seg_model("nuclei", str(missing), problems)
    assert len(problems) == 1 and "model not found" in problems[0]
    assert not model_cache.exists()


def test_segmentation_validation_refuses_a_bad_url_before_any_work(model_cache, tmp_path, unreachable_url):
    params = {
        "seg_run_nuclei": "True",
        "seg_run_cyto": "True",
        "seg_model_nuc": unreachable_url,
        "seg_model_cyto": "https://example.org/models/w.pt#sha256=abc",
    }
    with pytest.raises(ValueError) as caught:
        orchestrator.validate_segmentation_config(params, _segment_input(tmp_path))
    message = str(caught.value)
    assert "nuclei model: Could not download Cellpose weights from" in message, message
    assert "cell model: Cellpose weights URL" in message and "64 hex" in message, message
    assert not model_cache.exists(), "the check downloads nothing"


def test_segmentation_validation_accepts_a_reachable_or_cached_url(model_cache, weights_server, tmp_path):
    params = {"seg_run_cyto": "False", "seg_model_nuc": weights_server.url}
    folder = _segment_input(tmp_path)
    orchestrator.validate_segmentation_config(params, folder)  # reachable, not yet cached
    orchestrator._resolve_model_path(weights_server.url)
    weights_server.shutdown()
    weights_server.server_close()
    orchestrator.validate_segmentation_config(params, folder)  # cached: no network needed


def test_the_setup_check_refuses_an_unreachable_model_url_for_a_compartment_that_runs(
    model_cache, unreachable_url, monkeypatch
):
    import bfs2.config.preflight as preflight_module

    monkeypatch.setattr(preflight_module, "cuda_available", lambda: True)
    params = {"seg_model_nuc": unreachable_url, "seg_run_nuclei": "True", "seg_model_cyto": "cpsam"}

    def model_errors(values):
        report = preflight(values, ["segment"], required={})
        return [i.message for i in report.issues if i.severity == "error" and "seg_model" in i.message]

    [error] = model_errors(params)
    assert error.startswith("seg_model_nuc: Could not download Cellpose weights from")
    assert model_errors({**params, "seg_run_nuclei": "False"}) == []


def test_the_label_free_seg_eval_resolves_a_url_model(model_cache, weights_server):
    from bfs2.training.labelfree_project import _resolve_existing_model

    resolved = _resolve_existing_model(weights_server.url)
    assert resolved is not None and resolved.is_relative_to(model_cache)
    assert resolved.read_bytes() == weights_server.weights


def test_the_label_free_seg_eval_resolves_only_the_compartment_it_evaluates(model_cache, tmp_path, unreachable_url):
    """An unreachable cell URL must not cost the nuclei eval (it raises once resolved)."""
    from bfs2.training.labelfree_project import discover_seg_eval_config

    nuclei = tmp_path / "nuc.ckpt"
    nuclei.touch()
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "processing_parameters.csv").write_text(
        "Parameter,Value,Stage,Description\n"
        f"seg_model_nuc,{nuclei},segment,d\nseg_model_cyto,{unreachable_url},segment,d\n",
        encoding="utf-8",
    )
    cfg = discover_seg_eval_config(tmp_path, compartment="nuclei")
    assert cfg.nuclei_model == nuclei and cfg.cell_model is None


def test_resegmentation_loads_a_url_model_from_its_cached_copy(model_cache, weights_server, monkeypatch):
    from bfs2.visualization.reseg_context import ResegContext

    class _Model:
        def __init__(self, pretrained_model, gpu):
            self.pretrained_model = pretrained_model

    fake_cellpose = types.SimpleNamespace(models=types.SimpleNamespace(CellposeModel=_Model))
    monkeypatch.setitem(sys.modules, "cellpose", fake_cellpose)
    model = ResegContext().model("nuclei", weights_server.url)
    assert Path(model.pretrained_model).is_relative_to(model_cache)
    assert Path(model.pretrained_model).read_bytes() == weights_server.weights


def test_resegmentation_never_logs_a_presigned_model_url_that_fails_to_load(
    model_cache, unreachable_url, caplog, monkeypatch
):
    from bfs2.visualization.reseg_context import ResegContext

    fake_cellpose = types.SimpleNamespace(models=types.SimpleNamespace(CellposeModel=None))
    monkeypatch.setitem(sys.modules, "cellpose", fake_cellpose)
    url = f"{unreachable_url}?X-Amz-Credential=KEYID&X-Amz-Signature=SECRET"
    settings = types.SimpleNamespace(roles=("nuclei",), role=lambda role: types.SimpleNamespace(model=url))
    caplog.set_level("DEBUG", logger="bfs2.visualization.reseg_context")
    assert ResegContext().models_for(settings) == {}, "the role that failed is left out"
    [failure] = [r for r in caplog.records if r.name == "bfs2.visualization.reseg_context"]
    assert failure.getMessage().startswith("Could not load the nuclei model") and "/models/w.pt" in failure.getMessage()
    assert "SECRET" not in failure.getMessage() and "KEYID" not in failure.getMessage()


def test_fine_tuning_refuses_a_url_as_its_base_model(model_cache):
    from bfs2.training.trainer import resolve_base_model

    with pytest.raises(ValueError, match="is a URL") as caught:
        resolve_base_model("https://example.org/models/H2B_3D_compare_cpdino", ["cpsam"])
    assert str(model_cache) in str(caught.value), "it names where segmentation caches the file"
