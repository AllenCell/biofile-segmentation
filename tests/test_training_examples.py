"""Portable sample packs must retain real inputs, calibrated measurements and CLI routing."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
import tifffile

import bfs2.training.examples as examples_module
import bfs2.training.examples_runner as examples_runner_module
from bfs2.config._default_params import DEFAULT_PARAMS
from bfs2.config.params_io import load_params_csv, migrate_params_csv
from bfs2.plugins import builtin_plugins_dir, discover_all_plugins
from bfs2.training.examples import (
    EXAMPLE_RECIPES,
    TrainingExampleCommands,
    TrainingExamplesRequest,
    TrainingExamplesResult,
    prepare_training_examples,
)
from bfs2.training.examples_runner import _validate_inputs, dry_run_training_examples


@pytest.fixture(scope="module")
def example_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("sample packs with spaces")
    result = prepare_training_examples(TrainingExamplesRequest(root))
    assert result.success, result.errors
    return root


@pytest.mark.integration
@pytest.mark.parametrize("recipe", EXAMPLE_RECIPES)
def test_every_example_has_loadable_axes_filelist_registered_parameters_and_reference_ids(example_root, recipe):
    project = example_root / recipe
    manifest = _validate_inputs(project, recipe)
    rows = pd.read_csv(project / "paths_csv" / "file_list.csv")
    assert len(rows) == manifest["source_volumes"]
    assert rows.selected.all() and rows.scene_index.eq(0).all()
    annotations = pd.read_csv(project / "reference" / "annotations.csv")
    assert len(annotations) == len(rows) * manifest["shape_tczyx"][0] * 4
    assert not annotations.duplicated(["scene_id", "object_id", "timepoint"]).any()
    for row in rows.itertuples():
        with tifffile.TiffFile(row.path) as image:
            assert image.is_ome
            series = image.series[0]
            dims = dict(zip(series.axes, series.shape, strict=True))
            assert [dims.get(axis, 1) for axis in "TCZYX"] == manifest["shape_tczyx"]
        assert row.tp_start == 1 and row.tp_end == manifest["shape_tczyx"][0]
        assert row.channels == "0,1,2,3"
    config = project / "configs" / "processing_parameters.csv"
    values = load_params_csv(config)
    allowed = {row["Parameter"] for row in DEFAULT_PARAMS}
    allowed |= {f"ch{i}_name" for i in range(4)}
    plugins = discover_all_plugins(builtin_plugins_dir())
    allowed |= {p.csv_key(w.key) for p in plugins.values() for w in p.get_widgets()}
    assert set(values) <= allowed
    assert float(values["voxel_xy_um"]) == 0.5 and float(values["voxel_z_um"]) == 1
    assert values["feature_use_gpu"] == "False"
    before = config.read_bytes()
    migrate_params_csv(config)
    assert config.read_bytes() == before, "Batch import must not invalidate example checksums"
    _validate_inputs(project, recipe)


@pytest.mark.integration
def test_preparation_is_reproducible_and_refuses_to_overwrite(example_root, tmp_path):
    recipe = "fixed-cell-immunostain"
    result = prepare_training_examples(TrainingExamplesRequest(tmp_path, recipe))
    assert result.success
    first = json.loads((example_root / recipe / "example.json").read_text())
    second = json.loads((tmp_path / recipe / "example.json").read_text())

    def image_hashes(manifest):
        return {f["path"]: f["sha256"] for f in manifest["files"] if f["path"].endswith(".tif")}

    assert image_hashes(first) == image_hashes(second)
    marker = tmp_path / recipe / "user-notes.txt"
    marker.write_text("keep my work")
    blocked = prepare_training_examples(TrainingExamplesRequest(tmp_path, recipe))
    assert not blocked.success and "already exists" in blocked.errors[0]
    assert marker.read_text() == "keep my work"


@pytest.mark.integration
def test_changed_input_fails_before_any_stage_runs(tmp_path):
    recipe = "fixed-cell-immunostain"
    assert prepare_training_examples(TrainingExamplesRequest(tmp_path, recipe)).success
    source = next((tmp_path / recipe / "input").rglob("*.tif"))
    source.write_bytes(b"not the reference image")
    result = dry_run_training_examples(TrainingExamplesRequest(tmp_path, recipe))
    assert not result.success
    report = json.loads(result.report_path.read_text())
    assert report["recipes"][0]["steps"] == []
    assert "Example asset changed" in result.errors[0]


@pytest.mark.unit
def test_unknown_recipe_cannot_escape_output_directory(tmp_path):
    with pytest.raises(ValueError, match="Unknown recipe"):
        TrainingExamplesRequest(tmp_path, "../other-project")


@pytest.mark.unit
def test_sample_catalog_matches_all_recipe_presets():
    root = Path(__file__).resolve().parents[1]
    assert set(EXAMPLE_RECIPES) == {p.stem for p in (root / "docs/workflows/training/configs").glob("*.csv")}


@pytest.mark.integration
@pytest.mark.slow
def test_actual_cli_prepare_and_dry_run_with_spaces(tmp_path):
    """Exercise Fire routing and the actual public CPU pipeline, without mocks."""
    import subprocess
    import sys

    root = tmp_path / "portable example data"
    recipe = "40x-spinning-disk-seg-track"
    for command in ("prepare", "dry-run"):
        completed = subprocess.run(
            [sys.executable, "-m", "bfs2.cli_entry", "examples", command, str(root), "--recipe", recipe],
            capture_output=True,
            text=True,
            timeout=900,
        )
        assert completed.returncode == 0, completed.stdout + completed.stderr
    report = json.loads((root / f"dry_run_{recipe}.json").read_text())
    assert report["success"]
    assert any("no identity switches" in check for check in report["recipes"][0]["checks"])
    assert report["recipes"][0]["not_run"]
    _validate_inputs(root / recipe, recipe)


@pytest.mark.integration
def test_fixed_cell_immunostain_dry_run_runs_in_the_default_ci_selection(tmp_path):
    """Keep one whole example dry run inside CI's default marker selection.

    The ten-recipe end-to-end test above is marked ``slow`` and CI runs
    ``-m "not slow"``, so CI executed no example dry run at all: the generator,
    the ``bfs examples`` Fire routing, and the preprocess+features pipeline the
    recipes document were entirely unexercised there.

    ``fixed-cell-immunostain`` is the cheapest complete recipe -- its dry run is
    ``preprocess,features`` plus verification, with no tracking, classification,
    plugin, postprocess or training stage -- and needs only
    tifffile/numpy/pandas/scipy, all pinned in
    ``install/requirements/requirements-ci.txt``.

    Scope, stated so this is not mistaken for more than it is: CI installs no
    CuPy, so this cannot catch the device-gating class of bug that made four
    recipes fail on a CPU-only host with CuPy installed (#751) -- there the
    flags are false either way, and this recipe runs no tracking at all. What it
    does catch is a broken generator or manifest, a CLI/Fire routing regression,
    and feature extraction returning the wrong values or an identity-only table.
    """
    import subprocess
    import sys

    recipe = "fixed-cell-immunostain"
    root = tmp_path / "examples"
    for command in ("prepare", "dry-run"):
        completed = subprocess.run(
            [sys.executable, "-m", "bfs2.cli_entry", "examples", command, str(root), "--recipe", recipe],
            capture_output=True,
            text=True,
            timeout=600,
        )
        assert completed.returncode == 0, completed.stdout + completed.stderr

    report = json.loads((root / f"dry_run_{recipe}.json").read_text(encoding="utf-8"))
    assert report["success"]
    (entry,) = report["recipes"]
    assert entry["status"] == "passed"
    # The measurements themselves, not merely a zero exit: this is the assertion
    # that would have caught the silently ID-only feature table.
    assert any("all four channel means and physical volumes" in check for check in entry["checks"])
    assert entry["not_run"]
    _validate_inputs(root / recipe, recipe)


@pytest.mark.unit
def test_examples_prepare_wrapper_success_returns_zero_and_names_the_project(tmp_path, capsys):
    root = tmp_path / "wrapper output with spaces"
    recipe = "fixed-cell-immunostain"
    assert TrainingExampleCommands().prepare(str(root), recipe) == 0
    out, err = capsys.readouterr()
    assert f"Prepared: {root / recipe}" in out
    assert err == ""
    assert (root / recipe / "example.json").is_file()


@pytest.mark.unit
def test_examples_prepare_wrapper_existing_project_returns_nonzero_with_error(tmp_path, capsys):
    root = tmp_path / "wrapper output with spaces"
    recipe = "fixed-cell-immunostain"
    (root / recipe).mkdir(parents=True)
    assert TrainingExampleCommands().prepare(str(root), recipe) != 0
    out, err = capsys.readouterr()
    assert "Prepared:" not in out
    assert f"Error: Choose a fresh output directory; already exists: {root / recipe}\n" in err


@pytest.mark.unit
def test_examples_prepare_wrapper_write_failure_returns_nonzero_with_error(tmp_path, capsys, monkeypatch):
    def fail_write(project, recipe):
        raise OSError("disk full")

    monkeypatch.setattr(examples_module, "_write_project", fail_write)
    root = tmp_path / "wrapper output with spaces"
    assert TrainingExampleCommands().prepare(str(root), "fixed-cell-immunostain") != 0
    err = capsys.readouterr().err
    assert "Error: fixed-cell-immunostain: disk full; prepare again in a fresh directory." in err


@pytest.mark.unit
def test_examples_dry_run_wrapper_success_returns_zero_and_prints_report(tmp_path, capsys, monkeypatch):
    root = tmp_path / "wrapper output with spaces"
    report = root / "dry_run_fixed-cell-immunostain.json"
    seen = []

    def fake_dry_run(request):
        seen.append(request)
        return TrainingExamplesResult(True, projects=[request.output_dir / request.recipe], report_path=report)

    monkeypatch.setattr(examples_runner_module, "dry_run_training_examples", fake_dry_run)
    assert TrainingExampleCommands().dry_run(str(root), "fixed-cell-immunostain") == 0
    out, err = capsys.readouterr()
    assert f"Report: {report}" in out
    assert err == ""
    assert seen[0].output_dir == root.resolve() and seen[0].recipe == "fixed-cell-immunostain"


@pytest.mark.unit
def test_examples_dry_run_wrapper_missing_project_returns_nonzero_with_error(tmp_path, capsys):
    """No neural stage runs: input validation fails before any batch stage starts."""
    root = tmp_path / "wrapper output with spaces"
    recipe = "fixed-cell-immunostain"
    assert TrainingExampleCommands().dry_run(str(root), recipe) != 0
    out, err = capsys.readouterr()
    assert f"Report: {root / f'dry_run_{recipe}.json'}" in out
    assert f"Error: {recipe}:" in err
    assert "example.json" in err
    report = json.loads((root / f"dry_run_{recipe}.json").read_text(encoding="utf-8"))
    assert report["success"] is False and report["recipes"][0]["steps"] == []
