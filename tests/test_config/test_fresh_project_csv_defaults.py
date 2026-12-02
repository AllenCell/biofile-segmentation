"""A new project's parameter CSV carries the registry defaults; an existing one keeps its own values."""

from __future__ import annotations

import csv
import logging

import pytest

from bfs2.config._default_params import DEFAULT_PARAMS

pytestmark = pytest.mark.unit

#: The rows whose default this release changed. Each must reach every fresh CSV.
CHANGED = {"label_free_backend": "tensorrt", "seg_use_tensorrt": "True", "denoise_use_tensorrt": "True"}


def _read(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return {row["Parameter"]: row["Value"] for row in csv.DictReader(handle)}


def test_a_new_project_csv_is_the_registry(tmp_path):
    """What the GUI, the assistant, recipes and the CTC harness all write for a project with no CSV yet."""
    from bfs2.config.params_io import ensure_default_params

    path = tmp_path / "new_project" / "configs" / "processing_parameters.csv"
    loaded = ensure_default_params(path)
    written = _read(path)
    registry = {str(r["Parameter"]): str(r["Value"]) for r in DEFAULT_PARAMS}
    assert written == registry
    assert {k: loaded[k] for k in CHANGED} == {k: registry[k] for k in CHANGED} == CHANGED


def test_the_direct_cli_seed_carries_the_new_defaults(tmp_path):
    """``bfs pipeline ... --save-params-csv`` writes the defaults the run used."""
    from bfs2.cli_entry import BFS2Console

    cli = BFS2Console()
    cli._run_batch_pipeline = lambda **_kwargs: {"success": True}  # type: ignore[method-assign]
    path = tmp_path / "configs" / "processing_parameters.csv"
    assert (
        cli.pipeline(
            input_path=str(tmp_path / "input.nd2"),
            output_dir=str(tmp_path / "project"),
            stages="segment",
            channel="0",
            save_params_csv=str(path),
        )
        == 0
    )
    written = _read(path)
    assert {k: written[k] for k in CHANGED} == CHANGED


def test_an_existing_project_keeps_its_saved_backend_and_a_csv_without_the_row_is_told(tmp_path, caplog):
    """A saved value is the user's choice: loading and migrating never rewrite it. A CSV written before the row
    existed picks up the new default, and loading it says so once, with the row that keeps the old behaviour."""
    from bfs2.config import params_io

    saved = tmp_path / "saved.csv"
    saved.write_text(
        "Parameter,Value,Stage,Description\nseg_run_nuclei,True,segment,\nlabel_free_backend,pytorch,preprocessing,\n",
        encoding="utf-8",
    )
    params_io.migrate_params_csv(saved)
    assert params_io.load_params_csv(saved)["label_free_backend"] == "pytorch"

    old = tmp_path / "old.csv"
    old.write_text("Parameter,Value,Stage,Description\nseg_run_nuclei,True,segment,\n", encoding="utf-8")
    with caplog.at_level(logging.WARNING, logger="bfs2.config.params_io"):
        params_io.load_params_csv(old)
        params_io.load_params_csv(old)
    told = [r.getMessage() for r in caplog.records if "label_free_backend" in r.getMessage()]
    assert len(told) == 1 and "label_free_backend=pytorch" in told[0]
