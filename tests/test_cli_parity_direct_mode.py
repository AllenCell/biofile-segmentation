"""Tests for Fix C — cli_parity direct-mode bugs 8b / 8c / 8d.

Issue #8 reported three direct-mode failures that the `bfs2-cli segment`
subcommand exhibited even with valid inputs:

* **8b**: ``--input_path <dir>`` was ignored when ``--params_csv`` was supplied
  even though the path pointed at a canonical-layout preprocessed folder.
* **8c**: ``--channel "0"`` triggered Fire's int coercion and tripped
  ``if not channel:``, mistaking a valid channel-0 selection for an empty value.
* **8d**: cli_parity set ``seg_flow_threshold`` but cli.py read
  ``seg_nuclei_flow_threshold`` → ``Headless mode now requires explicit CSV
  values`` error in direct mode.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest


def _make_canonical_dir(tmp_path: Path) -> Path:
    """Canonical-layout scene directory with one *_C0_T*.tif file."""
    canonical = tmp_path / "preprocessed" / "Raw_AttenuationCorrected"
    scene = canonical / "sample_S0"
    scene.mkdir(parents=True)
    (scene / "sample_S0_C0_T0001.tif").touch()
    return canonical


@pytest.mark.unit
def test_segment_channel_string_zero_is_accepted(tmp_path):
    """`--channel "0"` must not trip the truthy guard introduced for ints from Fire."""
    from bfs2.cli_parity import CSVParityBFS2CLI

    cli = CSVParityBFS2CLI()
    # No params_csv → direct mode. Fire would coerce "0" → int 0; the new guard
    # treats int 0 as a valid channel and falls through to the real run path.
    with patch.object(cli, "_run_direct_cli", return_value=0) as mock_run:
        exit_code = cli.segment(
            input_path=str(tmp_path),
            channel=0,  # simulate Fire coercion
            gpu=False,
            use_3d=True,
        )
    assert exit_code == 0
    assert mock_run.called


@pytest.mark.unit
def test_segment_input_path_overrides_params_csv_resolver(tmp_path, monkeypatch):
    """`--input_path <canonical-dir>` + `--params_csv` skips _run_from_params_csv."""
    from bfs2.cli_parity import CSVParityBFS2CLI

    canonical = _make_canonical_dir(tmp_path)
    params_csv_path = tmp_path / "params.csv"
    params_csv_path.write_text("Parameter,Value,Stage,Description\nseg_run_nuclei,true,segment,Run nuclei\n")

    # Stub load_params_csv so we don't depend on the full CSV machinery.
    monkeypatch.setattr("bfs2.cli_parity.load_params_csv", lambda _p: {"seg_run_nuclei": "true"})

    cli = CSVParityBFS2CLI()
    with (
        patch.object(cli, "_run_from_params_csv", return_value=99) as resolver,
        patch.object(cli, "_run_direct_cli", return_value=0) as direct,
    ):
        exit_code = cli.segment(
            input_path=str(canonical),
            params_csv=str(params_csv_path),
            gpu=False,
        )
    assert exit_code == 0
    # Escape hatch was taken — direct path used, resolver skipped.
    assert direct.called
    assert not resolver.called


@pytest.mark.unit
def test_segment_params_csv_without_input_path_uses_resolver(tmp_path, monkeypatch):
    """The escape hatch must NOT fire when input_path is empty — preserve old behavior."""
    from bfs2.cli_parity import CSVParityBFS2CLI

    params_csv_path = tmp_path / "params.csv"
    params_csv_path.write_text("Parameter,Value,Stage,Description\nseg_run_nuclei,true,segment,Run nuclei\n")

    cli = CSVParityBFS2CLI()
    with (
        patch.object(cli, "_run_from_params_csv", return_value=0) as resolver,
        patch.object(cli, "_run_direct_cli", return_value=0) as direct,
    ):
        exit_code = cli.segment(
            params_csv=str(params_csv_path),
            gpu=False,
        )
    assert exit_code == 0
    assert resolver.called
    assert not direct.called


@pytest.mark.unit
def test_segment_direct_mode_populates_seg_nuclei_thresholds(tmp_path, monkeypatch):
    """Direct mode must set seg_nuclei_* names; cli.py:1866 reads those, not the bare names."""
    from bfs2.cli_parity import CSVParityBFS2CLI

    cli = CSVParityBFS2CLI()
    captured: dict[str, dict] = {}

    def _capture(*, input_path, output_dir, stages, params, gpu, verbose, save_params_csv="", **_):
        captured["params"] = params
        return 0

    monkeypatch.setattr(cli, "_run_direct_cli", _capture)
    cli.segment(
        input_path=str(tmp_path),
        channel="0",  # a name that matches no channel now raises instead of being ignored
        gpu=False,
        flow_threshold=0.5,
        cellprob_threshold=0.2,
        min_size=50,
    )

    params = captured["params"]
    assert params["seg_nuclei_flow_threshold"] == "0.5"
    assert params["seg_nuclei_cellprob_threshold"] == "0.2"
    assert params["seg_nuclei_min_size"] == "50"
    # stitch threshold gets a sensible default in direct mode
    assert "seg_nuclei_stitch_threshold" in params
