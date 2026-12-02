"""``PreprocessRequest.timepoints`` must reach every preprocessing stage as one representation.

``bfs batch`` sets ``request.timepoints`` to a 1-based list, and the API handed that list
straight into the params dict as ``tp_range``. TIFF-folder staging parsed ``tp_range`` as a
``"start-end"`` string, could not read ``"[97, 98, ...]"``, and silently staged every frame:
on the 200-timepoint lattice series a 12-frame window staged ~100 GB it never needed.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import tifffile

from bfs2.preprocessing.denoise import format_timepoint_range


def _stitched_series(root: Path, first: int = 100, count: int = 12) -> Path:
    """A folder numbered like the externally stitched lattice export (TP100..)."""
    root.mkdir(parents=True)
    for t in range(first, first + count):
        tifffile.imwrite(
            str(root / f"stitched_TP{t}_stitched.ome.tif"),
            np.full((3, 8, 8), t, np.uint16),
            ome=True,
            metadata={"axes": "ZYX"},
        )
    return root


@pytest.mark.unit
@pytest.mark.parametrize(
    ("timepoints", "expected"),
    [
        (list(range(97, 109)), "97-108"),
        ([5], "5-5"),
        ((3, 4), "3-4"),
        ([], ""),
        (None, ""),
    ],
)
def test_format_timepoint_range_renders_the_csv_form(timepoints, expected):
    assert format_timepoint_range(timepoints) == expected


@pytest.mark.unit
@pytest.mark.parametrize("timepoints", [[1, 3], [0, 1]])
def test_format_timepoint_range_rejects_what_a_range_cannot_express(timepoints):
    """A gap or a 0-based index must fail, never widen to a range that covers more."""
    with pytest.raises(ValueError):
        format_timepoint_range(timepoints)


@pytest.mark.integration
def test_a_windowed_request_stages_only_the_window(tmp_path):
    """The `bfs batch` contract: request.timepoints=[5, 6, 7] stages T0104-T0106 and nothing else."""
    from bfs2.api import run_preprocessing
    from bfs2.types import PreprocessRequest

    acq = _stitched_series(tmp_path / "stitched")
    request = PreprocessRequest(
        input_path=acq,
        output_dir=tmp_path / "project",
        timepoints=[5, 6, 7],
        denoise=False,
        black_reference=False,
        z_attenuation=False,
    )
    result = run_preprocessing(request)

    assert result.success, result.error_message
    staged = sorted(p.name for p in (tmp_path / "project" / "preprocessed").rglob("*.tif"))
    assert staged == ["stitched_S0_C0_T0104.tif", "stitched_S0_C0_T0105.tif", "stitched_S0_C0_T0106.tif"]


@pytest.mark.unit
def test_staging_refuses_a_tp_range_it_cannot_parse(tmp_path):
    """An unreadable window used to fall back to staging every frame."""
    from bfs2.preprocessing.raw_extraction import stage_tiff_folder_to_canonical

    acq = _stitched_series(tmp_path / "stitched", count=3)
    with pytest.raises(ValueError):
        stage_tiff_folder_to_canonical(str(acq), tmp_path / "Raw", {"tp_range": "first-few"})
    assert not list((tmp_path / "Raw").rglob("*.tif"))
