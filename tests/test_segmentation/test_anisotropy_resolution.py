"""Headless segmentation must derive `anisotropy_ratio` when the CSV cell is blank.

`anisotropy_ratio` ships with an empty default, so `require_param_float` aborted the
segment stage on any project where the ratio was never written — even though the
value is recoverable from `voxel_z_um / voxel_xy_um`. `resolve_anisotropy_ratio` is
the shared resolver the adapters already use; it raises an actionable error only when
no sampling is available at all.
"""

from __future__ import annotations

import pytest

from bfs2.config.voxel_sampling import resolve_anisotropy_ratio


@pytest.mark.unit
def test_derives_ratio_from_voxel_sizes_when_ratio_is_blank():
    params = {"anisotropy_ratio": "", "voxel_xy_um": "0.13", "voxel_z_um": "0.39"}
    assert resolve_anisotropy_ratio(params) == pytest.approx(3.0)


@pytest.mark.unit
def test_derives_ratio_when_the_key_is_absent_entirely():
    params = {"voxel_xy_um": "0.25", "voxel_z_um": "1.0"}
    assert resolve_anisotropy_ratio(params) == pytest.approx(4.0)


@pytest.mark.unit
def test_explicit_ratio_is_honoured_alongside_voxel_xy():
    params = {"anisotropy_ratio": "2.5", "voxel_xy_um": "0.2"}
    assert resolve_anisotropy_ratio(params) == pytest.approx(2.5)


@pytest.mark.unit
def test_voxel_derived_ratio_wins_over_an_explicit_one():
    """Same precedence the segmentation orchestrator already applies, so the CLI and
    the in-process path can never disagree about Z anisotropy for one params dict."""
    params = {"anisotropy_ratio": "99", "voxel_xy_um": "0.1", "voxel_z_um": "0.5"}
    assert resolve_anisotropy_ratio(params) == pytest.approx(5.0)


@pytest.mark.unit
def test_raises_actionable_error_when_no_sampling_is_available():
    with pytest.raises(ValueError) as exc:
        resolve_anisotropy_ratio({"anisotropy_ratio": "", "voxel_xy_um": "", "voxel_z_um": ""})
    message = str(exc.value)
    assert "voxel_xy_um" in message and "voxel_z_um" in message


@pytest.mark.unit
def test_cli_segment_block_no_longer_requires_anisotropy_ratio():
    """Guard: `anisotropy_ratio` must not reappear as an unconditional require_param
    on the segment stage, or blank-cell projects abort again."""
    from bfs2.tuning.analyze import discover_required_params

    segment_required = discover_required_params()["segment"]
    assert "anisotropy_ratio" not in segment_required
