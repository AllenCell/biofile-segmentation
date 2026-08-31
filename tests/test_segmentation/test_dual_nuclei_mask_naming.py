"""Dual nuclei masks are named after the primary nuclei channel.

Segmentation runs one pass on the synthetic merged channel, but only one mask
stack is needed downstream, so it is written under the *primary* nuclei
channel's token. Tracking, features and classification then resolve masks
through ``nuclei_channel_index`` exactly as in a single-nuclei run.
"""

from __future__ import annotations

import pytest

from bfs2.segmentation.channel_utils import nuclei_mask_stem

_STEM_MERGED = "exp_C11_49_S0_C3_T0001"
_STEM_PRIMARY = "exp_C11_49_S0_C0_T0001"


def _dual_params(**overrides: str) -> dict[str, str]:
    """Params for a 3-channel dual nuclei run (primary C0, secondary C2, merged C3)."""
    params = {
        "nuclei_merge_enabled": "True",
        "nuclei_channel_index": "0",
        "nuclei_channel_index_secondary": "2",
        "channel_count": "3",
    }
    params.update(overrides)
    return params


@pytest.mark.unit
def test_nuclei_mask_stem_renames_merged_channel_to_primary() -> None:
    """The merged channel's mask is written under the primary channel's token."""
    assert nuclei_mask_stem(_STEM_MERGED, _dual_params()) == _STEM_PRIMARY


@pytest.mark.unit
def test_nuclei_mask_stem_leaves_single_nuclei_runs_untouched() -> None:
    """Without dual nuclei mode the input stem is used verbatim."""
    assert nuclei_mask_stem(_STEM_PRIMARY, {"nuclei_channel_index": "0"}) == _STEM_PRIMARY


@pytest.mark.unit
def test_nuclei_mask_stem_ignores_non_merged_channels() -> None:
    """A cytoplasm (or any other) channel stem must not be rewritten."""
    cyto_stem = "exp_C11_49_S0_C1_T0001"
    assert nuclei_mask_stem(cyto_stem, _dual_params()) == cyto_stem


@pytest.mark.unit
def test_nuclei_mask_stem_preserves_well_token() -> None:
    """Only the channel token is rewritten — a row-C well name must survive."""
    assert nuclei_mask_stem("049_3500008817_C11_49_S0_C3_T0007", _dual_params()).startswith(
        "049_3500008817_C11_49_S0_C0"
    )


@pytest.mark.unit
def test_nuclei_mask_stem_handles_stem_without_channel_token() -> None:
    """A stem carrying no channel token is returned unchanged."""
    assert nuclei_mask_stem("scene_001", _dual_params()) == "scene_001"


def _write(path) -> None:
    """Create an empty placeholder file, parents included."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")


@pytest.mark.unit
def test_skip_if_exists_skips_dual_nuclei_run_with_primary_named_mask(tmp_path) -> None:
    """A merged-channel input is skipped when the primary-named mask already exists.

    Skip-if-exists predicts the mask filename from the input filename, so it has to
    apply the same rename segmentation does — otherwise a dual nuclei run looks
    entirely unsegmented and redoes every timepoint.
    """
    from bfs2.segmentation.orchestrator import _filter_skip_if_exists

    scene_in = tmp_path / "in" / "exp_S0"
    merged_input = scene_in / "exp_S0_C3_T0001.tif"
    _write(merged_input)
    _write(tmp_path / "out" / "_S0" / "exp_S0_C0_T0001_cp_masks.tif")

    nuclei_out, _, skipped = _filter_skip_if_exists(
        nuclei_files=[merged_input],
        cyto_files=[],
        output_dir=tmp_path / "out",
        run_cyto=False,
        params=_dual_params(),
    )

    assert nuclei_out == []
    assert skipped == [("_S0", 1)]


@pytest.mark.unit
def test_skip_if_exists_keeps_dual_nuclei_run_without_mask(tmp_path) -> None:
    """With no mask on disk the merged-channel input is still queued."""
    from bfs2.segmentation.orchestrator import _filter_skip_if_exists

    merged_input = tmp_path / "in" / "exp_S0" / "exp_S0_C3_T0001.tif"
    _write(merged_input)

    nuclei_out, _, skipped = _filter_skip_if_exists(
        nuclei_files=[merged_input],
        cyto_files=[],
        output_dir=tmp_path / "out",
        run_cyto=False,
        params=_dual_params(),
    )

    assert nuclei_out == [merged_input]
    assert skipped == []


@pytest.mark.unit
def test_skip_if_exists_does_not_rename_cyto_masks(tmp_path) -> None:
    """The cytoplasm side keeps its own channel token in dual nuclei mode."""
    from bfs2.segmentation.orchestrator import _filter_skip_if_exists

    scene_in = tmp_path / "in" / "exp_S0"
    merged_input = scene_in / "exp_S0_C3_T0001.tif"
    cyto_input = scene_in / "exp_S0_C1_T0001.tif"
    _write(merged_input)
    _write(cyto_input)
    _write(tmp_path / "out" / "_S0" / "exp_S0_C0_T0001_cp_masks.tif")
    _write(tmp_path / "out" / "_S0" / "exp_S0_C1_T0001_cp_masks.tif")

    nuclei_out, cyto_out, skipped = _filter_skip_if_exists(
        nuclei_files=[merged_input],
        cyto_files=[cyto_input],
        output_dir=tmp_path / "out",
        run_cyto=True,
        params=_dual_params(cyto_channel_index="1"),
    )

    assert (nuclei_out, cyto_out) == ([], [])
    assert skipped == [("_S0", 1)]


@pytest.mark.unit
def test_skip_if_exists_single_nuclei_unchanged(tmp_path) -> None:
    """Single-nuclei runs keep predicting the mask name from the input stem."""
    from bfs2.segmentation.orchestrator import _filter_skip_if_exists

    nuc_input = tmp_path / "in" / "exp_S0" / "exp_S0_C0_T0001.tif"
    _write(nuc_input)
    _write(tmp_path / "out" / "_S0" / "exp_S0_C0_T0001_cp_masks.tif")

    nuclei_out, _, skipped = _filter_skip_if_exists(
        nuclei_files=[nuc_input],
        cyto_files=[],
        output_dir=tmp_path / "out",
        run_cyto=False,
        params={"nuclei_channel_index": "0"},
    )

    assert nuclei_out == []
    assert skipped == [("_S0", 1)]
