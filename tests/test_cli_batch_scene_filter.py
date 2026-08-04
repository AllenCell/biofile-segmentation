"""Scene filtering and compartment wiring for the project-scoped stages.

Once features/track run once for the whole project they see every scene present on
disk, including positions from earlier runs. `_batch_selected_scene_keys` derives the
filter from the post-shard, post-`selected` file_infos — the same set of scenes this
invocation actually covers.

`_feature_compartments` closes the other GUI gap: batch never passed `compartments`,
so `params_adapter` defaulted to `["nuclei"]` and a user who selected nuclei + cell in
the GUI silently got nuclei only headless.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from bfs2.cli import _batch_selected_scene_keys, _feature_compartments


def _info(stem: str, scene: str | None) -> dict:
    params = {} if scene is None else {"scene": scene}
    return {"stem": stem, "params": params}


@pytest.mark.unit
def test_scene_keys_derived_from_stem_and_scene():
    infos = [_info("plate", "0"), _info("plate", "1"), _info("plate", "2")]
    assert _batch_selected_scene_keys(infos) == ["plate_S0", "plate_S1", "plate_S2"]


@pytest.mark.unit
def test_scene_keys_handle_integer_valued_floats():
    """pandas reads an int column with NaNs as float, so '0.0' must map to _S0."""
    assert _batch_selected_scene_keys([_info("plate", "0.0")]) == ["plate_S0"]


@pytest.mark.unit
def test_scene_keys_are_none_when_a_row_has_no_scene():
    """None means "no filter" — the same contract as get_selected_scene_keys."""
    assert _batch_selected_scene_keys([_info("a", "0"), _info("b", None)]) is None


@pytest.mark.unit
@pytest.mark.parametrize("scene", ["all", "0-3", "", "   "])
def test_scene_keys_are_none_for_unparseable_scene_values(scene):
    assert _batch_selected_scene_keys([_info("plate", scene)]) is None


@pytest.mark.unit
def test_scene_keys_deduplicate_across_rows():
    infos = [_info("plate", "1"), _info("plate", "1"), _info("plate", "0")]
    assert _batch_selected_scene_keys(infos) == ["plate_S0", "plate_S1"]


@pytest.mark.unit
def test_compartments_none_without_configured_mask_sets():
    """Lets params_adapter apply its ["nuclei"] default."""
    project = Path("/proj")
    assert _feature_compartments(project, project / "segmented" / "V", []) is None


@pytest.mark.unit
def test_compartments_keep_every_configured_mask_set(tmp_path):
    project = tmp_path / "proj"
    variant = project / "segmented" / "Raw_3d_flows"
    variant.mkdir(parents=True)
    mask_sets = [
        ("segmented/Raw_3d_flows", "*_cp_masks.tif", "nuclei"),
        ("segmented/Raw_3d_flows_cell", "*_cell.tif", "cell"),
    ]

    compartments = _feature_compartments(project, variant, mask_sets)

    assert compartments is not None
    assert [c["label"] for c in compartments] == ["nuclei", "cell"]
    assert compartments[1]["dir"] == "segmented/Raw_3d_flows_cell"
    assert compartments[1]["pattern"] == "*_cell.tif"


@pytest.mark.unit
def test_primary_is_the_mask_set_that_names_masks_dir_not_the_first(tmp_path):
    """A nuclei-only segment run against a [cell, nuclei] config previously measured the
    nuclei masks twice, one of them labelled "cell"."""
    project = tmp_path / "proj"
    variant = project / "segmented" / "Raw_3d_flows"
    variant.mkdir(parents=True)
    mask_sets = [
        ("segmented/Raw_3d_flows_cell", "*_cell.tif", "cell"),
        ("segmented/Raw_3d_flows", "*_cp_masks.tif", "nuclei"),
    ]

    compartments = _feature_compartments(project, variant, mask_sets)

    assert compartments is not None
    assert compartments[0] == {"dir": "segmented/Raw_3d_flows", "pattern": "*_cp_masks.tif", "label": "nuclei"}
    assert [c["label"] for c in compartments] == ["nuclei", "cell"]


@pytest.mark.unit
def test_primary_compartment_dir_is_the_relative_form_of_masks_dir(tmp_path):
    """batch_processor._resolve_comp_masks_dir_for infers the project root by walking
    masks_dir up len(compartments[0]["dir"].parts) levels, so a primary entry that
    disagrees with the dir actually passed resolves every secondary to a bad path."""
    project = tmp_path / "proj"
    variant = project / "segmented" / "Raw_3d_flows"
    variant.mkdir(parents=True)
    # A stale CSV entry pointing at a per-scene dir must not become compartments[0].
    mask_sets = [
        ("segmented/Raw_3d_flows/plate_S0", "*_cp_masks.tif", "nuclei"),
        ("segmented/Raw_3d_flows_cell", "*_cell.tif", "cell"),
    ]

    compartments = _feature_compartments(project, variant, mask_sets)

    assert compartments is not None
    assert compartments[0]["dir"] == "segmented/Raw_3d_flows"
    # The primary's pattern/label still come from the CSV entry.
    assert compartments[0]["pattern"] == "*_cp_masks.tif"
    assert compartments[0]["label"] == "nuclei"
    # Walking up the primary's parts must land back on the project root.
    root = variant
    for _ in Path(compartments[0]["dir"]).parts:
        root = root.parent
    assert root == project


@pytest.mark.unit
def test_blank_compartment_label_falls_back_to_nuclei(tmp_path):
    project = tmp_path / "proj"
    variant = project / "segmented" / "V"
    variant.mkdir(parents=True)
    compartments = _feature_compartments(project, variant, [("segmented/V", "*.tif", "")])
    assert compartments is not None
    assert compartments[0]["label"] == "nuclei"
