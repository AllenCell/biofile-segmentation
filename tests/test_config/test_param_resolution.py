"""The rules BFS2 uses to derive parameters from other parameters and from the input's metadata."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from bfs2.config._default_params import DEFAULT_PARAMS
from bfs2.config.param_resolution import (
    PARAM_DEPENDENCIES,
    DerivedParam,
    channel_metadata_updates,
    label_free_channel_indices,
    label_free_channel_updates,
    label_free_in_use,
    metadata_plane_count,
    plane_count_method_updates,
    resolve_dependent_params,
    ui_metadata,
)

pytestmark = pytest.mark.unit

DEFAULTS = {row["Parameter"]: row["Value"] for row in DEFAULT_PARAMS}
META = {"channels": ["BF", "H2B"], "num_channels": 2, "voxel_size_x_um": 0.2, "voxel_size_z_um": 0.5}


def test_label_free_channel_indices_are_the_slots_above_the_acquired_channels():
    assert label_free_channel_indices(3) == (3, 4)


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        ({}, False),
        ({"label_free_enabled": "True"}, True),
        ({"crop_use_label_free": "true"}, True),
        ({"seg_nuclei_input_source": "Label-Free"}, True),
        ({"seg_nuclei_input_source": "Label-Free", "seg_run_nuclei": "False"}, False),
        ({"seg_cell_input_source": "Label Free"}, False),
        ({"seg_cell_input_source": "Label Free", "seg_run_cyto": "True"}, True),
    ],
)
def test_label_free_in_use_follows_every_step_that_makes_or_reads_it(changes, expected):
    assert label_free_in_use({**DEFAULTS, **changes}) is expected


def test_label_free_channel_updates_follow_the_count_and_keep_set_values_when_asked():
    params = {"channel_count": "2", "lf_nuclei_channel_index": "7", "lf_cell_channel_index": ""}
    assert label_free_channel_updates(params, only_blank=True) == {"lf_cell_channel_index": "3"}
    assert label_free_channel_updates(params, only_blank=False) == {
        "lf_nuclei_channel_index": "2",
        "lf_cell_channel_index": "3",
    }


@pytest.mark.parametrize("count", ["", "0", "x"])
def test_label_free_channel_updates_change_nothing_while_the_count_is_unknown(count):
    # Index 0 would name a real acquired channel.
    assert label_free_channel_updates({"channel_count": count}, only_blank=False) == {}


def test_channel_metadata_updates_copy_names_and_clear_slots_past_the_count():
    updates = channel_metadata_updates({"channels": ["BF", "H2B"], "num_channels": 2})
    assert updates["channel_count"] == "2"
    assert (updates["ch0_name"], updates["ch1_name"], updates["ch2_name"], updates["ch3_name"]) == ("BF", "H2B", "", "")
    assert json.loads(updates["channel_name_map"]) == {"C0": "BF", "C1": "H2B"}
    assert channel_metadata_updates(None) == {}
    assert channel_metadata_updates({"channels": [], "num_channels": 0}) == {}


def test_ui_metadata_matches_the_load_data_dict():
    image = SimpleNamespace(
        channel_names=["A"],
        n_channels=1,
        n_timepoints=4,
        voxel_size_x_um=0.1,
        voxel_size_y_um=0.1,
        voxel_size_z_um=0.3,
        time_interval_ms=60000.0,
        dims="TCZYX",
        shape=(4, 1, 7, 64, 64),
    )
    assert ui_metadata(image) == {
        "channels": ["A"],
        "num_channels": 1,
        "num_timepoints": 4,
        "voxel_size_x_um": 0.1,
        "voxel_size_y_um": 0.1,
        "voxel_size_z_um": 0.3,
        "time_interval_ms": 60000.0,
        "num_z": 7,
    }


def test_resolve_dependent_params_fills_what_load_data_and_label_free_would_from_defaults():
    """The case that failed in a real session: label-free + segmentation set up without the pages."""
    params = {**DEFAULTS, "label_free_enabled": "True", "seg_nuclei_input_source": "Label-Free"}
    derived = {d.key: d for d in resolve_dependent_params(params, META)}
    assert derived["channel_count"].value == "2"
    assert derived["lf_nuclei_channel_index"].value == "2"
    assert derived["lf_cell_channel_index"].value == "3"
    assert (derived["voxel_xy_um"].value, derived["voxel_z_um"].value) == ("0.2", "0.5")
    assert float(derived["anisotropy_ratio"].value) == pytest.approx(2.5)
    assert all(isinstance(d, DerivedParam) and d.reason for d in derived.values())


def test_resolve_dependent_params_without_metadata_only_uses_the_saved_values():
    assert resolve_dependent_params({**DEFAULTS, "label_free_enabled": "True"}) == []
    derived = resolve_dependent_params({**DEFAULTS, "voxel_xy_um": "0.25", "voxel_z_um": "1"})
    assert [(d.key, d.value) for d in derived] == [("anisotropy_ratio", "4.0")]


def test_a_typed_ratio_survives_when_the_voxels_are_unknown():
    assert resolve_dependent_params({**DEFAULTS, "anisotropy_ratio": "3"}) == []


def test_resolve_dependent_params_returns_only_changes_and_keeps_user_voxel_overrides():
    params = {**DEFAULTS, **channel_metadata_updates(META), "voxel_xy_um": "0.3", "voxel_z_um": "0.9"}
    params.update(voxel_xy_um_from_file="0.2", voxel_z_um_from_file="0.5")  # recorded from the file, then edited
    derived = {d.key: d.value for d in resolve_dependent_params(params, META)}
    assert "channel_count" not in derived and "voxel_xy_um" not in derived
    assert float(derived["anisotropy_ratio"]) == pytest.approx(3.0)


def test_every_documented_dependency_is_a_registered_parameter():
    assert set(PARAM_DEPENDENCIES) <= set(DEFAULTS)


# ---------------------------------------------------------------- the GUI keeps its behaviour
def test_load_data_sync_writes_exactly_what_it_wrote_before_through_the_shared_rule(monkeypatch):
    """Load Data's metadata sync now calls the shared rule; the keys and values it saves must not change."""
    from bfs2.config import param_resolution
    from bfs2.ui.streamlit_app.pages import load_data

    meta = {"channels": ["BF", "H2B"], "num_channels": 2, "num_timepoints": 5}
    written: dict[str, str] = {}
    monkeypatch.setattr(load_data, "get_state", lambda key, default=None: meta if key == "bio_metadata" else default)
    monkeypatch.setattr(load_data, "get_params", lambda: {})
    monkeypatch.setattr(load_data, "set_param", lambda key, value: written.__setitem__(key, value))
    calls: list[dict] = []
    monkeypatch.setattr(
        load_data,
        "channel_metadata_updates",
        lambda m: calls.append(m) or param_resolution.channel_metadata_updates(m),
    )
    load_data.sync_metadata_to_params(include_voxels=False)
    assert calls == [meta]
    assert written == {
        "channel_count": "2",
        "ch0_name": "BF",
        "ch1_name": "H2B",
        "ch2_name": "",
        "ch3_name": "",
        "channel_name_map": json.dumps({"C0": "BF", "C1": "H2B"}),
        "num_timepoints": "5",
    }


@pytest.mark.parametrize("num_z", [1, "1", 1.0])
def test_a_single_plane_input_switches_both_methods_to_2d_stitched(num_z):
    params = {"seg_nuclei_method": "3d_flows", "seg_cell_method": "3d_flows"}
    assert plane_count_method_updates(num_z, params) == {
        "seg_nuclei_method": "2d_stitched",
        "seg_cell_method": "2d_stitched",
    }


@pytest.mark.parametrize("num_z", [2, 120, None, "", "unknown"])
def test_a_stack_or_an_unknown_plane_count_keeps_the_chosen_methods(num_z):
    assert plane_count_method_updates(num_z, {"seg_nuclei_method": "3d_flows", "seg_cell_method": "3d_flows"}) == {}


def test_a_single_plane_input_only_returns_the_methods_that_change():
    params = {"seg_nuclei_method": "2d_stitched", "seg_cell_method": ""}
    assert plane_count_method_updates(1, params) == {"seg_cell_method": "2d_stitched"}


@pytest.mark.parametrize(
    ("dims", "shape", "expected"),
    [("TCZYX", (1, 5, 1, 970, 970), 1), ("ZYX", (30, 64, 64), 30), ("TCYX", (1, 5, 970, 970), None), ("", (), None)],
)
def test_metadata_plane_count_reads_the_z_axis(dims, shape, expected):
    assert metadata_plane_count(SimpleNamespace(dims=dims, shape=shape)) == expected


def test_resolve_dependent_params_switches_a_2d_input_to_2d_stitched():
    derived = {d.key: d.value for d in resolve_dependent_params(DEFAULTS, {**META, "num_z": 1})}
    assert DEFAULTS["seg_nuclei_method"] == "3d_flows"
    assert derived["seg_nuclei_method"] == "2d_stitched"
    assert derived["seg_cell_method"] == "2d_stitched"
    assert "seg_nuclei_method" not in {d.key for d in resolve_dependent_params(DEFAULTS, {**META, "num_z": 40})}
