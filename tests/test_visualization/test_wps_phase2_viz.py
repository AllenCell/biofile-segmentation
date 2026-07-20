"""WPS-M-VIZ1/M-VIZ2 round-trip tests for napari display-option + annotation keys.

The visualize page binds its Napari "Display Options" and annotation widgets to
registered CSV keys via the ``sm.*`` helpers (no ``param_name`` override), so the
widget key *is* the CSV key. These tests exercise the pure GUI->CSV->reload
round-trip through ``bfs2.config.params_io`` -- mirroring how the collectors
persist (bool -> ``"true"``/``"false"``, selectbox/text -> raw string) and how
``get_param`` rehydrates -- rather than driving the Streamlit widget itself.

WPS-M-VIZ2 (mode A): Foundation2 registered the previously-missing ``viz_*``
display/annotation keys in ``DEFAULT_PARAMS``. With the registry rows present,
the central save/sync machinery round-trips them; these tests prove it.

WPS-M-VIZ1 (mode F, DEFERRED): the display-option *values* are persisted but
never reach the Napari subprocess (see the deferred-decision note). That gap is
about *forwarding*, not *persistence*; these tests only assert persistence.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from bfs2.config._default_params import DEFAULT_PARAMS
from bfs2.config.params_io import get_param, load_params_csv, save_params_csv

# Display-Options keys (the WPS-M-VIZ1 set), with the widget default used by the
# `default=` arg on each sm.* call in visualize.py render_napari_tab.
VIZ_DISPLAY_DEFAULTS: dict[str, object] = {
    "viz_colormap": "gray",
    "viz_auto_contrast": True,
    "viz_3d": False,
    "viz_label_colormap": "default",
    "viz_tracks_display": "both",
    "viz_outlines": False,
}

# Broader WPS-M-VIZ2 annotation/source string + bool keys persisted by the page.
VIZ_ANNOTATION_DEFAULTS: dict[str, object] = {
    "viz_data_source": "Local TIFs",
    "viz_network_zarr_root": "",
    "viz_enable_annotations": False,
    "viz_template_source": "Mitotic Stages (Default)",
    "viz_template_name": "custom_annotation_template",
    "viz_template_format": "JSON",
    "viz_annotation_save_name": "annotations",
    "viz_ann_add_timestamp": True,
    "viz_custom_classes": "",
    "viz_export_name": "training_annotations",
    "viz_export_format": "CSV",
    "viz_export_add_timestamp": True,
}

ALL_VIZ_DEFAULTS: dict[str, object] = {**VIZ_DISPLAY_DEFAULTS, **VIZ_ANNOTATION_DEFAULTS}


def _registry_row(name: str) -> dict[str, str]:
    for row in DEFAULT_PARAMS:
        if row.get("Parameter") == name:
            return row
    raise AssertionError(f"{name} not registered in DEFAULT_PARAMS")


def _persist(value: object) -> str:
    """Serialize as the widget collectors do: bool -> 'true'/'false', else str."""
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _roundtrip(csv_path: Path, key: str, value: object, default: object) -> object:
    """Persist as a collector would, reload from disk, read via get_param."""
    rows = [{"Parameter": key, "Value": _persist(value), "Stage": "visualization", "Description": ""}]
    save_params_csv(csv_path, rows, backup=False)
    reloaded = load_params_csv(csv_path)
    return get_param(reloaded, key, default)


@pytest.mark.unit
@pytest.mark.parametrize("key", sorted(ALL_VIZ_DEFAULTS))
def test_viz_phase2_key_registered_in_defaults(key: str) -> None:
    """Test that each WPS-M-VIZ display/annotation key has a DEFAULT_PARAMS row."""
    row = _registry_row(key)
    assert row["Stage"] == "visualization"


@pytest.mark.unit
@pytest.mark.parametrize("key,default", sorted(ALL_VIZ_DEFAULTS.items()))
def test_viz_phase2_default_roundtrips(tmp_path: Path, key: str, default: object) -> None:
    """Test that each key's widget default survives GUI->CSV->reload->get_param."""
    result = _roundtrip(tmp_path / "processing_parameters.csv", key, default, default)
    assert result == default
    assert type(result) is type(default)


@pytest.mark.unit
@pytest.mark.parametrize("key,default", sorted(VIZ_DISPLAY_DEFAULTS.items()))
def test_viz_display_option_non_default_roundtrips(tmp_path: Path, key: str, default: object) -> None:
    """Test that a *changed* display-option value survives the round-trip.

    Guards WPS-M-VIZ2: a user-edited display option must persist (the values are
    only later dropped at forwarding, which is the deferred WPS-M-VIZ1 gap).
    """
    changed: object
    if isinstance(default, bool):
        changed = not default
    elif key == "viz_colormap":
        changed = "viridis"
    elif key == "viz_label_colormap":
        changed = "glasbey"
    elif key == "viz_tracks_display":
        changed = "lines"
    else:  # pragma: no cover - defensive; all display keys handled above
        raise AssertionError(f"unhandled key {key}")
    result = _roundtrip(tmp_path / "processing_parameters.csv", key, changed, default)
    assert result == changed
    assert type(result) is type(default)


@pytest.mark.unit
def test_viz_registry_default_matches_widget_default() -> None:
    """Test the DEFAULT_PARAMS Value matches each widget's coded default.

    Otherwise a fresh CSV would hydrate the widget to a value that differs from
    its ``default=`` arg, surfacing as a silent value flip on first render.
    """
    for key, widget_default in ALL_VIZ_DEFAULTS.items():
        row = _registry_row(key)
        coerced = get_param({key: row["Value"]}, key, widget_default)
        assert coerced == widget_default, f"{key}: registry {row['Value']!r} != widget default {widget_default!r}"
