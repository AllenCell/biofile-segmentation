"""Unit tests for Data Viewer filter/chart presets and view configs (F12 / F24)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from bfs2.analytics import presets as presets_mod
from bfs2.analytics.presets import (
    EXPORTS_DIRNAME,
    PRESET_FILE_KIND,
    PRESETS_DIRNAME,
    PRESETS_FILENAME,
    delete_preset,
    export_preset,
    exports_dir,
    import_preset,
    load_presets,
    presets_path,
    presets_store_path,
    sanitize_preset_name,
    save_preset,
)


def _per_panel_view_config():
    """A F69 view config whose panels carry full per-panel chart config.

    Each layout entry has its grid position/size plus per-panel
    type/x/y/color_by/x_bin/y_bin (+ classifier) and the global filters dict.
    """
    return {
        "layout": [
            {
                "id": "p1",
                "type": "scatter",
                "x": 0,
                "y": 0,
                "w": 6,
                "h": 8,
                "panel_x": "timepoint",
                "panel_y": "gpu_volume_um3_C1",
                "color_by": "track_id",
                "x_bin": {"mode": "none"},
                "y_bin": {"mode": "percentile", "value": 5},
                "classifier": "mitotic",
            },
            {
                "id": "p2",
                "type": "box",
                "x": 6,
                "y": 0,
                "w": 6,
                "h": 8,
                "panel_x": "cp_area",
                "panel_y": "gpu_solidity",
                "color_by": "lineage_id",
                "x_bin": {"mode": "absolute", "value": 10.0},
                "y_bin": {"mode": "none"},
                "classifier": None,
            },
        ],
        "filters": {
            "x": "timepoint",
            "y": ["gpu_volume_um3_C1"],
            "color": "track_id",
            "tracks": [1, 2, 3],
            "ranges": {"area": [10.0, 999.0]},
        },
    }


def _sample_view_config():
    """A full F24 view config: panel layout list + filters dict + extra key."""
    return {
        "layout": [
            {"id": "p1", "type": "scatter", "x": 0, "y": 0, "w": 6, "h": 8},
            {"id": "p2", "type": "lineage", "x": 6, "y": 0, "w": 6, "h": 8},
            {"id": "p3", "type": "histogram", "x": 0, "y": 8, "w": 12, "h": 6},
        ],
        "filters": {
            "x": "timepoint",
            "y": ["gpu_volume_um3_C1", "cp_area"],
            "color": "track_id",
            "tracks": [1, 2, 3],
            "ranges": {"area": [10.0, 999.0]},
        },
        "active_panel": "p2",
    }


@pytest.mark.unit
def test_presets_path_is_under_data_viewer(tmp_path):
    """presets_path points at <root>/.data_viewer/presets.json."""
    path = presets_path(tmp_path)
    assert path == tmp_path / PRESETS_DIRNAME / PRESETS_FILENAME


@pytest.mark.unit
def test_save_then_load_round_trips(tmp_path):
    """A saved preset is returned unchanged by load_presets."""
    config = {"chart_type": "trellis", "y": ["gpu_volume_um3_C1"], "tracks": [1, 2, 3]}
    save_preset(tmp_path, "my preset", config)

    loaded = load_presets(tmp_path)

    assert loaded == {"my preset": config}


@pytest.mark.unit
def test_save_creates_directory_and_lf_file(tmp_path):
    """Saving creates the .data_viewer dir and writes LF-terminated JSON."""
    save_preset(tmp_path, "p1", {"a": 1})

    path = presets_path(tmp_path)
    assert path.exists()
    raw = path.read_bytes()
    assert b"\r\n" not in raw
    assert raw.endswith(b"\n")
    assert json.loads(raw.decode("utf-8")) == {"p1": {"a": 1}}


@pytest.mark.unit
def test_save_returns_sanitized_name(tmp_path):
    """save_preset returns the stripped/sanitized name actually stored."""
    returned = save_preset(tmp_path, "  spaced  ", {"a": 1})
    assert returned == "spaced"
    assert set(load_presets(tmp_path)) == {"spaced"}


@pytest.mark.unit
def test_overwrite_by_same_name(tmp_path):
    """Saving with an existing name overwrites that preset only."""
    save_preset(tmp_path, "keep", {"v": 1})
    save_preset(tmp_path, "edit", {"v": 1})
    save_preset(tmp_path, "edit", {"v": 99})

    loaded = load_presets(tmp_path)

    assert loaded == {"keep": {"v": 1}, "edit": {"v": 99}}


@pytest.mark.unit
def test_delete_existing_returns_true(tmp_path):
    """Deleting an existing preset removes it and returns True."""
    save_preset(tmp_path, "a", {"x": 1})
    save_preset(tmp_path, "b", {"x": 2})

    assert delete_preset(tmp_path, "a") is True
    assert set(load_presets(tmp_path)) == {"b"}


@pytest.mark.unit
def test_delete_missing_returns_false(tmp_path):
    """Deleting a non-existent preset returns False and leaves others intact."""
    save_preset(tmp_path, "b", {"x": 2})

    assert delete_preset(tmp_path, "absent") is False
    assert set(load_presets(tmp_path)) == {"b"}


@pytest.mark.unit
def test_load_missing_file_returns_empty(tmp_path):
    """A project with no presets file loads as an empty dict."""
    assert load_presets(tmp_path) == {}


@pytest.mark.unit
def test_load_corrupt_file_returns_empty(tmp_path):
    """A corrupt (non-JSON) presets file is tolerated as empty."""
    path = presets_path(tmp_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{not valid json", encoding="utf-8")

    assert load_presets(tmp_path) == {}


@pytest.mark.unit
def test_load_non_dict_json_returns_empty(tmp_path):
    """A presets file whose top-level JSON is not an object loads as empty."""
    path = presets_path(tmp_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("[1, 2, 3]", encoding="utf-8")

    assert load_presets(tmp_path) == {}


@pytest.mark.unit
def test_save_over_corrupt_file_recovers(tmp_path):
    """Saving onto a corrupt presets file replaces it with valid content."""
    path = presets_path(tmp_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("garbage", encoding="utf-8")

    save_preset(tmp_path, "fresh", {"ok": True})

    assert load_presets(tmp_path) == {"fresh": {"ok": True}}


@pytest.mark.unit
@pytest.mark.parametrize("bad", ["a/b", "a\\b", "..", ".", "/", "  ", ""])
def test_sanitize_rejects_invalid_names(bad):
    """Path separators, traversal tokens, and empty names are rejected."""
    with pytest.raises(ValueError):
        sanitize_preset_name(bad)


@pytest.mark.unit
def test_sanitize_strips_whitespace(tmp_path):
    """A valid name is returned with surrounding whitespace stripped."""
    assert sanitize_preset_name("  good name  ") == "good name"


@pytest.mark.unit
def test_save_rejects_path_separator_name(tmp_path):
    """save_preset refuses a name containing a path separator."""
    with pytest.raises(ValueError):
        save_preset(tmp_path, "../escape", {"a": 1})
    # Nothing should have been written outside the presets dir.
    assert load_presets(tmp_path) == {}


@pytest.mark.unit
def test_delete_rejects_path_separator_name(tmp_path):
    """delete_preset refuses a name containing a path separator."""
    with pytest.raises(ValueError):
        delete_preset(tmp_path, "a/b")


@pytest.mark.unit
def test_save_rejects_non_dict_config(tmp_path):
    """save_preset requires a dict config."""
    with pytest.raises(ValueError):
        save_preset(tmp_path, "p", [1, 2, 3])  # type: ignore[arg-type]


# --- F24: full view-config round-trip + export / import ---------------------


@pytest.mark.unit
def test_view_config_round_trips(tmp_path):
    """A full view config (layout list + filters dict) survives save/load."""
    config = _sample_view_config()
    save_preset(tmp_path, "full view", config)

    loaded = load_presets(tmp_path)

    assert loaded == {"full view": config}
    # The nested layout list and filters dict come back structurally identical.
    assert loaded["full view"]["layout"][1]["type"] == "lineage"
    assert loaded["full view"]["filters"]["ranges"]["area"] == [10.0, 999.0]


@pytest.mark.unit
def test_exports_dir_is_under_data_viewer(tmp_path):
    """exports_dir points at <root>/.data_viewer/exports/."""
    assert exports_dir(tmp_path) == tmp_path / PRESETS_DIRNAME / EXPORTS_DIRNAME


@pytest.mark.unit
def test_export_writes_wrapped_lf_json(tmp_path):
    """export_preset writes a self-describing, LF-terminated JSON file."""
    config = _sample_view_config()
    save_preset(tmp_path, "shareable", config)

    out = export_preset(tmp_path, "shareable")

    assert out == exports_dir(tmp_path) / "shareable.json"
    assert out.exists()
    raw = out.read_bytes()
    assert b"\r\n" not in raw
    assert raw.endswith(b"\n")
    payload = json.loads(raw.decode("utf-8"))
    assert payload["kind"] == PRESET_FILE_KIND
    assert payload["name"] == "shareable"
    assert payload["config"] == config


@pytest.mark.unit
def test_export_missing_preset_raises_keyerror(tmp_path):
    """Exporting a non-existent preset raises KeyError."""
    with pytest.raises(KeyError):
        export_preset(tmp_path, "nope")


@pytest.mark.unit
def test_export_then_import_reproduces_config(tmp_path):
    """Export from one project, import into another, config is identical."""
    config = _sample_view_config()
    src_root = tmp_path / "src"
    dst_root = tmp_path / "dst"
    save_preset(src_root, "team view", config)

    out = export_preset(src_root, "team view")
    name = import_preset(dst_root, out)

    assert name == "team view"
    assert load_presets(dst_root) == {"team view": config}


@pytest.mark.unit
def test_import_bare_config_uses_file_stem_name(tmp_path):
    """A bare (unwrapped) config file is imported, named after the file stem."""
    bare = tmp_path / "my_layout.json"
    config = {"layout": [{"id": "p1", "type": "box", "x": 0, "y": 0, "w": 4, "h": 4}]}
    bare.write_text(json.dumps(config), encoding="utf-8")

    name = import_preset(tmp_path, bare)

    assert name == "my_layout"
    assert load_presets(tmp_path) == {"my_layout": config}


@pytest.mark.unit
def test_import_sanitizes_embedded_name(tmp_path):
    """A wrapped file with a path-traversal name is imported under a safe name."""
    bad = tmp_path / "evil.json"
    bad.write_text(
        json.dumps({"kind": PRESET_FILE_KIND, "name": "../../etc/passwd", "config": {"x": 1}}),
        encoding="utf-8",
    )

    name = import_preset(tmp_path, bad)

    # Sanitized to a flat, separator-free name; the config still imported.
    assert "/" not in name and "\\" not in name
    assert load_presets(tmp_path) == {name: {"x": 1}}


@pytest.mark.unit
def test_import_missing_file_raises_valueerror(tmp_path):
    """Importing a non-existent file raises ValueError (tolerated, not OSError)."""
    with pytest.raises(ValueError):
        import_preset(tmp_path, tmp_path / "does_not_exist.json")


@pytest.mark.unit
def test_import_malformed_json_raises_valueerror(tmp_path):
    """A malformed (non-JSON) export file is tolerated as a clear ValueError."""
    bad = tmp_path / "broken.json"
    bad.write_text("{not valid json", encoding="utf-8")

    with pytest.raises(ValueError):
        import_preset(tmp_path, bad)


@pytest.mark.unit
def test_import_non_object_json_raises_valueerror(tmp_path):
    """A JSON file whose top level is not an object is rejected with ValueError."""
    bad = tmp_path / "list.json"
    bad.write_text("[1, 2, 3]", encoding="utf-8")

    with pytest.raises(ValueError):
        import_preset(tmp_path, bad)


@pytest.mark.unit
def test_import_overwrites_existing_preset(tmp_path):
    """Importing a preset whose name already exists overwrites that entry only."""
    save_preset(tmp_path, "keep", {"v": 1})
    save_preset(tmp_path, "shared", {"v": "old"})
    out = export_preset(tmp_path, "shared")
    # Mutate the stored preset, then re-import the old export to overwrite it.
    save_preset(tmp_path, "shared", {"v": "new"})

    name = import_preset(tmp_path, out)

    assert name == "shared"
    assert load_presets(tmp_path) == {"keep": {"v": 1}, "shared": {"v": "old"}}


# --- F69: per-panel chart config round-trip + store-path helper -------------


@pytest.mark.unit
def test_presets_store_path_is_under_data_viewer(tmp_path):
    """presets_store_path points at <root>/.data_viewer/presets.json."""
    assert presets_store_path(tmp_path) == tmp_path / PRESETS_DIRNAME / PRESETS_FILENAME


@pytest.mark.unit
def test_presets_store_path_matches_legacy_alias(tmp_path):
    """presets_store_path and the legacy presets_path alias agree."""
    assert presets_store_path(tmp_path) == presets_path(tmp_path)


@pytest.mark.unit
def test_per_panel_config_round_trips_save_load(tmp_path):
    """Per-panel {type,x,y,color_by,x_bin,y_bin,classifier} survives save/load."""
    config = _per_panel_view_config()
    save_preset(tmp_path, "per panel", config)

    loaded = load_presets(tmp_path)

    assert loaded == {"per panel": config}
    panel = loaded["per panel"]["layout"][0]
    # Every per-panel field comes back intact.
    assert panel["type"] == "scatter"
    assert panel["panel_x"] == "timepoint"
    assert panel["panel_y"] == "gpu_volume_um3_C1"
    assert panel["color_by"] == "track_id"
    assert panel["x_bin"] == {"mode": "none"}
    assert panel["y_bin"] == {"mode": "percentile", "value": 5}
    assert panel["classifier"] == "mitotic"
    # The second panel's absolute-width X binning + None classifier survive too.
    panel2 = loaded["per panel"]["layout"][1]
    assert panel2["x_bin"] == {"mode": "absolute", "value": 10.0}
    assert panel2["classifier"] is None


@pytest.mark.unit
def test_per_panel_config_round_trips_export_import(tmp_path):
    """Per-panel chart config survives export to a file and re-import."""
    config = _per_panel_view_config()
    src_root = tmp_path / "src"
    dst_root = tmp_path / "dst"
    save_preset(src_root, "team panels", config)

    out = export_preset(src_root, "team panels")
    name = import_preset(dst_root, out)

    assert name == "team panels"
    assert load_presets(dst_root) == {"team panels": config}
    # Spot-check a per-panel binning field survived the file round-trip.
    imported_panel = load_presets(dst_root)["team panels"]["layout"][0]
    assert imported_panel["y_bin"] == {"mode": "percentile", "value": 5}
    assert imported_panel["color_by"] == "track_id"


def test_save_preset_swaps_through_atomic_replace(tmp_path, monkeypatch):
    """Test that a preset write retries the swap on Windows, where a reader blocks os.replace (WinError 5)."""
    calls = []
    real = presets_mod.atomic_replace

    def recording(src, dst, **kwargs):
        calls.append(Path(dst).name)
        real(src, dst, **kwargs)

    monkeypatch.setattr(presets_mod, "atomic_replace", recording)
    save_preset(tmp_path, "a", {"x": 1})
    delete_preset(tmp_path, "a")

    assert calls == [PRESETS_FILENAME, PRESETS_FILENAME]
