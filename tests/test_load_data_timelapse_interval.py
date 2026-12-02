"""Unit tests for the Load Data timelapse-interval and voxel helpers.

The Streamlit widgets themselves need the Streamlit runtime; these cover the
pure helpers they compose.

The interval tests previously asserted a ``1.0`` fallback. That fallback was the
bug: a file carrying no interval silently declared its own time axis to be one
minute per frame, and every rate, velocity and "Time (min)" axis downstream
inherited it with nothing to distinguish it from a measured value.
"""

from __future__ import annotations

import pytest

from bfs2.config.param_resolution import resolved_voxel_sizes


def _load_data():
    # Lazy import: avoid pulling Streamlit at collection time. Deliberately NOT
    # wrapped in `except ImportError -> skip`: streamlit is in
    # install/requirements/requirements-ci.txt, so the only way this import can
    # fail is a broken import inside load_data or one of its dependencies --
    # exactly the failure a skip would turn green.
    from bfs2.ui.streamlit_app.pages import load_data

    return load_data


# ---------------------------------------------------------------------------
# Timelapse interval
# ---------------------------------------------------------------------------


def _record_set_param(monkeypatch) -> None:
    """Route load_data.set_param into the running app's session state, restored after the test.

    AppTest runs the app in this same process, so assigning ``load_data.set_param`` inside the
    app replaced it on the real, process-wide module and nothing put it back: every later test
    on the same xdist worker that saves a param through load_data wrote into a stale list
    instead. That is what made test_load_data_single_path fail whenever it landed after this
    file on one worker.
    """
    import streamlit as st

    from bfs2.ui.streamlit_app.pages import load_data

    monkeypatch.setattr(
        load_data, "set_param", lambda key, value: st.session_state.setdefault("written", []).append((key, value))
    )


@pytest.mark.unit
def test_interval_widget_follows_the_newly_loaded_file(monkeypatch):
    """Test that loading a file with a different interval replaces the shown value.

    The widget key is its identity in Streamlit, so a new ``value=`` alone did not reset
    it: the previous file's interval stayed on screen and was persisted for the new file.
    """
    from streamlit.testing.v1 import AppTest

    _record_set_param(monkeypatch)

    def app():
        import streamlit as st

        from bfs2.ui.streamlit_app.pages import load_data

        st.session_state.setdefault("written", [])
        load_data.render_timelapse_interval_widget(st.session_state["meta"], {})

    at = AppTest.from_function(app, default_timeout=120)
    at.session_state["meta"] = {"time_interval_ms": 300000}
    at.run()
    assert at.number_input(key="frame_interval_min_input").value == pytest.approx(5.0)

    at.session_state["meta"] = {"time_interval_ms": 600000}
    at.run()

    assert not at.exception
    assert at.number_input(key="frame_interval_min_input").value == pytest.approx(10.0)
    # The saved param is blank, so each accepted auto-detected interval is persisted.
    assert at.session_state["written"] == [("frame_interval_min", "5.0"), ("frame_interval_min", "10.0")]

    # A user edit on the same file still sticks and is persisted.
    at.number_input(key="frame_interval_min_input").set_value(7.5).run()
    assert at.number_input(key="frame_interval_min_input").value == pytest.approx(7.5)
    assert at.session_state["written"][-1] == ("frame_interval_min", "7.5")


@pytest.mark.unit
def test_interval_widget_does_not_rewrite_an_unchanged_saved_interval(monkeypatch):
    """Test that a saved interval equal to the shown value is not written again."""
    from streamlit.testing.v1 import AppTest

    _record_set_param(monkeypatch)

    def app():
        import streamlit as st

        from bfs2.ui.streamlit_app.pages import load_data

        st.session_state.setdefault("written", [])
        load_data.render_timelapse_interval_widget({"time_interval_ms": 300000}, {"frame_interval_min": "5.0"})

    at = AppTest.from_function(app, default_timeout=120)
    at.run()

    assert not at.exception
    assert at.session_state["written"] == []


@pytest.mark.unit
def test_interval_min_from_metadata_normalizes_ms_to_minutes():
    """Test that time_interval_ms is divided by 60000 to yield minutes."""
    helper = _load_data().interval_min_from_metadata

    assert helper({"time_interval_ms": 300000}) == pytest.approx(5.0)
    # The measured lattice cadence: 309.487 s per frame.
    assert helper({"time_interval_ms": 309487.24}) == pytest.approx(5.1581, rel=1e-4)


@pytest.mark.unit
@pytest.mark.parametrize(
    "meta",
    [
        pytest.param(None, id="no_metadata"),
        pytest.param({}, id="empty_metadata"),
        pytest.param({"time_interval_ms": None}, id="explicit_none"),
        pytest.param({"time_interval_ms": 0}, id="zero"),
        pytest.param({"time_interval_ms": -5}, id="negative"),
        pytest.param({"time_interval_ms": "not-a-number"}, id="unparseable"),
    ],
)
def test_interval_min_from_metadata_returns_none_when_unknown(meta):
    """Test that an unknown interval is None, never a fabricated 1.0.

    A returned 1.0 would be indistinguishable from a genuine one-minute
    acquisition, so nothing downstream could tell a measured cadence from a
    default one.
    """
    assert _load_data().interval_min_from_metadata(meta) is None


# ---------------------------------------------------------------------------
# Voxel sizes and the derived anisotropy ratio
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_resolved_voxel_sizes_prefers_the_saved_override():
    """Test that a saved param wins over the file's own metadata."""
    helper = resolved_voxel_sizes
    meta = {"voxel_size_x_um": 0.145, "voxel_size_z_um": 0.145}

    assert helper(meta, {"voxel_xy_um": "0.108", "voxel_z_um": "0.5"}) == (0.108, 0.5)


@pytest.mark.unit
def test_resolved_voxel_sizes_falls_back_to_file_metadata():
    """Test that blank params fall through to the values the file carries."""
    helper = resolved_voxel_sizes
    meta = {"voxel_size_x_um": 0.14499219272808386, "voxel_size_z_um": 0.14499219272808386}

    assert helper(meta, {"voxel_xy_um": "", "voxel_z_um": ""}) == (
        pytest.approx(0.14499219272808386),
        pytest.approx(0.14499219272808386),
    )


@pytest.mark.unit
@pytest.mark.parametrize("bad", ["", "0", "-1", "not-a-number", None])
def test_resolved_voxel_sizes_treats_unusable_values_as_absent(bad):
    """Test that blank, zero, negative and unparseable all mean 'unknown'."""
    helper = resolved_voxel_sizes

    assert helper(None, {"voxel_xy_um": bad, "voxel_z_um": bad}) == (None, None)


@pytest.mark.unit
def test_voxel_param_updates_fills_blank_voxels_from_the_file():
    """Test that a project with no voxel values picks them up from the file."""
    updates = _load_data().voxel_param_updates(
        {"voxel_size_x_um": 0.145, "voxel_size_z_um": 0.145},
        {"voxel_xy_um": "", "voxel_z_um": "", "anisotropy_ratio": ""},
    )

    assert updates["voxel_xy_um"] == "0.145"
    assert updates["voxel_z_um"] == "0.145"
    assert float(updates["anisotropy_ratio"]) == pytest.approx(1.0)


@pytest.mark.unit
def test_voxel_param_updates_never_overwrites_an_explicit_voxel_override():
    """Test that a value the user typed survives a metadata refresh."""
    updates = _load_data().voxel_param_updates(
        {"voxel_size_x_um": 0.145, "voxel_size_z_um": 0.145},
        {"voxel_xy_um": "0.108", "voxel_z_um": "0.5", "anisotropy_ratio": ""},
    )

    assert "voxel_xy_um" not in updates
    assert "voxel_z_um" not in updates


@pytest.mark.unit
def test_voxel_param_updates_recomputes_a_stale_anisotropy_ratio():
    """Test that a ratio left over from the old defaults is corrected.

    This is the exact state a real project was found in: voxels corrected to an
    isotropic 0.145 while ``anisotropy_ratio`` still held 3.077 (0.5 / 0.16) from
    the packaged defaults, because the ratio was only ever written when blank.
    Cellpose was being handed a threefold anisotropy for a cubic voxel.
    """
    updates = _load_data().voxel_param_updates(
        {"voxel_size_x_um": 0.145, "voxel_size_z_um": 0.145},
        {"voxel_xy_um": "0.145", "voxel_z_um": "0.145", "anisotropy_ratio": "3.0769230769230766"},
    )

    assert float(updates["anisotropy_ratio"]) == pytest.approx(1.0)


@pytest.mark.unit
def test_voxel_param_updates_derives_the_ratio_for_an_anisotropic_stack():
    """Test that a genuinely anisotropic acquisition gets its real ratio."""
    updates = _load_data().voxel_param_updates(
        {"voxel_size_x_um": 0.16, "voxel_size_z_um": 0.5},
        {"voxel_xy_um": "", "voxel_z_um": "", "anisotropy_ratio": ""},
    )

    assert float(updates["anisotropy_ratio"]) == pytest.approx(3.125)


@pytest.mark.unit
def test_voxel_param_updates_clears_a_ratio_whose_voxels_are_unknown():
    """Test that a ratio cannot outlive the numbers it was derived from."""
    updates = _load_data().voxel_param_updates(
        None,
        {"voxel_xy_um": "", "voxel_z_um": "", "anisotropy_ratio": "3.0769230769230766"},
    )

    assert updates["anisotropy_ratio"] == ""


@pytest.mark.unit
def test_voxel_param_updates_leaves_voxels_alone_for_a_tiff_folder():
    """Test that a TIFF folder's voxels come from its own widget, not from here.

    ``render_tiff_folder_setup`` owns those values and persists them on Apply;
    the ratio is still recomputed so it cannot go stale.
    """
    updates = _load_data().voxel_param_updates(
        {"voxel_size_x_um": 0.145, "voxel_size_z_um": 0.145},
        {"voxel_xy_um": "", "voxel_z_um": "", "anisotropy_ratio": ""},
        include_voxels=False,
    )

    assert "voxel_xy_um" not in updates
    assert "voxel_z_um" not in updates
    assert float(updates["anisotropy_ratio"]) == pytest.approx(1.0)


@pytest.mark.unit
def test_voxel_param_updates_returns_nothing_when_already_correct():
    """Test that an up-to-date project produces no spurious CSV writes."""
    updates = _load_data().voxel_param_updates(
        {"voxel_size_x_um": 0.145, "voxel_size_z_um": 0.145},
        {
            "voxel_xy_um": "0.145",
            "voxel_z_um": "0.145",
            "anisotropy_ratio": "1.0",
            "voxel_xy_um_from_file": "0.145",
            "voxel_z_um_from_file": "0.145",
        },
    )

    assert updates == {}
