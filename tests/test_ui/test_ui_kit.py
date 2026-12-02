"""Shared UI helpers: every public helper renders what its docstring says."""

from __future__ import annotations

import re

import pytest

pytest.importorskip("streamlit")

from streamlit.testing.v1 import AppTest  # noqa: E402

from bfs2.ui.streamlit_app import ui_kit  # noqa: E402


def _run(script, **kwargs) -> AppTest:
    at = AppTest.from_function(script, **kwargs)
    at.run(timeout=30)
    assert not at.exception, at.exception
    return at


@pytest.mark.unit
def test_inject_global_css_emits_one_style_block_with_every_rule_family(monkeypatch):
    """The stylesheet carries the zoom-safe image cap, focus rings and nav alignment, and no width cap."""
    emitted: list[str] = []
    monkeypatch.setattr(ui_kit.st, "html", emitted.append)

    ui_kit.inject_global_css()

    assert len(emitted) == 1
    css = emitted[0]
    assert css.startswith("<style>") and css.endswith("</style>")
    # A fixed cap left a maximized window on a large display mostly empty; the wide layout fills it.
    assert "stMainBlockContainer" not in css
    assert '[data-testid="stImage"] img' in css and "60vh" in css
    assert ":focus-visible" in css
    assert "st-key-nav_" in css and "justify-content: flex-start" in css


@pytest.mark.unit
def test_global_css_lets_a_fullscreen_image_outgrow_its_frame():
    """Fullscreen is keyed on the toolbar's own 'Close fullscreen' label, the only DOM signal Streamlit gives."""
    assert 'button[aria-label="Close fullscreen"]' in ui_kit._GLOBAL_CSS


@pytest.mark.unit
def test_every_media_size_sets_the_frame_height_cap_in_vh():
    for size, vh in ui_kit.MEDIA_SIZES_VH.items():
        assert f'[class*="__sz-{size.lower()}"]{{--bfs-frame-cap:{vh}vh}}' in ui_kit._GLOBAL_CSS


@pytest.mark.unit
def test_media_frame_height_is_a_cap_not_a_fixed_height_so_it_hugs_a_width_limited_image():
    """A fixed height letterboxed a wide plot inside a frame twice its height; max-height lets it shrink."""
    css = ui_kit._GLOBAL_CSS
    assert "max-height: var(--bfs-frame-cap" in css
    assert not re.search(r"__sz-\w+\"\]\{height:", css)
    assert '[style*="height"] { max-height: none; container-type: size; }' in css, "a dragged size lifts the cap"


@pytest.mark.unit
def test_disabled_primary_buttons_are_excluded_from_the_white_on_primary_text_rule():
    css = ui_kit._GLOBAL_CSS
    assert 'stBaseButton-primary"]:not(:disabled)' in css
    assert 'stBaseButton-primary"]:disabled' in css


@pytest.mark.unit
def test_page_header_renders_one_title_and_a_caption():
    def script():
        from bfs2.ui.streamlit_app.ui_kit import page_header

        page_header("Segment", "Find nuclei", icon="tune")

    at = _run(script)
    assert [t.value for t in at.title] == [":material/tune: Segment"]
    assert [c.value for c in at.caption] == ["Find nuclei"]


@pytest.mark.unit
def test_page_header_without_subtitle_or_icon_renders_only_the_title():
    def script():
        from bfs2.ui.streamlit_app.ui_kit import page_header

        page_header("Track", icon=":material/timeline:")
        page_header("Plain")

    at = _run(script)
    assert [t.value for t in at.title] == [":material/timeline: Track", "Plain"]
    assert len(at.caption) == 0


@pytest.mark.unit
def test_section_renders_an_h2_with_help():
    def script():
        from bfs2.ui.streamlit_app.ui_kit import section

        section("Filtering", help="How objects are kept")

    at = _run(script)
    assert [h.value for h in at.header] == ["Filtering"]
    assert at.header[0].help == "How objects are kept"


@pytest.mark.unit
def test_subsection_renders_an_h3_under_a_section_h2_with_help():
    def script():
        from bfs2.ui.streamlit_app.ui_kit import section, subsection

        section("CellProfiler Measurements")
        subsection("Intensity Measurements", help="Per-channel intensity statistics")

    at = _run(script)
    assert [h.value for h in at.header] == ["CellProfiler Measurements"]
    assert [h.value for h in at.subheader] == ["Intensity Measurements"]
    assert at.subheader[0].help == "Per-channel intensity statistics"
    assert at.subheader[0].proto.tag == "h3" and at.header[0].proto.tag == "h2", (
        "child must be a level below its parent"
    )
    assert at.subheader[0].proto.anchor == "" == at.header[0].proto.anchor


@pytest.mark.unit
def test_advanced_expander_is_collapsed_by_default_and_holds_its_children():
    def script():
        import streamlit as st

        from bfs2.ui.streamlit_app.ui_kit import advanced_expander

        with advanced_expander():
            st.checkbox("Debug mode", key="dbg")
        with advanced_expander("Extras", expanded=True):
            st.checkbox("Other", key="other")

    at = _run(script)
    expanders = [c for c in at.main.children.values() if c.type in ("expander", "status")]
    assert [(e.label, e.proto.expanded) for e in expanders] == [("Advanced & diagnostics", False), ("Extras", True)]
    assert at.checkbox(key="dbg").label == "Debug mode"


@pytest.mark.unit
@pytest.mark.parametrize("kind", list(ui_kit._BADGES))
def test_status_badge_renders_text_with_an_icon_for_every_kind(kind):
    def script(kind):
        from bfs2.ui.streamlit_app.ui_kit import status_badge

        status_badge("Queued", kind)

    at = _run(script, args=(kind,))
    icon, color = ui_kit._BADGES[kind]
    assert icon.startswith(":material/")
    (badge,) = [m for m in at.markdown if "Queued" in m.value]
    assert icon in badge.value and f"{color}-badge" in badge.value


@pytest.mark.unit
def test_status_badge_rejects_an_unknown_kind_with_the_valid_ones():
    with pytest.raises(ValueError, match="Unknown badge kind 'bogus'.*success"):
        ui_kit.status_badge("x", "bogus")  # type: ignore[arg-type]


@pytest.mark.unit
def test_run_bar_makes_only_run_primary_and_reports_clicks():
    def script():
        import streamlit as st

        from bfs2.ui.streamlit_app.ui_kit import run_bar

        result = run_bar("run_btn", save_key="save_btn", stop_key="stop_btn", stop_disabled=True)
        st.session_state["result"] = tuple(result)

    at = _run(script)
    assert [(b.key, b.proto.type) for b in at.button] == [
        ("save_btn", "secondary"),
        ("run_btn", "primary"),
        ("stop_btn", "secondary"),
    ]
    assert at.button(key="stop_btn").disabled
    assert at.session_state["result"] == (False, False, False)

    at.button(key="run_btn").click().run()
    assert at.session_state["result"] == (False, True, False)
    at.button(key="save_btn").click().run()
    assert at.session_state["result"] == (True, False, False)


@pytest.mark.unit
def test_run_bar_omits_save_and_stop_when_no_key_is_given():
    def script():
        from bfs2.ui.streamlit_app.ui_kit import run_bar

        run_bar("only_run", run_label="Go", run_disabled=True)

    at = _run(script)
    assert [(b.key, b.label, b.disabled) for b in at.button] == [("only_run", "Go", True)]


@pytest.mark.unit
def test_media_frame_stores_size_in_session_state_under_a_non_params_key():
    def script():
        import streamlit as st

        from bfs2.ui.streamlit_app.ui_kit import media_frame

        with media_frame("load preview", default="L"):
            st.write("inside")

    at = _run(script)
    control = at.get("button_group")[0]
    assert at.session_state["media_size_load preview"] == "L"
    assert [o.content for o in control.proto.options] == ["S", "M", "L", "XL"]


@pytest.mark.unit
def test_media_frame_container_key_carries_the_size_and_is_css_safe(monkeypatch):
    keys: list[str] = []
    monkeypatch.setattr(ui_kit.st, "segmented_control", lambda *a, **k: k["default"])
    monkeypatch.setattr(ui_kit.st, "container", lambda *a, **k: _NullCtx(keys, k))

    with ui_kit.media_frame("load preview/1", default="XL"):
        pass

    assert keys == ["media_load_preview_1__sz-xl"]


class _NullCtx:
    def __init__(self, keys, kwargs):
        if "key" in kwargs:
            keys.append(kwargs["key"])

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


@pytest.mark.unit
def test_media_frames_can_share_one_size_control_but_not_a_container_key():
    def script():
        import streamlit as st

        from bfs2.ui.streamlit_app.ui_kit import media_frame, media_size

        media_size("hist", default="S")
        for name in ("a", "b"):
            with media_frame(name, size_key="hist"):
                st.write(name)

    at = _run(script)
    assert len(at.get("button_group")) == 1
    assert at.session_state["media_size_hist"] == "S"

    at.get("button_group")[0].set_value("XL").run()
    assert not at.exception
    assert at.session_state["media_size_hist"] == "XL"


@pytest.mark.unit
def test_media_size_rejects_an_unknown_default_with_the_valid_sizes():
    with pytest.raises(ValueError, match="Unknown media size 'HUGE'.*S, M, L, XL"):
        ui_kit.media_size("k", "HUGE")


@pytest.mark.unit
def test_media_frame_falls_back_to_default_when_a_shared_size_is_unset(monkeypatch):
    keys: list[str] = []
    monkeypatch.setattr(ui_kit.st, "container", lambda *a, **k: _NullCtx(keys, k))
    with ui_kit.media_frame("solo", default="S", size_key="never_rendered"):
        pass
    assert keys == ["media_solo__sz-s"]
