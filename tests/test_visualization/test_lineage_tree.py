"""Unit tests for the lineage-tree SVG renderer (bfs2.visualization.lineage_tree).

Covers the §5.5 refactor: the shared ``_emit_tree_svg`` primitive, the
byte-for-byte backward-compatibility of ``render_tree_svg`` /
``render_all_trees_svg`` when the new ``labels``/``colors``/``flags`` args are
omitted, and the per-track styling those args enable.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from bfs2.visualization.lineage_tree import (
    _AUTO_MAX_HEIGHT,
    _AUTO_MAX_WIDTH,
    _AUTO_MIN_HEIGHT,
    _AUTO_MIN_WIDTH,
    _AUTO_X_PITCH,
    _SMALL_VOLUME_FLAG,
    _auto_svg_size,
    _emit_tree_svg,
    _load_track_volumes_cached,
    _safe_svg_color,
    layout_tree,
    load_track_volumes,
    render_all_trees_svg,
    render_tree_svg,
)

# Forest with one division: 10 -> 11, 12 ; 11 -> 13. (graph is child -> [parents])
_GRAPH = {11: [10], 12: [10], 13: [11]}


def _make_track_data() -> np.ndarray:
    """Build a [track_id, t, z, y, x] ndarray covering the _GRAPH tracks."""
    rows: list[list[float]] = []
    spans = {10: (0, 3), 11: (4, 7), 12: (4, 9), 13: (8, 11)}
    for tid, (t0, t1) in spans.items():
        for t in range(t0, t1 + 1):
            rows.append([tid, t, 5.0, 10.0, 20.0])
    return np.array(rows, dtype=float)


# ---------------------------------------------------------------------------
# _emit_tree_svg (shared drawing primitive)
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_emit_tree_svg_empty_nodes_returns_empty_string():
    """An empty node set yields an empty SVG string (no document)."""
    assert _emit_tree_svg({}, []) == ""


@pytest.mark.unit
def test_emit_tree_svg_emits_svg_document_with_title():
    """A laid-out tree renders an <svg> document carrying the given title."""
    nodes = {1: (0.0, 0.0, 3.0, 0.0)}
    svg = _emit_tree_svg(nodes, [], title="My Tree", width=400, height=300)
    assert svg.startswith('<svg xmlns="http://www.w3.org/2000/svg" width="400" height="300">')
    assert svg.endswith("</svg>")
    assert "My Tree" in svg


@pytest.mark.unit
def test_emit_tree_svg_colors_override_stroke_and_label_fill():
    """An explicit color is used for both the bar stroke and the label fill."""
    nodes = {7: (0.0, 0.0, 2.0, 0.0)}
    svg = _emit_tree_svg(nodes, [], colors={7: "#123456"})
    assert 'stroke="#123456"' in svg
    assert 'fill="#123456"' in svg
    # The legacy per-track hue must NOT appear when a color is supplied.
    assert "hsl(" not in svg


@pytest.mark.unit
def test_emit_tree_svg_default_color_is_per_track_hue():
    """With no color override the legacy per-track hue is used."""
    nodes = {7: (0.0, 0.0, 2.0, 0.0)}
    svg = _emit_tree_svg(nodes, [])
    assert f"hsl({(7 * 37) % 360}, 70%, 45%)" in svg


@pytest.mark.unit
def test_emit_tree_svg_labels_override_text():
    """An explicit label string replaces the default track-id text."""
    nodes = {7: (0.0, 0.0, 2.0, 0.0)}
    svg = _emit_tree_svg(nodes, [], labels={7: "T7 epithelial 320µm³"})
    assert "T7 epithelial 320µm³" in svg


@pytest.mark.unit
def test_safe_svg_color_accepts_hex_hsl_rgb_and_word():
    """Hex, hsl()/rgb() functions, and bare colour words pass through unchanged."""
    assert _safe_svg_color("#abc", "X") == "#abc"
    assert _safe_svg_color("#a1b2c3", "X") == "#a1b2c3"
    assert _safe_svg_color("hsl(120, 70%, 45%)", "X") == "hsl(120, 70%, 45%)"
    assert _safe_svg_color("rgb(1, 2, 3)", "X") == "rgb(1, 2, 3)"
    assert _safe_svg_color("red", "X") == "red"
    assert _safe_svg_color("  #abc  ", "X") == "#abc"


@pytest.mark.unit
def test_safe_svg_color_rejects_injection_falls_back_to_default():
    """Markup-bearing or malformed colour strings fall back to the default."""
    assert _safe_svg_color('red"/><script>x</script>', "DEFAULT") == "DEFAULT"
    assert _safe_svg_color("url(#evil)", "DEFAULT") == "DEFAULT"
    assert _safe_svg_color(None, "DEFAULT") == "DEFAULT"
    assert _safe_svg_color("", "DEFAULT") == "DEFAULT"


@pytest.mark.unit
def test_emit_tree_svg_escapes_label_markup():
    """Angle brackets / quotes in a label are HTML-escaped, not emitted raw."""
    nodes = {7: (0.0, 0.0, 2.0, 0.0)}
    svg = _emit_tree_svg(nodes, [], labels={7: '<script>alert("x")</script>'})
    assert "<script>" not in svg
    assert "&lt;script&gt;" in svg


@pytest.mark.unit
def test_emit_tree_svg_escapes_title_markup():
    """Angle brackets in the title are escaped so they can't inject elements."""
    nodes = {7: (0.0, 0.0, 2.0, 0.0)}
    svg = _emit_tree_svg(nodes, [], title="<g>evil</g>")
    assert "<g>evil</g>" not in svg
    assert "&lt;g&gt;evil&lt;/g&gt;" in svg


@pytest.mark.unit
def test_emit_tree_svg_unsafe_color_falls_back_to_default_hue():
    """An injection-bearing colour is dropped for the per-track default hue."""
    nodes = {7: (0.0, 0.0, 2.0, 0.0)}
    svg = _emit_tree_svg(nodes, [], colors={7: 'blue"/><script>x</script>'})
    assert "<script>" not in svg
    assert f"hsl({(7 * 37) % 360}, 70%, 45%)" in svg


@pytest.mark.unit
def test_emit_tree_svg_qc_flag_draws_badge_and_thickens():
    """A non-soft flag draws a red QC badge and thickens the bar to width 4."""
    nodes = {7: (0.0, 0.0, 2.0, 0.0)}
    svg = _emit_tree_svg(nodes, [], flags={7: "merge_undersegmentation"})
    assert "<circle" in svg
    assert 'stroke="#d00"' in svg
    assert 'stroke-width="4"' in svg


@pytest.mark.unit
def test_emit_tree_svg_small_volume_flag_thickens_without_badge():
    """The legacy soft small-volume flag thickens the bar but draws no badge."""
    nodes = {7: (0.0, 0.0, 2.0, 0.0)}
    svg = _emit_tree_svg(nodes, [], flags={7: _SMALL_VOLUME_FLAG})
    assert 'stroke-width="4"' in svg
    assert "<circle" not in svg


@pytest.mark.unit
def test_emit_tree_svg_unflagged_bar_is_width_three():
    """An unflagged track bar uses the default stroke-width of 3."""
    nodes = {7: (0.0, 0.0, 2.0, 0.0)}
    svg = _emit_tree_svg(nodes, [])
    assert 'stroke-width="3"' in svg
    assert "<circle" not in svg


@pytest.mark.unit
def test_emit_tree_svg_float_timepoints_do_not_crash_tick_loop():
    """Float t_start/t_end (analytics generation fallback) render without error."""
    nodes = {1: (0.0, 0.0, 0.8, 0.0), 2: (1.0, 1.0, 1.8, 1.0)}
    svg = _emit_tree_svg(nodes, [(1, 2)])
    assert svg.startswith("<svg")


# ---------------------------------------------------------------------------
# _auto_svg_size (canvas auto-sizing helper)
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_auto_svg_size_empty_returns_minimum():
    """An empty tree falls back to the minimum canvas size."""
    assert _auto_svg_size({}) == (_AUTO_MIN_WIDTH, _AUTO_MIN_HEIGHT)


@pytest.mark.unit
def test_auto_svg_size_width_grows_with_leaf_count():
    """More distinct leaf x-positions yield a wider canvas (no overlap)."""
    few = {i: (float(i), 0.0, 1.0, 0.0) for i in range(5)}
    many = {i: (float(i), 0.0, 1.0, 0.0) for i in range(200)}
    w_few, _ = _auto_svg_size(few)
    w_many, _ = _auto_svg_size(many)
    assert w_many > w_few
    # 200 leaves * pitch must clear the minimum-width floor by a wide margin.
    assert w_many >= 200 * _AUTO_X_PITCH


@pytest.mark.unit
def test_auto_svg_size_each_leaf_gets_minimum_pitch():
    """Plot width divided by leaf count is at least the per-leaf pitch."""
    n = 100
    nodes = {i: (float(i), 0.0, 1.0, 0.0) for i in range(n)}
    width, _ = _auto_svg_size(nodes)
    plot_w = width - 120  # margin_left + margin_right (mirrors _emit_tree_svg)
    assert plot_w / (n - 1) >= _AUTO_X_PITCH - 1  # span over (n-1) gaps


@pytest.mark.unit
def test_auto_svg_size_height_grows_with_time_span():
    """A longer timepoint span yields a taller canvas."""
    short = {1: (0.0, 0.0, 5.0, 0.0)}
    tall = {1: (0.0, 0.0, 500.0, 0.0)}
    _, h_short = _auto_svg_size(short)
    _, h_tall = _auto_svg_size(tall)
    assert h_tall > h_short


@pytest.mark.unit
def test_auto_svg_size_falls_back_to_generations_for_degenerate_spans():
    """Zero-width spans size height by generation count, not span."""
    nodes = {i: (float(i), float(i), float(i), float(i)) for i in range(50)}
    _, height = _auto_svg_size(nodes)
    assert height > _AUTO_MIN_HEIGHT


@pytest.mark.unit
def test_auto_svg_size_clamps_to_maximum():
    """An enormous tree clamps to the max canvas rather than growing unbounded."""
    huge = {i: (float(i), 0.0, 1e9, 0.0) for i in range(1_000_000)}
    width, height = _auto_svg_size(huge)
    assert width == _AUTO_MAX_WIDTH
    assert height == _AUTO_MAX_HEIGHT


@pytest.mark.unit
def test_auto_svg_size_dedups_shared_x_positions():
    """Nodes sharing an x-position count once (internal nodes overlap leaves)."""
    nodes = dict.fromkeys(range(20), (1.5, 0.0, 1.0, 0.0))
    width, _ = _auto_svg_size(nodes)
    assert width == _AUTO_MIN_WIDTH  # one distinct x -> floor


# ---------------------------------------------------------------------------
# render_tree_svg / render_all_trees_svg backward compatibility
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_render_tree_svg_lone_root_renders_single_bar():
    """An empty graph with a valid root lays out the root as one bar (legacy)."""
    svg = render_tree_svg({}, np.zeros((0, 5)), 1)
    assert svg.startswith("<svg")
    assert "Lineage Tree #1" in svg


@pytest.mark.unit
def test_render_tree_svg_default_matches_emit_with_legacy_defaults():
    """No new args reproduces the legacy volume-driven styling via _emit_tree_svg."""
    track_data = _make_track_data()
    volumes = {10: 500.0, 11: 150.0, 12: 800.0, 13: 50.0}  # 11, 13 below 200 µm³
    nodes, edges = layout_tree(_GRAPH, track_data, 10)

    expected_colors: dict[int, str] = {}
    expected_labels: dict[int, str] = {}
    expected_flags: dict[int, str] = {}
    for tid in nodes:
        vol = volumes.get(tid)
        if vol is not None and vol < 200.0:
            expected_colors[tid] = "hsl(0, 80%, 50%)"
            expected_flags[tid] = _SMALL_VOLUME_FLAG
        label = str(tid)
        if vol is not None:
            label += f" ({vol:.0f}µm³)"
        expected_labels[tid] = label

    expected = _emit_tree_svg(
        nodes,
        edges,
        labels=expected_labels,
        colors=expected_colors,
        flags=expected_flags,
        width=800,
        height=600,
        title="Lineage Tree #10",
    )
    assert render_tree_svg(_GRAPH, track_data, 10, volumes=volumes) == expected


@pytest.mark.unit
def test_render_tree_svg_small_volume_default_thickens_without_badge():
    """A below-threshold volume thickens the bar and uses red, but draws no badge."""
    track_data = _make_track_data()
    svg = render_tree_svg(_GRAPH, track_data, 10, volumes={13: 50.0})
    assert "hsl(0, 80%, 50%)" in svg  # small-volume red
    assert 'stroke-width="4"' in svg
    assert "<circle" not in svg  # soft flag -> no QC badge


@pytest.mark.unit
def test_render_tree_svg_default_no_volume_has_no_thick_or_badge():
    """With no volumes every bar is the default width 3 and unbadged."""
    track_data = _make_track_data()
    svg = render_tree_svg(_GRAPH, track_data, 10)
    assert 'stroke-width="3"' in svg
    assert 'stroke-width="4"' not in svg
    assert "<circle" not in svg


@pytest.mark.unit
def test_render_tree_svg_colors_and_flags_override_legacy_defaults():
    """Explicit colors/flags override the volume-driven defaults per track."""
    track_data = _make_track_data()
    svg = render_tree_svg(
        _GRAPH,
        track_data,
        10,
        volumes={13: 50.0},  # would normally make 13 red/small
        colors={13: "#00ff00"},
        flags={13: "split_oversegmentation"},
    )
    assert 'stroke="#00ff00"' in svg
    assert "<circle" in svg  # a real QC flag -> badge
    assert "hsl(0, 80%, 50%)" not in svg  # default small-volume red overridden


@pytest.mark.unit
def test_render_tree_svg_custom_labels_appear():
    """Custom per-track labels are rendered instead of the track id."""
    track_data = _make_track_data()
    svg = render_tree_svg(_GRAPH, track_data, 10, labels={10: "ROOT-NODE"})
    assert "ROOT-NODE" in svg


@pytest.mark.unit
def test_render_tree_svg_partial_override_merges_with_defaults():
    """A partial override dict restyles only named tracks; others keep defaults."""
    track_data = _make_track_data()
    volumes = {10: 500.0, 11: 150.0, 12: 800.0, 13: 50.0}  # 11, 13 below 200 µm³
    svg = render_tree_svg(
        _GRAPH,
        track_data,
        10,
        volumes=volumes,
        labels={10: "ROOT-NODE"},  # only track 10 overridden
    )
    # Track 10 uses the override label.
    assert "ROOT-NODE" in svg
    # Other tracks keep their volume-driven default labels (not bare ids, not lost).
    assert "11 (150µm³)" in svg
    assert "12 (800µm³)" in svg
    # And the small-volume defaults for 11/13 survive (colors/flags not wiped).
    assert "hsl(0, 80%, 50%)" in svg
    assert 'stroke-width="4"' in svg


@pytest.mark.unit
def test_render_all_trees_svg_empty_graph_returns_empty():
    """No roots yields an empty combined SVG string."""
    assert render_all_trees_svg({}, np.zeros((0, 5))) == ""


@pytest.mark.unit
def test_render_all_trees_svg_threads_styling_through():
    """labels/colors/flags reach the per-cell render in the combined SVG."""
    track_data = _make_track_data()
    svg = render_all_trees_svg(
        _GRAPH,
        track_data,
        colors={10: "#abcdef"},
        flags={11: "gate_violation"},
        labels={10: "ROOTLBL"},
    )
    assert 'stroke="#abcdef"' in svg
    assert "<circle" in svg
    assert "ROOTLBL" in svg


# ---------------------------------------------------------------------------
# load_track_volumes (memoized JSON parse)
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_load_track_volumes_caches_repeat_calls(tmp_path, monkeypatch):
    """Test the tracking JSON is parsed once then served from cache on repeats."""
    json_path = tmp_path / "tracking_data.json"
    json_path.write_text(
        json.dumps(
            {
                "tracks": {
                    "1": [{"volume_um3": 10.0}, {"volume_um3": 20.0}],
                    "2": [{"volume_um3": 30.0}],
                }
            }
        )
    )

    _load_track_volumes_cached.cache_clear()
    try:
        calls = []
        real_load = json.load
        # load_track_volumes does a local `import json`, which resolves the same
        # module object, so patching json.load here is observed by the parser.
        monkeypatch.setattr(json, "load", lambda fh: calls.append(1) or real_load(fh))

        v1 = load_track_volumes(str(json_path), (1.0, 1.0, 1.0))
        v2 = load_track_volumes(str(json_path), (1.0, 1.0, 1.0))

        assert v1 == {1: 15.0, 2: 30.0} and v2 == v1
        assert len(calls) == 1  # second call hit the lru_cache, no re-parse
    finally:
        _load_track_volumes_cached.cache_clear()


@pytest.mark.unit
def test_load_track_volumes_returns_fresh_copy(tmp_path):
    """Test mutating a returned volumes dict does not corrupt the cached parse."""
    json_path = tmp_path / "tracking_data.json"
    json_path.write_text(json.dumps({"tracks": {"1": [{"volume_um3": 10.0}]}}))

    _load_track_volumes_cached.cache_clear()
    try:
        v1 = load_track_volumes(str(json_path), (1.0, 1.0, 1.0))
        v1[1] = 999.0
        v1[42] = 7.0  # mutate the returned (fresh) dict

        v2 = load_track_volumes(str(json_path), (1.0, 1.0, 1.0))
        assert v2 == {1: 10.0}  # cache unaffected
    finally:
        _load_track_volumes_cached.cache_clear()
