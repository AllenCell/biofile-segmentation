"""Unit tests for bfs2.analytics.report_html (the generic offline HTML report shell)."""

from __future__ import annotations

import json
import re
import sys

import pytest

from bfs2.analytics.report_html import (
    DEFAULT_FIGURE_HEIGHT,
    SVG_POINT_LIMIT,
    Badge,
    BulletList,
    Callout,
    CodeBlock,
    Figure,
    KeyValues,
    Paragraph,
    ReportSection,
    ReportTable,
    Subheading,
    format_value,
    provenance_section,
    quantile_box_trace,
    render_document,
    scatter_trace_type,
    write_document,
)

pytestmark = pytest.mark.unit

EVIL = "<script>alert(1)</script>"


def _figure(title: str = "fig") -> dict:
    return {"data": [{"type": "bar", "x": ["a", "b"], "y": [1, 2]}], "layout": {"title": {"text": title}}}


def _specs(document: str) -> list[dict]:
    found = re.findall(
        r'<script type="application/json" class="plot-spec" data-target="[^"]+">(.*?)</script>', document
    )
    return [json.loads(text) for text in found]


def test_render_document_escapes_every_user_string():
    section = ReportSection(
        "s1",
        EVIL,
        (
            Paragraph(EVIL),
            Subheading(EVIL),
            BulletList((EVIL,)),
            KeyValues(((EVIL, EVIL), ("badge", Badge(EVIL, "bad")))),
            Callout(EVIL, tone="warn", title=EVIL),
            CodeBlock(EVIL, caption=EVIL),
            ReportTable((EVIL,), ((EVIL,),), caption=EVIL),
        ),
        lead=EVIL,
    )
    document = render_document(EVIL, [section], subtitle=EVIL, provenance={EVIL: EVIL}, generated_at=EVIL)
    assert EVIL not in document
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in document
    # Only the document's own scripts remain (the sort/plot loader); no plotly without figures.
    assert document.count("<script") == 1


def test_figure_json_cannot_close_its_script_element():
    pytest.importorskip("plotly")
    document = render_document("t", [ReportSection("s", "S", (Figure(_figure(EVIL)),))])
    assert EVIL not in document
    (spec,) = _specs(document)
    assert spec["layout"]["title"]["text"] == EVIL  # decodes back to the original text


def test_plotlyjs_embedded_exactly_once_for_several_figures():
    pytest.importorskip("plotly")
    from plotly.offline import get_plotlyjs

    sections = [
        ReportSection("a", "A", (Figure(_figure("one")), Figure(_figure("two"), half=True))),
        ReportSection("b", "B", (Figure(_figure("three")),)),
    ]
    document = render_document("t", sections)
    assert document.count('id="plotlyjs"') == 1
    assert document.count(get_plotlyjs()[:400]) == 1
    assert 'src="https://cdn.plot.ly' not in document
    assert len(_specs(document)) == 3
    assert document.count('class="plot-figure half"') == 1
    assert [f'id="figure-{i}"' in document for i in (1, 2, 3)] == [True, True, True]


def test_figure_ids_never_collide_with_section_ids():
    """A section called ``figure-1`` must not share its id with the first figure's plot container."""
    pytest.importorskip("plotly")
    sections = [
        ReportSection("figure-1", "Figure 1", (Figure(_figure("one")),)),
        ReportSection("figure-2", "Figure 2", (Figure(_figure("two")), Figure(_figure("three")))),
    ]
    document = render_document("t", sections)
    ids = re.findall(r'\sid="([^"]+)"', document)
    assert len(ids) == len(set(ids)), f"duplicate element ids: {sorted(i for i in ids if ids.count(i) > 1)}"
    plots = re.findall(r'<div class="plot" id="([^"]+)"', document)
    targets = re.findall(r'class="plot-spec" data-target="([^"]+)"', document)
    assert plots == targets == ["figure-3", "figure-4", "figure-5"]


def test_no_plotlyjs_without_figures():
    document = render_document("t", [ReportSection("a", "A", (Paragraph("text only"),))])
    assert 'id="plotlyjs"' not in document
    assert "plot-spec" not in document.split("<script>")[0]


def test_cdn_mode_links_the_installed_plotly_version():
    pytest.importorskip("plotly")
    from plotly.offline import get_plotlyjs_version

    document = render_document("t", [ReportSection("a", "A", (Figure(_figure()),))], plotlyjs="cdn")
    assert f'src="https://cdn.plot.ly/plotly-{get_plotlyjs_version()}.min.js"' in document
    assert len(document) < 200_000


def test_sections_get_numbered_headings_and_toc_anchors():
    sections = [ReportSection("first", "First"), ReportSection("second-part", "Second", lead="why")]
    document = render_document("Doc", sections, provenance={"bfs2_version": "9.9"})
    assert re.findall(r'<li><a href="#([^"]+)">', document) == ["first", "second-part", "provenance"]
    assert '<section class="report-section" id="first"><h2><span class="num">1.</span> First</h2>' in document
    assert '<span class="num">3.</span> Provenance' in document
    assert '<p class="lead">why</p>' in document
    assert "<title>Doc</title>" in document


def test_print_css_paginates_sections():
    document = render_document("t", [ReportSection("a", "A")])
    assert "@page { size: A4;" in document
    assert ".report-section { break-before: page;" in document
    assert '<meta name="viewport"' in document


def test_duplicate_and_invalid_section_ids_are_refused():
    with pytest.raises(ValueError, match="repeated: \\['a'\\]"):
        render_document("t", [ReportSection("a", "A"), ReportSection("a", "B")])
    with pytest.raises(ValueError, match="already|repeated"):
        render_document("t", [ReportSection("provenance", "P")], provenance={"x": 1})
    with pytest.raises(ValueError, match="not a valid anchor"):
        ReportSection("1 bad id", "x")


def test_the_plotlyjs_script_id_is_refused_as_a_section_id():
    """A section ``plotlyjs`` would share its id with the plotly.js script, so its TOC link would miss."""
    with pytest.raises(ValueError, match="reserved"):
        ReportSection("plotlyjs", "Plotly")
    with pytest.raises(ValueError, match="reserved"):
        provenance_section({"x": 1}, section_id="plotlyjs")


def test_block_validation_names_the_fix():
    with pytest.raises(ValueError, match="one cell per column"):
        ReportTable(("a", "b"), (("only one",),))
    with pytest.raises(ValueError, match="Unknown tone"):
        Badge("x", tone="purple")
    with pytest.raises(ValueError, match="Unknown tone"):
        Callout("x", tone="loud")


def test_unknown_block_type_raises():
    with pytest.raises(TypeError, match="Unsupported report block"):
        render_document("t", [ReportSection("a", "A", ("plain string",))])  # type: ignore[arg-type]


def test_tables_carry_sort_values_and_types():
    table = ReportTable(
        ("name", "value", "grade", "flag"),
        (("b", 2.5, Badge("severe", "bad", sort_key=3), True), ("a", None, Badge("plain"), False)),
    )
    document = render_document("t", [ReportSection("a", "A", (table,))])
    assert 'class="report-table sortable"' in document
    assert '<td data-sort="2.5" data-type="num">2.500</td>' in document
    assert '<td data-sort="" data-type="num">n/a</td>' in document
    assert 'data-sort="3.0" data-type="num"><span class="badge tone-bad">severe</span>' in document
    assert 'data-sort="plain" data-type="text"><span class="badge tone-neutral">plain</span>' in document
    assert '<td data-sort="1" data-type="num">yes</td>' in document
    fixed = render_document("t", [ReportSection("a", "A", (ReportTable(("x",), (("y",),), sortable=False),))])
    assert 'class="report-table"' in fixed and "sortable" not in fixed.split("<script>")[0].split("<main>")[1]


def test_sortable_headers_are_buttons_a_keyboard_can_reach():
    """A sortable header holds a native button (focusable, Enter/Space click it); a fixed one stays plain text."""
    sortable = render_document("t", [ReportSection("a", "A", (ReportTable(("name", EVIL), (("x", 1),)),))])
    head = re.search(r"<thead>(.*?)</thead>", sortable).group(1)
    assert head == (
        '<tr><th scope="col"><button type="button" class="sort-button">name</button></th>'
        '<th scope="col"><button type="button" class="sort-button">&lt;script&gt;alert(1)&lt;/script&gt;</button>'
        "</th></tr>"
    )
    # The sort runs on the button's click, which a keyboard fires; a click handler on the <th> never gets focus.
    assert "th.querySelector('button.sort-button')" in sortable and "th.addEventListener" not in sortable
    fixed = render_document("t", [ReportSection("a", "A", (ReportTable(("x",), (("y",),), sortable=False),))])
    assert re.search(r"<thead>(.*?)</thead>", fixed).group(1) == '<tr><th scope="col">x</th></tr>'


@pytest.mark.parametrize(
    ("value", "text"),
    [
        (None, "n/a"),
        (True, "yes"),
        (False, "no"),
        (12000, "12000"),
        (0.0, "0.000"),
        (0.1577, "0.158"),
        (0.000241, "2.41e-04"),
        (12345.6, "12346"),
        (float("nan"), "n/a"),
        (float("inf"), "n/a"),
        ("text", "text"),
    ],
)
def test_format_value(value, text):
    assert format_value(value) == text


def test_scatter_trace_type_switches_to_webgl_above_the_limit():
    assert scatter_trace_type(SVG_POINT_LIMIT) == "scatter"
    assert scatter_trace_type(SVG_POINT_LIMIT + 1) == "scattergl"
    assert scatter_trace_type(50, limit=10) == "scattergl"


def test_quantile_box_trace_is_a_valid_plotly_box():
    trace = quantile_box_trace("B0", q1=1.0, median=2.0, q3=3.0, lowerfence=0.0, upperfence=5.0, color="#123456")
    assert trace["q1"] == [1.0] and trace["median"] == [2.0] and trace["upperfence"] == [5.0]
    assert trace["marker"] == {"color": "#123456"}
    pio = pytest.importorskip("plotly.io")
    pio.to_json({"data": [trace], "layout": {}}, validate=True)  # raises on an invalid property
    with pytest.raises(ValueError, match="lowerfence <= q1"):
        quantile_box_trace("bad", q1=3.0, median=2.0, q3=1.0, lowerfence=0.0, upperfence=5.0)


def test_figure_height_comes_from_block_then_layout_then_default():
    pytest.importorskip("plotly")
    tall = {"data": [], "layout": {"height": 640}}
    document = render_document(
        "t", [ReportSection("a", "A", (Figure(_figure()), Figure(tall), Figure(tall, height=200)))]
    )
    heights = re.findall(r'class="plot" id="figure-\d" style="height:(\d+)px"', document)
    assert heights == [str(DEFAULT_FIGURE_HEIGHT), "640", "200"]


def test_figures_accept_plotly_figure_objects():
    go = pytest.importorskip("plotly.graph_objects")
    document = render_document("t", [ReportSection("a", "A", (Figure(go.Figure(_figure("obj"))),))])
    (spec,) = _specs(document)
    assert spec["data"][0]["type"] == "bar"


def test_missing_plotly_gives_an_actionable_import_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "plotly.io", None)
    with pytest.raises(ImportError, match="bfs2\\[analytics\\]"):
        render_document("t", [ReportSection("a", "A", (Figure(_figure()),))])


def test_provenance_section_flattens_nested_entries():
    section = provenance_section(
        {
            "bfs2_version": "2.41.0",
            "git": {"commit": "abc", "dirty": False},
            "inputs": [{"path": "F:/a.csv", "size": 10}, {"path": "F:/b.csv", "size": None}],
            "batches": ["L1", "L2"],
            "empty": {},
        }
    )
    (table,) = section.blocks
    assert isinstance(table, ReportTable)
    assert dict(table.rows) == {
        "bfs2_version": "2.41.0",
        "git.commit": "abc",
        "git.dirty": "no",
        "inputs[0].path": "F:/a.csv",
        "inputs[0].size": "10",
        "inputs[1].path": "F:/b.csv",
        "inputs[1].size": "n/a",
        "batches": "L1, L2",
        "empty": "",
    }


def test_write_document_writes_utf8_with_lf_line_endings(tmp_path):
    text = render_document("µm → ✓", [ReportSection("a", "A", (Paragraph("line one\nline two"),))])
    path = write_document(tmp_path / "doc.html", text)
    raw = path.read_bytes()
    assert b"\r\n" not in raw
    assert raw.decode("utf-8") == text
    assert "µm → ✓" in raw.decode("utf-8")
