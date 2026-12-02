"""The analysis guidance: the system prompt's section on analysing results, the guide topics, and
``bfs_analysis_guide``. The guidance must never send Claude to a tool or a setting that does not exist."""

from __future__ import annotations

import asyncio
import re

import pytest

pytest.importorskip("mcp")

from bfs2.config._default_params import DEFAULT_PARAMS
from bfs2.config.params_io import ensure_default_params
from bfs2.ui.assistant.analysis_guide import (
    BATCH_TOOLS,
    DATA_TOOLS,
    GUIDE_TOPICS,
    PLANNED_TOOLS,
    PLOT_TOOLS,
    TOPICS,
    VIEWER_TOOLS,
    GuideTools,
    analysis_prompt,
    tools_named,
)
from bfs2.ui.assistant.batch_tools import BatchTools
from bfs2.ui.assistant.data_tools import DataTools
from bfs2.ui.assistant.plot_tools import PlotTools
from bfs2.ui.assistant.router import SYSTEM_PROMPT, AssistantRouter
from bfs2.ui.assistant.session import AssistantSession
from bfs2.ui.assistant.tools import AssistantTools
from bfs2.ui.assistant.viewer_tools import ViewerTools

HEADER = "Analysing results (features, classes, tracks) of one project or several:"
EVERY_TOOL = frozenset(AssistantTools.TOOL_NAMES) | frozenset(PLANNED_TOOLS)
CORE_ONLY = frozenset(AssistantTools.CORE_TOOL_NAMES) | frozenset(GuideTools.TOOL_NAMES)
FULL_SECTION = analysis_prompt(EVERY_TOOL)
GUIDANCE = {
    "system prompt": SYSTEM_PROMPT,
    "full analysis section": FULL_SECTION,
    **{f"guide {topic}": text for topic, text in GUIDE_TOPICS.items()},
}
#: The analysis section with every planned tool registered: ~840 tokens on top of the ~2.7k-token setup prompt.
MAX_ANALYSIS_PROMPT_CHARS = 3500
#: Registry stage prefixes a parameter named in the guidance would carry.
_PARAM = re.compile(r"\b(?:prof|feat|seg|track|denoise|crop|blackref|pipeline|post)_[a-z0-9_]+\b")


@pytest.fixture
def session(tmp_path):
    csv = tmp_path / "configs" / "processing_parameters.csv"
    ensure_default_params(csv)
    return AssistantSession(tmp_path, csv)


# ---------------------------------------------------------------- the system prompt section
@pytest.mark.unit
def test_tools_named_lists_each_tool_once_in_order():
    text = "Call bfs_qc_checks, then bfs_plot(chart=box); bfs_qc_checks again. The bfs_* tools; mcp__bfs__x."
    assert tools_named(text) == ["bfs_qc_checks", "bfs_plot"]


@pytest.mark.unit
def test_analysis_prompt_keeps_the_principles_and_drops_lines_naming_missing_tools():
    core = analysis_prompt(CORE_ONLY)
    assert core.startswith(HEADER + "\n") and core.endswith("\n")
    assert not set(tools_named(core)) & set(PLANNED_TOOLS), "a line names a tool this build lacks"
    for principle in ("not the cell", "no correction can separate them", "fewer than 3 replicates", "say how many"):
        assert principle in core
    assert "bfs_analysis_guide(topic)" in core
    core_lines = core.splitlines()[1:]
    full_lines = FULL_SECTION.splitlines()[1:]
    assert len(full_lines) > len(core_lines) and set(core_lines) <= set(full_lines)
    assert [line for line in full_lines if line in core_lines] == core_lines, "the kept lines keep their order"


@pytest.mark.unit
def test_a_build_with_the_data_tools_but_not_the_batch_tools_names_no_batch_tool():
    section = analysis_prompt(CORE_ONLY | set(DATA_TOOLS))
    assert "bfs_describe_features" in section and "bfs_compare_projects" in section
    assert not set(tools_named(section)) & set(BATCH_TOOLS)
    assert "bfs_recommend_normalization" not in section and "bfs_batch_effect_report" not in section


@pytest.mark.unit
def test_the_full_analysis_section_stays_compact():
    """Measured: 3,354 characters (about 840 tokens) with every planned tool registered; the setup prompt
    before it is 10,702."""
    assert HEADER in FULL_SECTION
    assert len(FULL_SECTION) <= MAX_ANALYSIS_PROMPT_CHARS, len(FULL_SECTION)


@pytest.mark.unit
def test_the_system_prompt_ends_with_the_section_for_this_builds_tools():
    assert SYSTEM_PROMPT.endswith(analysis_prompt(AssistantTools.TOOL_NAMES))
    assert set(tools_named(SYSTEM_PROMPT)) <= set(AssistantTools.TOOL_NAMES), "the prompt names a missing tool"
    assert "bfs_analysis_guide" in AssistantTools.TOOL_NAMES


@pytest.mark.unit
def test_the_system_prompt_no_longer_says_claude_cannot_see_images():
    assert "cannot see images" not in SYSTEM_PROMPT
    assert "see only what they return" in SYSTEM_PROMPT and "cannot read files or use a shell" in SYSTEM_PROMPT


@pytest.mark.unit
def test_the_router_hands_the_cli_the_assembled_prompt(session):
    router = AssistantRouter(session, command=["claude"])
    try:
        assert router._system_prompt_file().read_text(encoding="utf-8") == SYSTEM_PROMPT
    finally:
        router.close()


# ---------------------------------------------------------------- names the guidance uses
@pytest.mark.unit
@pytest.mark.parametrize("source", sorted(GUIDANCE))
def test_every_tool_the_guidance_names_is_registered_or_planned(source):
    unknown = set(tools_named(GUIDANCE[source])) - EVERY_TOOL
    assert not unknown, f"{source} names {sorted(unknown)}, which no package registers or plans"


@pytest.mark.unit
def test_the_planned_tool_lists_are_distinct_from_each_other_and_from_the_built_ones():
    assert len(set(PLANNED_TOOLS)) == len(PLANNED_TOOLS)
    assert not set(PLANNED_TOOLS) & set(AssistantTools.CORE_TOOL_NAMES)
    assert not set(PLANNED_TOOLS) & set(GuideTools.TOOL_NAMES)
    assert all(name.startswith("bfs_") for name in PLANNED_TOOLS)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("mixin", "planned", "constant"),
    [
        (DataTools, DATA_TOOLS, "DATA_TOOLS"),
        (PlotTools, PLOT_TOOLS, "PLOT_TOOLS"),
        (ViewerTools, VIEWER_TOOLS, "VIEWER_TOOLS"),
        (BatchTools, BATCH_TOOLS, "BATCH_TOOLS"),
    ],
)
def test_a_theme_that_ships_tools_ships_the_ones_the_guidance_names(mixin, planned, constant):
    """Otherwise the prompt silently drops the lines naming the planned tools (a rename looks like a missing tool)."""
    if not mixin.TOOL_NAMES:
        pytest.skip(f"{mixin.__name__} registers no tools yet")
    missing = sorted(set(planned) - set(mixin.TOOL_NAMES))
    assert not missing, (
        f"{mixin.__name__} does not register {missing}: rename them in analysis_guide.{constant} and in the "
        "guide texts to the names it ships"
    )


@pytest.mark.unit
def test_every_parameter_the_guidance_names_is_registered():
    registered = {row["Parameter"] for row in DEFAULT_PARAMS}
    named = {match for text in [FULL_SECTION, *GUIDE_TOPICS.values()] for match in _PARAM.findall(text)}
    expected = {"prof_corrections", "prof_batch_column", "prof_control_column", "prof_control_label"}
    assert expected | {"feat_plate_metadata_csv"} <= named, "the scan found the parameters it is meant to check"
    assert named <= registered, f"not registered in DEFAULT_PARAMS: {sorted(named - registered)}"


@pytest.mark.unit
@pytest.mark.parametrize("source", sorted(GUIDANCE))
def test_the_guidance_uses_plain_punctuation(source):
    text = GUIDANCE[source]
    assert "\N{EM DASH}" not in text and "\N{EN DASH}" not in text, source


# ---------------------------------------------------------------- the guide topics
@pytest.mark.unit
def test_every_topic_has_a_guide_of_useful_length():
    assert len(TOPICS) == 10 and set(GUIDE_TOPICS) == set(TOPICS)
    for topic, text in GUIDE_TOPICS.items():
        assert 500 <= len(text) <= 3000, (topic, len(text))


@pytest.mark.unit
def test_the_guides_teach_refusal_where_the_design_cannot_answer():
    assert "no analysis can separate" in GUIDE_TOPICS["batch_effects"]
    assert "do not normalize" in GUIDE_TOPICS["normalization"]
    assert "refuse" in GUIDE_TOPICS["dose_response"] and "not doses" in GUIDE_TOPICS["dose_response"]
    assert "describe, do not infer" in GUIDE_TOPICS["statistics"]
    assert GUIDE_TOPICS["over_interpretation"].startswith("Refuse to conclude")


@pytest.mark.unit
def test_the_guides_quote_the_thresholds_the_engines_use():
    """The QC, group-comparison and curve-fit engines decide with these numbers; the guide must not drift."""
    pytest.importorskip("duckdb")
    pytest.importorskip("scipy")
    from bfs2.analytics import curve_fits
    from bfs2.analytics.explore import groups, qc

    text = GUIDE_TOPICS["qc"]
    assert f"|z| >= {qc.OUTLIER_Z:g}" in text and f"{qc.BORDERLINE_Z:.1f} to {qc.OUTLIER_Z:g}" in text
    assert "(1.4826 x MAD)" in text and qc._MAD_SCALE == 1.4826
    assert f"fewer than {qc.MIN_SCENES_FOR_Z} scenes" in text
    assert f"below {qc.DEBRIS_FACTOR:g}x" in text and f"above {qc.OVERSIZE_FACTOR:g}x" in text
    assert f"fewer than {qc.SHORT_TRACK_FRAMES} frames" in text
    assert f"fewer than {qc.SHORT_TRACK_FRAMES} frames" in GUIDE_TOPICS["timelapse"]
    for topic in ("statistics", "workflow"):
        assert f"fewer than {groups.MIN_REPLICATES} replicates" in GUIDE_TOPICS[topic].lower()
    hill4 = curve_fits.MODELS["hill4"]
    assert f"at least {len(hill4.params) + 1 + hill4.extra_distinct_x} dose levels" in GUIDE_TOPICS["dose_response"]
    assert f"steeper than {curve_fits._STEP_LIKE_HILL:g}" in GUIDE_TOPICS["dose_response"]


# ---------------------------------------------------------------- the tool
@pytest.mark.unit
def test_the_guide_tool_returns_the_topic_and_what_this_build_lacks(session):
    tools = AssistantTools(session)
    result = tools.bfs_analysis_guide("normalization")
    assert result["ok"] is True and result["topic"] == "normalization"
    assert result["guide"] == GUIDE_TOPICS["normalization"]
    missing = [name for name in tools_named(result["guide"]) if name not in AssistantTools.TOOL_NAMES]
    assert result.get("not_available", []) == missing
    assert ("note" in result) == bool(missing)


@pytest.mark.unit
def test_the_guide_tool_lists_tools_named_in_the_guide_that_are_not_registered():
    class OnlyTheGuide(GuideTools):
        pass

    class EveryTool(GuideTools):
        TOOL_NAMES = tuple(EVERY_TOOL)

    lacking = OnlyTheGuide().bfs_analysis_guide("batch_effects")
    assert lacking["not_available"] == ["bfs_compare_projects", "bfs_batch_effect_report"]
    assert "does not have" in lacking["note"]
    complete = EveryTool().bfs_analysis_guide("batch_effects")
    assert "not_available" not in complete and "note" not in complete


@pytest.mark.unit
def test_an_unknown_topic_is_refused_by_the_tool_schema(session):
    from mcp.server.mcpserver.exceptions import ToolError

    from bfs2.ui.assistant.server import create_server

    server = create_server(AssistantTools(session))
    tool = {t.name: t for t in asyncio.run(server.list_tools())}["bfs_analysis_guide"]
    assert tool.input_schema["properties"]["topic"]["enum"] == list(TOPICS)
    assert tool.input_schema["required"] == ["topic"] and tool.input_schema.get("additionalProperties") is False
    with pytest.raises(ToolError, match="topic"):
        asyncio.run(server.call_tool("bfs_analysis_guide", {"topic": "astrology"}))
    with pytest.raises(ToolError, match="Extra inputs are not permitted"):
        asyncio.run(server.call_tool("bfs_analysis_guide", {"topic": "qc", "detail": "high"}))


@pytest.mark.unit
def test_the_guide_tools_description_fits_the_new_tool_budget():
    doc = GuideTools.bfs_analysis_guide.__doc__ or ""
    assert 0 < len(doc) <= 900
    assert all(topic in doc for topic in TOPICS), "the description names every topic"
