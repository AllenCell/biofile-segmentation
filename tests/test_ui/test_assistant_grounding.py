"""The grounding guard: numbers in Claude's reply are looked up among the request's tool results."""

from __future__ import annotations

import json
import logging

import pytest

from bfs2.ui.assistant.grounding import (
    SMALL_INTEGER,
    Grounding,
    GroundingLog,
    Number,
    check,
    event_texts,
    extract_numbers,
    reference_values,
)

#: A bfs_describe_features-like result (numbers rounded to 4 significant digits, as the tools return them).
DESCRIBE = json.dumps(
    {
        "ok": True,
        "projects": [
            {
                "objects": 9815,
                "scenes": {"count": 25, "min": 161, "median": 392.6, "max": 563},
                "missing_patterns": [{"rows_missing": 1549, "fraction": 0.1578, "columns": 319}],
                "median_volume": 4719.58,
                "slope": -0.051,
                "accuracy": 0.586,
            }
        ],
    }
)


def _texts(numbers: list[Number]) -> list[str]:
    return [n.text for n in numbers]


# ---------------------------------------------------------------- what a reply states
@pytest.mark.unit
def test_extract_numbers_keeps_the_text_as_written():
    numbers = extract_numbers("9,815 objects, 15.78% missing, a 1.7x ratio, slope \N{MINUS SIGN}0.051 and 4.2e-05.")
    assert numbers == [
        Number("9,815", 9815.0, False),
        Number("15.78%", 15.78, True),
        Number("1.7x", 1.7, False),
        Number("\N{MINUS SIGN}0.051", -0.051, False),
        Number("4.2e-05", 4.2e-05, False),
    ]


@pytest.mark.unit
@pytest.mark.parametrize(
    "text",
    [
        "Step 12 compares the groups.",
        "## 12. Results",
        "13. Next, the plates.",
        "14) and then",
        "Table 15 and figure 16, #17, no. 18",
        "Imaged in 2025 on 2025-11-18 at 10:30.",
        "BFS2 2.41.0 and version 3.13.2",
        "Scene S12, channel C0, 3D, gpu_volume_um3_C0_nuclei and cp_Contrast_3_00_64.",
        "Saved to D:/data/plate_12/run_44.csv and https://example.org/a/123.",
        "a 95% CI, 99 % confidence and 80% power",
        f"{SMALL_INTEGER} wells and fewer than 3 replicates in 2 of them",
    ],
)
def test_ordinals_identifiers_paths_dates_versions_and_conventions_are_not_checked(text):
    assert extract_numbers(text) == []


@pytest.mark.unit
def test_small_integers_are_checked_when_written_as_a_ratio_or_percent():
    assert _texts(extract_numbers("3x more, 5% of objects, 11 scenes")) == ["3x", "5%", "11"]


@pytest.mark.unit
def test_a_range_gives_both_ends_and_a_list_marker_needs_its_line_start():
    assert _texts(extract_numbers("the axis ran 120-886 um3")) == ["120", "886"]
    assert _texts(extract_numbers("Of 9815 objects 12. were small")) == ["9815", "12"]
    assert _texts(extract_numbers("Results:\n  15. Volume\n> 16) Count\n- 17. Size")) == []


# ---------------------------------------------------------------- what counts as found
@pytest.mark.unit
def test_a_number_a_tool_returned_is_grounded_in_any_formatting():
    reply = (
        "There are 9,815 objects in 25 scenes; 1549 rows (15.78%) have no volume. Median volume 4719.58, "
        "or 4720 at four significant digits; slope -0.051, a drop of 0.051; accuracy 0.586."
    )
    result = check(reply, [DESCRIBE])
    assert result == Grounding(checked=9, ungrounded=(), complete=True)


@pytest.mark.unit
def test_a_number_no_tool_returned_is_reported_once_as_written():
    reply = "The ratio is 1.7x. Volume is 4700 um3, accuracy 0.59, again 1.7x, and 9815 objects."
    result = check(reply, [DESCRIBE])
    assert result.ungrounded == ("1.7x", "4700", "0.59"), "rounding of Claude's own is not a tool's number"
    assert result.checked == 5
    assert check("The ratio is 1.7x.", ['{"ratio": 1.7}']).ungrounded == ()


@pytest.mark.unit
def test_numbers_the_user_gave_are_not_flagged():
    reply = "At 3.15% laser power the median is 4719.58; at 6.3% it is 8226.84."
    assert check(reply, [DESCRIBE]).ungrounded == ("3.15%", "6.3%", "8226.84")
    assert check(reply, [DESCRIBE], user_text="Compare 3.15% with 6.3%, medians 8,226.84?").ungrounded == ()


@pytest.mark.unit
def test_a_percent_in_a_tool_text_grounds_its_fraction():
    assert check("0.1578 of rows", ["15.78% of rows lack nuclei"]).ungrounded == ()


@pytest.mark.unit
def test_reference_values_read_numbers_generously():
    values = reference_values('{"scene": "S12", "n": 9,815, "share": "15.78%", "e": 1e-05}')
    assert {12.0, 9815.0, 9.0, 815.0, 15.78, 1e-05} <= values
    assert any(value == pytest.approx(0.1578) for value in values), "a percent also gives its fraction"


# ---------------------------------------------------------------- the router's stream
def _tool_result(content):
    return {"type": "user", "message": {"role": "user", "content": [{"type": "tool_result", "content": content}]}}


@pytest.mark.unit
def test_event_texts_takes_tool_results_and_tool_arguments_only():
    image = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo123456"}}
    assert event_texts(_tool_result("plain 1549")) == ["plain 1549"]
    assert event_texts(_tool_result([{"type": "text", "text": DESCRIBE}, image])) == [DESCRIBE]
    call = {"type": "tool_use", "name": "mcp__bfs__bfs_query_features", "input": {"where": [{"value": 20}]}}
    assert event_texts({"type": "assistant", "message": {"content": [call]}}) == ['{"where": [{"value": 20}]}']
    said = {"type": "assistant", "message": {"content": [{"type": "text", "text": "I found 1.7x."}]}}
    assert event_texts(said) == [], "Claude's own words never ground its reply"
    assert event_texts({"type": "system", "subtype": "init", "model": "claude-sonnet-5-5"}) == []
    assert event_texts({"type": "user", "message": {"content": "The user wrote 42"}}) == []


@pytest.mark.unit
def test_a_log_fed_the_streamed_events_checks_the_final_reply():
    """As the router would use it: every stream-json event of one request, then the reply."""
    events = [
        {"type": "system", "subtype": "init", "model": "claude-sonnet-5-5"},
        {
            "type": "assistant",
            "message": {"content": [{"type": "tool_use", "name": "mcp__bfs__bfs_qc_checks", "input": {"size": 20}}]},
        },
        _tool_result([{"type": "text", "text": DESCRIBE}]),
        {"type": "assistant", "message": {"content": [{"type": "text", "text": "Volume rose 2.4x."}]}},
    ]
    log = GroundingLog()
    for event in events:
        log.add_event(event)
    reply = "9,815 objects; 1,549 (15.78%) lack a volume; objects under 20 um3 are debris; volume rose 2.4x."
    result = log.check(reply)
    assert result.ungrounded == ("2.4x",) and result.checked == 5
    assert result.to_dict() == {"checked": 5, "ungrounded": ["2.4x"], "complete": True}


@pytest.mark.unit
def test_a_full_log_stops_recording_and_says_the_check_is_incomplete(caplog):
    caplog.set_level(logging.WARNING, logger="bfs2.ui.assistant.grounding")
    log = GroundingLog(max_values=3)
    log.add_text("11 12 13")
    log.add_text("11 14 15")
    result = log.check("Values 12, 13 and 14.")
    assert result.complete is False and result.ungrounded == ("14",)
    assert "later ones are not recorded" in caplog.text


@pytest.mark.unit
def test_the_result_fits_the_sessions_record(tmp_path):
    from bfs2.config.params_io import ensure_default_params
    from bfs2.ui.assistant.session import AssistantSession

    csv = tmp_path / "configs" / "processing_parameters.csv"
    ensure_default_params(csv)
    session = AssistantSession(tmp_path, csv)
    request = session.submit_request("Describe my results", model=None, effort=None)
    result = check("1.7x more than 9815", [DESCRIBE])
    session.record_grounding(request["id"], checked=result.checked, ungrounded=list(result.ungrounded))
    assert session.snapshot()["requests"][-1]["grounding"] == {"checked": 2, "ungrounded": ["1.7x"]}
