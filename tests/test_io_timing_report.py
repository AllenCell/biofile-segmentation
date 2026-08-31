"""Tests for the HTML timing report (bfs2.io.timing_report)."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from bfs2.io.timelapse_timing import StackTiming, TimelapseTimingProfile, profile_rows
from bfs2.io.timing_report import (
    MAX_TRACES,
    FileSummary,
    cohort_stats,
    drift_histogram,
    interval_trace_chart,
    looks_like_timing_rows,
    measured_vs_nominal_chart,
    profiles_from_rows,
    render_report_html,
    summarize_profile,
    write_report_html,
)


def make_profile(
    name: str = "exp.nd2",
    *,
    num_timepoints: int = 12,
    interval_s: float = 10.0,
    drift_s: float = 0.0,
    nominal_interval_s: float | None = 10.0,
    duration_s: float = 3.0,
    scene: int = 0,
) -> TimelapseTimingProfile:
    """A profile whose interval grows by ``drift_s`` seconds each timepoint."""
    stacks = []
    start = 0.0
    for timepoint in range(num_timepoints):
        gap = None if timepoint == 0 else interval_s + drift_s * timepoint
        if gap is not None:
            start += gap
        stacks.append(StackTiming(timepoint=timepoint, start_s=start, duration_s=duration_s, interval_s=gap))
    return TimelapseTimingProfile(
        path=name,
        scene=scene,
        num_timepoints=num_timepoints,
        num_scenes=1,
        num_channels=2,
        num_z=20,
        nominal_interval_s=nominal_interval_s,
        stacks=stacks,
        source="AcqTimesCache",
    )


@pytest.mark.unit
def test_summarize_profile_reports_measured_interval_and_drift():
    """Test that summarize_profile carries the measured numbers off the profile."""
    summary = summarize_profile(make_profile(interval_s=10.0, drift_s=0.5))

    assert summary.file == "exp.nd2"
    assert summary.file_format == "ND2"
    assert summary.num_timepoints == 12
    assert summary.drift_s_per_timepoint == pytest.approx(0.5)
    assert summary.median_stack_duration_s == pytest.approx(3.0)
    assert summary.first_interval_s == pytest.approx(10.5)
    assert summary.last_interval_s == pytest.approx(15.5)


@pytest.mark.unit
def test_summarize_profile_overrun_is_measured_against_nominal():
    """Test that overrun_fraction compares the measured median to the declared interval."""
    summary = summarize_profile(make_profile(interval_s=12.0, nominal_interval_s=10.0))

    assert summary.overrun_fraction == pytest.approx(0.2)


@pytest.mark.unit
def test_summarize_profile_without_nominal_has_no_overrun():
    """Test that a file declaring no interval reports no overrun rather than zero."""
    summary = summarize_profile(make_profile(nominal_interval_s=None))

    assert summary.overrun_fraction is None


@pytest.mark.unit
def test_summarize_profile_all_zero_durations_report_no_stack_duration():
    """Test that one-stamp-per-stack timing does not read as instantaneous stacks."""
    summary = summarize_profile(make_profile(duration_s=0.0))

    assert summary.median_stack_duration_s is None


@pytest.mark.unit
def test_looks_like_timing_rows_distinguishes_saved_rows_from_a_file_list():
    """Test that only saved per-timepoint rows are recognised as timing rows."""
    assert looks_like_timing_rows(list(profile_rows(make_profile())[0].keys()))
    assert not looks_like_timing_rows(["file_path", "scene", "selected"])
    assert not looks_like_timing_rows([])
    assert not looks_like_timing_rows(None)


@pytest.mark.unit
def test_profiles_from_rows_round_trips_a_saved_profile():
    """Test that a profile survives a trip through profile_rows and back."""
    original = make_profile("exp.nd2", interval_s=10.0, drift_s=0.25)

    restored = profiles_from_rows(profile_rows(original))

    assert len(restored) == 1
    assert restored[0].path == "exp.nd2"
    assert restored[0].nominal_interval_s == pytest.approx(10.0)
    assert restored[0].source == "AcqTimesCache"
    assert [s.timepoint for s in restored[0].stacks] == list(range(12))
    assert restored[0].drift_s_per_timepoint == pytest.approx(0.25, abs=1e-6)


@pytest.mark.unit
def test_profiles_from_rows_groups_by_file_and_scene():
    """Test that two scenes of one file come back as two profiles."""
    rows = profile_rows(make_profile("exp.nd2", scene=0)) + profile_rows(make_profile("exp.nd2", scene=1))

    restored = profiles_from_rows(rows)

    assert sorted(p.scene for p in restored) == [0, 1]


@pytest.mark.unit
def test_profiles_from_rows_skips_rows_missing_their_timing():
    """Test that a blank or unparsable row is dropped instead of poisoning the profile."""
    rows = profile_rows(make_profile())
    rows.append({**rows[0], "start_s": ""})
    rows.append({**rows[0], "file": ""})
    rows.append({**rows[0], "timepoint": "not-a-number"})

    restored = profiles_from_rows(rows)

    assert len(restored) == 1
    assert len(restored[0].stacks) == 12


@pytest.mark.unit
def test_cohort_stats_counts_files_whose_interval_grew():
    """Test that cohort_stats separates drifting files from steady ones."""
    steady = [summarize_profile(make_profile(f"steady_{i}.nd2")) for i in range(3)]
    drifting = [summarize_profile(make_profile(f"drift_{i}.nd2", drift_s=1.0)) for i in range(2)]

    stats = cohort_stats(steady + drifting)

    assert stats["files"] == 5
    assert stats["growing"] == 2
    assert stats["worst"] is not None
    assert stats["median_drift_s_per_tp"] == pytest.approx(0.0)


@pytest.mark.unit
def test_cohort_stats_on_single_timepoint_files_reports_no_drift():
    """Test that files with no measurable interval leave the drift fields empty."""
    stats = cohort_stats([summarize_profile(make_profile(num_timepoints=1))])

    assert stats["median_drift_s_per_tp"] is None
    assert stats["worst"] is None
    assert stats["growing"] == 0


@pytest.mark.unit
@pytest.mark.parametrize(
    "builder",
    [
        lambda profiles, summaries: interval_trace_chart(profiles),
        lambda profiles, summaries: drift_histogram(summaries),
        lambda profiles, summaries: measured_vs_nominal_chart(summaries),
    ],
)
def test_charts_render_well_formed_svg(builder):
    """Test that each chart emits SVG a parser accepts."""
    profiles = [make_profile("a.nd2", drift_s=0.3), make_profile("b.czi", interval_s=30.0, nominal_interval_s=25.0)]
    summaries = [summarize_profile(p) for p in profiles]

    svg, _ = builder(profiles, summaries)

    assert svg.startswith("<svg")
    ET.fromstring(svg)


@pytest.mark.unit
def test_charts_explain_themselves_when_there_is_nothing_to_plot():
    """Test that an unplottable cohort returns a reason instead of an empty chart."""
    single = [make_profile(num_timepoints=1)]
    summaries = [summarize_profile(p) for p in single]

    for svg, note in (interval_trace_chart(single), drift_histogram(summaries)):
        assert svg == ""
        assert note

    svg, note = measured_vs_nominal_chart([summarize_profile(make_profile(nominal_interval_s=None))])
    assert svg == ""
    assert note


@pytest.mark.unit
def test_interval_trace_chart_samples_and_says_so_beyond_the_cap():
    """Test that a cohort past MAX_TRACES is sampled with the sampling stated."""
    profiles = [make_profile(f"exp_{i}.nd2") for i in range(MAX_TRACES + 5)]

    svg, note = interval_trace_chart(profiles)

    assert svg.count("<path") == MAX_TRACES
    assert f"{MAX_TRACES} of {MAX_TRACES + 5}" in note


@pytest.mark.unit
def test_measured_vs_nominal_chart_notes_files_it_could_not_plot():
    """Test that files without a usable nominal interval are counted, not dropped silently."""
    summaries = [
        summarize_profile(make_profile("a.nd2")),
        summarize_profile(make_profile("b.nd2", nominal_interval_s=None)),
    ]

    _, note = measured_vs_nominal_chart(summaries)

    assert "1 file(s)" in note


@pytest.mark.unit
def test_render_report_html_includes_every_file_and_both_formats():
    """Test that the report names each profiled file and colours ND2 apart from CZI."""
    profiles = [make_profile("nikon.nd2", drift_s=0.4), make_profile("zeiss.czi", interval_s=20.0)]

    report = render_report_html(profiles, title="Cohort")

    assert "<title>Cohort</title>" in report
    assert "nikon.nd2" in report
    assert "zeiss.czi" in report
    assert "ND2" in report and "CZI" in report


@pytest.mark.unit
def test_render_report_html_escapes_file_names():
    """Test that a file name containing markup cannot inject HTML into the report."""
    report = render_report_html([make_profile("<img src=x onerror=alert(1)>.nd2")])

    assert "<img src=x" not in report
    assert "&lt;img src=x onerror=alert(1)&gt;" in report


@pytest.mark.unit
def test_render_report_html_with_no_profiles_says_so():
    """Test that an empty run produces a report that states it, not a broken page."""
    report = render_report_html([])

    assert "No timing profiles to report." in report


@pytest.mark.unit
def test_write_report_html_creates_parent_directories(tmp_path: Path):
    """Test that the report is written even when its directory does not exist yet."""
    target = tmp_path / "reports" / "timing.html"

    written = write_report_html([make_profile()], target)

    assert written == target
    assert target.read_text(encoding="utf-8").startswith("<title>")


@pytest.mark.unit
def test_file_summary_overrun_ignores_a_nonpositive_nominal_interval():
    """Test that a zero or negative declared interval yields no overrun ratio."""
    summary = FileSummary(
        file="a.nd2",
        file_format="ND2",
        source="AcqTimesCache",
        scene=0,
        num_timepoints=3,
        nominal_interval_s=0.0,
        median_interval_s=10.0,
        first_interval_s=10.0,
        last_interval_s=10.0,
        drift_s_per_timepoint=0.0,
        median_stack_duration_s=1.0,
        total_elapsed_h=0.1,
    )

    assert summary.overrun_fraction is None
