"""A timelapse's nominal interval is not evidence of what it actually did.

``TimeLoop.dPeriod`` is the interval NIS-Elements was *configured* with. When a
stack takes longer than that period to acquire, the next timepoint simply starts
late, and the file keeps advertising the configured period. The per-frame
``CustomData|AcqTimesCache!`` array is the record of what happened; these tests
cover the reduction of that array to per-stack starts, intervals, and durations.
"""

from __future__ import annotations

import numpy as np
import pytest

from bfs2.io.timelapse_timing import (
    StackTiming,
    TimelapseTimingProfile,
    build_stack_timings,
    format_profile_report,
    least_squares_slope,
    profile_rows,
)


def _profile(stacks: list[StackTiming], nominal_interval_s: float | None = 600.0) -> TimelapseTimingProfile:
    return TimelapseTimingProfile(
        path="/data/experiment.nd2",
        scene=0,
        num_timepoints=len(stacks),
        num_scenes=1,
        num_channels=2,
        num_z=3,
        nominal_interval_s=nominal_interval_s,
        stacks=stacks,
    )


@pytest.mark.unit
def test_build_stack_timings_constant_interval_reports_nominal_spacing():
    """Test that evenly spaced stacks yield the spacing as every interval."""
    # 3 timepoints x 2 frames per stack, stacks starting 600 s apart, each
    # stack taking 10 s to acquire.
    frame_times_s = np.array([0.0, 10.0, 600.0, 610.0, 1200.0, 1210.0])
    stack_indices = [[0, 1], [2, 3], [4, 5]]

    timings = build_stack_timings(frame_times_s, stack_indices)

    assert [t.timepoint for t in timings] == [0, 1, 2]
    assert [t.start_s for t in timings] == [0.0, 600.0, 1200.0]
    assert [t.duration_s for t in timings] == [10.0, 10.0, 10.0]
    assert timings[0].interval_s is None, "the first stack has no predecessor to measure against"
    assert [t.interval_s for t in timings[1:]] == [600.0, 600.0]


@pytest.mark.unit
def test_build_stack_timings_lagging_acquisition_reports_growing_intervals():
    """Test that intervals lengthening across a run are measured, not the nominal period."""
    # Requested 600 s; each stack starts progressively later.
    starts = [0.0, 610.0, 1240.0, 1900.0]
    frame_times_s = np.array([t for start in starts for t in (start, start + 20.0)])
    stack_indices = [[2 * i, 2 * i + 1] for i in range(len(starts))]

    timings = build_stack_timings(frame_times_s, stack_indices)

    assert [t.interval_s for t in timings[1:]] == [610.0, 630.0, 660.0]


@pytest.mark.unit
def test_build_stack_timings_skips_timepoints_missing_frames():
    """Test that a run stopped mid-stack drops the partial timepoint, not the whole file."""
    frame_times_s = np.array([0.0, 10.0, 600.0])  # second stack's second frame never landed
    stack_indices = [[0, 1], [2, 3]]

    timings = build_stack_timings(frame_times_s, stack_indices)

    assert [t.timepoint for t in timings] == [0]


@pytest.mark.unit
def test_build_stack_timings_does_not_report_an_interval_across_a_gap():
    """Test that the interval after a skipped timepoint is left unmeasured.

    A gap spans two periods. Reporting it as one interval would inflate the
    median and show as drift the acquisition never had.
    """
    # Timepoint 1's second frame never landed, so that stack is skipped.
    frame_times_s = np.array([0.0, 10.0, 600.0, 1200.0, 1210.0, 1800.0, 1810.0])
    stack_indices = [[0, 1], [2, 99], [3, 4], [5, 6]]

    timings = build_stack_timings(frame_times_s, stack_indices)

    assert [t.timepoint for t in timings] == [0, 2, 3]
    assert timings[1].interval_s is None, "timepoint 2 follows the skipped 1, so its interval spans two periods"
    assert timings[2].interval_s == 600.0, "3 follows 2 directly, so that interval is measurable"


@pytest.mark.unit
def test_profile_drift_ignores_intervals_that_span_a_gap():
    """Test that an unmeasurable interval stays out of the drift fit entirely."""
    frame_times_s = np.array([0.0, 600.0, 1800.0, 2400.0])
    # Timepoint 2 is missing; 0, 1, 3, 4 are present and evenly spaced.
    timings = build_stack_timings(frame_times_s, [[0], [1], [], [2], [3]])
    profile = _profile(timings)

    assert profile.intervals_s.tolist() == [600.0, 600.0], "the 1->3 gap contributes no interval"
    assert profile.drift_s_per_timepoint is None, "two intervals are too few to call a trend"


@pytest.mark.unit
def test_build_stack_timings_interleaved_stack_uses_min_and_max_frame():
    """Test that a stack's start and duration come from its earliest and latest frame."""
    # Frame indices within a stack are not necessarily time-ordered.
    frame_times_s = np.array([5.0, 1.0, 9.0])
    timings = build_stack_timings(frame_times_s, [[0, 1, 2]])

    assert timings[0].start_s == 1.0
    assert timings[0].duration_s == 8.0


@pytest.mark.unit
def test_least_squares_slope_growing_series_is_positive():
    """Test that a steadily lengthening series reports its per-step growth."""
    assert least_squares_slope(np.array([600.0, 610.0, 620.0, 630.0])) == pytest.approx(10.0)


@pytest.mark.unit
def test_least_squares_slope_steady_series_is_zero():
    """Test that a constant interval series reports no drift."""
    assert least_squares_slope(np.array([600.0, 600.0, 600.0])) == pytest.approx(0.0)


@pytest.mark.unit
@pytest.mark.parametrize("values", [np.array([]), np.array([600.0]), np.array([600.0, 900.0])])
def test_least_squares_slope_too_few_points_returns_none(values: np.ndarray):
    """Test that fewer than three intervals report no trend rather than reading jitter as drift."""
    assert least_squares_slope(values) is None


@pytest.mark.unit
def test_profile_intervals_and_drift_measure_the_lag():
    """Test that a profile exposes measured intervals and their trend."""
    profile = _profile(
        [
            StackTiming(timepoint=0, start_s=0.0, duration_s=20.0, interval_s=None),
            StackTiming(timepoint=1, start_s=610.0, duration_s=22.0, interval_s=610.0),
            StackTiming(timepoint=2, start_s=1240.0, duration_s=24.0, interval_s=630.0),
            StackTiming(timepoint=3, start_s=1900.0, duration_s=26.0, interval_s=660.0),
        ]
    )

    assert profile.intervals_s.tolist() == [610.0, 630.0, 660.0]
    assert profile.total_elapsed_s == 1900.0
    assert profile.drift_s_per_timepoint == pytest.approx(25.0)


@pytest.mark.unit
def test_profile_single_stack_has_no_elapsed_time():
    """Test that a one-timepoint file reports no elapsed span instead of failing."""
    profile = _profile([StackTiming(timepoint=0, start_s=12.0, duration_s=20.0, interval_s=None)])

    assert profile.total_elapsed_s == 0.0
    assert profile.intervals_s.size == 0
    assert profile.drift_s_per_timepoint is None


@pytest.mark.unit
def test_profile_rows_blank_where_a_value_is_absent():
    """Test that the CSV rows leave missing values empty rather than writing a bogus zero."""
    profile = _profile(
        [
            StackTiming(timepoint=0, start_s=0.0, duration_s=20.0, interval_s=None),
            StackTiming(timepoint=1, start_s=610.0, duration_s=22.0, interval_s=610.0),
        ],
        nominal_interval_s=None,
    )

    rows = profile_rows(profile)

    assert [r["timepoint"] for r in rows] == [0, 1]
    assert rows[0]["interval_s"] == ""
    assert rows[1]["interval_s"] == 610.0
    assert all(r["nominal_interval_s"] == "" for r in rows)
    assert all(r["file"] == "experiment.nd2" for r in rows)


@pytest.mark.unit
def test_format_profile_report_states_measured_and_nominal():
    """Test that the report shows the measured interval alongside the declared one."""
    profile = _profile(
        [
            StackTiming(timepoint=0, start_s=0.0, duration_s=20.0, interval_s=None),
            StackTiming(timepoint=1, start_s=610.0, duration_s=22.0, interval_s=610.0),
            StackTiming(timepoint=2, start_s=1240.0, duration_s=24.0, interval_s=630.0),
            StackTiming(timepoint=3, start_s=1900.0, duration_s=26.0, interval_s=660.0),
        ]
    )

    report = format_profile_report(profile)

    assert "experiment.nd2" in report
    assert "600.00 s" in report, "the nominal interval must stay visible next to the measured one"
    assert "630.00" in report, "median measured interval"
    assert "+25.000 s per timepoint" in report


@pytest.mark.unit
def test_format_profile_report_single_timepoint_says_nothing_to_measure():
    """Test that a file with one complete stack reports that, not an empty interval table."""
    report = format_profile_report(_profile([StackTiming(timepoint=0, start_s=0.0, duration_s=20.0, interval_s=None)]))

    assert "no interval to measure" in report


def _reader_stub(**attrs: object):
    """A RemoteND2Reader with only the attributes under test set.

    ``__init__`` opens and parses a real ND2; these tests exercise the two
    metadata-only accessors, so the instance is built without it.
    """
    from bfs2.io.remote_file_utils import RemoteND2Reader

    reader = object.__new__(RemoteND2Reader)
    defaults: dict[str, object] = {
        "url": "/data/experiment.nd2",
        "num_z": 1,
        "num_channels": 1,
        "num_scenes": 1,
        "num_timepoints": 1,
        "sequence_count": 0,
        "time_interval_ms": None,
        "time_interval_source": None,
        "_channels_interleaved": False,
        "_channel_to_component": [],
        "_chunkmap": {},
        "_file": None,
        "_is_local": True,
    }
    defaults.update(attrs)
    for key, value in defaults.items():
        setattr(reader, key, value)
    return reader


def _nd2_chunk(name: bytes, payload: bytes) -> bytes:
    """Encode one ND2 chunk exactly as ``nd2.read_nd2_chunk`` expects to find it."""
    import struct

    header = struct.Struct("<IIQ")  # magic, name length, data length
    return header.pack(0x0ABECEDA, len(name), len(payload)) + name + payload


@pytest.mark.unit
def test_frame_times_ms_decodes_acq_times_cache():
    """Test that per-frame times are decoded from the acquisition-time cache."""
    pytest.importorskip("nd2")
    import io

    times = np.array([0.0, 100.0, 600.0, 700.0], dtype=np.float64)
    name = b"CustomData|AcqTimesCache!"
    reader = _reader_stub(
        sequence_count=4,
        _chunkmap={name: (0, 0)},
        _file=io.BytesIO(_nd2_chunk(name, times.tobytes())),
    )

    assert reader.frame_times_ms().tolist() == times.tolist()


@pytest.mark.unit
def test_frame_times_ms_trims_cache_allocated_for_unacquired_frames():
    """Test that a run stopped early reports only the frames the file holds."""
    pytest.importorskip("nd2")
    import io

    # NIS allocates the cache for the planned frame count; a stopped run leaves
    # the tail zeroed, which would otherwise read as timepoints acquired at t=0.
    planned = np.array([0.0, 100.0, 600.0, 0.0, 0.0], dtype=np.float64)
    name = b"CustomData|AcqTimesCache!"
    reader = _reader_stub(
        sequence_count=3,
        _chunkmap={name: (0, 0)},
        _file=io.BytesIO(_nd2_chunk(name, planned.tobytes() + b"\x00\x00\x00")),  # + partial double
    )

    assert reader.frame_times_ms().tolist() == [0.0, 100.0, 600.0]


@pytest.mark.unit
def test_frame_times_ms_without_cache_chunk_returns_none():
    """Test that a file carrying no acquisition-time cache reports that, not zeros."""
    assert _reader_stub(_chunkmap={b"ImageMetadataLV!": (0, 0)}).frame_times_ms() is None


@pytest.mark.unit
def test_stack_frame_indices_separate_channel_frames_covers_every_channel_and_z():
    """Test that a stack collects one frame per channel per Z when channels are separate frames."""
    reader = _reader_stub(num_z=3, num_channels=2, num_scenes=1, _channels_interleaved=False)

    # Frame order is T -> S -> C -> Z, so timepoint 1 starts at frame 6.
    assert reader.stack_frame_indices(t=0) == [0, 1, 2, 3, 4, 5]
    assert reader.stack_frame_indices(t=1) == [6, 7, 8, 9, 10, 11]


@pytest.mark.unit
def test_stack_frame_indices_interleaved_channels_returns_one_frame_per_z():
    """Test that interleaved channels share a frame instead of being counted twice."""
    reader = _reader_stub(num_z=3, num_channels=2, num_scenes=1, _channels_interleaved=True)

    assert reader.stack_frame_indices(t=1) == [3, 4, 5]


@pytest.mark.unit
def test_stack_frame_indices_selects_the_requested_scene():
    """Test that a multi-scene file profiles the scene asked for, not the first."""
    reader = _reader_stub(num_z=2, num_channels=1, num_scenes=3, _channels_interleaved=False)

    assert reader.stack_frame_indices(t=0, s=0) == [0, 1]
    assert reader.stack_frame_indices(t=0, s=2) == [4, 5]
    assert reader.stack_frame_indices(t=1, s=0) == [6, 7]


@pytest.mark.unit
def test_profile_nd2_timing_converts_frame_times_to_seconds(monkeypatch: pytest.MonkeyPatch, tmp_path):
    """Test that the profiler reports seconds from the file's millisecond record."""
    import bfs2.io.remote_file_utils as remote_file_utils
    from bfs2.io.timelapse_timing import profile_nd2_timing

    reader = _reader_stub(
        num_timepoints=3,
        num_z=2,
        num_channels=1,
        num_scenes=1,
        sequence_count=6,
        time_interval_ms=600_000.0,
        time_interval_source="dPeriod",
    )
    monkeypatch.setattr(reader, "frame_times_ms", lambda: np.array([0.0, 5e3, 610e3, 615e3, 1240e3, 1245e3]))
    monkeypatch.setattr(remote_file_utils, "RemoteND2Reader", lambda path: reader)

    profile = profile_nd2_timing(str(tmp_path / "experiment.nd2"))

    assert profile.nominal_interval_s == 600.0
    assert profile.intervals_s.tolist() == [610.0, 630.0]
    assert profile.durations_s.tolist() == [5.0, 5.0, 5.0]


@pytest.mark.unit
def test_profile_nd2_timing_nominal_interval_only_when_the_file_declared_one(monkeypatch: pytest.MonkeyPatch, tmp_path):
    """Test that an AcqTimesCache-derived interval is not reported as nominal.

    The reader falls back to the first measured interval when the file declares
    no dPeriod. Passing that through as "nominal" would compare this module's
    measurement against itself and print a 0% deviation on a drifting run.
    """
    from bfs2.io.timelapse_timing import profile_nd2_timing

    def _reader(source: str) -> object:
        reader = _reader_stub(
            num_timepoints=3,
            num_z=1,
            num_channels=1,
            num_scenes=1,
            sequence_count=3,
            time_interval_ms=600_000.0,
            time_interval_source=source,
        )
        monkeypatch.setattr(reader, "frame_times_ms", lambda: np.array([0.0, 610e3, 1240e3]))
        return reader

    import bfs2.io.remote_file_utils as remote_file_utils

    # Built before patching: _reader_stub resolves RemoteND2Reader from this module.
    declared, measured = _reader("dPeriod"), _reader("AcqTimesCache")

    monkeypatch.setattr(remote_file_utils, "RemoteND2Reader", lambda path: declared)
    assert profile_nd2_timing(str(tmp_path / "declared.nd2")).nominal_interval_s == 600.0

    monkeypatch.setattr(remote_file_utils, "RemoteND2Reader", lambda path: measured)
    assert profile_nd2_timing(str(tmp_path / "measured.nd2")).nominal_interval_s is None


@pytest.mark.unit
@pytest.mark.parametrize("scene", [-1, -5])
def test_profile_nd2_timing_rejects_a_negative_scene(monkeypatch: pytest.MonkeyPatch, tmp_path, scene: int):
    """Test that a negative scene raises instead of wrapping onto other frames.

    NumPy resolves a negative frame index against the end of the array, so this
    would otherwise print a complete, plausible report built from the wrong
    frames -- the one failure mode a timing profile must never have.
    """
    import bfs2.io.remote_file_utils as remote_file_utils
    from bfs2.io.timelapse_timing import profile_nd2_timing

    reader = _reader_stub(num_scenes=2, num_timepoints=3, time_interval_ms=600_000.0)
    monkeypatch.setattr(remote_file_utils, "RemoteND2Reader", lambda path: reader)

    with pytest.raises(IndexError, match=f"Scene {scene}"):
        profile_nd2_timing(str(tmp_path / "experiment.nd2"), scene=scene)


@pytest.mark.unit
def test_profile_nd2_timing_without_frame_times_returns_none(monkeypatch: pytest.MonkeyPatch, tmp_path):
    """Test that a file with no acquisition-time cache profiles to nothing, not to zeros."""
    import bfs2.io.remote_file_utils as remote_file_utils
    from bfs2.io.timelapse_timing import profile_nd2_timing

    reader = _reader_stub(num_timepoints=3, time_interval_ms=600_000.0)
    monkeypatch.setattr(reader, "frame_times_ms", lambda: None)
    monkeypatch.setattr(remote_file_utils, "RemoteND2Reader", lambda path: reader)

    assert profile_nd2_timing(str(tmp_path / "experiment.nd2")) is None


@pytest.mark.unit
def test_profile_nd2_timing_rejects_scene_not_in_file(monkeypatch: pytest.MonkeyPatch, tmp_path):
    """Test that asking for an absent scene raises instead of profiling scene 0's frames."""
    import bfs2.io.remote_file_utils as remote_file_utils
    from bfs2.io.timelapse_timing import profile_nd2_timing

    reader = _reader_stub(num_scenes=2, num_timepoints=3, time_interval_ms=600_000.0)
    monkeypatch.setattr(remote_file_utils, "RemoteND2Reader", lambda path: reader)

    with pytest.raises(IndexError, match="Scene 4"):
        profile_nd2_timing(str(tmp_path / "experiment.nd2"), scene=4)


@pytest.mark.unit
def test_format_profile_report_unknown_nominal_interval():
    """Test that a file declaring no period reports the measurement without it."""
    profile = _profile(
        [
            StackTiming(timepoint=0, start_s=0.0, duration_s=20.0, interval_s=None),
            StackTiming(timepoint=1, start_s=610.0, duration_s=22.0, interval_s=610.0),
        ],
        nominal_interval_s=None,
    )

    report = format_profile_report(profile)

    assert "Nominal interval: unknown" in report
    assert "vs nominal" not in report
