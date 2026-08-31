"""Profile the *actual* time interval between timepoints in a timelapse.

The interval a file's metadata reports (ND2 ``TimeLoop.dPeriod``, surfaced as
:attr:`~bfs2.io.remote_file_utils.RemoteND2Reader.time_interval_ms`; the CZI
``Interval/Increment``) is the interval the acquisition was *configured* with.
It is not what the microscope necessarily achieved: when a stack takes longer to
acquire than the requested period -- autofocus, stage settling, disk pressure,
thermal drift correction -- the software simply starts the next timepoint late,
and the nominal period silently overstates the temporal resolution of the data.

Both formats record what actually happened, in different places:

- **ND2**: ``CustomData|AcqTimesCache!``, one float64 elapsed millisecond value
  per frame.
- **CZI**: the ``TimeStamps`` (``CZTIMS``) attachment, one array of seconds read
  in a single request, with ``METADATA/Tags/AcquisitionTime`` from the first
  subblock of each timepoint as the fallback when the attachment maps onto
  nothing.

This module reduces either record to the same per-stack view -- start time,
inter-stack interval, per-stack acquisition duration, and interval drift -- so
the two platforms can be compared directly, and so a timelapse can be checked
before its timing is used for velocity, division-rate, or any other
per-unit-time measurement.

Reading is metadata-only -- no pixel data is fetched.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

SUPPORTED_SUFFIXES = (".nd2", ".czi")


@dataclass
class StackTiming:
    """Timing of a single Z-stack (one timepoint at one scene)."""

    timepoint: int
    start_s: float
    """Elapsed seconds from experiment start to the first frame of this stack."""
    duration_s: float
    """Seconds from the first to the last frame of this stack (acquisition time)."""
    interval_s: float | None
    """Seconds since the previous stack started; ``None`` for the first stack."""


@dataclass
class TimelapseTimingProfile:
    """Measured acquisition timing for one scene of a timelapse."""

    path: str
    scene: int
    num_timepoints: int
    num_scenes: int
    num_channels: int
    num_z: int
    nominal_interval_s: float | None
    """Interval declared by the file's metadata, or ``None`` if it declares none."""
    stacks: list[StackTiming]
    source: str = ""
    """Which timing record the measurements came from.

    Load-bearing for a CZI: the attachment and the per-subblock stamps differ in
    what they can express, so a reader comparing two files needs to know which
    produced each set of numbers.
    """

    @property
    def intervals_s(self) -> np.ndarray:
        """Measured inter-stack intervals in seconds (length ``len(stacks) - 1``)."""
        return np.array([s.interval_s for s in self.stacks if s.interval_s is not None], dtype=np.float64)

    @property
    def durations_s(self) -> np.ndarray:
        """Measured per-stack acquisition durations in seconds."""
        return np.array([s.duration_s for s in self.stacks], dtype=np.float64)

    @property
    def total_elapsed_s(self) -> float:
        """Seconds from the first stack's start to the last stack's start."""
        if len(self.stacks) < 2:
            return 0.0
        return self.stacks[-1].start_s - self.stacks[0].start_s

    @property
    def drift_s_per_timepoint(self) -> float | None:
        """Least-squares slope of interval vs timepoint, in seconds per timepoint.

        Positive means each timepoint waits longer than the one before it -- the
        signature of an acquisition that cannot keep up with its own period.
        """
        return least_squares_slope(self.intervals_s)


def least_squares_slope(values: np.ndarray) -> float | None:
    """Slope of a least-squares line through ``values`` against their index.

    Returns ``None`` for fewer than three points, where a "trend" is just the
    difference between two samples and reads as drift on any jittery pair.
    """
    if len(values) < 3:
        return None
    x = np.arange(len(values), dtype=np.float64)
    slope, _intercept = np.polyfit(x, values, 1)
    return float(slope)


def build_stack_timings(
    frame_times_s: np.ndarray,
    stack_indices: list[list[int]],
) -> list[StackTiming]:
    """Reduce per-frame times to per-stack start, duration, and interval.

    Args:
        frame_times_s: Elapsed seconds per linear frame index.
        stack_indices: For each timepoint, the frame indices making up its stack.

    Returns:
        One :class:`StackTiming` per timepoint whose frames are all present in
        ``frame_times_s``. Timepoints indexing past the end of the array are
        skipped: a run stopped early leaves its final stack partially written,
        and a stack missing frames has no meaningful start or duration.
    """
    timings: list[StackTiming] = []
    previous_start: float | None = None
    previous_timepoint: int | None = None

    for timepoint, indices in enumerate(stack_indices):
        if not indices or max(indices) >= len(frame_times_s):
            logger.debug("Timepoint %d has no complete frame-time record; skipping", timepoint)
            continue
        times = frame_times_s[np.asarray(indices, dtype=np.int64)]
        start = float(times.min())
        # An interval is only meaningful between *consecutive* timepoints. After a
        # skipped one the gap spans two or more periods, and reporting it as one
        # interval would inflate the median and read as drift the run never had.
        spans_a_gap = previous_timepoint is not None and previous_timepoint != timepoint - 1
        timings.append(
            StackTiming(
                timepoint=timepoint,
                start_s=start,
                duration_s=float(times.max()) - start,
                interval_s=None if previous_start is None or spans_a_gap else start - previous_start,
            )
        )
        previous_start = start
        previous_timepoint = timepoint

    return timings


def profile_nd2_timing(path: str, scene: int = 0) -> TimelapseTimingProfile | None:
    """Measure per-stack acquisition timing for one scene of an ND2 file.

    Args:
        path: Local, UNC, or HTTP/S3 path to the ``.nd2`` file.
        scene: Scene (XY position) index to profile.

    Returns:
        The measured profile, or ``None`` when the file carries no per-frame
        acquisition-time cache and nothing can be measured.

    Raises:
        IndexError: If ``scene`` is not present in the file.
    """
    from .remote_file_utils import RemoteND2Reader

    with RemoteND2Reader(path) as reader:
        # Negative indices must be refused, not wrapped: they produce negative
        # linear frame indices, which NumPy resolves against the end of the
        # frame-time array and would report a complete profile of other frames.
        if scene < 0 or scene >= reader.num_scenes:
            raise IndexError(f"Scene {scene} not in {Path(path).name}: it holds {reader.num_scenes} scene(s) (0-based)")

        frame_times_ms = reader.frame_times_ms()
        if frame_times_ms is None or len(frame_times_ms) == 0:
            logger.warning(
                "%s carries no CustomData|AcqTimesCache! chunk; per-timepoint timing "
                "cannot be measured and only the nominal interval is available.",
                Path(path).name,
            )
            return None

        stack_indices = [reader.stack_frame_indices(t, scene) for t in range(reader.num_timepoints)]
        return TimelapseTimingProfile(
            path=str(path),
            scene=scene,
            num_timepoints=reader.num_timepoints,
            num_scenes=reader.num_scenes,
            num_channels=reader.num_channels,
            num_z=reader.num_z,
            # Only a declared dPeriod is a nominal interval. When the file
            # declares none, the reader falls back to the first interval in
            # AcqTimesCache -- a measurement, which reported as "nominal" would
            # compare this module's measurement against itself.
            nominal_interval_s=(
                reader.time_interval_ms / 1000.0
                if reader.time_interval_ms is not None and reader.time_interval_source == "dPeriod"
                else None
            ),
            source="AcqTimesCache",
            stacks=build_stack_timings(frame_times_ms / 1000.0, stack_indices),
        )


def czi_time_stamp_groups(
    stamps: np.ndarray | None,
    blocks: list,
    scene: int,
) -> tuple[np.ndarray, dict[int, list[int]], str] | None:
    """Map a ``CZTIMS`` TimeStamps attachment onto one scene's timepoints.

    The attachment is a bare array of seconds: unlike the per-subblock
    ``AcquisitionTime`` stamps it carries no coordinates, so what each entry
    refers to has to be inferred from how many there are. Only two counts say
    that unambiguously:

    - **one stamp per subblock** -- assigned in file-position order, which is the
      order the subblocks were written and therefore acquired. Full per-stack
      timing, durations included.
    - **one stamp per timepoint**, in a single-scene file -- assigned to
      timepoints directly. Intervals only; a single stamp per stack says nothing
      about how long the stack took, so durations come out zero.

    Any other count is refused rather than guessed at: a wrong mapping would
    produce plausible intervals that are silently attributed to the wrong
    timepoints. Returns ``(times, indices per timepoint, source label)``, or
    ``None`` when no mapping applies.
    """
    if stamps is None or stamps.size == 0:
        return None

    timepoints = sorted({block.index("T") for block in blocks})
    scenes = {block.index("S") for block in blocks}

    if len(stamps) == len(blocks):
        ordered = sorted(range(len(blocks)), key=lambda i: blocks[i].file_position)
        selected = [
            (blocks[i], float(stamps[position])) for position, i in enumerate(ordered) if blocks[i].index("S") == scene
        ]
        if not selected:
            return None
        origin = min(time for _block, time in selected)
        times = np.array([time - origin for _block, time in selected], dtype=np.float64)
        groups: dict[int, list[int]] = defaultdict(list)
        for position, (block, _time) in enumerate(selected):
            groups[block.index("T")].append(position)
        return times, groups, "TimeStamps attachment (per subblock)"

    if len(stamps) == len(timepoints) and len(scenes) == 1:
        times = np.asarray(stamps, dtype=np.float64) - float(stamps.min())
        groups = {timepoint: [position] for position, timepoint in enumerate(timepoints)}
        return times, groups, "TimeStamps attachment (per timepoint)"

    logger.debug(
        "TimeStamps attachment holds %d stamps, which matches neither the %d subblocks nor "
        "the %d timepoints of this %d-scene file; refusing to guess which is which.",
        len(stamps),
        len(blocks),
        len(timepoints),
        len(scenes),
    )
    return None


def profile_czi_timing(path: str, scene: int = 0) -> TimelapseTimingProfile | None:
    """Measure per-stack acquisition timing for one scene of a CZI file.

    The ``TimeStamps`` (``CZTIMS``) attachment is read first: it is one request
    whatever the file's size, and :func:`czi_time_stamp_groups` refuses it unless
    its stamp count maps unambiguously onto the subblocks or the timepoints.

    Only when it maps onto neither are the subblocks read for their
    ``METADATA/Tags/AcquisitionTime`` stamps, and then only the first subblock of
    each timepoint: an interval needs the start of each stack, not the time of
    every plane and channel within it, and each stamp is its own range request.
    Sampling that way costs one request per timepoint instead of one per
    subblock, at the price of stack durations, which report zero.

    Either way the earliest stamp in the scene becomes time zero, so the elapsed
    seconds are directly comparable to an ND2 profile's, and ``profile.source``
    names which record produced them.

    Args:
        path: Local, UNC, or HTTP/S3 path to the ``.czi`` file.
        scene: Scene (``S`` dimension) index to profile.

    Returns:
        The measured profile, or ``None`` when neither timing record can be read
        for the requested scene.

    Raises:
        IndexError: If ``scene`` is not present in the file.
    """
    from .czi_timing import (
        CZIByteSource,
        CZISubBlock,
        parse_nominal_interval_s,
        read_acquisition_times,
        read_file_metadata_xml,
        read_subblock_directory,
        read_time_stamps,
    )

    with CZIByteSource(path) as source:
        blocks = read_subblock_directory(source)
        scenes = sorted({block.index("S") for block in blocks})
        if scene not in scenes:
            raise IndexError(f"Scene {scene} not in {Path(path).name}: it holds scene(s) {scenes}")

        by_timepoint: dict[int, list[int]]

        # The attachment is a single read; per-subblock AcquisitionTime costs one
        # range request per subblock, which on a lattice time-lapse is hundreds of
        # thousands of them. Read the cheap record first and walk the subblocks
        # only when its stamp count maps onto neither them nor the timepoints.
        mapped = czi_time_stamp_groups(read_time_stamps(source), blocks, scene)
        if mapped is not None:
            frame_times_s, by_timepoint, source_name = mapped
        else:
            # Each stamp is its own range request, and measuring an interval needs
            # only when a timepoint started -- not when every plane and channel in
            # its stack did. Reading the first subblock of each timepoint, in file
            # position order, turns the 398,898-request walk of a 929 GB lattice
            # file into one request per timepoint. Stack durations are what that
            # costs: a single stamp per timepoint says nothing about how long the
            # stack took, so they come out zero, exactly as they do for the
            # per-timepoint attachment mapping above.
            selected = [block for block in blocks if block.index("S") == scene]
            first_of_timepoint: dict[int, CZISubBlock] = {}
            for block in sorted(selected, key=lambda b: b.file_position):
                first_of_timepoint.setdefault(block.index("T"), block)
            sampled = [first_of_timepoint[timepoint] for timepoint in sorted(first_of_timepoint)]
            times = read_acquisition_times(source, sampled)
            stamped = [(block, time) for block, time in zip(sampled, times, strict=True) if time is not None]
            if not stamped:
                logger.warning(
                    "%s scene %d: neither a usable TimeStamps attachment nor "
                    "METADATA/Tags/AcquisitionTime in its subblocks; per-timepoint timing "
                    "cannot be measured and only the nominal interval is available.",
                    Path(path).name,
                    scene,
                )
                return None
            source_name = "subblock AcquisitionTime (per timepoint)"
            origin = min(time for _block, time in stamped)
            frame_times_s = np.array([(time - origin).total_seconds() for _block, time in stamped], dtype=np.float64)
            by_timepoint = defaultdict(list)
            for position, (block, _time) in enumerate(stamped):
                by_timepoint[block.index("T")].append(position)

        nominal_interval_s = parse_nominal_interval_s(read_file_metadata_xml(source))

    num_timepoints = len({block.index("T") for block in blocks})
    return TimelapseTimingProfile(
        path=str(path),
        scene=scene,
        num_timepoints=num_timepoints,
        num_scenes=len(scenes),
        num_channels=len({block.index("C") for block in blocks}),
        num_z=len({block.index("Z") for block in blocks}),
        source=source_name,
        nominal_interval_s=nominal_interval_s,
        stacks=build_stack_timings(frame_times_s, [by_timepoint.get(t, []) for t in range(num_timepoints)]),
    )


def scene_indices(path: str) -> list[int]:
    """The scene (XY position) indices a timelapse file actually holds.

    Not ``range(scene_count(path))``: a multi-position acquisition saved one
    scene per file keeps each scene's original index, so the 22nd file of a
    22-position run holds scene 21 and nothing else. Counting its scenes gives
    1, and asking it for scene 0 raises.

    Reads only what identifies the scenes: the ND2 metadata chunks, or the CZI
    subblock directory (which :func:`profile_czi_timing` then reuses from cache).

    Raises:
        ValueError: If the suffix is not one this module can read.
    """
    suffix = Path(path).suffix.lower()
    if suffix == ".nd2":
        from .remote_file_utils import RemoteND2Reader

        with RemoteND2Reader(path) as reader:
            return list(range(reader.num_scenes))
    if suffix == ".czi":
        from .czi_timing import CZIByteSource, read_subblock_directory

        with CZIByteSource(path) as source:
            return sorted({block.index("S") for block in read_subblock_directory(source)})
    raise ValueError(f"Cannot profile {Path(path).name}: timing is read from {' or '.join(SUPPORTED_SUFFIXES)} files")


def scene_count(path: str) -> int:
    """Number of scenes (XY positions) in a timelapse file.

    Use :func:`scene_indices` to address them: the count and the indices differ
    for a file holding one scene of a split multi-position acquisition.
    """
    return len(scene_indices(path))


def profile_timing(path: str, scene: int = 0) -> TimelapseTimingProfile | None:
    """Profile whichever timelapse format ``path`` names.

    Raises:
        ValueError: If the suffix is not one this module can read.
    """
    suffix = Path(path).suffix.lower()
    if suffix == ".nd2":
        return profile_nd2_timing(path, scene=scene)
    if suffix == ".czi":
        return profile_czi_timing(path, scene=scene)
    raise ValueError(f"Cannot profile {Path(path).name}: timing is read from {' or '.join(SUPPORTED_SUFFIXES)} files")


def profile_rows(profile: TimelapseTimingProfile) -> list[dict[str, object]]:
    """Flatten a profile to one row per timepoint, ready for CSV."""
    name = Path(profile.path).name
    file_format = Path(profile.path).suffix.lstrip(".").upper()
    return [
        {
            "file": name,
            "format": file_format,
            "source": profile.source,
            "scene": profile.scene,
            "timepoint": stack.timepoint,
            "start_s": round(stack.start_s, 3),
            "interval_s": "" if stack.interval_s is None else round(stack.interval_s, 3),
            "stack_duration_s": round(stack.duration_s, 3),
            "nominal_interval_s": "" if profile.nominal_interval_s is None else round(profile.nominal_interval_s, 3),
        }
        for stack in profile.stacks
    ]


def format_profile_report(profile: TimelapseTimingProfile) -> str:
    """Render a human-readable summary of a timing profile."""
    lines = [
        f"{Path(profile.path).name}  [scene {profile.scene} of {profile.num_scenes}]",
        f"  Dimensions:       {profile.num_timepoints}T x {profile.num_channels}C x {profile.num_z}Z",
    ]

    if profile.source:
        lines.append(f"  Measured from:    {profile.source}")

    nominal = profile.nominal_interval_s
    lines.append(f"  Nominal interval: {'unknown' if nominal is None else f'{nominal:.2f} s'}  (from metadata)")

    intervals = profile.intervals_s
    if len(intervals) == 0:
        lines.append("  Measured:         only one complete timepoint -- no interval to measure")
        return "\n".join(lines)

    median = float(np.median(intervals))
    lines.append(
        f"  Measured:         median {median:.2f} s | min {intervals.min():.2f} | "
        f"max {intervals.max():.2f} | first {intervals[0]:.2f} | last {intervals[-1]:.2f}"
    )
    if nominal is not None and nominal > 0:
        lines.append(f"  Median vs nominal: {median / nominal - 1:+.1%} ({median - nominal:+.2f} s per timepoint)")

    drift = profile.drift_s_per_timepoint
    if drift is not None:
        lines.append(f"  Interval drift:   {drift:+.3f} s per timepoint (least-squares slope)")

    durations = profile.durations_s
    # All-zero durations mean the timing record holds one stamp per stack (the
    # CZI per-timepoint fallback), not that the stacks were instantaneous.
    if len(durations) and durations.any():
        lines.append(
            f"  Stack duration:   median {float(np.median(durations)):.2f} s | "
            f"first {durations[0]:.2f} | last {durations[-1]:.2f}"
        )

    elapsed = profile.total_elapsed_s
    lines.append(f"  Total elapsed:    {elapsed / 3600:.2f} h over {len(profile.stacks)} timepoints")
    if nominal is not None and nominal > 0:
        # Periods the elapsed span covers, which is the timepoint range -- not
        # the number of stacks measured, since skipped timepoints still consumed
        # their period and would otherwise inflate the reported overrun.
        expected = nominal * (profile.stacks[-1].timepoint - profile.stacks[0].timepoint)
        if expected > 0:
            lines.append(f"  vs nominal total: {expected / 3600:.2f} h  ({elapsed / expected - 1:+.1%})")

    return "\n".join(lines)
