"""The params adapter must forward every tracking knob the CLI sets.

``params_to_tracking_request`` fed ``params_to_pipeline_request``, and it silently
dropped 24 of the fields ``cli.py`` populates — every cost weight, the whole
physical-units path, and the execution/I-O knobs. A pipeline built through the
adapter therefore ran stock defaults while the project CSV said otherwise, with
nothing in the log to say so. The same class of bug had already been fixed once
for the post-filters (see the comment in the adapter).
"""

import csv
import dataclasses
import re
from pathlib import Path

import pytest

from bfs2.adapters.params_adapter import params_to_tracking_request
from bfs2.types.requests import TrackingRequest

_REPO = Path(__file__).resolve().parents[2]

#: The validated `lattice` preset (bfs2/tracking/auto_tuner.py) — non-default on
#: every field, so a dropped forward shows up as a default rather than by luck.
LATTICE = {
    "track_physical_units": "True",
    "track_search_radius_um": "80.0",
    "track_max_jump_factor": "2.0",
    "track_dist_weight_in_cost": "0.10",
    "track_max_z_step": "5.0",
    "track_size_weight": "0.3",
    "track_motion_weight": "0.15",
    "track_global_window": "6",
    "track_min_overlap_fraction": "0.03",
    "voxel_xy_um": "0.145",
    "voxel_z_um": "0.145",
    "nuclei_channel_index": "1",
}


@pytest.fixture
def request_for(tmp_path):
    """Build a TrackingRequest with ABSOLUTE dirs.

    A hardcoded "/tmp/out" is a *relative* WindowsPath (no drive letter), and
    ``TrackingRequest.__post_init__`` rejects a relative output_dir with no
    project_root — so the POSIX-looking literal passes on Linux and reds Windows.
    """

    def _build(**overrides):
        params = dict(LATTICE)
        params.update(overrides)
        return params_to_tracking_request(params, tmp_path / "masks", tmp_path / "out", "EGFP")

    return _build


@pytest.mark.unit
def test_every_cost_and_linking_weight_is_forwarded(request_for):
    """Test that the tuned cost weights survive the adapter."""
    request = request_for()

    assert request.dist_weight_in_cost == pytest.approx(0.10)
    assert request.motion_weight == pytest.approx(0.15)
    assert request.size_weight == pytest.approx(0.3)
    assert request.max_jump_factor == pytest.approx(2.0)
    assert request.min_overlap_fraction == pytest.approx(0.03)
    assert request.max_z_step == pytest.approx(5.0)
    assert request.global_window == 6


@pytest.mark.unit
def test_physical_search_radius_is_converted_to_voxels(request_for):
    """Test that a µm radius reaches `search_radius`, which is what the tracker reads.

    Forwarding only ``search_radius_um`` is not enough: the orchestrator resolves
    ``search_radius``, and the "auto" sentinel makes it estimate from mask size
    statistics — silently discarding the user's µm setting.
    """
    request = request_for()

    assert request.physical_units is True
    assert request.search_radius_um == pytest.approx(80.0)
    assert request.search_radius == pytest.approx(80.0 / 0.145)
    assert not isinstance(request.search_radius, str)


@pytest.mark.unit
def test_pixel_mode_keeps_the_auto_sentinel(request_for):
    """Test that the pixel-domain path is unchanged when physical units are off."""
    request = request_for(track_physical_units="False", track_search_radius="auto")

    assert request.search_radius == "auto"
    assert request.search_radius_um is None


@pytest.mark.unit
def test_physical_units_without_voxel_size_is_refused(request_for):
    """Test that a missing voxel size raises instead of silently mis-scaling."""
    with pytest.raises(ValueError, match="voxel_xy_um"):
        request_for(voxel_xy_um="")


@pytest.mark.unit
def test_gap_distance_uses_the_um_value_only_in_physical_mode(request_for):
    """Test that the pixel default is not divided by the voxel size.

    Reusing the pixel-domain default (100 px) in physical mode would divide a
    pixel count by 0.145 and inflate the gate ~7x.
    """
    assert request_for(track_max_gap_dist_um="50.0").max_gap_distance == pytest.approx(50.0 / 0.145)
    assert request_for(track_physical_units="False", track_max_gap_dist="100").max_gap_distance == pytest.approx(100.0)


@pytest.mark.unit
def test_execution_and_io_knobs_are_forwarded(request_for):
    """Test that worker counts and output format are not silently defaulted."""
    request = request_for(track_workers="12", track_chunk_frames="7", track_output_format="csv")

    assert request.num_workers == 12
    assert request.chunk_frames == 7
    assert request.output_format == "csv"


@pytest.mark.unit
def test_defaults_are_read_from_the_dataclass_not_an_instance(request_for):
    """Test that the adapter does not construct a TrackingRequest to read defaults.

    ``TrackingRequest.__post_init__`` validates (a relative output_dir with no
    project_root raises), so instantiating one just to read defaults can fail for
    reasons unrelated to the caller's parameters.
    """
    source = (_REPO / "bfs2/adapters/params_adapter.py").read_text(encoding="utf-8")

    assert "dataclasses.fields(TrackingRequest)" in source


@pytest.mark.unit
def test_batch_supplies_only_run_scoped_fields_itself(request_for):
    """bfs batch must take its tracking params from the adapter, not hand-rolled.

    The previous version parsed cli.py for an inline `TrackingRequest(` block and
    compared field names. That block no longer exists -- batch now calls
    params_to_tracking_request, which is the fix -- so the test failed with
    "substring not found" while the invariant it guarded was actually satisfied.

    The invariant that still matters: anything batch overrides after the adapter
    must be RUN-SCOPED (something the CSV cannot express), never a CSV-derived
    knob quietly diverging from the shared path.
    """
    cli_src = (_REPO / "bfs2/cli.py").read_text(encoding="utf-8")
    assert "params_to_tracking_request(" in cli_src, "bfs batch must build its request via the adapter"

    start = cli_src.index("tracking_request = dataclasses.replace(")
    block = cli_src[start : cli_src.index("\n                )", start)]
    overridden = set(re.findall(r"^\s{20}([a-z_]+)=", block, re.M))

    run_scoped = {
        "masks_dir",  # resolved from this run's segmentation variant
        "output_dir",  # this run's tracking output
        "nuclei_channel_index",  # resolved with GUI precedence from several keys
        "search_radius",  # computed in the pixel/physical-units branch above
        "max_displacement",  # same branch
        "skip_existing",  # combined with the CLI --force flag
        "selected_scene_keys",  # which scenes THIS run covers
        "phenotype_split_predictions",  # path to THIS run's classification output
        "use_gpu",  # ANDed with the CLI --gpu flag, which the CSV cannot turn back on
    }
    assert "use_gpu" in overridden, "bfs batch --gpu False must reach tracking, as it does every other stage"
    leaked = overridden - run_scoped
    assert not leaked, (
        f"batch overrides CSV-derived fields the adapter already sets: {sorted(leaked)}. "
        "Those belong in params_to_tracking_request so the GUI and headless paths cannot diverge."
    )
    valid = {f.name for f in dataclasses.fields(TrackingRequest)}
    assert overridden <= valid, f"unknown TrackingRequest fields: {sorted(overridden - valid)}"


@pytest.mark.unit
def test_a_real_project_csv_round_trips(tmp_path):
    """Test the adapter against a CSV shaped like a real project file."""
    csv_path = tmp_path / "processing_parameters.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["Parameter", "Value", "Stage", "Description"])
        for key, value in LATTICE.items():
            writer.writerow([key, value, "track", ""])

    params = {}
    with open(csv_path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            params[row["Parameter"]] = row["Value"]

    request = params_to_tracking_request(params, tmp_path / "m", tmp_path / "o", "EGFP")

    assert request.search_radius == pytest.approx(80.0 / 0.145)
    assert request.dist_weight_in_cost == pytest.approx(0.10)


class TestVoxelCalibrationIsParsedAndValidated:
    """Both voxel fields are declared `float | None` on TrackingRequest.

    `_get_param` preserves the CSV STRING, so a str satisfied neither the type
    contract nor any consumer doing arithmetic — and the truthy string "0" defeated
    a `if not voxel_xy_um` guard and reached the um->voxel division.
    """

    @pytest.mark.unit
    @pytest.mark.parametrize("physical", ["True", "False"])
    def test_both_voxel_fields_are_floats_in_either_mode(self, request_for, physical):
        """Test that neither field leaks a string, physical units on or off."""
        request = request_for(track_physical_units=physical)

        assert isinstance(request.voxel_xy_um, float)
        assert isinstance(request.voxel_z_um, float)

    @pytest.mark.unit
    @pytest.mark.parametrize("bad", ["0", "0.0", "-1", "nan", "inf", "-inf", "abc", ""])
    def test_unusable_calibration_is_refused_in_physical_mode(self, request_for, bad):
        """Test that zero, negative, non-finite and non-numeric all raise.

        Every one of these previously produced either a ZeroDivisionError, an
        opaque float-conversion error, or — worst — a silently NEGATIVE search
        radius that links nothing and reports nothing.
        """
        with pytest.raises(ValueError, match="voxel_xy_um"):
            request_for(voxel_xy_um=bad)

    @pytest.mark.unit
    def test_pixel_mode_tolerates_missing_calibration(self, request_for):
        """Test that the pixel-domain path does not require voxel sizes.

        Only the um->voxel conversion needs them; demanding them in pixel mode
        would break projects that never set them.
        """
        request = request_for(track_physical_units="False", voxel_xy_um="", voxel_z_um="")

        assert request.voxel_xy_um is None
        assert request.search_radius == "auto"

    @pytest.mark.unit
    def test_unknown_z_anisotropy_is_refused_in_physical_mode(self, request_for):
        """Test that physical-units tracking will not assume an isotropic stack.

        `resolve_track_z_scale` raises when neither voxel_z_um nor an explicit
        anisotropy_ratio is set. Swallowing that gave z_scale the dataclass
        default of 1.0 -- which is an ASSERTION that the data is isotropic, not a
        neutral default. The matcher multiplies centroid Z separation by it, so an
        anisotropic stack got silently wrong Z distances and nothing downstream
        could tell that 1.0 from a genuine isotropic dataset.
        """
        with pytest.raises(ValueError, match="anisotropy"):
            request_for(voxel_z_um="", anisotropy_ratio="")

    @pytest.mark.unit
    def test_pixel_mode_still_tolerates_an_unknown_z_anisotropy(self, request_for):
        """Test that the pixel-domain compatibility fallback is preserved."""
        request = request_for(track_physical_units="False", voxel_xy_um="", voxel_z_um="", anisotropy_ratio="")

        assert request.z_scale == TrackingRequest.__dataclass_fields__["anisotropy_ratio"].default


@pytest.mark.unit
def test_tracking_request_skip_existing_reads_the_track_key_not_the_segment_one(tmp_path):
    """`track_skip_existing` owns this flag; the segmentation key must not drive it.

    Reading `seg_skip_if_exists` here made the Track page's toggle inert, and a
    project that skips existing SEGMENTATION output silently skipped tracking too.
    """
    params = {
        "track_skip_existing": True,
        "seg_skip_if_exists": False,
        "seg_skip_existing": False,
    }
    req = params_to_tracking_request(params, tmp_path / "m", tmp_path / "o", "EGFP")
    assert req.skip_existing is True

    params = {
        "track_skip_existing": False,
        "seg_skip_if_exists": True,
        "seg_skip_existing": True,
    }
    req = params_to_tracking_request(params, tmp_path / "m", tmp_path / "o", "EGFP")
    assert req.skip_existing is False


@pytest.mark.unit
@pytest.mark.parametrize(
    ("prefixed", "unprefixed", "value", "default"),
    [
        ("track_size_weight", "size_weight", 0.0, 0.2),
        ("track_motion_weight", "motion_weight", 0.5, 0.0),
        ("track_dist_weight_in_cost", "dist_weight_in_cost", 0.5, 0.03),
        ("track_min_overlap_fraction", "min_overlap_fraction", 0.5, 0.05),
        ("track_max_jump_factor", "max_jump_factor", 3.0, 1.8),
        ("track_global_window", "global_window", 9, 6),
    ],
)
def test_csv_track_keys_are_honoured_by_the_orchestrator(prefixed, unprefixed, value, default):
    """A CSV params dict handed straight to run_tracking must not silently get the
    DEFAULTS. size_weight is the one that bites: the CSV says 0.0 but the default is
    0.2, and weighting volume change penalises exactly the parent->daughter link a
    division is, so divisions are suppressed with nothing in the log to say why.
    """
    import re
    from pathlib import Path

    source = (_REPO / "bfs2/tracking/orchestrator.py").read_text(encoding="utf-8")
    pattern = rf'params\.get\(\s*"{unprefixed}",\s*params\.get\(\s*"{prefixed}"'
    assert re.search(pattern, source), (
        f"{unprefixed} must fall back to the CSV spelling {prefixed}; "
        f"without it a CSV value is ignored in favour of {default}"
    )


@pytest.mark.unit
def test_min_track_length_falls_back_to_the_csv_spelling():
    """The orchestrator reads `min_track_length` (default 1) while the CSV spells it
    `track_min_length` (3). Without the fallback a CSV params dict kept every 1- and
    2-frame track -- a large fraction of the spurious ones -- and the run looked far
    worse than the same masks tracked through the adapter."""
    import re

    source = (_REPO / "bfs2/tracking/orchestrator.py").read_text(encoding="utf-8")
    assert re.search(r'_flt_int\(\s*"track_min_length"', source), (
        "min_track_length must fall back to the CSV spelling track_min_length"
    )


@pytest.mark.unit
def test_corrective_passes_reach_the_api_tracking_path():
    """Every surface -- bfs track, bfs batch, bfs pipeline, the GUI and the REST service --
    calls api.run_tracking, which drives process_position_group DIRECTLY and never enters
    orchestrator.run_tracking. Wiring a corrective pass only into the orchestrator leaves
    it inert everywhere a user can reach.

    This asserts BEHAVIOUR. The previous version grepped api.py for the literal
    "fragment_targets=targets", which passed while proving nothing and broke the moment
    the call was refactored to pass targets as **kwargs.
    """
    from bfs2.api import _apply_corrective_passes

    calls = []

    class _Req:
        fragment_correction = True
        bead_filter = False
        fragment_rejoin = False
        merge_split = False

    result = _apply_corrective_passes(
        {"stats": {}},
        "tracks_dir",
        {},
        _Req(),
        run_group=lambda **t: calls.append(dict(t)) or {"stats": {}, "pass": len(calls)},
        planners={
            "fragment_targets": lambda *a: {5: {11}},
            "bead_targets": lambda *a: {},
            "rejoin_targets": lambda *a: {},
            "split_targets": lambda *a: {},
        },
    )

    assert len(calls) == 1, "one enabled gate means exactly one re-track"
    assert calls[0] == {"fragment_targets": {5: {11}}}
    assert result["pass"] == 1


@pytest.mark.unit
def test_every_gate_is_planned_from_pass_one_and_applied_in_a_single_retrack():
    """TWO passes, never more -- and every plan must come from the FIRST pass's tracks.

    Re-tracking once per gate was not merely slower (95 min for three gates against 11 min
    of tracking); it changed the answer. Each planner reads the group's tracking_data.json,
    which a re-track OVERWRITES, and ``plan_fragment_rejoins`` gates a shard on
    ``volume >= 0.5 * frame_median[tp]``. On the AICS61 series at T254 the bead filter
    removed 6 objects from that frame, the median rose 829 -> 844 um3, the gate rose
    414 -> 422, and a 420 um3 survivor silently stopped qualifying. So this pins BOTH
    halves: one re-track, and every planner handed the same pass-1 result.
    """
    from bfs2.api import _apply_corrective_passes

    calls = []
    planned_against = []

    class _Req:
        bead_filter = True
        fragment_rejoin = True
        fragment_correction = False
        merge_split = False

    pass_one = {"stats": {}, "pass": 1}

    def _planner(targets):
        def plan(_tracks_dir, result, _group_params, _request):
            planned_against.append(id(result))
            return targets

        return plan

    _apply_corrective_passes(
        pass_one,
        "tracks_dir",
        {},
        _Req(),
        run_group=lambda **t: calls.append(dict(t)) or {"stats": {}, "pass": 2},
        planners={
            "bead_targets": _planner({1: {2}}),
            "rejoin_targets": _planner({3: {4}}),
            "fragment_targets": _planner({}),
            "split_targets": _planner({}),
        },
    )

    assert len(calls) == 1, "two enabled gates must still cost exactly ONE re-track"
    assert calls[0] == {"bead_targets": {1: {2}}, "rejoin_targets": {3: {4}}}, (
        "the single re-track must carry every gate's targets"
    )
    assert set(planned_against) == {id(pass_one)}, (
        "every planner must see the FIRST pass's result -- planning a later gate against a "
        "re-tracked result is what let the frame median drift and silently drop T254"
    )


@pytest.mark.unit
def test_zero_disables_the_own_median_guard_and_a_broken_value_does_not(tmp_path):
    """0 is the documented way to switch the guard off, and it has to survive the plumbing.

    ``getattr(...) or DEFAULT`` broke it both ways: 0.0 is falsy so the guard came back on,
    and NaN is truthy so it reached the planner, where ``volume < nan * median`` is always
    False -- disabling the false-split guard silently, which is the worse failure. A blank
    CSV cell read through pandas arrives as exactly that NaN.
    """
    import json

    from bfs2.api import _split_targets_for_group

    # A chronically large nucleus that dips and rebounds: refused at 1.4, planned with no guard.
    big = [
        {
            "timepoint": 100 + i,
            "label_id": 1,
            "volume_um3": float(v),
            "centroid": [10.0, 10.0, 11.0 if v > 1000 else 8.0],
        }
        for i, v in enumerate([1600] * 6 + [700, 700] + [1600] * 16)
    ]
    partner = [
        {"timepoint": 100 + i, "label_id": 2, "volume_um3": 800.0, "centroid": [10.0, 10.0, 14.0]} for i in range(8)
    ]
    bystanders = {
        str(10 + k): [
            {"timepoint": 100 + i, "label_id": 10 + k, "volume_um3": 800.0, "centroid": [40.0, 40.0, 40.0]}
            for i in range(24)
        ]
        for k in range(4)
    }
    (tmp_path / "P_C").mkdir()
    (tmp_path / "P_C" / "tracking_data.json").write_text(json.dumps({"tracks": {"1": big, "2": partner, **bystanders}}))

    class _Req:
        merge_split_min_history = 5

        def __init__(self, ratio):
            self.merge_split_min_own_median = ratio

    def plan_with(ratio):
        return _split_targets_for_group(
            tmp_path,
            {"position": "P", "channel": "C"},
            {"voxel_xy_um": 1.0, "voxel_z_um": 1.0},
            _Req(ratio),
        )

    assert plan_with(1.4) == {}, "the fixture must be refused at the default, or this proves nothing"
    assert 108 in plan_with(0.0), "0 must disable the guard"
    assert plan_with(float("nan")) == {}, "NaN must fall back to the default, never disable the guard"
    assert plan_with(None) == {}, "a missing value falls back to the default too"


@pytest.mark.unit
def test_a_blank_own_median_cell_does_not_disable_the_guard(tmp_path):
    """The CSV side of the same knob: blank falls back, an explicit 0 is carried through.

    ``tmp_path``, never ``Path("/tmp/...")``: that is absolute on Linux but RELATIVE on
    Windows (no drive), so the request rejects it and the test passes locally while Test
    (Windows) goes red.
    """
    from bfs2.adapters.params_adapter import params_to_tracking_request

    def ratio(value):
        return params_to_tracking_request(
            {"track_merge_split_min_own_median": value},
            masks_dir=tmp_path / "masks",
            output_dir=tmp_path / "out",
        ).merge_split_min_own_median

    assert ratio("1.4") == 1.4
    assert ratio("0") == 0.0, "an explicit 0 is how the guard is disabled and must survive"
    assert ratio("") == 1.4, "a blank cell falls back to the default rather than disabling it"
    assert ratio("not a number") == 1.4


@pytest.mark.unit
def test_the_bead_planner_measures_the_groups_own_masks(tmp_path, monkeypatch):
    """``find_mask_files`` recurses across every position folder, and keyed on timepoint alone
    the bead planner measured whichever position sorted LAST -- so P0's beads were judged on
    P1's masks. It must group the files exactly as the orchestrator did and take its own."""
    import json

    import numpy as np
    import tifffile

    import bfs2.tracking.bead_filter as bead_filter
    from bfs2.api import _bead_targets_for_group

    masks = tmp_path / "masks"
    for pos, label in (("P0", 5), ("P1", 9)):
        folder = masks / f"data_{pos}"
        folder.mkdir(parents=True)
        vol = np.zeros((4, 8, 8), np.uint16)
        vol[1:3, 2:5, 2:5] = label
        tifffile.imwrite(folder / f"data_{pos}_C1_T001_cp_masks.tif", vol)
    images = tmp_path / "images"
    images.mkdir()
    tifffile.imwrite(images / "data_P0_C1_T001.tif", np.full((4, 8, 8), 100, np.uint16))
    tracks_dir = tmp_path / "tracks"
    (tracks_dir / "data_P0_C1").mkdir(parents=True)
    (tracks_dir / "data_P0_C1" / "tracking_data.json").write_text(json.dumps({"tracks": {}}))

    measured = []

    def measure(_candidates, mask_path_for, _image_path_for, *_args, **_kwargs):
        measured.append(int(tifffile.imread(mask_path_for(1)).max()))
        return {}

    monkeypatch.setattr(bead_filter, "measure_bead_like_candidates", measure)

    class _Req:
        bead_min_intensity = 50.0
        bead_max_um3 = 600.0
        bead_image_folder = str(images)
        masks_dir = masks

    _bead_targets_for_group(
        tracks_dir,
        {"position": "data_P0", "channel": "C1"},
        {"voxel_xy_um": 1.0, "voxel_z_um": 1.0},
        _Req(),
    )
    assert measured == [5], f"P0 was measured on labels {measured}; 9 is P1's mask"


@pytest.mark.unit
def test_tracking_request_carries_the_fragment_fields():
    from bfs2.types.requests import TrackingRequest

    for field in ("fragment_correction", "fragment_max_frames", "fragment_max_um3", "fragment_union_max_um3"):
        assert field in TrackingRequest.__dataclass_fields__, f"{field} missing from TrackingRequest"


@pytest.mark.unit
def test_gap_closing_and_max_gap_reach_the_gui_path(tmp_path):
    """`track_gap_closing` and `track_max_gap` are registered CSV keys that never
    reached the tracker through api.run_tracking: max_gap_length silently fell back
    to gap_frames, so a project asking for a 6-frame gap ran a 2-frame one."""
    req = params_to_tracking_request(
        {"track_max_gap": "6", "track_gap_closing": "True"}, tmp_path / "m", tmp_path / "o", "C1"
    )
    assert req.max_gap_length == 6
    assert req.gap_closing is True

    source = (_REPO / "bfs2/api.py").read_text(encoding="utf-8")
    assert '"max_gap_length": getattr(request, "max_gap_length"' in source
    assert '"gap_closing": getattr(request, "gap_closing"' in source


@pytest.mark.unit
def test_pass_one_without_masks_still_gets_a_pass_two_when_every_plan_is_empty():
    """Pass 1 of a corrective run skips the tracked masks because pass 2 rewrites them. If
    every planner comes back empty there is no pass 2 to write them -- so one must still
    run, with no targets, or the position finishes with no masks at all."""
    from bfs2.api import _apply_corrective_passes

    calls = []

    class _Req:
        bead_filter = True
        fragment_correction = False
        fragment_rejoin = False
        merge_split = False

    empty = {k: (lambda *a: {}) for k in ("bead_targets", "fragment_targets", "rejoin_targets", "split_targets")}
    run = lambda **t: calls.append(dict(t)) or {"pass": 2}  # noqa: E731

    assert _apply_corrective_passes({"pass": 1}, "d", {}, _Req(), run, planners=empty, pass_one_wrote_masks=False) == {
        "pass": 2
    }
    assert calls == [{}]
    calls.clear()
    assert _apply_corrective_passes({"pass": 1}, "d", {}, _Req(), run, planners=empty)["pass"] == 1
    assert calls == [], "pass 1 that DID write its masks is still the final answer"


@pytest.mark.unit
def test_group_tracks_json_reads_only_the_folder_the_group_wrote(tmp_path):
    """A shared or position-only tracking_data.json belongs to some OTHER run or group;
    the planners key on label ids, so loading it plans corrections against foreign objects."""
    import json

    from bfs2.api import _group_tracks_json

    (tmp_path / "tracking_data.json").write_text(json.dumps({"tracks": {}}))
    (tmp_path / "P").mkdir()
    (tmp_path / "P" / "tracking_data.json").write_text(json.dumps({"tracks": {}}))
    assert _group_tracks_json(tmp_path, {"position": "P", "channel": "C"}) is None

    (tmp_path / "P_C").mkdir()
    own = tmp_path / "P_C" / "tracking_data.json"
    own.write_text(json.dumps({"tracks": {}}))
    assert _group_tracks_json(tmp_path, {"position": "P", "channel": "C"}) == own

    written = {"position": "P", "channel": "C", "position_output_dir": str(tmp_path / "P")}
    assert _group_tracks_json(tmp_path, written) == tmp_path / "P" / "tracking_data.json"


@pytest.mark.unit
@pytest.mark.parametrize(("value", "expected"), [("1.0", 1), ("2", 2), (0, 0), ("0", 0), ("", None), (None, None)])
def test_nuclei_channel_index_accepts_float_formatted_cells(tmp_path, value, expected):
    request = params_to_tracking_request(
        {"nuclei_channel_index": value}, masks_dir=tmp_path / "masks", output_dir=tmp_path / "out"
    )
    assert request.nuclei_channel_index == expected


@pytest.mark.unit
def test_track_combo_refuses_a_sibling_checkout_that_shares_the_root_prefix(tmp_path, monkeypatch):
    """/repo/BFS-old starts with the string /repo/BFS; only a component-wise check refuses it."""
    import importlib.util

    import bfs2

    script = _REPO / ".claude/skills/tune-tracking/scripts/track_combo.py"
    spec = importlib.util.spec_from_file_location("track_combo_under_test", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    (tmp_path / "BFS-old" / "bfs2").mkdir(parents=True)
    (tmp_path / "BFS" / "bfs2").mkdir(parents=True)
    monkeypatch.setenv("BFS2_EXPECT_ROOT", str(tmp_path / "BFS"))
    monkeypatch.setattr(bfs2, "__file__", str(tmp_path / "BFS-old" / "bfs2" / "__init__.py"))
    with pytest.raises(SystemExit):
        module._assert_bfs2_origin()
    monkeypatch.setattr(bfs2, "__file__", str(tmp_path / "BFS" / "bfs2" / "__init__.py"))
    module._assert_bfs2_origin()


@pytest.mark.unit
def test_a_bead_split_plan_alone_still_triggers_the_second_pass():
    """The bead planner can find no bead to erase yet plan a bead-split detachment, which
    lives in group_params and is only applied by pass 2 -- so pass 2 must still run."""
    from bfs2.api import _apply_corrective_passes

    calls = []

    class _Req:
        bead_filter = True
        fragment_correction = False
        fragment_rejoin = False
        merge_split = False

    def bead_planner(_tracks_dir, _result, group_params, _request):
        group_params["_bead_split_children"] = {5: {11}}
        return {}

    pass_one = {"stats": {}, "pass": 1}
    result = _apply_corrective_passes(
        pass_one,
        "tracks_dir",
        {},
        _Req(),
        run_group=lambda **t: calls.append(dict(t)) or {"stats": {}, "pass": 2},
        planners={"bead_targets": bead_planner},
    )
    assert calls == [{}]
    assert result["pass"] == 2

    calls.clear()
    no_plan = _apply_corrective_passes(
        pass_one,
        "tracks_dir",
        {},
        _Req(),
        run_group=lambda **t: calls.append(dict(t)) or {"stats": {}, "pass": 2},
        planners={"bead_targets": lambda *a: {}},
    )
    assert calls == [] and no_plan is pass_one, "no plan of any kind keeps the single pass"


@pytest.mark.unit
@pytest.mark.parametrize("cell", ["TRUE", "FALSE"])
def test_track_compact_ids_reaches_the_orchestrator_through_api_run_tracking(tmp_path, monkeypatch, cell):
    """The orchestrator reads ``track_compact_ids`` from its params, but every surface goes
    through ``api.run_tracking``, whose ``base_params`` never carried it -- so the registered
    CSV key was unreachable from bfs batch, the GUI and the REST service alike."""
    import numpy as np
    import tifffile

    import bfs2.tracking.orchestrator as orch
    from bfs2.api import run_tracking

    masks = tmp_path / "masks"
    masks.mkdir()
    tifffile.imwrite(masks / "data_P0_C1_T001_cp_masks.tif", np.ones((2, 4, 4), np.uint16))

    seen: list[dict] = []

    class _Stop(Exception):
        pass

    def _capture(**kwargs):
        seen.append(dict(kwargs["params"]))
        raise _Stop

    monkeypatch.setattr(orch, "process_position_group", _capture)
    request = params_to_tracking_request(
        {"track_compact_ids": cell, "voxel_xy_um": "0.5", "voxel_z_um": "1.0", "track_use_gpu": "False"},
        masks,
        tmp_path / "out",
        "C1",
    )
    run_tracking(request)  # the group fails at the stub; only the params it was handed matter

    assert seen, "process_position_group was never reached"
    assert seen[0].get("track_compact_ids") is (cell == "TRUE")


def _bead_planner_measures(tmp_path, monkeypatch, positions, image_name, group_position):
    """Run the bead planner for one group; return the mask labels it measured."""
    import json

    import numpy as np
    import tifffile

    import bfs2.tracking.bead_filter as bead_filter
    from bfs2.api import _bead_targets_for_group

    masks = tmp_path / "masks"
    for pos, label in positions:
        folder = masks / pos
        folder.mkdir(parents=True)
        vol = np.zeros((4, 8, 8), np.uint16)
        vol[1:3, 2:5, 2:5] = label
        tifffile.imwrite(folder / f"{pos}_C1_T001_cp_masks.tif", vol)
    images = tmp_path / "images"
    images.mkdir()
    tifffile.imwrite(images / image_name, np.full((4, 8, 8), 100, np.uint16))
    tracks_dir = tmp_path / "tracks"
    (tracks_dir / f"{group_position}_C1").mkdir(parents=True)
    (tracks_dir / f"{group_position}_C1" / "tracking_data.json").write_text(json.dumps({"tracks": {}}))

    measured = []

    def measure(_candidates, mask_path_for, _image_path_for, *_args, **_kwargs):
        measured.append(int(tifffile.imread(mask_path_for(1)).max()))
        return {}

    monkeypatch.setattr(bead_filter, "measure_bead_like_candidates", measure)

    class _Req:
        bead_min_intensity = 50.0
        bead_max_um3 = 600.0
        bead_image_folder = str(images)
        masks_dir = masks

    _bead_targets_for_group(
        tracks_dir,
        {"position": group_position, "channel": "C1"},
        {"voxel_xy_um": 1.0, "voxel_z_um": 1.0},
        _Req(),
    )
    return measured


@pytest.mark.unit
def test_a_folder_of_one_other_positions_volumes_is_not_applied_to_every_group(tmp_path, monkeypatch):
    """Multi-position run, bead folder holding only P1's volumes: P0 must be skipped rather
    than judged on P1's intensities, while P1 itself is still measured."""
    positions = (("data_P0", 5), ("data_P1", 9))
    assert _bead_planner_measures(tmp_path / "a", monkeypatch, positions, "data_P1_C1_T001.tif", "data_P0") == []
    assert _bead_planner_measures(tmp_path / "b", monkeypatch, positions, "data_P1_C1_T001.tif", "data_P1") == [9]


@pytest.mark.unit
def test_a_single_position_run_keeps_a_differently_named_bead_folder(tmp_path, monkeypatch):
    """Preprocessed volumes are named after the stage folder (AttenuationCorrected_Crop_C1_T0001),
    which the parser reads as a position that never equals the mask stem. With one position
    there is nothing to confuse it with, so the folder is still this group's."""
    measured = _bead_planner_measures(
        tmp_path, monkeypatch, (("data_P0", 5),), "AttenuationCorrected_Crop_C1_T0001.tif", "data_P0"
    )
    assert measured == [5]


@pytest.mark.unit
def test_a_failing_planner_skips_its_gate_instead_of_failing_the_group():
    """A corrupt intensity volume raises inside the bead planner. Pass 1 already succeeded,
    so the group must keep it and still apply the other gates, not land in failed_groups."""
    from bfs2.api import _apply_corrective_passes

    calls = []

    class _Req:
        bead_filter = True
        fragment_rejoin = True
        fragment_correction = False
        merge_split = False

    def _broken(*_a):
        raise OSError("truncated TIFF")

    result = _apply_corrective_passes(
        {"pass": 1},
        "tracks_dir",
        {},
        _Req(),
        run_group=lambda **t: calls.append(dict(t)) or {"pass": 2},
        planners={
            "bead_targets": _broken,
            "rejoin_targets": lambda *a: {3: {4}},
            "fragment_targets": lambda *a: {},
            "split_targets": lambda *a: {},
        },
    )
    assert calls == [{"rejoin_targets": {3: {4}}}]
    assert result == {"pass": 2}


@pytest.mark.unit
def test_retained_fiducials_alone_still_trigger_the_second_pass():
    """When every bead qualifies as a fiducial there is nothing to erase, but only pass 2 sees
    _bead_fiducial_labels -- pass 1's statistics count the fiducials as nuclei and no
    fiducials.csv is written. Pass 2 must still run."""
    from bfs2.api import _apply_corrective_passes

    calls = []

    class _Req:
        bead_filter = True
        fragment_correction = False
        fragment_rejoin = False
        merge_split = False

    def bead_planner(_tracks_dir, _result, group_params, _request):
        group_params["_bead_split_children"] = {}
        group_params["_bead_fiducial_labels"] = {0: {7}}
        return {}

    result = _apply_corrective_passes(
        {"pass": 1},
        "tracks_dir",
        {},
        _Req(),
        run_group=lambda **t: calls.append(dict(t)) or {"pass": 2},
        planners={"bead_targets": bead_planner},
    )
    assert calls == [{}]
    assert result["pass"] == 2


@pytest.mark.unit
@pytest.mark.parametrize(
    ("folder", "params", "expected"),
    [
        ("masks_LabelFree", {"nuclei_channel_index": "1", "lf_nuclei_channel_index": "4"}, 4),
        ("masks_LabelFree", {"nuclei_channel_index": "1", "lf_nuclei_channel_index": ""}, 1),
        ("masks", {"nuclei_channel_index": "1", "lf_nuclei_channel_index": "4"}, 1),
        (
            "masks_LabelFree",
            {"track_mask_channel_index": "2", "nuclei_channel_index": "1", "lf_nuclei_channel_index": "4"},
            2,
        ),
    ],
)
def test_label_free_masks_select_the_virtual_nuclei_channel(tmp_path, folder, params, expected):
    """Segment writes label-free masks at lf_nuclei_channel_index; the GUI and bfs batch
    already prefer it for a label-free folder, and find_mask_files filters on the _C<N>_
    token, so the primary channel finds no masks."""
    request = params_to_tracking_request(params, masks_dir=tmp_path / folder, output_dir=tmp_path / "out")
    assert request.nuclei_channel_index == expected


@pytest.mark.unit
def test_a_hidden_lineage_plan_alone_still_triggers_the_second_pass():
    """Handoffs and hidden divisions live in group_params and only pass 2 applies them."""
    from bfs2.api import _apply_corrective_passes

    calls = []

    class _Req:
        bead_filter = True
        fragment_correction = False
        fragment_rejoin = False
        merge_split = False

    def bead_planner(_tracks_dir, _result, group_params, _request):
        group_params["_bead_hidden_lineage"] = [{"kind": "handoff", "t": 5, "bead": 11, "nucleus": 12}]
        return {}

    result = _apply_corrective_passes(
        {"stats": {}, "pass": 1},
        "tracks_dir",
        {},
        _Req(),
        run_group=lambda **t: calls.append(dict(t)) or {"stats": {}, "pass": 2},
        planners={"bead_targets": bead_planner},
    )
    assert calls == [{}] and result["pass"] == 2


@pytest.mark.unit
@pytest.mark.parametrize("save_masks", ["TRUE", "FALSE"])
def test_pass_one_of_a_corrective_run_is_a_planning_pass_whatever_the_mask_flag(tmp_path, monkeypatch, save_masks):
    """With tracked masks off (the fast tuning mode) pass 1 used to be an ordinary pass, so it
    ran the merge-hidden rejoin and hid from merge-split the very merges pass 2 splits."""
    import numpy as np
    import tifffile

    import bfs2.tracking.orchestrator as orch
    from bfs2.api import run_tracking

    masks = tmp_path / "masks"
    masks.mkdir()
    tifffile.imwrite(masks / "data_P0_C1_T001_cp_masks.tif", np.ones((2, 4, 4), np.uint16))
    seen: list[dict] = []

    class _Stop(Exception):
        pass

    def _capture(**kwargs):
        seen.append(dict(kwargs["params"]))
        raise _Stop

    monkeypatch.setattr(orch, "process_position_group", _capture)
    request = params_to_tracking_request(
        {
            "track_merge_split": "TRUE",
            "track_save_tracked_masks": save_masks,
            "voxel_xy_um": "0.5",
            "voxel_z_um": "1.0",
            "track_use_gpu": "False",
        },
        masks,
        tmp_path / "out",
        "C1",
    )
    run_tracking(request)

    assert seen and seen[0].get("_planning_pass") is True
    assert seen[0].get("save_tracked_masks") is False


@pytest.mark.unit
def test_a_pass_one_that_held_edits_back_is_never_the_final_result():
    from bfs2.api import _apply_corrective_passes

    class _Req:
        bead_filter = True
        fragment_correction = False
        fragment_rejoin = False
        merge_split = False

    calls = []
    empty = {k: (lambda *a: {}) for k in ("bead_targets", "fragment_targets", "rejoin_targets", "split_targets")}
    run = lambda **t: calls.append(dict(t)) or {"pass": 2}  # noqa: E731
    out = _apply_corrective_passes({"pass": 1}, "d", {}, _Req(), run, planners=empty, pass_one_held_back=True)
    assert out == {"pass": 2} and calls == [{}]


@pytest.mark.unit
def test_physical_units_on_2d_masks_need_no_z_step(request_for, tmp_path):
    """A 2-D image reports no Z step; tracking its single-plane masks in um still builds."""
    import numpy as np
    import tifffile

    scene = tmp_path / "masks" / "site_S0"
    scene.mkdir(parents=True)
    tifffile.imwrite(scene / "site_S0_C0_T0001_cp_masks.tif", np.zeros((1, 16, 16), dtype=np.uint16))
    assert request_for(voxel_z_um="").z_scale == pytest.approx(1.0)
    tifffile.imwrite(scene / "site_S0_C0_T0001_cp_masks.tif", np.zeros((4, 16, 16), dtype=np.uint16))
    with pytest.raises(ValueError, match="Z anisotropy is unknown"):
        request_for(voxel_z_um="")
