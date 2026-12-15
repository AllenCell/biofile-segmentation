"""Case sheet built from a run's lineage for ``bfs review-tracks --build-cases``."""

from __future__ import annotations

import pytest

from bfs2.analytics.track_cases import COLUMNS, QUESTIONS, build_cases

VOXEL = (1.0, 1.0, 1.0)


def rec(t, zyx=(0.0, 0.0, 0.0), volume=100.0, kids=(), label=None):
    return {"timepoint": t, "centroid": list(zyx), "volume_um3": volume, "children_ids": list(kids), "label_id": label}


def by_type(rows, case_type):
    return [r for r in rows if r["case_type"] == case_type]


@pytest.mark.unit
def test_build_cases_clean_division_is_routine_and_points_at_the_birth_frame():
    tracks = {
        "1": [rec(0), rec(1, (2.0, 3.0, 4.0), 100.0, kids=(2, 3), label=7)],
        "2": [rec(t, volume=50.0) for t in range(2, 6)],
        "3": [rec(t, volume=50.0) for t in range(2, 6)],
    }
    (row,) = by_type(build_cases(tracks, VOXEL, "BFS", {2: "img_T0002_tracked.tif"}), "division_candidate")
    assert row["case_id"] == "T2:parent1:children2,3"
    assert (row["timepoint"], row["z"], row["y"], row["x"]) == ("1", "2.00", "3.00", "4.00")
    assert (row["track_ids"], row["seg_label"], row["birth_timepoint"]) == ("1 2 3", "7", "2")
    assert (row["daughter_to_parent_volume_ratio"], row["flags"], row["priority"]) == ("1.00", "", "2")
    assert row["compare_with"] == "img_T0002_tracked.tif"
    assert (row["tracker"], row["status"], row["question"]) == ("BFS", "unreviewed", QUESTIONS["division_candidate"])
    assert list(row) == list(COLUMNS)


@pytest.mark.unit
def test_build_cases_flags_volume_extra_daughters_late_birth_and_short_daughters():
    tracks = {
        "1": [rec(0), rec(1, kids=(2, 3, 4))],
        "2": [rec(t, volume=60.0) for t in range(3, 8)],
        "3": [rec(t, volume=60.0) for t in range(3, 8)],
        "4": [rec(3, volume=60.0)],
        "9": [rec(t) for t in range(0, 8)],
    }
    (row,) = by_type(build_cases(tracks, VOXEL, "BFS"), "division_candidate")
    assert row["priority"] == "1"
    for text in (
        "1.80x the mother's volume",
        "3 daughters",
        "daughter 2 first seen T3, 3 first seen T3, 4 first seen T3, not T2",
        "daughter 4 lasts under 3",
    ):
        assert text in row["flags"]
    assert row["compare_with"] == ""  # no mask names given


@pytest.mark.unit
def test_build_cases_single_child_link_flags_a_gap_and_a_lone_daughter():
    tracks = {
        "1": [rec(0), rec(1, kids=(2,))],
        "2": [rec(t, (0.0, 3.0, 4.0), 50.0) for t in range(3, 6)],
        "5": [rec(0), rec(1, kids=(6,))],
        "6": [rec(t) for t in range(2, 6)],
    }
    flagged, routine = sorted(
        by_type(build_cases(tracks, VOXEL, "BFS"), "continuation_relabel"), key=lambda r: r["priority"]
    )
    assert flagged["case_id"] == "T3:parent1:children2" and flagged["gap_frames"] == "2"
    assert "1 frame gap" in flagged["flags"] and "0.50x the parent's volume" in flagged["flags"]
    assert "5.0 µm away" in flagged["evidence"]
    assert (routine["case_id"], routine["flags"], routine["priority"]) == ("T2:parent5:children6", "", "2")


@pytest.mark.unit
def test_build_cases_parentless_later_start_names_the_track_that_ended_nearby():
    tracks = {
        "1": [rec(t) for t in range(0, 3)],  # ends T2 at the origin
        "2": [rec(t, (0.0, 0.0, 3.0)) for t in range(3, 5)],  # starts T3, 3 µm away, 2 frames
        "3": [rec(t, (0.0, 0.0, 9.0)) for t in range(0, 5)],
    }
    (row,) = by_type(build_cases(tracks, VOXEL, "BFS"), "new_id_without_parent")
    assert (row["case_id"], row["timepoint"], row["priority"]) == ("T3:unlinked2", "3", "1")
    assert "track 1 ended T2, 3.0 µm away" in row["flags"] and "lasts 2 frame(s)" in row["flags"]
    assert (row["nearest_track_id"], row["nearest_distance_um"]) == ("1", "3.0")  # nearest in T2


@pytest.mark.unit
def test_build_cases_track_end_flags_a_new_track_starting_nearby():
    tracks = {
        "1": [rec(t) for t in range(0, 3)],
        "2": [rec(t, (0.0, 0.0, 3.0)) for t in range(3, 6)],
        "3": [rec(t, (0.0, 50.0, 0.0)) for t in range(0, 4)],  # ends T3, nothing starts near it
        "4": [rec(t, (0.0, 90.0, 0.0)) for t in range(0, 6)],  # ends on the last frame: not a case
    }
    rows = by_type(build_cases(tracks, VOXEL, "BFS", {t: f"m_T{t}.tif" for t in range(6)}), "track_end")
    assert [r["case_id"] for r in rows] == ["T2:terminal1", "T3:terminal3"]
    near, alone = rows
    assert "track 2 starts T3, 3.0 µm away" in near["flags"] and near["priority"] == "1"
    assert near["compare_with"] == "m_T3.tif"
    assert (alone["flags"], alone["priority"], alone["compare_with"]) == ("", "3", "m_T4.tif")


@pytest.mark.unit
def test_build_cases_starts_on_the_first_frame_and_far_starts_are_not_flagged():
    tracks = {
        "1": [rec(t, volume=None) for t in range(0, 6)],
        "2": [rec(t, (0.0, 0.0, 40.0)) for t in range(2, 6)],  # parentless, far from anything that ended
    }
    rows = build_cases(tracks, VOXEL, "BFS")
    assert [r["case_type"] for r in rows] == ["new_id_without_parent"]
    assert rows[0]["flags"] == "" and rows[0]["priority"] == "2"


@pytest.mark.unit
def test_build_cases_orders_flagged_cases_first_then_by_time():
    tracks = {
        "1": [rec(0), rec(1, kids=(2, 3))],
        "2": [rec(t, volume=50.0) for t in range(2, 6)],
        "3": [rec(t, volume=50.0) for t in range(2, 6)],
        "4": [rec(3, (0.0, 0.0, 99.0))],  # short parentless start at T3: flagged
        "5": [rec(t, (0.0, 0.0, 60.0)) for t in range(0, 5)],  # routine end at T4
        "": [],  # empty tracks are ignored
    }
    rows = build_cases(tracks, VOXEL, "BFS")
    assert [(r["priority"], r["case_type"]) for r in rows] == [
        ("1", "track_end"),  # T3:terminal4 sorts before T3:unlinked4
        ("1", "new_id_without_parent"),
        ("2", "division_candidate"),
        ("3", "track_end"),
    ]


@pytest.mark.unit
def test_build_cases_merge_gives_each_parent_one_row_and_flags_the_merge():
    tracks = {
        "1": [rec(0), rec(1, kids=(3, 4))],
        "2": [rec(0, (0.0, 0.0, 5.0)), rec(1, (0.0, 0.0, 5.0), kids=(3,))],
        "3": [rec(t, volume=50.0) for t in range(2, 6)],
        "4": [rec(t, volume=50.0) for t in range(2, 6)],
    }
    rows = build_cases(tracks, VOXEL, "BFS")
    assert sorted(r["case_id"] for r in rows) == ["T2:parent1:children3,4", "T2:parent2:children3"]
    assert all("3 also has parent(s) 1, 2 (merge)" in r["flags"] for r in rows)


@pytest.mark.unit
def test_build_cases_two_parents_of_one_child_each_get_a_link_row():
    tracks = {"1": [rec(0), rec(1, kids=(3,))], "2": [rec(0), rec(1, kids=(3,))], "3": [rec(t) for t in range(2, 5)]}
    rows = build_cases(tracks, VOXEL, "BFS")
    assert sorted(r["case_id"] for r in rows) == ["T2:parent1:children3", "T2:parent2:children3"]


@pytest.mark.unit
def test_build_cases_empty_run_has_no_cases():
    assert build_cases({}, VOXEL, "BFS") == []
    assert build_cases({"1": []}, VOXEL, "BFS") == []


@pytest.mark.unit
def test_build_cases_run_frames_come_from_the_masks():
    tracks = {"1": [rec(t) for t in range(2, 5)], "2": [rec(t, (0.0, 0.0, 50.0)) for t in range(2, 6)]}
    names = {t: f"m_T{t}.tif" for t in range(0, 8)}  # masks run T0-T7; nothing tracked at T0-T1 or T6-T7
    rows = build_cases(tracks, VOXEL, "BFS", names)
    assert sorted(r["case_id"] for r in rows) == [
        "T2:unlinked1",
        "T2:unlinked2",
        "T4:terminal1",
        "T5:terminal2",
    ]


@pytest.mark.unit
def test_build_cases_flags_children_that_appear_before_the_parent_ends():
    tracks = {
        "1": [rec(0, kids=(2,)), rec(1), rec(2)],  # child listed early; parent keeps living
        "2": [rec(t, (0.0, 0.0, 30.0)) for t in range(1, 5)],
    }
    (row,) = by_type(build_cases(tracks, VOXEL, "BFS"), "continuation_relabel")
    assert "the child appear(s) at T1, before the parent's last frame T2" in row["flags"] and row["priority"] == "1"


@pytest.mark.unit
def test_build_cases_flags_each_daughter_that_appears_late():
    tracks = {
        "1": [rec(0), rec(1, kids=(2, 3))],
        "2": [rec(t, volume=50.0) for t in range(2, 8)],
        "3": [rec(t, volume=50.0) for t in range(4, 8)],
    }
    (row,) = by_type(build_cases(tracks, VOXEL, "BFS"), "division_candidate")
    assert "daughter 3 first seen T4, not T2" in row["flags"] and "2 first seen T4" not in row["flags"]
    assert "2 first seen T2 (50.0 µm³), 3 first seen T4 (50.0 µm³)" in row["evidence"]
    assert (row["birth_timepoint"], row["priority"]) == ("2", "1")
