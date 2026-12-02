"""A curated lineage replaces the tracker's, and every output is rebuilt from it."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import tifffile

from bfs2.tracking.lineage_override import (
    LineageOverride,
    LineageOverrideRefused,
    apply_lineage_override,
    read_lineage_override,
)
from bfs2.tracking.nucleus_tracker import Nucleus

SHAPE = (4, 48, 48)
#: Four nuclei, labels 1-4 in every frame: A top-left, B top-right, C bottom-left, D bottom-right.
CORNERS = {1: (8, 8), 2: (8, 34), 3: (34, 8), 4: (34, 34)}
FRAMES = range(6)


def _frame(t: int) -> np.ndarray:
    mask = np.zeros(SHAPE, np.uint16)
    for label, (y, x) in CORNERS.items():
        mask[1:3, y + t % 2 : y + 6 + t % 2, x : x + 6] = label
    return mask


def _run(tmp_path: Path, out: str, override: Path | None = None) -> Path:
    """Track the synthetic series; returns the position's output folder."""
    from bfs2.tracking.orchestrator import process_position_group

    masks = tmp_path / "masks"
    masks.mkdir(exist_ok=True)
    file_list = []
    for t in FRAMES:
        path = masks / f"plate_S0_C0_T{t:04d}_cp_masks.tif"
        if not path.exists():
            tifffile.imwrite(path, _frame(t), photometric="minisblack")
        file_list.append((str(path), t))
    params = {
        "save_tracked_masks": True,
        "write_outputs": True,
        "export_geff": True,
        "z_scale": 1.0,
        "voxel_xy_um": 1.0,
        "voxel_z_um": 1.0,
        "use_gpu": False,
        "search_radius": 10.0,
        "global_window": 0,
        "gap_closing": False,
        "allow_division": False,
        "split_on_outlier_step": False,
        "track_lineage_override_csv": str(override) if override else "",
    }
    result = process_position_group(("S0", "C0"), file_list, tmp_path / out, params)
    return Path(result["position_output_dir"])


def _tracks(folder: Path) -> dict:
    return json.loads((folder / "tracking_data.json").read_text())["tracks"]


def _mask(folder: Path, t: int) -> np.ndarray:
    (path,) = folder.glob(f"*_T{t:04d}_tracked.tif")
    return tifffile.imread(path)


def _lut(folder: Path) -> pd.DataFrame:
    return pd.read_csv(folder / "object_id_to_track_id.csv")


def _write_override(path: Path, lut: pd.DataFrame) -> Path:
    lut.to_csv(path, index=False)
    return path


def _curated(lut: pd.DataFrame, *, parent_of_split: int) -> pd.DataFrame:
    """Split A at T3 into track 50 (parent ``parent_of_split``) and merge D into C."""
    track = {o: int(lut[(lut.object_id == o) & (lut.timepoint == 0)].track_id.iloc[0]) for o in CORNERS}
    cur = lut.copy()
    cur["parent_id"] = pd.array([pd.NA] * len(cur), dtype="Int64")
    split = (cur.track_id == track[1]) & (cur.timepoint >= 3)
    cur.loc[split, "track_id"] = 50
    cur.loc[split, "parent_id"] = track[parent_of_split]
    cur.loc[cur.track_id == track[4], "track_id"] = track[3]
    return cur


@pytest.mark.unit
def test_feeding_the_run_its_own_lut_reproduces_every_output(tmp_path, caplog):
    run = _run(tmp_path, "run")
    with caplog.at_level("INFO"):
        again = _run(tmp_path, "again", _write_override(tmp_path / "own.csv", _lut(run)))

    assert "[lineage-override] applied" in caplog.text, "the override must actually have run"
    assert "0 track(s) rewritten, 0 frame(s) relabelled" in caplog.text

    assert _tracks(again) == _tracks(run)
    pd.testing.assert_frame_equal(_lut(again), _lut(run))
    for name in ("frame_statistics.csv", "tracking_statistics.csv"):
        pd.testing.assert_frame_equal(pd.read_csv(again / name), pd.read_csv(run / name))
    for t in FRAMES:
        assert np.array_equal(_mask(again, t), _mask(run, t))


@pytest.mark.unit
def test_a_curated_split_merge_and_parent_are_written_to_every_output(tmp_path):
    run = _run(tmp_path, "run")
    lut = _lut(run)
    track = {o: int(lut[(lut.object_id == o) & (lut.timepoint == 0)].track_id.iloc[0]) for o in CORNERS}
    curated = _write_override(tmp_path / "curated.csv", _curated(lut, parent_of_split=1))

    out = _run(tmp_path, "curated", curated)

    tracks = _tracks(out)
    a, c = str(track[1]), str(track[3])
    assert str(track[4]) not in tracks, "D was merged into C"
    assert [d["timepoint"] for d in tracks[a]] == [0, 1, 2]
    assert [d["timepoint"] for d in tracks["50"]] == [3, 4, 5]
    assert tracks["50"][0]["parent_id"] == track[1]
    assert tracks["50"][0]["parent_object_number"] == 1 and tracks["50"][0]["parent_image_number"] == 2
    assert tracks[a][-1]["children_ids"] == [50]
    assert len(tracks[c]) == 12, "two objects per frame in one track: a merged nucleus"
    new_lut = _lut(out)
    assert set(new_lut[new_lut.track_id == 50].timepoint) == {3, 4, 5}
    m4 = _mask(out, 4)
    assert set(np.unique(m4[_frame(4) == 1])) == {50}
    assert set(np.unique(m4[_frame(4) == 4])) == {track[3]}, "the merged pair is written as one label"
    stats = pd.read_csv(out / "tracking_statistics.csv")
    assert set(stats.track_id) == {track[1], track[2], track[3], 50}
    frames = pd.read_csv(out / "frame_statistics.csv").set_index("timepoint")
    run_frames = pd.read_csv(run / "frame_statistics.csv").set_index("timepoint")
    assert frames.loc[3, "split_object_count"] == 1 and run_frames.loc[3, "split_object_count"] == 0
    assert frames.loc[3, "new_object_count"] == run_frames.loc[3, "new_object_count"] == 0


@pytest.mark.unit
def test_the_geff_is_written_from_the_curated_graph(tmp_path):
    geff = pytest.importorskip("geff")
    run = _run(tmp_path, "run")
    lut = _lut(run)
    track = {o: int(lut[(lut.object_id == o) & (lut.timepoint == 0)].track_id.iloc[0]) for o in CORNERS}
    # The split piece's parent relinked from A (its own past) to B.
    out = _run(tmp_path, "relinked", _write_override(tmp_path / "relinked.csv", _curated(lut, parent_of_split=2)))

    graph, _meta = geff.read(str(out / "tracking_graph.geff"), backend="networkx")
    node = {(int(d["t"]), int(d["seg_id"])): k for k, d in graph.nodes(data=True)}
    assert graph.has_edge(node[(2, 2)], node[(3, 1)]), "the reassigned link B(T2) -> 50(T3) is in the graph"
    assert not graph.has_edge(node[(2, 1)], node[(3, 1)]), "the old link A(T2) -> A(T3) is gone"
    assert graph.nodes[node[(4, 4)]]["track_id"] == track[3]
    run_graph, _ = geff.read(str(run / "tracking_graph.geff"), backend="networkx")
    run_node = {(int(d["t"]), int(d["seg_id"])): k for k, d in run_graph.nodes(data=True)}
    assert run_graph.has_edge(run_node[(2, 1)], run_node[(3, 1)])


@pytest.mark.unit
def test_an_override_naming_detections_the_run_lacks_is_refused_and_the_run_kept(tmp_path, caplog):
    run = _run(tmp_path, "run")
    lut = _lut(run)
    extra = pd.DataFrame(
        {"scene_id": lut.scene_id.iloc[0], "timepoint": [1, 2], "object_id": [99, 98], "track_id": 1, "parent_id": None}
    )
    bad = _write_override(tmp_path / "bad.csv", pd.concat([lut, extra]))

    with caplog.at_level("ERROR"):
        out = _run(tmp_path, "refused", bad)

    assert "2 of 26 override row(s) name a detection this run does not have (T1 object 99, T2 object 98)" in caplog.text
    assert _tracks(out) == _tracks(run), "a refused override keeps the run's own tracking"


@pytest.mark.unit
@pytest.mark.parametrize(
    ("name", "content"),
    [("empty.csv", b""), ("binary.csv", b"\xff\xfe\x00\x81\x8d\x8f"), ("quoting.csv", b'timepoint,object_id\n"1,2\n')],
)
def test_an_unreadable_override_csv_is_refused_and_the_run_kept(tmp_path, caplog, name, content):
    """An empty, non-text or malformed file is a refusal like any other, not a failed position."""
    run = _run(tmp_path, "run")
    bad = tmp_path / name
    bad.write_bytes(content)

    with pytest.raises(LineageOverrideRefused, match="cannot be read as a CSV"):
        read_lineage_override(bad)
    with caplog.at_level("ERROR"):
        out = _run(tmp_path, f"refused_{bad.stem}", bad)

    assert "cannot be read as a CSV" in caplog.text
    assert _tracks(out) == _tracks(run), "a refused override keeps the run's own tracking"


@pytest.mark.unit
def test_uncovered_detections_keep_their_run_identity_above_the_override_ids(tmp_path, caplog):
    run = _run(tmp_path, "run")
    lut = _lut(run)
    track_b = int(lut[(lut.object_id == 2) & (lut.timepoint == 0)].track_id.iloc[0])
    partial = lut[lut.track_id != track_b].copy()
    partial.loc[partial.track_id == partial.track_id.max(), "track_id"] = 70

    with caplog.at_level("INFO"):
        out = _run(tmp_path, "partial", _write_override(tmp_path / "partial.csv", partial))

    tracks = _tracks(out)
    assert str(70 + track_b) in tracks and len(tracks[str(70 + track_b)]) == 6
    assert set(np.unique(_mask(out, 5)[_frame(5) == 2])) == {70 + track_b}
    assert "6 run detection(s) the override does not cover kept in 1 renumbered track(s)" in caplog.text


@pytest.mark.unit
def test_the_run_records_the_override_path_and_sha256(tmp_path):
    from bfs2.api import run_tracking
    from bfs2.tracking.lineage_override import file_sha256
    from bfs2.types.requests import TrackingRequest

    _run(tmp_path, "run")  # writes the masks

    def request(out: str, override: str = "") -> TrackingRequest:
        return TrackingRequest(
            masks_dir=tmp_path / "masks",
            output_dir=tmp_path / out,
            search_radius=10.0,
            global_window=0,
            gap_closing=False,
            allow_division=False,
            split_on_outlier_step=False,
            use_gpu=False,
            num_workers=1,
            voxel_xy_um=1.0,
            voxel_z_um=1.0,
            lineage_override_csv=override,
        )

    assert run_tracking(request("api")).success
    (lut_path,) = (tmp_path / "api").rglob("object_id_to_track_id.csv")
    override = _write_override(tmp_path / "own.csv", pd.read_csv(lut_path))

    result = run_tracking(request("api_override", str(override)))

    assert result.success, result.error_message
    provenance = result.summary_metrics["lineage_override"]
    assert provenance["path"] == str(override)
    assert provenance["sha256"] == file_sha256(override)
    assert [p["status"] for p in provenance["positions"].values()] == ["applied"]
    assert result.artifacts.checksums["lineage_override_csv"] == file_sha256(override)


def _nuclei(spec: dict[int, list[tuple[int, int]]]) -> dict[int, list[Nucleus]]:
    """``{run track: [(timepoint, label)]}`` as tracker nuclei."""
    out = {}
    for tid, dets in spec.items():
        out[tid] = []
        for t, label in dets:
            n = Nucleus(label, None, t, centroid=(0.0, 0.0, 0.0), area=10)
            n.track_id = tid
            out[tid].append(n)
    return out


@pytest.mark.unit
def test_a_merged_run_label_the_override_would_split_is_refused():
    tracks = _nuclei({1: [(0, 1), (0, 2)]})
    override = LineageOverride(assignment={(0, 1): 1, (0, 2): 2}, parents={1: None, 2: None})

    with pytest.raises(LineageOverrideRefused, match="cannot be split by relabelling"):
        apply_lineage_override(tracks, override)


@pytest.mark.unit
def test_read_lineage_override_refuses_an_unknown_parent_and_warns_on_many_daughters(tmp_path):
    path = tmp_path / "o.csv"
    pd.DataFrame(
        {"timepoint": [0, 1, 1, 1], "object_id": [1, 2, 3, 4], "track_id": [1, 2, 3, 4], "parent_id": [None, 9, 1, 1]}
    ).to_csv(path, index=False)
    with pytest.raises(LineageOverrideRefused, match="parent_id 9 names no track"):
        read_lineage_override(path)

    pd.DataFrame(
        {
            "scene_id": "S",
            "timepoint": [0, 1, 1, 1],
            "object_id": [1, 2, 3, 4],
            "track_id": [1, 2, 3, 4],
            "parent_id": [None, 1, 1, 1],
            "source": "extra columns are ignored",
        }
    ).to_csv(path, index=False)
    override = read_lineage_override(path, "S")
    assert override.parents == {1: None, 2: 1, 3: 1, 4: 1}
    assert override.warnings == ["track 1 has 3 daughters"]
    with pytest.raises(LineageOverrideRefused, match="no rows for scene 'T'"):
        read_lineage_override(path, "T")


@pytest.mark.unit
def test_a_parent_named_only_on_a_later_row_is_not_a_lineage_link(tmp_path):
    """The run's own LUT can carry a stale parent on a detection it moved between tracks (seen on
    the W1-P11 series: track 354, parent 254 on its last row only); the first row decides."""
    path = tmp_path / "o.csv"
    pd.DataFrame(
        {
            "timepoint": [0, 1, 2, 3],
            "object_id": [1, 1, 2, 2],
            "track_id": [1, 1, 2, 2],
            "parent_id": [None, None, None, 1],
        }
    ).to_csv(path, index=False)

    override = read_lineage_override(path)

    assert override.parents == {1: None, 2: None}
    assert override.warnings == [
        "1 track(s) name a parent only on a later row, not their first, so they keep no parent: [2]"
    ]


@pytest.mark.unit
def test_read_lineage_override_refuses_a_file_without_scene_ids_when_a_scene_is_named(tmp_path):
    """Labels restart at 1 in every position, so a scene-less file would match every position of a run."""
    path = tmp_path / "o.csv"
    pd.DataFrame({"timepoint": [0, 1], "object_id": [1, 1], "track_id": [1, 1], "parent_id": [None, None]}).to_csv(
        path, index=False
    )
    with pytest.raises(LineageOverrideRefused, match="no scene_id column"):
        read_lineage_override(path, "S")
    assert read_lineage_override(path).parents == {1: None}  # no scene to match: accepted as before
