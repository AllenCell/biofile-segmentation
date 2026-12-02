"""Label-free temporal context (lf_temporal_context): frame pairing, edge handling and wiring."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

from bfs2.preprocessing.label_free_temporal import (
    TemporalContextMismatchError,
    check_temporal_context,
    clamped_frame_indices,
    load_context_frames,
    outputs_are_current,
    read_brightfield_input,
    resolve_lf_temporal_context,
    split_timepoint,
    stack_frames,
    temporal_context_paths,
    warn_window_edges,
)

REPO = Path(__file__).resolve().parents[2]
BFS2 = REPO / "bfs2"


def _series(folder: Path, timepoints, *, prefix="exp_S2_C3_T", suffix=".tif") -> list[Path]:
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for t in timepoints:
        path = folder / f"{prefix}{t:04d}{suffix}"
        path.write_bytes(b"")
        paths.append(path)
    return paths


# ---------------------------------------------------------------------------
# The parameter
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize(("value", "expected"), [(None, 0), ("", 0), ("  ", 0), ("0", 0), ("1", 1), ("2.0", 2), (3, 3)])
def test_resolve_lf_temporal_context_reads_whole_numbers(value, expected):
    params = {} if value is None else {"lf_temporal_context": value}
    assert resolve_lf_temporal_context(params) == expected


@pytest.mark.unit
@pytest.mark.parametrize("value", ["-1", "1.5", "one", "nan", "inf"])
def test_resolve_lf_temporal_context_refuses_anything_else(value):
    with pytest.raises(ValueError, match="lf_temporal_context="):
        resolve_lf_temporal_context({"lf_temporal_context": value})


@pytest.mark.unit
def test_registry_default_is_off():
    from bfs2.config._default_params import DEFAULT_PARAMS

    rows = [r for r in DEFAULT_PARAMS if r["Parameter"] == "lf_temporal_context"]
    assert len(rows) == 1
    assert rows[0]["Stage"] == "preprocessing"
    assert resolve_lf_temporal_context({"lf_temporal_context": rows[0]["Value"]}) == 0


@pytest.mark.unit
def test_check_temporal_context_refuses_a_different_frame_count():
    check_temporal_context(1, 1, "m.ckpt")
    with pytest.raises(TemporalContextMismatchError, match=r"trained with temporal context 1 \(3 brightfield"):
        check_temporal_context(1, 0, "m.ckpt")
    with pytest.raises(ValueError, match="lf_temporal_context=0"):
        check_temporal_context(0, 2, "m.ckpt")


# ---------------------------------------------------------------------------
# Pairing frames and repeating the edges
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_split_timepoint_uses_the_last_timepoint_token():
    assert split_timepoint("exp_T9_S2_C3_T0005.tif") == ("exp_T9_S2_C3_T", 5, ".tif")
    assert split_timepoint("scene0_T0012_input.tif") == ("scene0_T", 12, "_input.tif")
    assert split_timepoint("scene0_bf.tif") is None


@pytest.mark.unit
@pytest.mark.parametrize(
    ("t", "k", "expected"),
    [(5, 1, [4, 5, 6]), (1, 1, [1, 1, 2]), (9, 1, [8, 9, 9]), (2, 2, [1, 1, 2, 3, 4]), (5, 0, [5])],
)
def test_clamped_frame_indices_repeat_the_edge_frame(t, k, expected):
    assert clamped_frame_indices(t, k, 1, 9) == expected


@pytest.mark.unit
def test_temporal_context_paths_pair_each_frame_with_its_neighbours(tmp_path):
    frames = _series(tmp_path / "S2", range(1, 6))
    got = temporal_context_paths(frames, 1)
    assert got[frames[2]] == [frames[1], frames[2], frames[3]]
    assert got[frames[0]] == [frames[0], frames[0], frames[1]]  # first timepoint: edge repeated
    assert got[frames[4]] == [frames[3], frames[4], frames[4]]  # last timepoint: edge repeated


@pytest.mark.unit
def test_temporal_context_paths_take_context_from_frames_that_are_not_centres(tmp_path):
    """A frame outside the predicted range is still the neighbour of the range's first frame."""
    frames = _series(tmp_path / "S2", range(1, 6))
    got = temporal_context_paths(frames[2:3], 1, candidates=frames)
    assert got == {frames[2]: [frames[1], frames[2], frames[3]]}


@pytest.mark.unit
def test_temporal_context_paths_keep_series_apart(tmp_path):
    """Another channel or scene in the same folder is never a neighbour."""
    bf = _series(tmp_path / "S2", [1, 2, 3])
    _series(tmp_path / "S2", [4], prefix="exp_S2_C1_T")
    _series(tmp_path / "S2", [4], prefix="exp_S2_C3_T", suffix=".partial.tif")
    got = temporal_context_paths([bf[2]], 1)
    assert got[bf[2]] == [bf[1], bf[2], bf[2]]


@pytest.mark.unit
def test_temporal_context_paths_keep_the_context_inside_a_run_window(tmp_path):
    """A run's tp_range edges repeat their own frame, whatever other frames sit in the folder."""
    frames = _series(tmp_path / "S2", range(1, 11))
    got = temporal_context_paths(frames[4:7], 1, frames, window=(5, 7))
    assert got[frames[4]] == [frames[4], frames[4], frames[5]]
    assert got[frames[6]] == [frames[5], frames[6], frames[6]]
    # A one-timepoint window of a longer series repeats that frame; only a one-timepoint SERIES is refused.
    assert temporal_context_paths([frames[4]], 1, frames, window=(5, 5))[frames[4]] == [frames[4]] * 3


@pytest.mark.unit
def test_temporal_context_paths_refuse_a_gap_inside_the_series(tmp_path):
    frames = _series(tmp_path / "S2", [1, 2, 4, 5])
    with pytest.raises(ValueError, match=r"exp_S2_C3_T0002\.tif needs T3") as err:
        temporal_context_paths(frames, 1)
    assert "T0004" in str(err.value) and "needs T3" in str(err.value)  # both sides of the gap are named
    assert "lf_temporal_context=0" in str(err.value)


@pytest.mark.unit
def test_temporal_context_paths_refuse_a_scene_of_one_timepoint(tmp_path):
    """A static stack has no neighbours to repeat: it is refused, not fed three copies of itself."""
    (frame,) = _series(tmp_path / "S2", [1])
    with pytest.raises(ValueError, match=r"exp_S2_C3_T0001\.tif is the only timepoint of its series"):
        temporal_context_paths([frame], 1)


@pytest.mark.unit
def test_temporal_context_paths_repeat_a_one_timepoint_window_staged_alone(tmp_path):
    """Staging copies only tp_range: a folder holding T5 alone is a window of a longer scene, not a static stack."""
    (alone,) = _series(tmp_path / "S2", [5])
    asked: list[Path] = []

    def count(folder: Path) -> int:
        asked.append(folder)
        return 100

    assert temporal_context_paths([alone], 1, window=(5, 5), source_timepoints=count)[alone] == [alone] * 3
    assert asked == [tmp_path / "S2"]


@pytest.mark.unit
def test_temporal_context_paths_answer_a_one_timepoint_window_alike_with_a_stale_neighbour(tmp_path):
    """A frame an earlier run left in the folder does not decide whether the same window is refused."""
    (alone,) = _series(tmp_path / "alone", [5])
    stale = _series(tmp_path / "stale", [5, 6])

    def hundred(_folder: Path) -> int:
        return 100

    got_alone = temporal_context_paths([alone], 2, window=(5, 5), source_timepoints=hundred)[alone]
    got_stale = temporal_context_paths([stale[0]], 2, window=(5, 5), source_timepoints=hundred)[stale[0]]
    assert [p.name for p in got_alone] == [p.name for p in got_stale] == [alone.name] * 5


@pytest.mark.unit
@pytest.mark.parametrize("n_source", [1, None])
def test_temporal_context_paths_refuse_a_window_of_a_one_timepoint_scene(tmp_path, n_source):
    """A source of one timepoint, or one whose count cannot be read, is refused inside a window too."""
    (frame,) = _series(tmp_path / "S2", [1])
    with pytest.raises(ValueError, match=r"exp_S2_C3_T0001\.tif is the only timepoint of its series"):
        temporal_context_paths([frame], 1, window=(1, 1), source_timepoints=lambda _folder: n_source)


@pytest.mark.unit
def test_temporal_context_paths_refuse_a_wider_window_with_one_frame_staged(tmp_path):
    """Window 4-6 with T5 alone staged is missing T4 and T6, however long the source scene is."""
    (alone,) = _series(tmp_path / "S2", [5])
    with pytest.raises(ValueError, match="is the only timepoint of its series"):
        temporal_context_paths([alone], 1, window=(4, 6), source_timepoints=lambda _folder: 100)


@pytest.mark.unit
def test_temporal_context_paths_ask_the_source_only_for_a_window(tmp_path):
    """Without a window the folder holds the whole staged series, so one file is a scene of one timepoint."""
    (frame,) = _series(tmp_path / "S2", [1])
    with pytest.raises(ValueError, match="is the only timepoint of its series"):
        temporal_context_paths([frame], 1, source_timepoints=lambda _folder: pytest.fail("source read without window"))


@pytest.mark.unit
def test_temporal_context_paths_refuse_a_name_without_a_timepoint(tmp_path):
    (tmp_path / "scene0_bf.tif").write_bytes(b"")
    with pytest.raises(ValueError, match="has no _T<timepoint>"):
        temporal_context_paths([tmp_path / "scene0_bf.tif"], 1, fix="or train without context")


# ---------------------------------------------------------------------------
# How many timepoints the source scene of a windowed staged folder has
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_source_timepoint_count_reads_a_tiff_folder_by_its_file_names(tmp_path):
    from bfs2.preprocessing.raw_extraction import source_timepoint_count

    for t in range(1, 6):
        (tmp_path / f"pos_tp{t:03d}.tif").write_bytes(b"")
    assert source_timepoint_count(tmp_path, {}, 0) == 5
    assert source_timepoint_count(tmp_path, {}, None) == 5


@pytest.mark.unit
def test_source_timepoint_count_reads_the_time_axis_inside_a_hyperstack(tmp_path):
    """One TIFF whose name carries no timepoint is split by staging along its own T axis."""
    import tifffile

    from bfs2.preprocessing.raw_extraction import source_timepoint_count

    tifffile.imwrite(tmp_path / "stack.tif", np.zeros((5, 2, 4, 4), np.uint16), imagej=True, metadata={"axes": "TZYX"})
    assert source_timepoint_count(tmp_path, {}, 0) == 5
    tifffile.imwrite(tmp_path / "stack.tif", np.zeros((1, 2, 4, 4), np.uint16), imagej=True, metadata={"axes": "TZYX"})
    assert source_timepoint_count(tmp_path, {}, 0) == 1


@pytest.mark.unit
def test_source_timepoint_count_reads_a_file_from_its_metadata_for_the_scene(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from bfs2.io import metadata_extractor
    from bfs2.preprocessing.raw_extraction import source_timepoint_count

    asked: list[tuple[str, int | None]] = []

    def fake(path, scene=None, **_kw):
        asked.append((path, scene))
        return SimpleNamespace(n_timepoints=40)

    monkeypatch.setattr(metadata_extractor, "extract_metadata", fake)
    raw = tmp_path / "plate.nd2"
    assert source_timepoint_count(raw, {}, 2) == 40
    assert asked == [(str(raw), 2)]


@pytest.mark.unit
def test_source_timepoint_count_is_none_when_it_cannot_be_told(tmp_path, monkeypatch, caplog):
    from bfs2.io import metadata_extractor
    from bfs2.preprocessing.raw_extraction import source_timepoint_count

    def broken(path, scene=None, **_kw):
        raise OSError("unreadable header")

    monkeypatch.setattr(metadata_extractor, "extract_metadata", broken)
    with caplog.at_level("WARNING"):
        assert source_timepoint_count(tmp_path / "plate.nd2", {}, 0) is None
    assert "unreadable header" in caplog.text
    (tmp_path / "folder").mkdir()
    (tmp_path / "folder" / "pos_tp001.tif").write_bytes(b"")
    with caplog.at_level("WARNING"):  # a TIFF folder staging itself cannot scan
        assert source_timepoint_count(tmp_path / "folder", {"voxel_xy_um": "abc"}, 0) is None
    assert "voxel_xy_um" in caplog.text


@pytest.mark.unit
def test_source_timepoint_count_keeps_a_presigned_query_out_of_its_warning(monkeypatch, caplog):
    from bfs2.io import metadata_extractor
    from bfs2.preprocessing.raw_extraction import source_timepoint_count

    url = "https://bucket.example.org/plate.nd2?X-Amz-Signature=secret123&X-Amz-Credential=key456"

    def broken(path, scene=None, **_kw):
        raise OSError(f"403 Forbidden for url {path}")

    monkeypatch.setattr(metadata_extractor, "extract_metadata", broken)
    with caplog.at_level("WARNING"):
        assert source_timepoint_count(url, {}, 0) is None
    assert "403 Forbidden" in caplog.text and "plate.nd2" in caplog.text
    assert "secret123" not in caplog.text and "key456" not in caplog.text


@pytest.mark.unit
def test_lf_source_timepoints_asks_for_the_scene_its_folder_was_staged_from(monkeypatch):
    from bfs2.preprocessing import orchestrator, raw_extraction

    asked: list[tuple[object, int | None]] = []
    monkeypatch.setattr(raw_extraction, "source_timepoint_count", lambda src, p, scene: asked.append((src, scene)) or 9)
    count = orchestrator._lf_source_timepoints("plate.nd2", {})
    assert count is not None
    assert count(Path("Raw/plate_S3")) == 9 and count(Path("Raw")) == 9
    assert asked == [("plate.nd2", 3), ("plate.nd2", None)]
    assert orchestrator._lf_source_timepoints(None, {}) is None  # a scene folder whose source is not in the file list


@pytest.mark.unit
def test_lf_source_timepoints_counts_a_csv_rows_staged_copy_from_its_raw_folder(monkeypatch):
    """A CSV row stages its raw TIFF folder first; the staged copy holds only the row's window."""
    from bfs2.preprocessing import orchestrator, raw_extraction

    asked: list[tuple[object, dict, int | None]] = []
    monkeypatch.setattr(
        raw_extraction, "source_timepoint_count", lambda src, p, scene: asked.append((src, p, scene)) or 5
    )
    staged = {"path": "/data/raw_folder", "tiff_filename_regex": r"^pos_tp(?P<T>\d+)\.tif$"}
    count = orchestrator._lf_source_timepoints("/out/Raw/raw_folder_S0", {orchestrator.STAGED_SOURCE_KEY: staged})
    assert count is not None and count(Path("/out/Raw/raw_folder_S0")) == 5
    ((src, params, scene),) = asked
    assert (src, scene) == ("/data/raw_folder", 0)
    assert params["tiff_filename_regex"] == staged["tiff_filename_regex"]  # the row's layout reads the source


# ---------------------------------------------------------------------------
# Reading the stacked input
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_read_brightfield_input_without_context_reads_the_frame_alone(tmp_path):
    reads: list[str] = []
    out = read_brightfield_input(tmp_path / "a_T0001.tif", {}, lambda p: reads.append(p) or np.ones((2, 3, 3)))
    assert reads == [str(tmp_path / "a_T0001.tif")]
    assert out.shape == (2, 3, 3)


@pytest.mark.unit
def test_read_brightfield_input_stacks_the_context_oldest_first_reading_an_edge_frame_once(tmp_path):
    frames = _series(tmp_path / "S2", [1, 2])
    context = temporal_context_paths(frames, 1)
    reads: list[str] = []

    def read(path):
        reads.append(path)
        return np.full((2, 3, 3), split_timepoint(Path(path).name)[1], dtype=np.uint16)

    out = read_brightfield_input(frames[0], context, read)
    assert out.shape == (3, 2, 3, 3)
    assert out[:, 0, 0, 0].tolist() == [1, 1, 2]
    assert reads == [str(frames[0]), str(frames[1])]


@pytest.mark.unit
def test_stack_frames_refuses_frames_of_different_shapes():
    with pytest.raises(ValueError, match=r"b is \(3, 3, 3\)"):
        stack_frames([np.zeros((2, 3, 3)), np.zeros((3, 3, 3))], ["a", "b"])


@pytest.mark.unit
def test_load_context_frames_clamps_to_the_file_and_fails_on_a_missing_frame():
    seen: list[int] = []

    def load(t):
        seen.append(t)
        return np.full((1, 2, 2), t)

    out = load_context_frames(load, 0, 1, 0, 4)
    assert out[:, 0, 0, 0].tolist() == [0, 0, 1]
    assert seen == [0, 1]
    assert load_context_frames(load, 3, 0, 0, 4).shape == (1, 2, 2)  # k = 0: the frame alone
    assert load_context_frames(lambda t: None if t == 4 else np.zeros((1, 2, 2)), 3, 1, 0, 4) is None


def _prediction(path: Path, context) -> Path:
    import tifffile

    from bfs2.preprocessing.label_free_temporal import context_metadata

    tifffile.imwrite(str(path), np.zeros((2, 4, 4), np.uint16), metadata={"axes": "ZYX", **context_metadata(context)})
    return path


@pytest.mark.unit
def test_outputs_are_current_redoes_a_timepoint_predicted_before_its_neighbour_was_staged(tmp_path):
    """T2 predicted while T3 was missing used [T1, T2, T2]; once T3 is staged, T2 must be predicted again.

    Whatever the file times: staging keeps the source's own times, so T3 can look older than the output.
    """
    frames = _series(tmp_path / "S2", [1, 2, 3])
    out = _prediction(tmp_path / "out_T0002.tif", [frames[0], frames[1], frames[1]])

    assert outputs_are_current([out], [frames[0], frames[1], frames[1]]) is True
    assert outputs_are_current([out], frames) is False
    assert outputs_are_current([_prediction(tmp_path / "one.tif", [])], frames) is False  # a single-frame run's
    assert outputs_are_current([_prediction(tmp_path / "one_k0.tif", [])], []) is True  # single-frame, as before
    assert outputs_are_current([out], []) is False  # a temporal-context run's output is not a single-frame one
    assert outputs_are_current([out, tmp_path / "missing.tif"], []) is False
    (tmp_path / "torn.tif").write_bytes(b"II*\x00")  # a write that stopped partway
    assert outputs_are_current([tmp_path / "torn.tif"], frames) is False


@pytest.mark.unit
def test_warn_window_edges_names_the_window_and_only_fires_for_one(caplog):
    warn_window_edges("", 1)
    assert not caplog.records
    warn_window_edges("10-20", 1)
    assert "tp_range=10-20" in caplog.text and "repeat the edge frame" in caplog.text


# ---------------------------------------------------------------------------
# Wiring: every run path carries the field and reads its context
# ---------------------------------------------------------------------------


def _label_free_builds() -> list[tuple[str, int, set[str]]]:
    """Every ``LabelFreeSettings(``/``LabelFreePredictor(`` call that sets ``overlap`` (a configured build)."""
    found = []
    for path in sorted(BFS2.rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        if "LabelFreeSettings(" not in text and "LabelFreePredictor(" not in text:
            continue
        for node in ast.walk(ast.parse(text)):
            if not isinstance(node, ast.Call):
                continue
            name = getattr(node.func, "id", getattr(node.func, "attr", None))
            if name in ("LabelFreeSettings", "LabelFreePredictor"):
                kwargs = {kw.arg for kw in node.keywords if kw.arg}
                if "overlap" in kwargs:
                    found.append((path.relative_to(REPO).as_posix(), node.lineno, kwargs))
    return found


@pytest.mark.unit
def test_every_configured_label_free_build_passes_the_temporal_context():
    builds = _label_free_builds()
    # orchestrator x3, load_predictors, preload_lf_models, Generate Float Stats, crop preview, seg eval
    assert len(builds) >= 8, builds
    assert any(rel == "bfs2/training/labelfree_seg_eval.py" for rel, _, _ in builds)
    missing = [f"{rel}:{line}" for rel, line, kwargs in builds if "temporal_context" not in kwargs]
    assert not missing, f"label-free builds that drop lf_temporal_context: {missing}"


@pytest.mark.unit
def test_every_orchestrator_label_free_worker_reads_its_input_with_context():
    tree = ast.parse((BFS2 / "preprocessing/orchestrator.py").read_text(encoding="utf-8"))
    names = [getattr(n.func, "id", getattr(n.func, "attr", None)) for n in ast.walk(tree) if isinstance(n, ast.Call)]
    assert names.count("read_brightfield_input") == 3
    assert names.count("temporal_context_paths") == 3
    assert names.count("context_metadata") == 3  # every output records the frames it came from
    assert names.count("outputs_are_current") == 2  # both workers that skip existing outputs check them
    # No worker reads the bare brightfield file any more.
    bare = [
        n.lineno
        for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and getattr(n.func, "attr", None) == "imread"
        and n.args
        and isinstance(n.args[0], ast.Call)
        and any(isinstance(a, ast.Name) and a.id == "bf_tiff" for a in n.args[0].args)
    ]
    assert not bare, f"orchestrator lines reading a brightfield frame without its context: {bare}"


@pytest.mark.unit
def test_preprocessing_page_binds_and_collects_lf_temporal_context(monkeypatch):
    tree = ast.parse((BFS2 / "ui/streamlit_app/pages/preprocessing.py").read_text(encoding="utf-8"))
    bound = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "sm"
        and len(node.args) >= 2
        and isinstance(node.args[1], ast.Constant)
        and node.args[1].value == "lf_temporal_context"
    ]
    assert len(bound) == 1

    from bfs2.ui.streamlit_app.pages.preprocessing import _PREPROCESSING_PARAM_WIDGET_KEYS

    assert "lf_temporal_context" in _PREPROCESSING_PARAM_WIDGET_KEYS

    from bfs2.ui.streamlit_app import widget_collectors

    collected: list[str] = []
    monkeypatch.setattr(widget_collectors, "_collect_from_session", lambda keys: collected.extend(keys) or {})
    monkeypatch.setattr(widget_collectors, "_resolve_channel_checkboxes", lambda values, *_: values)
    widget_collectors.collect_preprocess_widgets()
    assert "lf_temporal_context" in collected


@pytest.mark.unit
def test_crop_preview_refuses_an_invalid_temporal_context_before_loading_anything():
    from bfs2.ui.streamlit_app.pages import load_data

    def loader(*_args):
        raise AssertionError("brightfield must not be loaded")

    params = {"lf_temporal_context": "-1", "bf_channel_index": "3"}
    assert load_data._run_lf_prediction_cached("x.nd2", 0, 0, params, zstack_loader=loader) is None


@pytest.mark.unit
def test_crop_preview_loads_the_context_frames_of_the_file(monkeypatch):
    from bfs2.ui.streamlit_app.pages import load_data

    keys: list[tuple] = []
    monkeypatch.setattr(load_data, "get_cached_metadata", lambda *a: keys.append(a) or {"num_timepoints": 3})
    monkeypatch.setattr(load_data, "_current_tiff_layout_sig", lambda _p: "layout-v2")
    calls: list[tuple] = []

    def loader(path, t, ch, scene):
        calls.append((path, t, ch, scene))
        return np.full((2, 2, 2), t)

    out = load_data.load_lf_preview_input("x.nd2", 2, 3, 1, 1, loader)
    assert out[:, 0, 0, 0].tolist() == [1, 2, 2]  # last timepoint repeated
    assert calls == [("x.nd2", 1, 3, 1), ("x.nd2", 2, 3, 1)]
    assert keys[0][0] == "x.nd2" and keys[0][2] == "layout-v2"  # the timepoint count follows the current layout
    assert load_data.load_lf_preview_input("x.nd2", 2, 3, 1, 0, loader).shape == (2, 2, 2)
    calls.clear()
    out = load_data.load_lf_preview_input("x.nd2", 1, 3, 1, 1, loader, window=(1, 2))
    assert out[:, 0, 0, 0].tolist() == [1, 1, 2]  # a run window's first timepoint repeats itself
    assert [c[1] for c in calls] == [1, 2]


@pytest.mark.unit
def test_crop_preview_caches_predictions_per_temporal_context(monkeypatch):
    from bfs2.ui.streamlit_app.pages import load_data

    monkeypatch.setattr(
        load_data,
        "_lf_prediction_cache",
        {
            "_lf_crop_cache_x.nd2_0_0_None": {"nuclei": "one frame"},
            "_lf_crop_cache_x.nd2_0_0_None_tc1": {"nuclei": "3"},
        },
    )
    assert load_data._run_lf_prediction_cached("x.nd2", 0, 0, {}) == {"nuclei": "one frame"}
    assert load_data._run_lf_prediction_cached("x.nd2", 0, 0, {"lf_temporal_context": "1"}) == {"nuclei": "3"}


# ---------------------------------------------------------------------------
# Generate Float Stats reads the selected row's own timepoint range
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_row_tp_range_reads_both_columns_and_makes_a_zero_start_one_based(caplog):
    import pandas as pd

    from bfs2.preprocessing.orchestrator import row_tp_range

    assert row_tp_range(pd.Series({"path": "a.nd2", "tp_start": 5.0, "tp_end": 6.0})) == "5-6"
    with caplog.at_level("WARNING"):
        assert row_tp_range({"tp_start": "0", "tp_end": "4"}) == "1-5"
    assert "tp_start=0" in caplog.text
    assert row_tp_range(pd.Series({"tp_start": 5, "tp_end": float("nan")})) is None
    assert row_tp_range({"tp_start": " ", "tp_end": 6}) is None
    assert row_tp_range({"path": "a.nd2"}) is None


@pytest.mark.unit
def test_float_stats_take_the_selected_rows_timepoint_range():
    """Global 5-10, row 5-6, k=2: the run predicts T5 from [T5,T5,T5,T6,T6], so the stats window is the row's."""
    from bfs2.ui.streamlit_app.pages import preprocessing

    params = {"tp_range": "5-10"}
    assert preprocessing._stats_timepoints(params, {"tp_start": 5, "tp_end": 6}) == (5, (5, 6))
    assert preprocessing._stats_timepoints(params, {"tp_start": 7, "tp_end": 8}) == (7, (7, 8))
    assert preprocessing._stats_timepoints(params, {"path": "a.nd2"}) == (5, (5, 10))  # no override on the row
    assert preprocessing._stats_timepoints(params, None) == (5, (5, 10))
    assert preprocessing._stats_timepoints({"tp_range": ""}, None) == (0, None)
    assert preprocessing._stats_timepoints({"tp_range": "5-x"}, None) == (5, None)


@pytest.mark.unit
def test_float_stats_read_both_branches_with_the_rows_window():
    """The local Raw read and the source fallback both take the window _stats_timepoints gives for the row."""
    tree = ast.parse((BFS2 / "ui/streamlit_app/pages/preprocessing.py").read_text(encoding="utf-8"))
    (tab,) = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "render_label_free_tab"]

    def call_named(node: ast.AST, name: str) -> bool:
        return isinstance(node, ast.Call) and getattr(node.func, "id", getattr(node.func, "attr", None)) == name

    (bound,) = [n for n in ast.walk(tab) if isinstance(n, ast.Assign) and call_named(n.value, "_stats_timepoints")]
    assert ast.unparse(bound.targets[0]) == "(first_tp, tp_window)"
    assert ast.unparse(bound.value.args[1]) == "rows_by_scene.get(selected_scene)"
    for name in ("temporal_context_paths", "load_lf_preview_input"):
        (call,) = [n for n in ast.walk(tab) if call_named(n, name)]
        window = {kw.arg: kw.value for kw in call.keywords}["window"]
        assert "tp_window" in {n.id for n in ast.walk(window) if isinstance(n, ast.Name)}, name
    assert "tp_range_str" not in {n.id for n in ast.walk(tab) if isinstance(n, ast.Name)}
