"""Feature tables: Parquet parts per timepoint and the streamed final tables.

The final table and every output derived from it (per-scene split, per-compartment
sidecars, the API's Parquet table) used to be built from one all-scene DataFrame and
re-reads of the final CSV. ``stream_final_tables`` writes them one scene at a time; it
must produce the same bytes as the in-memory combine (kept as ``_combine_in_memory``),
including the value changes of the old CSV round trips.
"""

from __future__ import annotations

import shutil

import numpy as np
import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("pyarrow")

from bfs2.features import feature_tables as ft  # noqa: E402
from bfs2.features.batch_processor import _combine_in_memory, _raise_lost_scene_csvs  # noqa: E402


def _scene_frames():
    """Three scenes whose columns, dtypes and blanks differ, as per-scene CSVs carry them."""
    rng = np.random.default_rng(0)
    frames = []
    for s, n in enumerate((9, 14, 6)):
        df = pd.DataFrame(
            {
                "scene_id": f"exp_S{s:02d}",
                "timepoint": np.repeat([1, 0], [n // 2, n - n // 2]),
                "object_id": rng.permutation(n) * 7 + 3,
                "gpu_int_mean_C0_nuclei": rng.random(n) * 1000,
                "gpu_int_mean_C1_nuclei": rng.random(n) * 900 + 1e-5,
                "gpu_int_std_C0_nuclei": (rng.random(n) * 50).astype(np.float32),
                "cp_NumberOfNeighbors_C0_nuclei": rng.integers(0, 5, n),
                "cp_NeighborLabelIDs_C0_nuclei": [
                    ",".join(map(str, rng.integers(1, 99, k))) for k in rng.integers(0, 3, n)
                ],
                "cp_Area_voxel_C0_cell": rng.random(n) * 1e7,
                "struct_megaseg_C1_vol_voxels_nuclei": rng.integers(0, 40, n),
            }
        )
        # Neighbour ids that look numeric in some scenes (single ids, a blank) and are
        # text in another ("3,7"): the per-scene re-read types them differently.
        single = [str(v) for v in rng.integers(1, 99, n)]
        if s == 1:
            single[1] = "3,7"
        if s == 2:
            single[0] = ""
        df["cp_NeighborLabelIDs_C1_nuclei"] = single
        if s == 1:
            df.loc[2, "cp_NumberOfNeighbors_C0_nuclei"] = np.nan  # int column with a blank -> float
            df.loc[3, "gpu_int_mean_C1_nuclei"] = np.inf  # blanked on write
            df = df.drop(columns=["cp_Area_voxel_C0_cell"])  # a compartment absent in one scene
            df["all_blank"] = np.nan
        frames.append(df)
    return frames


def _write_scene_csvs(directory):
    directory.mkdir(parents=True, exist_ok=True)
    out = []
    for i, df in enumerate(_scene_frames()):
        path = directory / f"_scene_tmp_{i:04d}.csv"
        df.replace([np.inf, -np.inf], np.nan).to_csv(path, index=False, lineterminator="\n")
        out.append((i, path))
    return out


def _outputs(directory):
    return {p.name: p for p in directory.iterdir() if p.is_file() and not p.name.startswith("_scene_tmp_")}


@pytest.mark.unit
@pytest.mark.parametrize("chunk_rows", [100_000, 4, 1])
@pytest.mark.parametrize("output_format", ["csv", "parquet"])
def test_streamed_tables_equal_the_in_memory_combine(tmp_path, monkeypatch, chunk_rows, output_format):
    """Test that every output file is byte-identical (Parquet: equal frames) to the old combine."""
    monkeypatch.setattr(ft, "_FINAL_CHUNK_ROWS", chunk_rows)
    old_dir, new_dir = tmp_path / "old", tmp_path / "new"
    compartments = [{"label": "nuclei"}, {"label": "cell"}]
    params = {"feat_compartment_encoding": "Separate tables per compartment"}

    old_csvs = _write_scene_csvs(old_dir)
    _combine_in_memory(
        old_csvs,
        old_dir / "x_features.csv",
        existing_scene_timepoints=set(),
        dual_nuclei=(0, 1),
        split_by_scene=True,
        compartments=compartments,
        params=params,
    )
    if output_format == "parquet":  # what the API did with the CSV
        pd.read_csv(old_dir / "x_features.csv").to_parquet(old_dir / "x_features.parquet", index=False)
        (old_dir / "x_features.csv").unlink()

    new_csvs = _write_scene_csvs(new_dir)
    tables = ft.stream_final_tables(
        new_csvs,
        new_dir / "x_features.csv",
        on_lost_scenes=_raise_lost_scene_csvs,
        cache_dir=new_dir / "_cache",
        split_by_scene=True,
        compartment_labels=["cell", "nuclei"],
        dual_nuclei=(0, 1),
        output_format=output_format,
    )
    assert tables is not None and tables.total_rows == 29
    old_files, new_files = _outputs(old_dir), _outputs(new_dir)
    assert sorted(old_files) == sorted(new_files)
    for name in old_files:
        if name.endswith(".parquet"):
            a, b = pd.read_parquet(old_files[name]), pd.read_parquet(new_files[name])
            assert list(a.columns) == list(b.columns)
            assert all(a[c].dtype == b[c].dtype for c in a.columns)
            pd.testing.assert_frame_equal(a, b)
        else:
            assert old_files[name].read_bytes() == new_files[name].read_bytes(), name
    assert "nuclei_C0_C1_ratio" in tables.columns
    assert not (new_dir / "_cache").exists()


@pytest.mark.unit
def test_shared_scene_ids_fall_back_to_the_in_memory_combine(tmp_path):
    """Test that two scenes with one scene id (their rows would interleave) return None."""
    csvs = _write_scene_csvs(tmp_path)
    df = pd.read_csv(csvs[1][1])
    df["scene_id"] = "exp_S00"
    df.to_csv(csvs[1][1], index=False)
    result = ft.stream_final_tables(
        csvs,
        tmp_path / "x.csv",
        on_lost_scenes=_raise_lost_scene_csvs,
        cache_dir=tmp_path / "_cache",
        split_by_scene=False,
        compartment_labels=None,
        dual_nuclei=None,
        output_format="csv",
    )
    assert result is None and not (tmp_path / "x.csv").exists()


@pytest.mark.unit
def test_a_lost_scene_csv_refuses_the_table(tmp_path):
    """Test that a missing per-scene CSV raises instead of writing a partial table."""
    csvs = _write_scene_csvs(tmp_path)
    csvs[2][1].unlink()
    with pytest.raises(RuntimeError, match="would drop 1 of 3 scene"):
        ft.stream_final_tables(
            csvs,
            tmp_path / "x.csv",
            on_lost_scenes=_raise_lost_scene_csvs,
            cache_dir=tmp_path / "_cache",
            split_by_scene=False,
            compartment_labels=None,
            dual_nuclei=None,
            output_format="csv",
        )
    assert not (tmp_path / "x.csv").exists()


@pytest.mark.unit
def test_part_store_round_trips_frames_exactly_in_timepoint_order(tmp_path):
    """Test that stored frames come back with their dtypes and values, sorted by timepoint."""
    store = ft.FeaturePartStore(tmp_path / "parts")
    frames = {}
    for t in (2, 0, 1):
        frames[t] = pd.DataFrame(
            {
                "scene_id": "S0",
                "timepoint": np.int64(t),
                "object_id": np.arange(3, dtype=np.int64),
                "gpu_int_std_C0_nuclei": np.array([0.1, 2.5, 3.0], np.float32),
                "gpu_volume_um3_C0_nuclei": [1.0, np.nan, 3.25],
            }
        )
        store.add(0, "S0", "nuclei", t, frames[t])
    store.add(0, "S0", "cell", 0, frames[0].iloc[:0])  # an empty frame stays in memory
    got = store.frames(0, "nuclei")
    assert [int(f["timepoint"].iloc[0]) for f in got] == [0, 1, 2]
    for t, frame in zip((0, 1, 2), got, strict=True):
        pd.testing.assert_frame_equal(frame, frames[t])
    assert store.frames(0, "cell")[0].empty and store.frames(5, "nuclei") == []
    assert (tmp_path / "parts" / "scene=S0" / "compartment=nuclei" / "timepoint=1").is_dir()
    store.close()
    assert not (tmp_path / "parts").exists()


@pytest.mark.unit
def test_streamed_combine_holds_one_scene_not_all(tmp_path):
    """Test that the final combine's peak memory stays near one scene's, not all scenes'."""
    import tracemalloc

    def write(directory, n_scenes):
        rng = np.random.default_rng(1)  # the same tables for both modes
        directory.mkdir()
        out = []
        for i in range(n_scenes):
            df = pd.DataFrame({"scene_id": f"S{i:02d}", "timepoint": 0, "object_id": np.arange(4000)})
            for k in range(40):
                df[f"gpu_f{k}_C0_nuclei"] = rng.random(4000)
            path = directory / f"_scene_tmp_{i:04d}.csv"
            df.to_csv(path, index=False)
            out.append((i, path))
        return out

    warm = tmp_path / "warm.parquet"  # first-use imports and caches are not what is measured
    pd.DataFrame({"a": [1.0]}).to_parquet(warm)
    pd.read_parquet(warm)
    peaks = {}
    for mode in ("memory", "stream"):
        csvs = write(tmp_path / mode, 10)
        tracemalloc.start()
        if mode == "memory":
            _combine_in_memory(
                csvs,
                tmp_path / mode / "x.csv",
                existing_scene_timepoints=set(),
                dual_nuclei=None,
                split_by_scene=False,
                compartments=[],
                params={},
            )
        else:
            ft.stream_final_tables(
                csvs,
                tmp_path / mode / "x.csv",
                on_lost_scenes=_raise_lost_scene_csvs,
                cache_dir=tmp_path / mode / "_cache",
                split_by_scene=False,
                compartment_labels=None,
                dual_nuclei=None,
                output_format="csv",
            )
        peaks[mode] = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
    assert (tmp_path / "memory" / "x.csv").read_bytes() == (tmp_path / "stream" / "x.csv").read_bytes()
    assert peaks["stream"] < 0.5 * peaks["memory"], peaks
    shutil.rmtree(tmp_path / "memory")
