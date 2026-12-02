"""Tests for bfs2.visualization.luxar_export: per-nucleus retention of a luxar fit.

A luxar render reconstructs ``V - image_min`` (the subtracted background floor is
never added back), so retention must be scored on that basis. These tests pin
that shift, the below-floor flag, and the folder/timepoint matching the CLI uses.
"""

from __future__ import annotations

import numpy as np
import pytest
import tifffile
import zarr

from bfs2.visualization.luxar_export import (
    index_by_timepoint,
    nucleus_signal_retention,
    parse_timepoint_list,
    read_luxar_image_min,
    run_luxar_qc,
    tiff_signal_retention,
)


def _two_nuclei(shape=(4, 8, 8)):
    """Background 100; label 1 at 300, label 2 (dim) at 110."""
    labels = np.zeros(shape, dtype=np.uint16)
    labels[:, :4, :4] = 1
    labels[:, 4:, 4:] = 2
    source = np.full(shape, 100.0, dtype=np.float32)
    source[labels == 1] = 300.0
    source[labels == 2] = 110.0
    return source, labels


def _store(path, **attrs):
    root = zarr.open_group(str(path), mode="w")
    root.create_group("pipeline").attrs.update(attrs)
    return path


@pytest.mark.unit
def test_nucleus_signal_retention_scores_on_the_fit_basis():
    """A perfect render of V - image_min must score 1.0, not (V - floor) / V."""
    source, labels = _two_nuclei()
    rendered = np.clip(source - 100.0, 0, None)

    table = nucleus_signal_retention(source, rendered, labels, image_min=100.0)

    assert table["retention"].tolist() == pytest.approx([1.0, 1.0])
    assert not table["flagged"].any()


@pytest.mark.unit
def test_nucleus_signal_retention_flags_a_dimmed_nucleus():
    source, labels = _two_nuclei()
    rendered = np.clip(source - 100.0, 0, None)
    rendered[labels == 2] *= 0.5

    table = nucleus_signal_retention(source, rendered, labels, image_min=100.0, min_retention=0.8)

    assert table.set_index("label")["flagged"].to_dict() == {1: False, 2: True}
    assert table.set_index("label").loc[2, "retention"] == pytest.approx(0.5)


@pytest.mark.unit
def test_nucleus_signal_retention_flags_a_nucleus_the_floor_erased():
    """A nucleus at or below the subtracted floor has no signal left to render."""
    source, labels = _two_nuclei()
    rendered = np.clip(source - 120.0, 0, None)

    table = nucleus_signal_retention(source, rendered, labels, image_min=120.0).set_index("label")

    assert bool(table.loc[2, "below_floor"]) and bool(table.loc[2, "flagged"])
    assert np.isnan(table.loc[2, "retention"])
    assert not bool(table.loc[1, "flagged"])


@pytest.mark.unit
def test_nucleus_signal_retention_accumulates_across_slabs():
    """Volumes taller than one accumulation slab must give the same answer."""
    source, labels = _two_nuclei(shape=(70, 8, 8))
    rendered = np.clip(source - 100.0, 0, None)
    rendered[labels == 1] *= 0.9

    table = nucleus_signal_retention(source, rendered, labels, image_min=100.0).set_index("label")

    assert table.loc[1, "n_voxels"] == 70 * 16
    assert table.loc[1, "retention"] == pytest.approx(0.9)


@pytest.mark.unit
def test_nucleus_signal_retention_rejects_mismatched_grids():
    source, labels = _two_nuclei()
    with pytest.raises(ValueError, match="--shape 4,8,8"):
        nucleus_signal_retention(source, source[:, :4], labels)


@pytest.mark.unit
def test_nucleus_signal_retention_rejects_float_labels():
    source, labels = _two_nuclei()
    with pytest.raises(ValueError, match="integer mask"):
        nucleus_signal_retention(source, source, labels.astype(np.float32))


@pytest.mark.unit
def test_read_luxar_image_min_prefers_image_min_then_floor(tmp_path):
    assert read_luxar_image_min(_store(tmp_path / "a.zarr", image_min=110.0, floor=90.0)) == 110.0
    assert read_luxar_image_min(_store(tmp_path / "b.zarr", floor=90.0)) == 90.0  # batch-fit merge


@pytest.mark.unit
def test_read_luxar_image_min_ignores_luxar_codecs_in_consolidated_metadata(tmp_path):
    """A real luxar store consolidates arrays encoded with its own codec, which BFS's zarr cannot parse."""
    import json

    store = tmp_path / "fit.gsplats.zarr"
    (store / "pipeline").mkdir(parents=True)
    unknown_codec_array = {
        "zarr_format": 3,
        "node_type": "array",
        "shape": [4],
        "data_type": "float32",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [4]}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "fill_value": 0.0,
        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}, {"name": "luxar_delta_v1"}],
        "attributes": {},
    }
    pipeline = {"zarr_format": 3, "node_type": "group", "attributes": {"image_min": 17.5, "floor": 17.5}}
    root = {
        "zarr_format": 3,
        "node_type": "group",
        "attributes": {},
        "consolidated_metadata": {
            "kind": "inline",
            "must_understand": False,
            "metadata": {"pipeline": pipeline, "part_0/cholesky_factors_diag": unknown_codec_array},
        },
    }
    (store / "zarr.json").write_text(json.dumps(root), encoding="utf-8")
    (store / "pipeline" / "zarr.json").write_text(json.dumps(pipeline), encoding="utf-8")

    assert read_luxar_image_min(store) == 17.5


@pytest.mark.unit
def test_read_luxar_image_min_treats_missing_or_negative_as_unrecorded(tmp_path):
    assert read_luxar_image_min(_store(tmp_path / "neg.zarr", image_min=-3.0)) is None
    zarr.open_group(str(tmp_path / "bare.zarr"), mode="w")
    assert read_luxar_image_min(tmp_path / "bare.zarr") is None


@pytest.mark.unit
@pytest.mark.parametrize(
    ("spec", "expected"),
    [("", None), ("5", [5]), ("100-103", [100, 101, 102, 103]), ("10-11, 0,5,5", [0, 5, 10, 11])],
)
def test_parse_timepoint_list_accepts_values_and_ranges(spec, expected):
    assert parse_timepoint_list(spec) == expected


@pytest.mark.unit
@pytest.mark.parametrize(("spec", "expected"), [((0, 5, 10), [0, 5, 10]), ([3, "1-2"], [1, 2, 3]), (7, [7])])
def test_parse_timepoint_list_accepts_what_fire_passes(spec, expected):
    """Fire turns `--timepoints 0,5,10` into a tuple and `--timepoints 7` into an int."""
    assert parse_timepoint_list(spec) == expected


@pytest.mark.unit
@pytest.mark.parametrize("spec", ["a", "5-2", "1-x"])
def test_parse_timepoint_list_rejects_bad_parts(spec):
    with pytest.raises(ValueError, match="not a timepoint or an ascending range"):
        parse_timepoint_list(spec)


@pytest.mark.unit
def test_index_by_timepoint_rejects_two_files_for_one_timepoint(tmp_path):
    (tmp_path / "a_T0001.tif").write_bytes(b"")
    (tmp_path / "b_T0001.tif").write_bytes(b"")
    with pytest.raises(ValueError, match="timepoint 1 matches both"):
        index_by_timepoint(tmp_path, ("*.tif",))


def _qc_folders(tmp_path, *, dim_factor=0.5):
    source, labels = _two_nuclei()
    rendered = np.clip(source - 100.0, 0, None)
    rendered[labels == 2] *= dim_factor
    dirs = {name: tmp_path / name for name in ("src", "ren", "msk", "fits")}
    for d in dirs.values():
        d.mkdir()
    for tp in (1, 2):
        tifffile.imwrite(dirs["src"] / f"denoised_T{tp:04d}.tif", source, photometric="minisblack")
        tifffile.imwrite(dirs["ren"] / f"render_T{tp:04d}.tif", rendered.astype(np.float32), photometric="minisblack")
        tifffile.imwrite(dirs["msk"] / f"masks_T{tp:04d}.tif", labels, photometric="minisblack")
        # distinct per timepoint, so reading the wrong store is caught; the
        # render was made on the 100 basis, so T2 retention shifts accordingly
        _store(dirs["fits"] / f"fit_T{tp:04d}.gsplats.zarr", image_min=100.0 if tp == 1 else 90.0)
    tifffile.imwrite(dirs["src"] / "denoised_T0003.tif", source, photometric="minisblack")  # no render: skipped
    return dirs


@pytest.mark.unit
def test_run_luxar_qc_matches_timepoints_and_reads_each_stores_floor(tmp_path):
    dirs = _qc_folders(tmp_path)

    table = run_luxar_qc(dirs["src"], dirs["ren"], dirs["msk"], gsplats_dir=dirs["fits"])

    assert table.groupby("timepoint")["image_min"].first().to_dict() == {1: 100.0, 2: 90.0}
    t1 = table[table["timepoint"] == 1].set_index("label")
    t2 = table[table["timepoint"] == 2].set_index("label")
    assert t1["retention"].to_dict() == pytest.approx({1: 1.0, 2: 0.5})
    assert t2.loc[1, "retention"] == pytest.approx(200.0 / 210.0)  # source scored on the 90 basis


@pytest.mark.unit
def test_run_luxar_qc_requires_a_store_for_every_timepoint(tmp_path):
    dirs = _qc_folders(tmp_path)
    import shutil

    shutil.rmtree(dirs["fits"] / "fit_T0002.gsplats.zarr")
    with pytest.raises(FileNotFoundError, match="timepoint 2"):
        run_luxar_qc(dirs["src"], dirs["ren"], dirs["msk"], gsplats_dir=dirs["fits"])


@pytest.mark.unit
def test_run_luxar_qc_warns_when_a_store_records_no_level(tmp_path, caplog):
    dirs = _qc_folders(tmp_path)
    _store(dirs["fits"] / "fit_T0002.gsplats.zarr")  # rewritten without image_min/floor

    with caplog.at_level("WARNING", logger="bfs2.visualization.luxar_export"):
        table = run_luxar_qc(dirs["src"], dirs["ren"], dirs["msk"], gsplats_dir=dirs["fits"])

    assert "fit_T0002.gsplats.zarr records no image_min or floor" in caplog.text
    assert table[table["timepoint"] == 2]["image_min"].isna().all()


@pytest.mark.unit
def test_run_luxar_qc_explicit_image_min_needs_no_stores(tmp_path):
    dirs = _qc_folders(tmp_path, dim_factor=1.0)

    table = run_luxar_qc(dirs["src"], dirs["ren"], dirs["msk"], image_min=100.0)

    assert not table["flagged"].any()


@pytest.mark.unit
def test_run_luxar_qc_warns_when_the_basis_is_unknown(tmp_path, caplog):
    dirs = _qc_folders(tmp_path)
    with caplog.at_level("WARNING", logger="bfs2.visualization.luxar_export"):
        run_luxar_qc(dirs["src"], dirs["ren"], dirs["msk"])
    assert "compared unshifted" in caplog.text


@pytest.mark.unit
def test_run_luxar_qc_raises_when_no_timepoint_is_complete(tmp_path):
    dirs = _qc_folders(tmp_path)
    for f in dirs["msk"].iterdir():
        f.unlink()
    with pytest.raises(FileNotFoundError, match="No timepoint has"):
        run_luxar_qc(dirs["src"], dirs["ren"], dirs["msk"], gsplats_dir=dirs["fits"])


@pytest.mark.unit
def test_cli_luxar_qc_writes_the_table_through_the_console(tmp_path, capsys):
    """Reached through the console Fire routes, not BFS2CLI directly."""
    import pandas as pd

    from bfs2.cli_parity import CSVParityBFS2CLI

    dirs = _qc_folders(tmp_path)
    out = tmp_path / "qc" / "luxar_qc.csv"

    CSVParityBFS2CLI().luxar_qc(
        str(dirs["src"]), str(dirs["ren"]), str(dirs["msk"]), str(out), gsplats_dir=str(dirs["fits"])
    )

    assert len(pd.read_csv(out)) == 4
    assert "2/4 nuclei flagged across 2 timepoint(s)" in capsys.readouterr().out


@pytest.mark.unit
def test_cli_luxar_tracks_defaults_frames_to_every_tracked_timepoint(tmp_path, monkeypatch, capsys):
    import json

    import bfs2.tracking.geff_export as geff_export
    from bfs2.cli_parity import CSVParityBFS2CLI

    calls = {}
    monkeypatch.setattr(geff_export, "write_geff", lambda data, path, **kw: calls.update(kw) or path)
    tracking = tmp_path / "tracking_data.json"
    tracking.write_text(
        json.dumps({"tracks": {"1": [{"timepoint": tp, "object_id": 1, "centroid": [0, 0, 0]} for tp in (7, 5, 6)]}}),
        encoding="utf-8",
    )

    CSVParityBFS2CLI().luxar_tracks(str(tracking), str(tmp_path / "tracks.geff"), voxel_xy_um=0.1, voxel_z_um=0.3)

    assert calls["frame_timepoints"] == [5, 6, 7]
    assert calls["coordinate_space"] == "voxel"
    out = capsys.readouterr().out
    assert "frames 0..2 = timepoints 5..7" in out
    assert "WARNING" not in out


@pytest.mark.unit
def test_cli_luxar_tracks_warns_when_tracked_timepoints_have_gaps(tmp_path, monkeypatch, capsys):
    """An untracked timepoint in the fitted range would shift every later frame early."""
    import json

    import bfs2.tracking.geff_export as geff_export
    from bfs2.cli_parity import CSVParityBFS2CLI

    monkeypatch.setattr(geff_export, "write_geff", lambda data, path, **kw: path)
    tracking = tmp_path / "tracking_data.json"
    tracking.write_text(
        json.dumps({"tracks": {"1": [{"timepoint": tp, "object_id": 1, "centroid": [0, 0, 0]} for tp in (5, 7)]}}),
        encoding="utf-8",
    )

    CSVParityBFS2CLI().luxar_tracks(str(tracking), str(tmp_path / "tracks.geff"))

    assert "WARNING: timepoints [6] have no tracked detection" in capsys.readouterr().out


@pytest.mark.unit
def test_cli_luxar_tracks_explicit_timepoints_skip_the_gap_warning(tmp_path, monkeypatch, capsys):
    import json

    import bfs2.tracking.geff_export as geff_export
    from bfs2.cli_parity import CSVParityBFS2CLI

    calls = {}
    monkeypatch.setattr(geff_export, "write_geff", lambda data, path, **kw: calls.update(kw) or path)
    tracking = tmp_path / "tracking_data.json"
    tracking.write_text(
        json.dumps({"tracks": {"1": [{"timepoint": tp, "object_id": 1, "centroid": [0, 0, 0]} for tp in (5, 7)]}}),
        encoding="utf-8",
    )

    CSVParityBFS2CLI().luxar_tracks(str(tracking), str(tmp_path / "tracks.geff"), timepoints=(5, 6, 7))

    assert calls["frame_timepoints"] == [5, 6, 7]
    assert "WARNING" not in capsys.readouterr().out


@pytest.mark.unit
def test_cli_luxar_tracks_physical_space_requires_voxel_sizes(tmp_path):
    from bfs2.cli_parity import CSVParityBFS2CLI

    with pytest.raises(ValueError, match="needs --voxel-xy-um and --voxel-z-um"):
        CSVParityBFS2CLI().luxar_tracks(str(tmp_path / "t.json"), str(tmp_path / "t.geff"), space="physical")


@pytest.mark.unit
def test_cli_luxar_tracks_rejects_an_unknown_space(tmp_path):
    from bfs2.cli_parity import CSVParityBFS2CLI

    with pytest.raises(ValueError, match="space='micron'"):
        CSVParityBFS2CLI().luxar_tracks(str(tmp_path / "t.json"), str(tmp_path / "t.geff"), space="micron")


def _tall_volume():
    """70 planes (three slabs); label ids 1..3 first appear in later slabs, so the bins must grow."""
    shape = (70, 8, 8)
    labels = np.zeros(shape, dtype=np.uint16)
    labels[:20, :4, :4] = 1
    labels[30:50, 4:, 4:] = 2
    labels[65:, :4, 4:] = 3
    source = np.full(shape, 100.0, dtype=np.float32)
    source[labels > 0] = 200.0
    rendered = np.clip(source - 100.0, 0, None)
    rendered[labels == 3] *= 0.25
    return source, rendered, labels


@pytest.mark.unit
def test_tiff_signal_retention_matches_the_in_memory_result(tmp_path):
    source, rendered, labels = _tall_volume()
    paths = []
    for name, arr in (("s", source), ("r", rendered), ("m", labels)):
        paths.append(tmp_path / f"{name}.tif")
        tifffile.imwrite(paths[-1], arr, photometric="minisblack")

    from_tiffs = tiff_signal_retention(*paths, image_min=100.0)
    in_memory = nucleus_signal_retention(source, rendered, labels, image_min=100.0)

    assert from_tiffs.equals(in_memory)
    assert from_tiffs.set_index("label")["flagged"].to_dict() == {1: False, 2: False, 3: True}


@pytest.mark.unit
def test_tiff_signal_retention_reads_a_volume_that_is_not_one_page_per_plane(tmp_path):
    """A tiled volumetric TIFF is one page; the reader falls back to the whole series."""
    source, rendered, labels = _tall_volume()
    paths = []
    for name, arr in (("s", source), ("r", rendered), ("m", labels)):
        paths.append(tmp_path / f"{name}.tif")
        tifffile.imwrite(paths[-1], arr, tile=(16, 16, 16), photometric="minisblack")
    with tifffile.TiffFile(paths[0]) as tif:
        assert len(tif.series[0].pages) == 1  # the layout under test

    table = tiff_signal_retention(*paths, image_min=100.0)

    assert table.equals(nucleus_signal_retention(source, rendered, labels, image_min=100.0))


@pytest.mark.unit
def test_tiff_signal_retention_rejects_mismatched_grids_from_the_headers(tmp_path):
    source, rendered, labels = _tall_volume()
    tifffile.imwrite(tmp_path / "s.tif", source, photometric="minisblack")
    tifffile.imwrite(tmp_path / "r.tif", rendered[:, :4], photometric="minisblack")
    tifffile.imwrite(tmp_path / "m.tif", labels, photometric="minisblack")

    with pytest.raises(ValueError, match="--shape 70,8,8"):
        tiff_signal_retention(tmp_path / "s.tif", tmp_path / "r.tif", tmp_path / "m.tif")


@pytest.mark.unit
def test_run_luxar_qc_never_loads_a_whole_volume(tmp_path, monkeypatch):
    """Three whole lattice volumes are 7-8 GB; the QC must stream them slab by slab."""
    dirs = _qc_folders(tmp_path)

    def refuse(*args, **kwargs):
        raise AssertionError("tifffile.imread loads the whole volume")

    monkeypatch.setattr(tifffile, "imread", refuse)
    table = run_luxar_qc(dirs["src"], dirs["ren"], dirs["msk"], gsplats_dir=dirs["fits"])

    assert sorted(table["timepoint"].unique()) == [1, 2]
