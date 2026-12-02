"""Cell Painting plate loaders: LoadData CSV, per-site TIFF folders, BFS scene layout."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bfs2.io import cellpainting_plates as cpp
from bfs2.io.formats import is_never_image, is_supported_image_path

tifffile = pytest.importorskip("tifffile")

pytestmark = pytest.mark.unit

_PLATE = "110000293081"
_CHANNEL_FILES = {"DNA": "C01", "ER": "C02", "RNA": "C03", "AGP": "C04", "Mito": "C05"}


def _jump_name(well: str, site: int, code: str) -> str:
    return f"{_PLATE}_{well}_T0001F{site:03d}L01A01Z01{code}.tif"


def _write_jump_folder(folder: Path, wells=("A01", "B12"), sites=(1, 2)) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for w_i, well in enumerate(wells):
        for site in sites:
            for c_i, code in enumerate(_CHANNEL_FILES.values()):
                value = 100 * w_i + 10 * site + c_i
                tifffile.imwrite(folder / _jump_name(well, site, code), np.full((6, 8), value, np.uint16))


def _write_load_data(path: Path, image_dir: Path, *, url_root: str | None = None, wells=("A01", "B12")) -> None:
    rows = []
    for well in wells:
        for site in (1, 2):
            row = {
                "Metadata_Source": "source_6",
                "Metadata_Batch": "p210824",
                "Metadata_Plate": _PLATE,
                "Metadata_Well": well,
                "Metadata_Site": site,
            }
            for ch, code in _CHANNEL_FILES.items():
                name = _jump_name(well, site, code)
                if url_root:
                    row[f"URL_Orig{ch}"] = f"{url_root}/{name}"
                else:
                    row[f"FileName_Orig{ch}"] = name
                    row[f"PathName_Orig{ch}"] = str(image_dir)
            row["URL_OrigBrightfield"] = "s3://bucket/project/bf.tif"
            rows.append(row)
    pd.DataFrame(rows).to_csv(path, index=False)


def test_read_load_data_csv_filename_pathname_columns_resolve_paths(tmp_path):
    images = tmp_path / "images"
    _write_jump_folder(images)
    csv = tmp_path / "load_data.csv"
    _write_load_data(csv, images)

    sites = cpp.read_load_data_csv(csv)

    assert sites.channels == list(cpp.CELLPAINTING_CHANNELS)  # Brightfield left out, DNA first
    assert len(sites) == 4
    assert sites.table["Metadata_Plate"].tolist() == [_PLATE] * 4  # text, never 1.1e11
    assert Path(sites.table.at[0, "ER"]) == images / _jump_name("A01", 1, "C02")


def test_read_load_data_csv_gallery_urls_map_onto_image_root(tmp_path):
    root = tmp_path / "cpg0016"
    images = root / "source_6" / "images" / "plate" / "images" / _PLATE
    _write_jump_folder(images)
    csv = tmp_path / "load_data.csv"
    url = f"s3://cellpainting-gallery/cpg0016-jump/source_6/images/plate/images/{_PLATE}"
    _write_load_data(csv, images, url_root=url)

    sites = cpp.read_load_data_csv(csv, image_root=root, channels=["Mito", "DNA"])

    assert sites.channels == ["Mito", "DNA"]
    assert Path(sites.table.at[0, "DNA"]) == images / _jump_name("A01", 1, "C01")


def test_read_load_data_csv_url_without_image_root_raises(tmp_path):
    csv = tmp_path / "load_data.csv"
    _write_load_data(csv, tmp_path, url_root="s3://cellpainting-gallery/cpg0016-jump/source_6")
    with pytest.raises(ValueError, match="image_root"):
        cpp.read_load_data_csv(csv, verify=False)


def test_read_load_data_csv_missing_files_raise_unless_unverified(tmp_path):
    csv = tmp_path / "load_data.csv"
    _write_load_data(csv, tmp_path / "absent")
    with pytest.raises(FileNotFoundError, match="missing"):
        cpp.read_load_data_csv(csv)
    assert len(cpp.read_load_data_csv(csv, verify=False)) == 4


def test_scan_site_folder_matches_load_data_paths(tmp_path):
    images = tmp_path / "images"
    _write_jump_folder(images)
    (images / "notes.txt").write_text("not an image")
    csv = tmp_path / "load_data.csv"
    _write_load_data(csv, images)

    scanned = cpp.scan_site_folder(images, channel_names=list(_CHANNEL_FILES), source="source_6")
    loaded = cpp.read_load_data_csv(csv)

    keys = ["Metadata_Plate", "Metadata_Well", "Metadata_Site"]
    merged = scanned.table.merge(loaded.table, on=keys, suffixes=("_scan", "_csv"))
    assert len(merged) == 4
    for ch in _CHANNEL_FILES:
        assert (merged[f"{ch}_scan"].map(Path) == merged[f"{ch}_csv"].map(Path)).all()


def test_scan_site_folder_harmony_rows_and_columns_become_wells(tmp_path):
    for site in (1, 2):
        for ch in (1, 2):
            tifffile.imwrite(tmp_path / f"r02c03f{site:02d}p01-ch{ch}sk1fk1fl1.tiff", np.zeros((4, 4), np.uint16))

    sites = cpp.scan_site_folder(tmp_path, pattern="harmony", plate="P1")

    assert sites.channels == ["ch1", "ch2"]
    assert sites.table["Metadata_Well"].tolist() == ["B03", "B03"]
    assert sites.table["Metadata_Site"].tolist() == ["1", "2"]


def test_scan_site_folder_without_plate_or_with_missing_channel_raises(tmp_path):
    tifffile.imwrite(tmp_path / "r01c01f01p01-ch1sk1fk1fl1.tiff", np.zeros((4, 4), np.uint16))
    with pytest.raises(ValueError, match="plate"):
        cpp.scan_site_folder(tmp_path, pattern="harmony")
    tifffile.imwrite(tmp_path / "r01c01f02p01-ch2sk1fk1fl1.tiff", np.zeros((4, 4), np.uint16))
    with pytest.raises(ValueError, match="missing a channel"):
        cpp.scan_site_folder(tmp_path, pattern="harmony", plate="P1")


def test_select_accepts_unpadded_wells_and_load_site_image_is_c_1_y_x(tmp_path):
    images = tmp_path / "images"
    _write_jump_folder(images)
    sites = cpp.scan_site_folder(images, channel_names=list(_CHANNEL_FILES)).select(wells=["b12"], sites=[2])

    assert len(sites) == 1
    image = cpp.load_site_image(sites, 0)
    assert image.shape == (5, 1, 6, 8)
    assert image[:, 0, 0, 0].tolist() == [120, 121, 122, 123, 124]  # channel order kept


def test_write_plate_scenes_lays_out_bfs_scene_folders(tmp_path):
    images = tmp_path / "images"
    _write_jump_folder(images)
    sites = cpp.scan_site_folder(images, channel_names=list(_CHANNEL_FILES), source="source_6", batch="b1")
    raw = tmp_path / "project" / "raw"

    table_path = cpp.write_plate_scenes(sites, raw)

    scene = f"{_PLATE}_B12_site2_S0"
    files = sorted(p.name for p in (raw / scene).iterdir())
    assert files == [f"{scene}_C{i}_T0001.tif" for i in range(5)]
    assert tifffile.imread(raw / scene / f"{scene}_C3_T0001.tif")[0, 0] == 123
    table = pd.read_csv(table_path, dtype=str)
    assert table["scene_id"].tolist() == sites.scene_ids()
    assert table.loc[0, "channel_names"] == "DNA,ER,RNA,AGP,Mito"
    assert table.loc[0, "Metadata_Batch"] == "b1"


def test_write_plate_scenes_copies_by_default(tmp_path):
    images = tmp_path / "images"
    _write_jump_folder(images, wells=("A01",), sites=(1,))
    sites = cpp.scan_site_folder(images, channel_names=list(_CHANNEL_FILES))
    raw = tmp_path / "raw"
    cpp.write_plate_scenes(sites, raw)  # copying is the default
    out = raw / f"{_PLATE}_A01_site1_S0" / f"{_PLATE}_A01_site1_S0_C0_T0001.tif"
    out.write_bytes(b"changed")  # a copy: the source is untouched
    assert tifffile.imread(images / _jump_name("A01", 1, "C01"))[0, 0] == 10


@pytest.mark.parametrize("name", ["plate_sites.csv", "load_data.csv", "manifest.json", "features.parquet"])
def test_plate_tables_are_never_image_inputs(name):
    assert is_never_image(name)
    assert not is_supported_image_path(name)


def test_gallery_url_to_local_virtual_hosted_form_drops_only_the_project():
    url = "https://cellpainting-gallery.s3.amazonaws.com/cpg0016-jump/source_6/images/x.tiff"
    assert cpp.gallery_url_to_local(url, "root") == Path("root", "source_6", "images", "x.tiff")


def test_write_plate_scenes_table_is_a_filelist_bfs_batch_can_run(tmp_path):
    from bfs2.io.plate_metadata import read_plate_sites
    from bfs2.utils.path_utils import scene_stem

    images = tmp_path / "images"
    _write_jump_folder(images, wells=("A01",), sites=(1, 2))
    sites = cpp.scan_site_folder(images, channel_names=list(_CHANNEL_FILES))
    table = pd.read_csv(cpp.write_plate_scenes(sites, tmp_path / "raw"), dtype=str)
    derived = [f"{scene_stem(p)}_S{i}" for p, i in zip(table["path"], table["scene_index"], strict=True)]
    assert derived == table["scene_id"].tolist()  # the stem bfs batch derives names the scene folder
    assert all((tmp_path / "raw" / sc).is_dir() for sc in derived)
    assert read_plate_sites(tmp_path / "raw" / "plate_sites.csv")["scene_id"].tolist() == derived


def test_gallery_url_to_local_https_form_drops_bucket_and_project():
    url = "https://s3.amazonaws.com/cellpainting-gallery/cpg0016-jump/source_6/a.tif"
    assert cpp.gallery_url_to_local(url, "root") == Path("root", "source_6", "a.tif")


def test_read_load_data_csv_rejects_tables_it_cannot_read(tmp_path):
    images = tmp_path / "images"
    _write_jump_folder(images)
    good = tmp_path / "load_data.csv"
    _write_load_data(good, images)
    df = pd.read_csv(good, dtype=str)

    no_site = tmp_path / "no_site.csv"
    df.drop(columns=["Metadata_Site"]).to_csv(no_site, index=False)
    with pytest.raises(ValueError, match="no Metadata_Site column"):
        cpp.read_load_data_csv(no_site)

    no_images = tmp_path / "no_images.csv"
    df[["Metadata_Plate", "Metadata_Well", "Metadata_Site"]].to_csv(no_images, index=False)
    with pytest.raises(ValueError, match="no per-channel image columns"):
        cpp.read_load_data_csv(no_images)

    with pytest.raises(ValueError, match=r"Channels \['Actin'\] are not in this plate"):
        cpp.read_load_data_csv(good, channels=["Actin"])

    repeated = tmp_path / "repeated.csv"
    pd.concat([df, df.iloc[:1]]).to_csv(repeated, index=False)
    with pytest.raises(ValueError, match="more than once"):
        cpp.read_load_data_csv(repeated)


def test_gallery_url_with_no_path_below_the_project_raises():
    with pytest.raises(ValueError, match="no path below the project"):
        cpp.gallery_url_to_local("s3://cellpainting-gallery/cpg0016-jump", "E:/mirror")


def test_scan_site_folder_rejects_patterns_names_and_duplicates(tmp_path):
    images = tmp_path / "images"
    _write_jump_folder(images, wells=("A01",), sites=(1,))
    with pytest.raises(ValueError, match="needs 'site' and 'channel' groups"):
        cpp.scan_site_folder(images, pattern=r"(?P<site>\d+)")
    with pytest.raises(ValueError, match="No file in"):
        cpp.scan_site_folder(images, pattern="harmony")
    with pytest.raises(ValueError, match="2 channel names given for 5 channels"):
        cpp.scan_site_folder(images, channel_names=["DNA", "ER"])
    tifffile.imwrite(images / _jump_name("A01", 1, "C01").replace("L01", "L02"), np.zeros((6, 8), np.uint16))
    with pytest.raises(ValueError, match="more than one file"):
        cpp.scan_site_folder(images, channel_names=list(_CHANNEL_FILES))


def test_load_site_image_squeezes_unit_axes_and_rejects_mismatched_channels(tmp_path):
    images = tmp_path / "images"
    _write_jump_folder(images, wells=("A01",), sites=(1,))
    sites = cpp.scan_site_folder(images, channel_names=list(_CHANNEL_FILES))
    tifffile.imwrite(sites.table.at[0, "DNA"], np.zeros((1, 6, 8), np.uint16))  # a (1, Y, X) plane is fine
    assert cpp.load_site_image(sites, 0).shape == (5, 1, 6, 8)
    tifffile.imwrite(sites.table.at[0, "ER"], np.zeros((6, 9), np.uint16))
    with pytest.raises(ValueError, match="differ in shape"):
        cpp.load_site_image(sites, 0)
    tifffile.imwrite(sites.table.at[0, "ER"], np.zeros((2, 6, 8), np.uint16))
    with pytest.raises(ValueError, match="is not a 2-D image"):
        cpp.load_site_image(sites, 0)


def test_write_plate_scenes_hard_links_when_asked_and_rewrites_existing_files(tmp_path):
    images = tmp_path / "images"
    _write_jump_folder(images, wells=("A01",), sites=(1,))
    sites = cpp.scan_site_folder(images, channel_names=list(_CHANNEL_FILES))
    raw = tmp_path / "raw"
    cpp.write_plate_scenes(sites, raw)
    cpp.write_plate_scenes(sites, raw, link=True)  # replaces the copies with links where the volume allows
    out = raw / f"{_PLATE}_A01_site1_S0" / f"{_PLATE}_A01_site1_S0_C0_T0001.tif"
    assert out.stat().st_nlink == 2
    assert out.samefile(sites.table.at[0, "DNA"])


def test_write_plate_scenes_copies_and_warns_when_links_are_refused(tmp_path, monkeypatch, caplog):
    """A volume without hard links (exFAT, another drive) gets copies and one warning."""

    def refuse(*_args, **_kwargs):
        raise OSError("Incorrect function")

    monkeypatch.setattr(cpp.os, "link", refuse)
    images = tmp_path / "images"
    _write_jump_folder(images, wells=("A01",), sites=(1,))
    sites = cpp.scan_site_folder(images, channel_names=list(_CHANNEL_FILES))
    with caplog.at_level("WARNING", logger=cpp.logger.name):
        cpp.write_plate_scenes(sites, tmp_path / "raw", link=True)
    out = tmp_path / "raw" / f"{_PLATE}_A01_site1_S0" / f"{_PLATE}_A01_site1_S0_C0_T0001.tif"
    assert out.stat().st_nlink == 1
    assert "Copied 5 of 5 plate images" in caplog.text
