"""Tests for bfs2/tools/fms_barcode_filelist.py — FMS barcode → filelist tool.

Covers the pure parsing / rendering / CSV helpers against the real issue-body and
FMS-filename variants seen on AllenCell/lumenoid-program #69–#76. The FMS query is
exercised with a fake client so no network or aicsfiles install is required.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

# Add scripts/ to path so we can import the standalone tool (same pattern as
# tests/test_sync_deps.py).
from bfs2.tools import fms_barcode_filelist as fbf

pytestmark = pytest.mark.unit


# --- extract_barcode --------------------------------------------------------


@pytest.mark.parametrize(
    "title,expected",
    [
        ("3500008771", "3500008771"),  # #69 — 10 digits
        ("350008806", "350008806"),  # (pre-fix #70) 9 digits, must not be rejected
        ("3500008806", "3500008806"),  # fixed #70
        ("  3500008808  ", "3500008808"),
        ("barcode 3500008811 (label free)", "3500008811"),
    ],
)
def test_extract_barcode(title, expected):
    assert fbf.extract_barcode(title) == expected


def test_extract_barcode_no_digits_raises():
    with pytest.raises(ValueError, match="No barcode"):
        fbf.extract_barcode("no digits here")


# --- parse_position_from_name -----------------------------------------------


@pytest.mark.parametrize(
    "name,expected",
    [
        ("3500008771_20260603_E9-124.nd2", "124"),  # #69 well-dash-pos
        ("178_3500008811_20260623_D4_178.nd2", "178"),  # #73 prefix==suffix, underscore
        ("139_3500008807_20260616_C7-139.nd2", "139"),  # #71 dash
        ("094_3500008847_20260630_D7_96.nd2", "96"),  # #76 prefix(94)!=trailing(96); we take trailing
        ("097_3500008806_20260618_C11_97.nd2", "97"),  # padded prefix, unpadded trailing
        ("no_number_here.nd2", None),
    ],
)
def test_parse_position_from_name(name, expected):
    assert fbf.parse_position_from_name(name) == expected


# --- normalize_vast_path / looks_like_vast_path -----------------------------


@pytest.mark.parametrize(
    "raw",
    [
        r"\\allen\programs\br.nd2",
        r"\allen\programs\br.nd2",  # malformed single backslash
        "//allen/programs/br.nd2",
        "/allen/programs/br.nd2",
    ],
)
def test_normalize_unc(raw):
    out = fbf.normalize_vast_path(raw, "unc")
    assert out.startswith("\\\\allen\\") and "/" not in out


def test_normalize_posix_single_slash():
    assert fbf.normalize_vast_path(r"\\allen\programs\br.nd2", "posix") == "/allen/programs/br.nd2"
    assert fbf.normalize_vast_path(r"\allen\x\br.nd2", "posix") == "/allen/x/br.nd2"


def test_normalize_preserve_repairs_single_backslash_only():
    assert fbf.normalize_vast_path(r"\allen\x\br.nd2", "preserve") == r"\\allen\x\br.nd2"
    assert fbf.normalize_vast_path(r"\\allen\x\br.nd2", "preserve") == r"\\allen\x\br.nd2"
    assert fbf.normalize_vast_path("/allen/x/br.nd2", "preserve") == "/allen/x/br.nd2"


def test_normalize_empty_raises():
    with pytest.raises(ValueError):
        fbf.normalize_vast_path("   ")


@pytest.mark.parametrize(
    "path,expected",
    [
        ("/allen/programs/x.nd2", True),
        ("//allen/programs/x.nd2", True),
        (r"\allen\programs\x.nd2", True),
        (r"\\allen\programs\x.nd2", True),
        ("production.files.allencell.org/4f6/x.nd2", False),
        ("https://s3.us-west-2.amazonaws.com/production.files/x.nd2", False),
        ("/allentown/x.nd2", False),
    ],
)
def test_looks_like_vast_path(path, expected):
    assert fbf.looks_like_vast_path(path) is expected


# --- black reference + parse_issue (real issue bodies) ----------------------

BODY_69 = (
    "Label free training data\n"
    "Imaged on Nikon1 20260603 and 20260604 (2 and 3 days after lumenoid induction respectively)\n"
    "AICS-193\n\nBlack reference\n"
    "FMS file ID: 292c5b60eeb741a9832d7d011acf774a\n"
    r"VAST file path: \\allen\programs\allencell\data\proj0\74a\br_20260428.nd2"
    "\n"
)
BODY_71 = (
    "Label free training data\n\nImaged on Nikon0 on 20260616\n\nAICS-193\n\nBlack reference\n"
    "FMS file ID: 2b1ae8699af247e5b018e9358e333296\n"
    r"VAST file path: \allen\programs\allencell\data\proj0\296\Br_20260616.nd2"
)
BODY_76 = (
    "Label free training data\n\nImaged on Nikon2 on 20260630\n\nAICS-193\n\nBlack reference\n"
    "FMS file ID:  d86eabef2c0e437eb60dc1c4a04618fa\n"  # double space
    "VAST file path: //allen/programs/allencell/data/proj0/8fa/br_20260630.nd2"
)


def test_extract_black_reference_variants():
    raw69, id69 = fbf.extract_black_reference(BODY_69)
    assert id69 == "292c5b60eeb741a9832d7d011acf774a"
    assert raw69.endswith("br_20260428.nd2") and raw69.startswith("\\\\allen")

    raw71, id71 = fbf.extract_black_reference(BODY_71)
    assert id71 == "2b1ae8699af247e5b018e9358e333296"
    assert raw71.startswith("\\allen")  # single backslash preserved in raw

    raw76, id76 = fbf.extract_black_reference(BODY_76)
    assert id76 == "d86eabef2c0e437eb60dc1c4a04618fa"  # double-space trimmed
    assert raw76.startswith("//allen")


def test_extract_black_reference_missing_path_raises():
    with pytest.raises(ValueError, match="VAST file path"):
        fbf.extract_black_reference("Black reference\nFMS file ID: " + "a" * 32)


def test_parse_issue():
    ds = fbf.parse_issue("3500008771", BODY_69)
    assert ds.barcode == "3500008771"
    assert ds.br_fms_id == "292c5b60eeb741a9832d7d011acf774a"
    assert ds.br_vast_path_raw.startswith("\\\\allen")


# --- beads parsing (section-scoped so it doesn't collide with the black reference) ---

_BODY_BR_AND_BEADS = (
    "Label free training data\n\n"
    "Black reference\n"
    "FMS file ID: d86eabef2c0e437eb60dc1c4a04618fa\n"
    "VAST file path: //allen/programs/allencell/data/proj0/br_20260630.nd2\n\n"
    "Beads image\n"
    "FMS file ID: aa6b1e46c62c40e895dc0dec4832c874\n"
    "VAST file path: //allen/programs/allencell/data/proj0/3500008293_beads.nd2\n"
)


def test_extract_beads_scoped_to_its_section():
    path, fid = fbf.extract_beads(_BODY_BR_AND_BEADS)
    assert fid == "aa6b1e46c62c40e895dc0dec4832c874"
    assert path.endswith("3500008293_beads.nd2")


def test_black_reference_not_contaminated_by_beads_block():
    raw, fid = fbf.extract_black_reference(_BODY_BR_AND_BEADS)
    assert fid == "d86eabef2c0e437eb60dc1c4a04618fa"  # BR id, not the beads id
    assert raw.endswith("br_20260630.nd2")


def test_extract_beads_absent_returns_none():
    assert fbf.extract_beads(BODY_69) == (None, None)  # #69 has no beads block


def test_parse_issue_includes_beads_when_present():
    ds = fbf.parse_issue("3500008848", _BODY_BR_AND_BEADS)
    assert ds.beads_fms_id == "aa6b1e46c62c40e895dc0dec4832c874"
    assert ds.br_fms_id == "d86eabef2c0e437eb60dc1c4a04618fa"


# --- path rendering per variant ---------------------------------------------


def _pos():
    return fbf.PositionFile(
        name="3500008771_20260603_E9-124.nd2",
        local_path="/allen/programs/allencell/data/proj0/4f6/3500008771_20260603_E9-124.nd2",
        fms_path="production.files.allencell.org/4f6/3500008771_20260603_E9-124.nd2",
        well_label="E9",
        position="124",
    )


def test_render_position_path_windows():
    out = fbf.render_position_path(_pos(), "windows")
    assert out == r"\\allen\programs\allencell\data\proj0\4f6\3500008771_20260603_E9-124.nd2"


def test_render_position_path_linux():
    out = fbf.render_position_path(_pos(), "linux")
    assert out == "/allen/programs/allencell/data/proj0/4f6/3500008771_20260603_E9-124.nd2"


def test_render_position_path_beaker_s3():
    out = fbf.render_position_path(_pos(), "beaker")
    assert out == "s3://production.files.allencell.org/4f6/3500008771_20260603_E9-124.nd2"


def _s3_only_pos():
    # FMS returns local_path=None for S3-only files (VAST leaf never materialized).
    return fbf.PositionFile(
        name="3500008061_20251118_Nikon1.nd2",
        local_path="",
        fms_path="production.files.allencell.org/831/3bf/3500008061_20251118_Nikon1.nd2",
        cloud_path="https://s3.us-west-2.amazonaws.com/production.files.allencell.org/831/3bf/3500008061_20251118_Nikon1.nd2",
        well_label="F8",
        position="61",
    )


def test_render_position_path_s3_only_windows_uses_https_not_bare_key():
    # regression: no VAST local_path must NOT emit the bare storage key (resolves
    # nowhere) — fall back to the streamable https URL for windows/linux too.
    out = fbf.render_position_path(_s3_only_pos(), "windows")
    assert out.startswith("https://")
    assert "production.files.allencell.org" not in out.split("://", 1)[0]  # scheme intact, not mangled


def test_render_position_path_s3_only_linux_uses_https():
    out = fbf.render_position_path(_s3_only_pos(), "linux")
    assert out == _s3_only_pos().cloud_path


def test_render_position_path_s3_only_no_cloud_falls_back_to_s3():
    pos = fbf.PositionFile(name="x.nd2", local_path="", fms_path="production.files.allencell.org/9/x.nd2")
    out = fbf.render_position_path(pos, "windows")
    assert out == "s3://production.files.allencell.org/9/x.nd2"


def test_position_has_local_path():
    assert fbf.position_has_local_path(_pos()) is True
    assert fbf.position_has_local_path(_s3_only_pos()) is False


def test_render_br_path_per_variant():
    ds = fbf.parse_issue("3500008771", BODY_69)
    assert fbf.render_br_path(ds, "windows", None).startswith("\\\\allen\\")
    assert fbf.render_br_path(ds, "linux", None) == "/allen/programs/allencell/data/proj0/74a/br_20260428.nd2"
    # beaker uses the resolved S3 path, not the VAST one
    assert fbf.render_br_path(ds, "beaker", "s3://bucket/br.nd2") == "s3://bucket/br.nd2"
    assert fbf.render_br_path(ds, "beaker", None) == ""  # unresolved -> blank


def test_render_bead_path_per_variant():
    ds = fbf.parse_issue("3500008848", _BODY_BR_AND_BEADS)
    assert fbf.render_bead_path(ds, "windows", None).startswith("\\\\allen\\")
    assert fbf.render_bead_path(ds, "linux", None).endswith("/proj0/3500008293_beads.nd2")
    # beaker uses the resolved S3 path, not the VAST one
    assert fbf.render_bead_path(ds, "beaker", "s3://bucket/beads.nd2") == "s3://bucket/beads.nd2"
    assert fbf.render_bead_path(ds, "beaker", None) == ""  # unresolved -> blank


def test_render_bead_path_absent_beads_is_blank():
    ds = fbf.parse_issue("3500008771", BODY_69)  # #69 has no beads block
    assert fbf.render_bead_path(ds, "windows", None) == ""
    assert fbf.render_bead_path(ds, "linux", None) == ""
    assert fbf.render_bead_path(ds, "beaker", "s3://bucket/beads.nd2") == "s3://bucket/beads.nd2"


# --- filelist DataFrame / CSV -----------------------------------------------


def test_build_filelist_dataframe_bead_path_present_and_absent():
    positions = [_pos()]
    # WITH beads -> the rendered bead path lands in every row
    df = fbf.build_filelist_dataframe(positions, variant="linux", br_path="/allen/br.nd2", bead_path="/allen/beads.nd2")
    assert set(df["bead_path"]) == {"/allen/beads.nd2"}
    # WITHOUT beads -> column present but blank (never a crash)
    df_blank = fbf.build_filelist_dataframe(positions, variant="linux", br_path="/allen/br.nd2")
    assert set(df_blank["bead_path"]) == {""}


def test_build_filelist_dataframe_fills_plate_columns_from_barcode_and_well_label():
    df = fbf.build_filelist_dataframe([_pos()], variant="linux", br_path="/allen/br.nd2", barcode="3500008771")
    row = df.iloc[0]
    assert (row["Metadata_Plate"], row["Metadata_Well"], row["Metadata_Site"]) == ("3500008771", "E09", "124")


def test_build_filelist_dataframe_full_schema():
    positions = [
        _pos(),
        fbf.PositionFile(name="x_E9-125.nd2", local_path="/allen/x_E9-125.nd2", fms_path="b/x.nd2", position="125"),
    ]
    df = fbf.build_filelist_dataframe(positions, variant="linux", br_path="/allen/br.nd2")
    # exact schema + order
    assert list(df.columns) == fbf.CSV_COLUMN_ORDER
    # populated fields
    assert list(df["scene_index"]) == [0, 0]  # single-scene physical index
    assert list(df["scenes"]) == ["124", "125"]  # position labels
    assert set(df["selected"]) == {True} and set(df["valid"]) == {True}
    assert set(df["br_path"]) == {"/allen/br.nd2"}
    assert set(df["channels"]) == {"all"}
    # crop columns blank (bfs batch auto-computes at runtime)
    for c in ("crop_z_min", "crop_z_max", "crop_x_min", "crop_x_max"):
        assert set(df[c]) == {""}


def test_build_filelist_dataframe_tp_and_selection():
    positions = [
        _pos(),
        fbf.PositionFile(name="b_E9-125.nd2", local_path="/allen/b.nd2", fms_path="b/b.nd2", position="125"),
        fbf.PositionFile(name="c_E9-126.nd2", local_path="/allen/c.nd2", fms_path="c/c.nd2", position="126"),
    ]
    df = fbf.build_filelist_dataframe(positions, variant="linux", br_path="/allen/br.nd2", n_selected=2)
    assert set(df["tp_start"]) == {1} and set(df["tp_end"]) == {1}  # single-timepoint default
    assert list(df["selected"]) == [True, True, False]  # only first 2 selected


def test_build_filelist_dataframe_sorts_by_scene():
    # positions arrive out of scene order (FMS order); rows must come out ascending
    positions = [
        fbf.PositionFile(name="c_126.nd2", local_path="/allen/c.nd2", fms_path="c/c.nd2", position="126"),
        fbf.PositionFile(name="a_9.nd2", local_path="/allen/a.nd2", fms_path="a/a.nd2", position="9"),
        fbf.PositionFile(name="b_124.nd2", local_path="/allen/b.nd2", fms_path="b/b.nd2", position="124"),
    ]
    df = fbf.build_filelist_dataframe(positions, variant="linux", br_path="/allen/br.nd2", n_selected=2)
    # numeric ascending (9 before 124, not string-sorted where "124" < "9")
    assert list(df["scenes"]) == ["9", "124", "126"]
    assert list(df["selected"]) == [True, True, False]  # first 2 = lowest scenes


def test_scene_sort_key_numeric_then_label_then_missing():
    P = fbf.PositionFile
    order = [
        P(name="", local_path="", fms_path="", position=None),
        P(name="", local_path="", fms_path="", position="B4"),
        P(name="", local_path="", fms_path="", position="10"),
        P(name="", local_path="", fms_path="", position="2"),
    ]
    ranked = sorted(order, key=fbf.scene_sort_key)
    assert [p.position for p in ranked] == ["2", "10", "B4", None]


def test_write_filelist_csv_roundtrip(tmp_path):
    out = fbf.write_filelist_csv(
        [_pos()], variant="windows", br_path=r"\\allen\br.nd2", out_path=tmp_path / "w" / "bc.csv"
    )
    df = pd.read_csv(out)
    assert df.loc[0, "path"].startswith("\\\\allen\\")
    assert list(df.columns) == fbf.CSV_COLUMN_ORDER


def test_build_filelist_empty_raises():
    with pytest.raises(ValueError, match="empty filelist"):
        fbf.build_filelist_dataframe([], variant="linux", br_path="x")


def test_csv_column_order_matches_bfs2_if_available():
    """Guard against schema drift from bfs2/io/filelist_generator.py."""
    fg = pytest.importorskip("bfs2.io.filelist_generator")
    assert fbf.CSV_COLUMN_ORDER == fg.CSV_COLUMN_ORDER


# --- FMS query / resolution (fake client) -----------------------------------


class _FakeFMSFile:
    def __init__(self, name, local_path, fms_path, annotations=None):
        self.name = name
        self.local_path = local_path
        self.path = fms_path
        self._annotations = annotations or {}

    def get_annotation(self, key):
        return set(self._annotations.get(key, []))


class _FakeFMS:
    def __init__(self, files):
        self._files = files

    def find(self, annotations, limit=None):  # noqa: ARG002
        # crude: barcode query returns all; file_id query returns match by path tag
        fid = annotations.get("file_id")
        if fid is not None:
            return [f for f in self._files if getattr(f, "_fid", None) == fid][:1]
        return list(self._files)


def test_query_positions_filters_and_parses():
    files = [
        _FakeFMSFile("3500008771_20260603_E9-124.nd2", "/allen/a/f1.nd2", "b/f1.nd2", {"Well Label": ["E9"]}),
        _FakeFMSFile("deriv.csv", "/allen/a/deriv.csv", "b/deriv.csv"),  # filtered out
        _FakeFMSFile("178_3500008811_20260623_D4_178.nd2", "/allen/a/f2.nd2", "b/f2.nd2", {"Well Label": ["D4"]}),
    ]
    positions = fbf.query_positions("3500008771", _FakeFMS(files), file_types=["nd2"])
    assert [p.name for p in positions] == [files[0].name, files[2].name]
    assert positions[0].well_label == "E9" and positions[0].position == "124"
    assert positions[1].position == "178"


def test_query_positions_no_results_raises():
    with pytest.raises(ValueError, match="no files"):
        fbf.query_positions("0000000000", _FakeFMS([]), file_types=["nd2"])


def test_resolve_black_reference_s3():
    br = _FakeFMSFile("br.nd2", "/allen/br.nd2", "production.files.allencell.org/74a/br.nd2")
    br._fid = "292c5b60eeb741a9832d7d011acf774a"
    fms = _FakeFMS([br])
    assert fbf.resolve_black_reference_s3(br._fid, fms) == "s3://production.files.allencell.org/74a/br.nd2"
    assert fbf.resolve_black_reference_s3("", fms) is None
    assert fbf.resolve_black_reference_s3("deadbeef", fms) is None  # not found


def test_get_fms_missing_aicsfiles_raises_actionable(monkeypatch):
    monkeypatch.setitem(sys.modules, "aicsfiles", None)
    with pytest.raises(RuntimeError, match="aicsfiles"):
        fbf.get_fms()


# --- channel selection ------------------------------------------------------


def test_select_channel_indices_excludes_by_name():
    names = ["488", "640", "EM B525/50", "TL"]
    # exclude the empty emission channel -> keep original indices 0,1,3
    assert fbf.select_channel_indices(names, ["EM B525/50"]) == "0,1,3"
    # case-insensitive + whitespace tolerant
    assert fbf.select_channel_indices(names, ["  em b525/50 "]) == "0,1,3"


def test_select_channel_indices_all_when_nothing_excluded():
    names = ["488", "640", "TL"]
    assert fbf.select_channel_indices(names, []) == "all"
    assert fbf.select_channel_indices(names, ["not-a-channel"]) == "all"  # name absent -> keep all


def test_select_channel_indices_all_when_full_set_kept():
    # excluding a name that isn't present keeps everything -> "all", not "0,1,2"
    assert fbf.select_channel_indices(["a", "b", "c"], ["z"]) == "all"


def test_select_channel_indices_raises_if_everything_excluded():
    with pytest.raises(ValueError, match="drop every channel"):
        fbf.select_channel_indices(["EM B525/50"], ["EM B525/50"])


def test_build_filelist_dataframe_channels_column():
    df = fbf.build_filelist_dataframe([_pos()], variant="linux", br_path="/allen/br.nd2", channels="0,1,3")
    assert set(df["channels"]) == {"0,1,3"}


def test_list_channels_reads_via_injected_extract_metadata(monkeypatch):
    import types

    class _Meta:
        n_channels = 4
        channel_names = ["488", "640", "EM B525/50", "TL"]

    fake = types.ModuleType("bfs2.io.metadata_extractor")
    fake.extract_metadata = lambda path: _Meta()  # noqa: ARG005
    monkeypatch.setitem(sys.modules, "bfs2.io.metadata_extractor", fake)

    pos = fbf.PositionFile(name="p.nd2", local_path="/allen/p.nd2", fms_path="b/p.nd2", cloud_path="https://s3/x")
    assert fbf.list_channels(pos) == ["488", "640", "EM B525/50", "TL"]


def test_list_channels_missing_bfs2_raises(monkeypatch):
    monkeypatch.setitem(sys.modules, "bfs2.io.metadata_extractor", None)
    pos = fbf.PositionFile(name="p.nd2", local_path="/allen/p.nd2", fms_path="b/p.nd2")
    with pytest.raises(RuntimeError, match="bfs2/bioio"):
        fbf.list_channels(pos)


# --- per-barcode params remap ----------------------------------------------

BASE_LAYOUT = ["488", "640", "Dummy", "TL"]  # base config layout: cyto,nuclei,empty,bf


def test_classify_channel_roles():
    assert fbf.classify_channel("640") == "nuclei"
    assert fbf.classify_channel("488") == "cyto"
    assert fbf.classify_channel("TL") == "brightfield"
    assert fbf.classify_channel("Cam1 left") == "brightfield"  # #76 brightfield is a camera name
    assert fbf.classify_channel("EM B525/50") == "empty"
    assert fbf.classify_channel("Dummy") == "empty"
    assert fbf.classify_channel("Cam2 back") == "empty"  # #76 empty camera channel
    assert fbf.classify_channel("something else") == "other:something else"


def test_build_channel_index_remap_69_permuted():
    # #69 layout [Dummy, TL, 488, 640] -> 640@3, 488@2, TL@1, empty(Dummy)@0
    remap = fbf.build_channel_index_remap(BASE_LAYOUT, ["Dummy", "TL", "488", "640"])
    assert remap == {0: 2, 1: 3, 2: 0, 3: 1}  # cyto0->2, nuclei1->3, empty2->0, bf3->1


def test_build_channel_index_remap_identity_for_matching_layout():
    remap = fbf.build_channel_index_remap(BASE_LAYOUT, ["488", "640", "EM B525/50", "TL"])
    assert remap == {0: 0, 1: 1, 2: 2, 3: 3}  # empty 'Dummy'->'EM B525/50' still index 2


def test_build_channel_index_remap_76_camera_names():
    # #76 [640, 488, Cam1 left(bf), Cam2 back(empty)] now maps: nuclei0, cyto1, bf2, empty3
    remap = fbf.build_channel_index_remap(BASE_LAYOUT, ["640", "488", "Cam1 left", "Cam2 back"])
    # base: 488(cyto)@0->1, 640(nuclei)@1->0, Dummy(empty)@2->3, TL(bf)@3->2
    assert remap == {0: 1, 1: 0, 2: 3, 3: 2}


def test_build_channel_index_remap_missing_role_raises():
    # a layout with no empty channel -> base empty channel cannot map
    with pytest.raises(ValueError, match="no counterpart"):
        fbf.build_channel_index_remap(BASE_LAYOUT, ["488", "640", "TL"])


def test_default_empty_channel_names_covers_known_empties():
    d = fbf.default_empty_channel_names().lower()
    assert "dummy" in d and "em b525/50" in d and "cam2 back" in d


def test_remap_params_rows_69():
    rows = [
        ["Parameter", "Value", "Stage", "Description"],  # header untouched
        ["nuclei_channel_index", "1", "io", "Nuclei"],
        ["cyto_channel_index", "0", "io", "Cyto"],
        ["bf_channel_index", "3", "io", "BF"],
        ["channels_to_process", "0,1,3", "io", "process"],
        ["blackref_channels", "0,1", "preprocessing", "correct"],
        ["crop_roi_channel", "0", "load_data", "roi"],
        ["nuclei_channel_index_secondary", "-1", "io", "disabled (negative passthrough)"],
        ["seg_input_channel_axis", "1", "segment", "axis not a channel"],
        ["ch0_name", "488", "io", "n"],
        ["ch1_name", "640", "io", "n"],
        ["ch2_name", "Dummy", "io", "n"],
        ["ch3_name", "TL", "io", "n"],
        ["channel_count", "4", "io", "n"],
    ]
    out = {r[0]: r[1] for r in fbf.remap_params_rows(rows, ["Dummy", "TL", "488", "640"])}
    assert out["nuclei_channel_index"] == "3"  # 640 now at 3
    assert out["cyto_channel_index"] == "2"  # 488 now at 2
    assert out["bf_channel_index"] == "1"  # TL now at 1
    assert out["channels_to_process"] == "1,2,3"  # cyto2,nuclei3,bf1 -> sorted (drops Dummy@0)
    assert out["blackref_channels"] == "2,3"  # 488->2, 640->3
    assert out["crop_roi_channel"] == "2"  # 488 (cyto) now at 2
    # secondary nuclei index is a real channel-index param: -1 (disabled) passes
    # through the negative branch of _remap_index_value now that the key is recognized.
    assert out["nuclei_channel_index_secondary"] == "-1"  # negative passthrough
    assert out["seg_input_channel_axis"] == "1"  # axis untouched
    assert out["ch0_name"] == "Dummy" and out["ch3_name"] == "640"  # names refreshed
    assert out["channel_count"] == "4"


def _blank_template_rows() -> list[list[str]]:
    # The stock installer template: most params set, but channel names/indices blank.
    return [
        ["Parameter", "Value", "Stage", "Description"],
        ["nuclei_channel_index", "", "io", "set in Load Data"],
        ["cyto_channel_index", "", "io", "set in Load Data"],
        ["bf_channel_index", "", "io", "set in Load Data"],
        ["channels_to_process", "all", "io", "process"],
        ["blackref_channels", "all", "preprocessing", "correct"],
        ["zatt_channels", "all", "preprocessing", "correct"],
        ["denoise_channels", "0", "denoise", "denoise"],
        ["crop_roi_channel", "0", "load_data", "roi"],
        ["seg_threshold", "0.4", "segment", "non-channel param, preserved"],
        ["ch0_name", "", "io", "n"],
        ["ch1_name", "", "io", "n"],
        ["ch2_name", "", "io", "n"],
        ["ch3_name", "", "io", "n"],
        ["channel_count", "0", "io", "n"],
    ]


def test_remap_params_rows_assigns_from_target_when_base_layout_blank():
    # Blank ch*_name -> nothing to remap FROM; channel params come from the plate.
    out = {r[0]: r[1] for r in fbf.remap_params_rows(_blank_template_rows(), ["640", "488", "Cam1 left", "Cam2 back"])}
    assert out["nuclei_channel_index"] == "0"  # 640 at 0
    assert out["cyto_channel_index"] == "1"  # 488 at 1
    assert out["bf_channel_index"] == "2"  # Cam1 left at 2
    assert out["channels_to_process"] == "0,1,2"  # drops Cam2 back (empty) at 3
    assert out["crop_roi_channel"] == "0"  # nuclei
    assert out["ch0_name"] == "640" and out["ch3_name"] == "Cam2 back"
    assert out["channel_count"] == "4"
    assert out["seg_threshold"] == "0.4"  # non-channel row untouched


def test_assign_channel_params_from_target_69_layout():
    out = {
        r[0]: r[1] for r in fbf.assign_channel_params_from_target(_blank_template_rows(), ["Dummy", "TL", "488", "640"])
    }
    assert out["nuclei_channel_index"] == "3"  # 640 at 3
    assert out["cyto_channel_index"] == "2"  # 488 at 2
    assert out["bf_channel_index"] == "1"  # TL at 1
    assert out["channels_to_process"] == "1,2,3"  # drops Dummy (empty) at 0
    assert out["crop_roi_channel"] == "3"  # nuclei
    # black ref / z-att / denoise correct the FL channels only (not brightfield/empty).
    assert out["blackref_channels"] == "2,3"
    assert out["zatt_channels"] == "2,3"
    assert out["denoise_channels"] == "2,3"


def test_channel_name_map_refreshed_to_target_in_assign_path():
    rows = _blank_template_rows() + [
        ["channel_name_map", '{"C0": "640", "C1": "488", "C2": "Cam1 left", "C3": "Cam2 back"}', "io", "map"]
    ]
    out = {r[0]: r[1] for r in fbf.remap_params_rows(rows, ["Dummy", "TL", "488", "640"])}
    assert out["channel_name_map"] == '{"C0": "Dummy", "C1": "TL", "C2": "488", "C3": "640"}'


def test_channel_name_map_refreshed_in_remap_path():
    # A base tuned on the #76 layout (FL=0,1) remapped to #69 (FL=2,3): the stale
    # channel_name_map + the black-ref/z-att/denoise channel lists must all follow.
    rows = [
        ["Parameter", "Value", "Stage", "Description"],
        ["blackref_channels", "0,1", "preprocessing", "correct"],
        ["zatt_channels", "0,1", "preprocessing", "correct"],
        ["denoise_channels", "0,1", "denoise", "denoise"],
        ["channel_name_map", '{"C0": "640", "C1": "488", "C2": "Cam1 left", "C3": "Cam2 back"}', "io", "map"],
        ["ch0_name", "640", "io", "n"],
        ["ch1_name", "488", "io", "n"],
        ["ch2_name", "Cam1 left", "io", "n"],
        ["ch3_name", "Cam2 back", "io", "n"],
    ]
    out = {r[0]: r[1] for r in fbf.remap_params_rows(rows, ["Dummy", "TL", "488", "640"])}
    assert out["blackref_channels"] == "2,3"  # 640->3, 488->2
    assert out["zatt_channels"] == "2,3"
    assert out["denoise_channels"] == "2,3"
    assert out["channel_name_map"] == '{"C0": "Dummy", "C1": "TL", "C2": "488", "C3": "640"}'


def test_write_channel_map_csv_index_name_role(tmp_path):
    out = fbf.write_channel_map_csv(["Dummy", "TL", "488", "640"], tmp_path / "bc.channel_map.csv")
    rows = list(__import__("csv").reader(out.open()))
    assert rows[0] == ["index", "name", "role"]
    assert rows[1] == ["0", "Dummy", "empty"]
    assert rows[2] == ["1", "TL", "brightfield"]
    assert rows[3] == ["2", "488", "cyto"]
    assert rows[4] == ["3", "640", "nuclei"]


def test_correction_channels_forced_to_fl_even_on_same_layout_base():
    # Base tuned on the #69 layout but with black-ref/z-att/denoise mis-set to 0,1
    # (Dummy+TL). Remapping to the SAME layout is identity, so the wrong 0,1 would
    # survive -- unless we force the FL channels. This is the real-run bug.
    rows = [
        ["Parameter", "Value", "Stage", "Description"],
        ["blackref_channels", "0,1", "preprocessing", "correct"],
        ["zatt_channels", "0,1", "preprocessing", "correct"],
        ["denoise_channels", "0,1", "denoise", "denoise"],
        ["ch0_name", "Dummy", "io", "n"],
        ["ch1_name", "TL", "io", "n"],
        ["ch2_name", "488", "io", "n"],
        ["ch3_name", "640", "io", "n"],
    ]
    out = {r[0]: r[1] for r in fbf.remap_params_rows(rows, ["Dummy", "TL", "488", "640"])}
    assert out["blackref_channels"] == "2,3"  # forced to FL (488,640), not the base's 0,1
    assert out["zatt_channels"] == "2,3"
    assert out["denoise_channels"] == "2,3"


def test_channels_to_process_by_role_scopes():
    layout = ["Dummy", "TL", "488", "640"]  # empty0, bf1, cyto2, nuclei3
    assert fbf.channels_to_process_by_role(layout, "fl+bf") == "1,2,3"  # bf + cyto + nuclei
    assert fbf.channels_to_process_by_role(layout, "fl") == "2,3"  # cyto + nuclei only (BF dropped)


def test_assign_fl_scope_drops_brightfield_but_keeps_bf_index():
    out = {
        r[0]: r[1]
        for r in fbf.assign_channel_params_from_target(
            _blank_template_rows(), ["Dummy", "TL", "488", "640"], channels_scope="fl"
        )
    }
    assert out["channels_to_process"] == "2,3"  # FL only downstream
    assert out["bf_channel_index"] == "1"  # BF still recorded (Raw_Crop + label-free input)


def test_remap_params_rows_fl_scope_restricts_channels_to_process():
    # Even with a real tuned base layout, --channels-scope fl narrows channels_to_process.
    rows = [
        ["Parameter", "Value", "Stage", "Description"],
        ["channels_to_process", "0,1,3", "io", "process"],
        ["ch0_name", "488", "io", "n"],
        ["ch1_name", "640", "io", "n"],
        ["ch2_name", "Dummy", "io", "n"],
        ["ch3_name", "TL", "io", "n"],
    ]
    out = {r[0]: r[1] for r in fbf.remap_params_rows(rows, ["Dummy", "TL", "488", "640"], channels_scope="fl")}
    assert out["channels_to_process"] == "2,3"  # nuclei(640@3) + cyto(488@2), TL dropped


def test_remap_secondary_nuclei_index_is_remapped():
    # a POSITIVE nuclei_channel_index_secondary must be remapped by the layout, not
    # passed through — else a dual-nuclei plate uses the wrong second nuclei channel.
    rows = [
        ["Parameter", "Value", "Stage", "Description"],
        ["nuclei_channel_index_secondary", "1", "io", "second nuclei = 640 in base layout"],
        ["ch0_name", "488", "io", "n"],
        ["ch1_name", "640", "io", "n"],
        ["ch2_name", "Dummy", "io", "n"],
        ["ch3_name", "TL", "io", "n"],
    ]
    out = {r[0]: r[1] for r in fbf.remap_params_rows(rows, ["Dummy", "TL", "488", "640"])}
    assert out["nuclei_channel_index_secondary"] == "3"  # 640 (base idx 1) now at idx 3


def test_channel_key_matchers_cover_indices_lists_and_preview():
    # single-index keys: *_channel_index(_secondary), crop_roi_channel, preview_channel
    for key in (
        "nuclei_channel_index",
        "nuclei_channel_index_secondary",
        "crop_roi_channel",
        "preview_channel",
    ):
        assert fbf._is_single_channel_index_key(key), key
    assert not fbf._is_single_channel_index_key("seg_input_channel_axis")  # axis, not a channel
    # list keys: *_channels, *_channel_indices, channels_to_process
    for key in (
        "crop_z_detect_channels",
        "feat_selected_channel_indices",
        "post_selected_channel_indices",
        "channels_to_process",
    ):
        assert fbf._is_channel_list_key(key), key


def test_remap_params_rows_index_lists_and_preview_channel():
    # feat_/post_ *_channel_indices lists and preview_channel are real channel
    # indices consumed by the GUI features/postprocess/visualize pages and must
    # be remapped to the plate's layout, not left at the base-config indices.
    rows = [
        ["Parameter", "Value", "Stage", "Description"],
        ["preview_channel", "0", "visualization", "Preview channel"],
        ["feat_selected_channel_indices", "0,1", "features", "Selected channel indices"],
        ["post_selected_channel_indices", "0,1,3", "postprocess", "Selected channel indices"],
        ["ch0_name", "Dummy", "io", "n"],
        ["ch1_name", "TL", "io", "n"],
        ["ch2_name", "488", "io", "n"],
        ["ch3_name", "640", "io", "n"],
    ]
    # target 488,640,EM B525/50,TL: Dummy(empty)->2, TL(bf)->3, 488(cyto)->0, 640(nuclei)->1
    out = {r[0]: r[1] for r in fbf.remap_params_rows(rows, ["488", "640", "EM B525/50", "TL"])}
    assert out["preview_channel"] == "2"  # base 0 (Dummy/empty) -> 2 (EM/empty)
    assert out["feat_selected_channel_indices"] == "2,3"  # 0->2, 1->3
    assert out["post_selected_channel_indices"] == "1,2,3"  # 0->2, 1->3, 3->1 (sorted)


def test_write_barcode_params_csv_roundtrip(tmp_path):
    base = tmp_path / "base.csv"
    base.write_text(
        "nuclei_channel_index,1,io,Nuclei\n"
        'channels_to_process,"0,1,3",io,process\n'
        "track_method,hybrid,track,Method: overlap, hungarian, hybrid\n"  # unquoted commas in desc
        "ch0_name,488,io,n\nch1_name,640,io,n\nch2_name,Dummy,io,n\nch3_name,TL,io,n\n"
    )
    out = fbf.write_barcode_params_csv(base, ["Dummy", "TL", "488", "640"], tmp_path / "bc.csv")
    text = out.read_text()
    assert "nuclei_channel_index,3," in text
    assert '"1,2,3"' in text or "1,2,3" in text
    # the unquoted-comma description survives (re-quoted by the writer)
    assert "hungarian" in text
