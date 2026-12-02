"""The lattice tracking profile: what it sets, when it applies itself, and how it turns off."""

from __future__ import annotations

import dataclasses
from pathlib import Path, PureWindowsPath

import pytest

from bfs2.adapters.params_adapter import params_to_tracking_request
from bfs2.config._default_params import DEFAULT_PARAMS
from bfs2.tracking.auto_tuner import TRACKING_PROFILES

REGISTRY = {row["Parameter"]: row["Value"] for row in DEFAULT_PARAMS}
VOXEL = "0.14499219272808386"
LATTICE_META = {"Microscope": "Lattice Lightsheet"}

#: The TrackingRequest the Figure 5 lattice run tracked with (fig5_main/lattice_main_cpu:
#: 105/106 confirmed divisions, 17/17 tracking cases), as params_to_tracking_request built
#: it from that run's params_used.json on main f67d99673. Five of these values (size_weight,
#: dist_weight_in_cost, max_jump_factor, max_z_step, min_overlap_fraction) and the output
#: format came from adapter FALLBACKS, not from the run's parameters. Paths, ids and
#: export_geff (an extra output file, no effect on any track) are left out.
FIG5_REQUEST = {
    "allow_division": True,
    "anisotropy_enabled": True,
    "anisotropy_ratio": 1.0,
    "appearance_weight": 0.03,
    "auto_anisotropy": True,
    "bead_fiducial_max_drift_um": 3.0,
    "bead_fiducial_min_nucleus_dist_um": 10.0,
    "bead_filter": True,
    "bead_keep_fiducials": 5,
    "bead_max_motion_um": 2.5,
    "bead_max_um3": 600.0,
    "bead_min_intensity": 48000.0,
    "bead_min_run": 3,
    "bead_min_track_frames": 10,
    "chunk_frames": 100,
    "compact_ids": False,
    "continuation_max_dist_um": 15.0,
    "continuation_max_gap": 2,
    "continuation_ratio_hi": 1.4,
    "continuation_ratio_lo": 0.7,
    "cost_function": "iou",
    "daughter_max_distance_factor": 2.0,
    "daughter_volume_ratio_max": 3.0,
    "detect_mitosis": False,
    "dist_weight_in_cost": 0.03,
    "division_distance_factor": 1.5,
    "division_recovery": True,
    "division_recovery_conservation_hi": 1.25,
    "division_recovery_conservation_lo": 0.6,
    "division_recovery_max_dist_um": 11.0,
    "division_recovery_ratio_max": 1.5,
    "division_size_ratio": 0.3,
    "fragment_correction": False,
    "fragment_max_frames": 5,
    "fragment_max_um3": 600.0,
    "fragment_rejoin": True,
    "fragment_union_max_um3": 1600.0,
    "gap_closing": True,
    "gap_frames": 2,
    "global_window": 6,
    "iou_threshold": 0.1,
    "link_model": "default",
    "max_daughters": 2,
    "max_displacement": 344.84615384615387,
    "max_displacement_filter": 0.0,
    "max_gap_distance": 344.84615384615387,
    "max_gap_fraction": 0.2,
    "max_gap_length": 6,
    "max_jump_factor": 1.8,
    "max_merge_parents": 2,
    "max_objects_per_frame": 10000,
    "max_track_length": 0,
    "max_z_step": 10.0,
    "merge_continuations": True,
    "merge_split": True,
    "merge_split_min_history": 5,
    "merge_split_min_own_median": 1.4,
    "min_displacement": 0.0,
    "min_division_interval": 5,
    "min_overlap_fraction": 0.05,
    "min_track_length": 3,
    "min_track_length_for_mitosis": 3,
    "min_volume_um3": 0.0,
    "mitotic_resplit": False,
    "mitotic_resplit_image_folder": "",
    "mitosis_cost_threshold": 0.7,
    "mitosis_max_area_ratio": 0.7,
    "mitosis_min_area_ratio": 0.3,
    "mitosis_phenotype_validation": False,
    "mitosis_volume_percentile": 25.0,
    "motion_weight": 0.0,
    "must_end_after": 0,
    "must_start_before": 0,
    "normalize_costs": True,
    "ooc": False,
    "ooc_ram_gb": 8.0,
    "outlier_k_sigma": 3.0,
    "output_format": "parquet",
    "overlap_weight": 0.0,
    "phenotype_split": False,
    "physical_units": True,
    "prefetch": 2,
    "remove_division_artifacts": False,
    "remove_edge": False,
    "remove_incomplete": False,
    "save_lineage": True,
    "save_tracked_masks": True,
    "search_radius": 65.52076923076923,
    "search_radius_um": 9.5,
    "shape_weight": 0.0,
    "size_weight": 0.5,
    "split_on_outlier_step": True,
    "use_intensity_drop": False,
    "voxel_xy_um": 0.14499219272808386,
    "voxel_z_um": 0.14499219272808386,
    "z_scale": 1.0,
}


def _lattice_dataset_rows(images: Path) -> dict[str, str]:
    """The rows that describe THIS acquisition rather than the tracker: no profile values."""
    return {
        "voxel_xy_um": VOXEL,
        "voxel_z_um": VOXEL,
        "track_intensity_image_folder": str(images),
        "track_bead_filter": "True",
        "track_bead_min_intensity": "48000",
    }


@pytest.mark.unit
def test_the_lattice_profile_rebuilds_the_figure_5_request(tmp_path):
    """Registry + the lattice profile + the dataset's rows == the Figure 5 lattice request.

    Reproducing that run no longer depends on fallbacks: every value it took from them is
    now a profile value, so the request is identical field for field.
    """
    images = tmp_path / "images"
    images.mkdir()
    params = {**REGISTRY, **_lattice_dataset_rows(images)}
    params.update({k: str(v) for k, v in TRACKING_PROFILES["lattice"]["settings"].items()})

    request = params_to_tracking_request(params, tmp_path / "masks", tmp_path / "out")

    got = {f.name: getattr(request, f.name) for f in dataclasses.fields(request) if f.name in FIG5_REQUEST}
    assert got == FIG5_REQUEST

    # The run named its bead folder; the profile run leaves it blank and the filter finds
    # the same volumes through the intensity folder.
    from bfs2.tracking.file_utils import resolve_bead_image_folder

    assert request.bead_image_folder == ""
    assert resolve_bead_image_folder("", request.intensity_image_folder, request.masks_dir)[0] == images


@pytest.mark.unit
def test_every_lattice_profile_value_is_a_registered_change_from_the_registry():
    """The profile holds exactly the differences: a registered key, and never the registry's
    own value. Beads are not among them: whether a sample has fiducial beads is a property
    of the data, not of the microscope."""
    from bfs2.tracking.profiles import same_setting

    for key, value in TRACKING_PROFILES["lattice"]["settings"].items():
        assert key in REGISTRY, f"{key} is not a registered parameter"
        assert not same_setting(REGISTRY[key], value), f"{key}={value!r} is already the registry default"
        assert not key.startswith("track_bead_"), key


# ---------------------------------------------------------------------------
# Detection
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize(
    "metadata",
    [
        {"Microscope": "Lattice Lightsheet"},  # OME summary of an embedded stitched TIFF
        {"instrument": "Lattice Lightsheet 7"},  # CZIAcquisitionMetadata.to_dict()
        {"Channel0.ZenAcquisitionMode": "LatticeLightsheet"},
        {"channels": [{"label": "EGFP", "acquisition_mode": "LatticeLightsheet"}]},
    ],
)
def test_lattice_lightsheet_metadata_selects_the_lattice_profile(metadata):
    from bfs2.tracking.profiles import tracking_profile_for

    assert tracking_profile_for(metadata, {}) == "lattice"


@pytest.mark.unit
@pytest.mark.parametrize(
    "metadata",
    [
        None,
        {},
        {"Microscope": "Celldiscoverer 7"},
        {"instrument": "LSM 980"},
        {"Channel0.ZenAcquisitionMode": "SpinningDisk"},
        # A lattice-sounding file NAME is not instrument metadata.
        {"SourceCZI": "lattice_lightsheet_run.czi"},
    ],
)
def test_other_metadata_selects_no_profile(metadata):
    from bfs2.tracking.profiles import tracking_profile_for

    assert tracking_profile_for(metadata, {}) is None


@pytest.mark.unit
def test_isotropic_voxels_alone_do_not_make_a_lattice_dataset():
    """A deskewed or resampled volume of any microscope is isotropic; geometry is not evidence."""
    from bfs2.tracking.profiles import tracking_profile_for

    assert tracking_profile_for({}, {"voxel_xy_um": VOXEL, "voxel_z_um": VOXEL}) is None


@pytest.mark.unit
def test_dataset_modality_lattice_lightsheet_selects_the_profile_without_metadata():
    from bfs2.tracking.profiles import tracking_profile_for

    assert tracking_profile_for({}, {"dataset_modality": "lattice_lightsheet"}) == "lattice"


@pytest.mark.unit
def test_an_epifluorescence_z_correction_does_not_hide_a_lattice_instrument():
    """dataset_modality picks the z-attenuation path; the AICS61 lattice recipes set it to
    epifluorescence on purpose, and their data is still lattice data."""
    from bfs2.tracking.profiles import tracking_profile_for

    assert tracking_profile_for(LATTICE_META, {"dataset_modality": "epifluorescence"}) == "lattice"


@pytest.mark.unit
def test_the_profile_metadata_of_a_stitched_lattice_tiff_is_read_from_its_ome_xml(tmp_path):
    """The fields scripts/embed_czi_metadata_in_tiffs.py writes are what detection reads."""
    import numpy as np
    import tifffile

    from bfs2.tracking.profiles import read_profile_metadata, tracking_profile_for

    xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<OME xmlns="http://www.openmicroscopy.org/Schemas/OME/2016-06">'
        '<Instrument ID="Instrument:0"><Microscope Model="Lattice Lightsheet"/></Instrument>'
        '<Image ID="Image:0"><Pixels ID="Pixels:0" DimensionOrder="XYZCT" Type="uint16" SizeX="4" SizeY="4" '
        'SizeZ="1" SizeC="1" SizeT="1"><Channel ID="Channel:0:0" SamplesPerPixel="1"/>'
        '<TiffData IFD="0" PlaneCount="1"/></Pixels></Image>'
        '<StructuredAnnotations><MapAnnotation ID="Annotation:0"><Value>'
        '<M K="Channel0.ZenAcquisitionMode">LatticeLightsheet</M></Value></MapAnnotation></StructuredAnnotations>'
        "</OME>"
    )
    folder = tmp_path / "stitched"
    folder.mkdir()
    tifffile.imwrite(folder / "stitched_TP100_stitched.ome.tif", np.zeros((4, 4), np.uint16), description=xml)

    metadata = read_profile_metadata(folder)

    assert metadata["Microscope"] == "Lattice Lightsheet"
    assert tracking_profile_for(metadata, {}) == "lattice"


@pytest.mark.unit
def test_the_profile_metadata_of_a_czi_is_its_microscope_and_acquisition_modes(tmp_path, monkeypatch):
    import bfs2.io.czi_timing as czi_timing
    from bfs2.tracking.profiles import read_profile_metadata

    xml = (
        b"<ImageDocument><Metadata><Information>"
        b'<Instrument><Microscopes><Microscope Id="Microscope:1" Name="Lattice Lightsheet"/></Microscopes></Instrument>'
        b"<Image><Dimensions><Channels>"
        b"<Channel><AcquisitionMode>LatticeLightsheet</AcquisitionMode></Channel>"
        b"<Channel><AcquisitionMode>LatticeLightsheet</AcquisitionMode></Channel>"
        b"</Channels></Dimensions></Image></Information></Metadata></ImageDocument>"
    )
    czi = tmp_path / "acq.czi"
    czi.write_bytes(b"\0")
    monkeypatch.setattr(czi_timing, "read_file_metadata_xml", lambda _source: xml)

    assert read_profile_metadata(czi) == {
        "Microscope": "Lattice Lightsheet",
        "Channel0.ZenAcquisitionMode": "LatticeLightsheet",
        "Channel1.ZenAcquisitionMode": "LatticeLightsheet",
    }


@pytest.mark.unit
def test_unreadable_inputs_give_no_metadata(tmp_path, monkeypatch):
    import fsspec

    import bfs2.io.remote_file_utils as remote
    from bfs2.tracking.profiles import read_profile_metadata

    reached: list[tuple[object, ...]] = []

    def no_network(*args, **kwargs):
        # Raising stops the fetch, but the reader catches every exception and returns {}, so the
        # recorded call is what fails the test.
        reached.append(args)
        raise AssertionError(f"a test reached the network: {args}")

    monkeypatch.setattr(remote, "_fetch_byte_range", no_network)
    monkeypatch.setattr(remote, "open_remote_binary", no_network)
    monkeypatch.setattr(fsspec.core, "url_to_fs", no_network)

    assert read_profile_metadata(None) == {}
    assert read_profile_metadata(tmp_path / "missing.czi") == {}
    assert read_profile_metadata(tmp_path) == {}  # a folder with no TIFF
    assert read_profile_metadata("s3://bucket/plate.nd2") == {}
    assert reached == [], "no instrument reader for ND2: nothing is fetched"


@pytest.mark.unit
def test_a_malformed_url_gives_no_metadata_and_is_not_logged(caplog):
    """urlsplit raises on an unmatched IPv6 bracket; that is an unreadable input, not a crash in run set-up."""
    from bfs2.tracking.profiles import read_profile_metadata

    with caplog.at_level("DEBUG", logger="bfs2.tracking.profiles"):
        assert read_profile_metadata("https://[broken/plate.czi?X-Amz-Signature=secret") == {}
    assert "not a well-formed URL" in caplog.text
    assert "secret" not in caplog.text, "a presigned URL's signature never reaches the log"


# ---------------------------------------------------------------------------
# Remote and OME-Zarr inputs: the same data must get the same answer wherever it lives
# ---------------------------------------------------------------------------

#: The header fields of the lls-seg-track recipe's CZI (s3://production.files.allencell.org/.../
#: 20260220_H2B lumenoid_concatenated_4 stacks_5min_tp100-399.czi), as ZEN writes them.
LATTICE_CZI_XML = (
    b'<?xml version="1.0"?><ImageDocument><Metadata><Information>'
    b'<Instrument><Microscopes><Microscope Id="Microscope:1" Name="Lattice Lightsheet">'
    b"<UserDefinedName>2586000112</UserDefinedName></Microscope></Microscopes></Instrument>"
    b"<Image><Dimensions><Channels>"
    b"<Channel><AcquisitionMode>LatticeLightsheet</AcquisitionMode></Channel>"
    b"<Channel><AcquisitionMode>LatticeLightsheet</AcquisitionMode></Channel>"
    b"</Channels></Dimensions></Image></Information></Metadata></ImageDocument>"
)
LATTICE_CZI_FIELDS = {
    "Microscope": "Lattice Lightsheet",
    "Channel0.ZenAcquisitionMode": "LatticeLightsheet",
    "Channel1.ZenAcquisitionMode": "LatticeLightsheet",
}


def _czi_header_bytes(xml: bytes) -> bytes:
    """The start of a CZI: the ZISRAWFILE segment, then the ZISRAWMETADATA segment it points at.

    Laid out from the public ZISRAW schema (32-byte segment header: id, allocated size, used
    size), not from bfs2.io.czi_timing's own structs, so a reader that drifts from the format fails.
    """
    import struct

    metadata_position = 512
    file_header = struct.pack("<iiii16s16siqqiq", 1, 0, 0, 0, b"\0" * 16, b"\0" * 16, 0, 0, metadata_position, 0, 0)
    head = struct.pack("<16sqq", b"ZISRAWFILE", len(file_header), len(file_header)) + file_header
    body = struct.pack("<ii", len(xml), 0) + b"\0" * 248 + xml
    metadata = struct.pack("<16sqq", b"ZISRAWMETADATA", len(body), len(body)) + body
    return head.ljust(metadata_position, b"\0") + metadata


@pytest.mark.unit
@pytest.mark.parametrize(
    ("given", "url"),
    [
        (
            "s3://production.files.allencell.org/064/a0d/20260220_H2B lumenoid_concatenated_4 stacks.czi",
            "s3://production.files.allencell.org/064/a0d/20260220_H2B lumenoid_concatenated_4 stacks.czi",
        ),
        # a URL that went through Path() has lost one slash, and on Windows its slashes are backslashes
        (Path("s3://bucket/run/plate.czi"), "s3://bucket/run/plate.czi"),
        (PureWindowsPath("s3://bucket/run/plate.czi"), "s3://bucket/run/plate.czi"),
        ("https://host/run/plate.czi?X-Amz-Signature=abc", "https://host/run/plate.czi?X-Amz-Signature=abc"),
    ],
)
def test_a_remote_czi_is_read_in_place_from_its_header(monkeypatch, given, url):
    """The lls-seg-track recipe names an s3:// CZI: it must get the lattice profile its downloaded copy gets."""
    import bfs2.io.remote_file_utils as remote
    from bfs2.tracking.profiles import read_profile_metadata, tracking_profile_for

    blob = _czi_header_bytes(LATTICE_CZI_XML)
    reads: list[tuple[str, int, int]] = []

    def fetch(where: str, offset: int, size: int) -> bytes:
        reads.append((where, offset, size))
        return blob[offset : offset + size]

    monkeypatch.setattr(remote, "_fetch_byte_range", fetch)

    metadata = read_profile_metadata(given)

    assert metadata == LATTICE_CZI_FIELDS
    assert tracking_profile_for(metadata, {}) == "lattice"
    assert {where for where, _, _ in reads} == {url}, "the input's own URI is read, scheme intact"
    assert max(offset + size for _, offset, size in reads) <= len(blob), "the header only, never pixel data"


@pytest.mark.unit
def test_a_remote_header_that_cannot_be_fetched_gives_no_metadata(monkeypatch, caplog):
    import requests

    import bfs2.io.remote_file_utils as remote
    from bfs2.tracking.profiles import read_profile_metadata

    url = "https://host/run/plate.czi?X-Amz-Signature=secret"

    def fetch(where: str, offset: int, size: int) -> bytes:
        raise requests.ConnectionError(f"Max retries exceeded with url: {where}")

    monkeypatch.setattr(remote, "_fetch_byte_range", fetch)

    with caplog.at_level("DEBUG", logger="bfs2.tracking.profiles"):
        assert read_profile_metadata(url) == {}
    assert "header not read" in caplog.text and "ConnectionError" in caplog.text
    assert "secret" not in caplog.text, "a presigned URL's signature never reaches the log"


@pytest.mark.unit
def test_a_fetched_header_that_is_not_a_czi_gives_no_metadata(monkeypatch, caplog):
    """An unparseable header that DID arrive is not a lattice file, and is not logged as a network failure."""
    import bfs2.io.remote_file_utils as remote
    from bfs2.tracking.profiles import read_profile_metadata

    page = b"<html><body>Lattice Lightsheet</body></html>".ljust(4096, b" ")
    monkeypatch.setattr(remote, "_fetch_byte_range", lambda _where, offset, size: page[offset : offset + size])

    with caplog.at_level("DEBUG", logger="bfs2.tracking.profiles"):
        assert read_profile_metadata("s3://bucket/run/plate.czi") == {}
    assert "header unparseable" in caplog.text


_LATTICE_OME_XML = (
    '<?xml version="1.0" encoding="UTF-8"?>'
    '<OME xmlns="http://www.openmicroscopy.org/Schemas/OME/2016-06">'
    '<Instrument ID="Instrument:0"><Microscope Model="Lattice Lightsheet"/></Instrument>'
    '<Image ID="Image:0"><Pixels ID="Pixels:0" DimensionOrder="XYZCT" Type="uint16" SizeX="4" SizeY="4" '
    'SizeZ="1" SizeC="1" SizeT="1"><Channel ID="Channel:0:0" SamplesPerPixel="1"/>'
    '<TiffData IFD="0" PlaneCount="1"/></Pixels></Image>'
    '<StructuredAnnotations><MapAnnotation ID="Annotation:0"><Value>'
    '<M K="Channel0.ZenAcquisitionMode">LatticeLightsheet</M></Value></MapAnnotation></StructuredAnnotations>'
    "</OME>"
)


@pytest.mark.unit
def test_a_remote_ome_tiff_is_read_from_its_header(tmp_path, monkeypatch):
    import numpy as np
    import tifffile

    import bfs2.io.remote_file_utils as remote
    from bfs2.tracking.profiles import read_profile_metadata, tracking_profile_for

    local = tmp_path / "stitched_TP100_stitched.ome.tif"
    tifffile.imwrite(local, np.zeros((4, 4), np.uint16), description=_LATTICE_OME_XML)
    opened: list[str] = []

    def open_remote(where: str, block_size: int):
        opened.append(where)
        return open(local, "rb")  # noqa: SIM115 -- closed by the reader's own `with`

    monkeypatch.setattr(remote, "open_remote_binary", open_remote)

    metadata = read_profile_metadata("s3://bucket/fig5/stitched_TP100_stitched.ome.tif")

    assert metadata == {"Microscope": "Lattice Lightsheet", "Channel0.ZenAcquisitionMode": "LatticeLightsheet"}
    assert tracking_profile_for(metadata, {}) == "lattice"
    assert opened == ["s3://bucket/fig5/stitched_TP100_stitched.ome.tif"]


#: What bioformats2raw writes to OME/METADATA.ome.xml for a Zeiss lattice CZI. Bio-Formats maps
#: neither the microscope Name nor LatticeLightsheet to an OME field, so they survive only in its
#: OriginalMetadata annotations, keyed by XML path (ZeissCZIReader.populateOriginalMetadata).
_BIOFORMATS_LATTICE_OME_XML = (
    '<?xml version="1.0" encoding="UTF-8"?>'
    '<OME xmlns="http://www.openmicroscopy.org/Schemas/OME/2016-06">'
    '<Instrument ID="Instrument:0"><Microscope/></Instrument>'
    '<Image ID="Image:0"><Pixels ID="Pixels:0" DimensionOrder="XYZCT" Type="uint16" SizeX="4" SizeY="4" '
    'SizeZ="1" SizeC="1" SizeT="1" PhysicalSizeX="0.145" PhysicalSizeY="0.145" PhysicalSizeZ="0.145">'
    '<Channel ID="Channel:0:0" AcquisitionMode="Other" SamplesPerPixel="1"/></Pixels></Image>'
    '<StructuredAnnotations><XMLAnnotation ID="Annotation:0" Namespace="openmicroscopy.org/OriginalMetadata"><Value>'
    "<OriginalMetadata><Key>Information|Instrument|Microscope|Name #1</Key><Value>Lattice Lightsheet</Value>"
    "</OriginalMetadata></Value></XMLAnnotation>"
    '<XMLAnnotation ID="Annotation:1" Namespace="openmicroscopy.org/OriginalMetadata"><Value>'
    "<OriginalMetadata><Key>Information|Image|Channel|AcquisitionMode #1</Key><Value>LatticeLightsheet</Value>"
    "</OriginalMetadata></Value></XMLAnnotation></StructuredAnnotations>"
    "</OME>"
)


def _bioformats2raw_store(root: Path, ome_xml: str | None) -> Path:
    """A bioformats2raw layout: a v2 root group, the image at 0/, and the OME-XML beside it."""
    import json

    root.mkdir()
    (root / ".zgroup").write_text(json.dumps({"zarr_format": 2}), encoding="utf-8")
    (root / ".zattrs").write_text(json.dumps({"bioformats2raw.layout": 3}), encoding="utf-8")
    (root / "0").mkdir()
    (root / "0" / ".zgroup").write_text(json.dumps({"zarr_format": 2}), encoding="utf-8")
    if ome_xml is not None:
        (root / "OME").mkdir()
        (root / "OME" / "METADATA.ome.xml").write_text(ome_xml, encoding="utf-8")
    return root


@pytest.mark.unit
@pytest.mark.parametrize(
    ("ome_xml", "expected"),
    [
        (_LATTICE_OME_XML, {"Microscope": "Lattice Lightsheet", "Channel0.ZenAcquisitionMode": "LatticeLightsheet"}),
        (
            _BIOFORMATS_LATTICE_OME_XML,
            {
                "Information|Instrument|Microscope|Name #1": "Lattice Lightsheet",
                "Information|Image|Channel|AcquisitionMode #1": "LatticeLightsheet",
            },
        ),
    ],
)
def test_an_ome_zarr_is_read_from_its_bioformats2raw_ome_xml(tmp_path, ome_xml, expected):
    from bfs2.tracking.profiles import read_profile_metadata, tracking_profile_for

    store = _bioformats2raw_store(tmp_path / "lattice.ome.zarr", ome_xml)

    metadata = read_profile_metadata(str(store))

    assert metadata == expected
    assert tracking_profile_for(metadata, {}) == "lattice"


@pytest.mark.unit
@pytest.mark.parametrize("zarr_format", [2, 3])
def test_an_ome_zarr_written_by_bfs_is_read_from_its_provenance_block(tmp_path, zarr_format):
    """The converter keeps the source CZI's microscope as bfs.instrument; detection reads it back."""
    zarr = pytest.importorskip("zarr")
    from bfs2.postprocessing.omezarr_converter import build_bfs_provenance, write_ome_metadata
    from bfs2.tracking.profiles import read_profile_metadata, tracking_profile_for

    store = tmp_path / "lattice.ome.zarr"
    root = zarr.open_group(str(store), mode="w", zarr_format=zarr_format)
    write_ome_metadata(root, [_isotropic_multiscales()], bfs=build_bfs_provenance(instrument="Lattice Lightsheet"))

    metadata = read_profile_metadata(store)

    assert metadata == {"Microscope": "Lattice Lightsheet"}
    assert tracking_profile_for(metadata, {}) == "lattice"


def _isotropic_multiscales() -> dict:
    return {
        "version": "0.4",
        "axes": [{"name": a, "type": "space", "unit": "micrometer"} for a in "zyx"],
        "datasets": [{"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [0.145] * 3}]}],
    }


@pytest.mark.unit
@pytest.mark.parametrize("zarr_format", [2, 3])
def test_an_ome_zarr_that_records_no_instrument_gives_no_metadata(tmp_path, zarr_format):
    """Isotropic 0.145 um voxels and a deskewed shape are not an instrument; the profile is never inferred."""
    zarr = pytest.importorskip("zarr")
    from bfs2.postprocessing.omezarr_converter import build_bfs_provenance, write_ome_metadata
    from bfs2.tracking.profiles import read_profile_metadata

    store = tmp_path / "plain.ome.zarr"
    root = zarr.open_group(str(store), mode="w", zarr_format=zarr_format)
    write_ome_metadata(root, [_isotropic_multiscales()], bfs=build_bfs_provenance(source_file="plate.czi"))

    assert read_profile_metadata(store) == {}
    assert read_profile_metadata(_bioformats2raw_store(tmp_path / "b2r.ome.zarr", None)) == {}


class _AnonymousBucket:
    """What fsspec hands back for a public bucket: ``cat_file`` of a key, and an error for one it lacks."""

    def __init__(self, files: dict[str, bytes], missing: type[OSError]):
        self.files, self.missing, self.read = files, missing, []

    def cat_file(self, path: str) -> bytes:
        self.read.append(path)
        if path not in self.files:
            raise self.missing(path)
        return self.files[path]


@pytest.mark.unit
@pytest.mark.parametrize("missing", [FileNotFoundError, PermissionError])
def test_a_remote_ome_zarr_is_read_from_its_root_documents(monkeypatch, missing):
    """A remote store: zarr.json absent (v2 store; a bucket without list access answers 403), the OME-XML read."""
    import fsspec

    from bfs2.tracking.profiles import read_profile_metadata, tracking_profile_for

    bucket = _AnonymousBucket(
        {
            "bucket/fig5/lattice.ome.zarr/.zattrs": b'{"bioformats2raw.layout": 3}',
            "bucket/fig5/lattice.ome.zarr/OME/METADATA.ome.xml": _BIOFORMATS_LATTICE_OME_XML.encode(),
        },
        missing,
    )
    seen: list[str] = []

    def url_to_fs(url: str, **_options):
        seen.append(url)
        return bucket, url.split("://", 1)[1]

    monkeypatch.setattr(fsspec.core, "url_to_fs", url_to_fs)

    metadata = read_profile_metadata("s3://bucket/fig5/lattice.ome.zarr/")

    assert tracking_profile_for(metadata, {}) == "lattice"
    assert seen == ["s3://bucket/fig5/lattice.ome.zarr"]
    assert not [path for path in bucket.read if "/0/" in path], "root documents only, never an array"


@pytest.mark.unit
@pytest.mark.parametrize(
    "given",
    ["s3://bucket/fig5/lattice.ome.zarr/0", "s3://bucket/fig5/lattice.zarr/0/", "s3://bucket/fig5/lattice.zarr/0/1"],
)
def test_a_remote_path_inside_an_ome_zarr_is_read_at_the_store_root(monkeypatch, given):
    """A resolution level or bioformats2raw series names a path inside the store; the instrument is at its root."""
    import fsspec

    from bfs2.tracking.profiles import read_profile_metadata, tracking_profile_for

    store = given.split("/0", 1)[0]
    key = store.split("://", 1)[1]
    bucket = _AnonymousBucket(
        {
            f"{key}/.zattrs": b'{"bioformats2raw.layout": 3}',
            f"{key}/OME/METADATA.ome.xml": _BIOFORMATS_LATTICE_OME_XML.encode(),
        },
        FileNotFoundError,
    )
    seen: list[str] = []

    def url_to_fs(url: str, **_options):
        seen.append(url)
        return bucket, url.split("://", 1)[1]

    monkeypatch.setattr(fsspec.core, "url_to_fs", url_to_fs)

    assert tracking_profile_for(read_profile_metadata(given), {}) == "lattice"
    assert seen == [store]


@pytest.mark.unit
@pytest.mark.parametrize(
    "given", ["https://host/fig5/lattice.ome.zarr?token=abc", "https://host/fig5/lattice.ome.zarr/0?token=abc"]
)
def test_a_remote_ome_zarr_with_an_access_query_reads_every_document_with_it(monkeypatch, given):
    """The query does not hide the store's .zarr suffix, and each root document is fetched with it."""
    import fsspec

    from bfs2.tracking.profiles import read_profile_metadata, tracking_profile_for

    store = "https://host/fig5/lattice.ome.zarr"
    bucket = _AnonymousBucket(
        {
            f"{store}/.zattrs?token=abc": b'{"bioformats2raw.layout": 3}',
            f"{store}/OME/METADATA.ome.xml?token=abc": _BIOFORMATS_LATTICE_OME_XML.encode(),
        },
        PermissionError,  # a document fetched without its token is refused
    )
    seen: list[str] = []

    def url_to_fs(url: str, **_options):
        seen.append(url)
        return bucket, url  # HTTPFileSystem keeps the whole URL as its path

    monkeypatch.setattr(fsspec.core, "url_to_fs", url_to_fs)

    assert tracking_profile_for(read_profile_metadata(given), {}) == "lattice"
    assert seen == [store]
    assert bucket.read and all(path.endswith("?token=abc") for path in bucket.read)


@pytest.mark.unit
@pytest.mark.parametrize("zarr_format", [2, 3])
@pytest.mark.parametrize("level", ["0", "0/1"])
def test_a_local_path_inside_a_bfs_ome_zarr_is_read_at_the_store_root(tmp_path, zarr_format, level):
    zarr = pytest.importorskip("zarr")
    from bfs2.postprocessing.omezarr_converter import build_bfs_provenance, write_ome_metadata
    from bfs2.tracking.profiles import read_profile_metadata

    store = tmp_path / "lattice.ome.zarr"
    root = zarr.open_group(str(store), mode="w", zarr_format=zarr_format)
    write_ome_metadata(root, [_isotropic_multiscales()], bfs=build_bfs_provenance(instrument="Lattice Lightsheet"))
    if level == "0":
        root.create_array("0", shape=(2, 2, 2), dtype="uint16")
    else:
        root.create_group("0").create_array("1", shape=(2, 2, 2), dtype="uint16")

    assert read_profile_metadata(store / level) == {"Microscope": "Lattice Lightsheet"}


@pytest.mark.unit
@pytest.mark.parametrize("name", ["lattice.ome.zarr", "lattice_store"])
def test_a_local_bioformats2raw_series_is_read_at_the_store_root(tmp_path, name):
    """A series group (``store/0``) is read at the root that holds OME/, with or without a .zarr suffix."""
    from bfs2.tracking.profiles import read_profile_metadata, tracking_profile_for

    store = _bioformats2raw_store(tmp_path / name, _BIOFORMATS_LATTICE_OME_XML)

    assert tracking_profile_for(read_profile_metadata(store / "0"), {}) == "lattice"


@pytest.mark.unit
def test_a_file_list_raw_row_resolves_to_its_first_path(tmp_path):
    from bfs2.tracking.profiles import raw_input_for_profile

    file_list = tmp_path / "file_list.csv"
    file_list.write_text("path,scene_index\n/data/stitched,0\n/data/other,1\n", encoding="utf-8")

    assert raw_input_for_profile({"raw": str(file_list)}) == "/data/stitched"
    assert raw_input_for_profile({"raw": "/data/plate.czi"}) == "/data/plate.czi"
    assert raw_input_for_profile({"raw": ""}) is None


@pytest.mark.unit
@pytest.mark.parametrize("column", ["scene_path", "path", "file_path", "input_path"])
def test_a_file_list_resolves_through_every_path_column_batch_accepts(tmp_path, column):
    """`bfs batch` reads scene_path / path / file_path / input_path, in that order; so does detection."""
    from bfs2.tracking.profiles import raw_input_for_profile

    file_list = tmp_path / "file_list.csv"
    file_list.write_text(f"{column},scene\n/data/stitched,0\n", encoding="utf-8")

    assert raw_input_for_profile({"raw": str(file_list)}) == "/data/stitched"


# ---------------------------------------------------------------------------
# Applying it to a run being set up
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_a_new_lattice_project_gets_every_profile_value_and_records_it():
    from bfs2.tracking.profiles import tracking_profile_setup

    setup = tracking_profile_setup(LATTICE_META, dict(REGISTRY))

    assert setup.profile == "lattice"
    assert setup.kept == {}
    assert setup.updates == {**TRACKING_PROFILES["lattice"]["settings"], "track_profile": "lattice"}


@pytest.mark.unit
def test_a_value_the_user_changed_is_kept_and_reported():
    from bfs2.tracking.profiles import tracking_profile_setup

    params = {**REGISTRY, "track_min_length": "5", "track_size_weight": "0.30"}  # 0.30 == the default 0.3
    setup = tracking_profile_setup(LATTICE_META, params)

    assert "track_min_length" not in setup.updates
    assert setup.kept == {"track_min_length": "5"}
    assert setup.updates["track_size_weight"] == 0.5


@pytest.mark.unit
@pytest.mark.parametrize("track_profile", ["none", "lattice", "spinning_disk"])
def test_a_project_whose_profile_is_already_decided_is_never_changed(track_profile):
    """Once applied (or turned off) the CSV is used as written: a value later put back to
    its default must not be overwritten by a second application."""
    from bfs2.tracking.profiles import tracking_profile_setup

    setup = tracking_profile_setup(LATTICE_META, {**REGISTRY, "track_profile": track_profile})

    assert setup.updates == {}


@pytest.mark.unit
def test_non_lattice_data_is_left_on_the_registry_defaults():
    from bfs2.tracking.profiles import tracking_profile_setup

    setup = tracking_profile_setup({"Microscope": "Celldiscoverer 7"}, dict(REGISTRY))

    assert setup.profile is None
    assert setup.updates == {}


@pytest.mark.unit
def test_turning_the_profile_off_restores_the_defaults_it_replaced():
    from bfs2.tracking.profiles import profile_reverts, tracking_profile_setup

    params = dict(REGISTRY)
    params.update(tracking_profile_setup(LATTICE_META, params).updates)
    params["track_min_length"] = "7"  # changed after the profile was applied: the user's now

    reverts = profile_reverts("lattice", params)

    assert reverts["track_profile"] == "none"
    assert "track_min_length" not in reverts
    assert reverts["track_size_weight"] == REGISTRY["track_size_weight"]
    assert reverts["track_physical_units"] == REGISTRY["track_physical_units"]
    assert set(reverts) == set(TRACKING_PROFILES["lattice"]["settings"]) - {"track_min_length"} | {"track_profile"}


# ---------------------------------------------------------------------------
# The mouse organoid profile, and what it must leave alone
# ---------------------------------------------------------------------------

#: Every track_ registry default as it stood before the mouse organoid profile and the
#: mitotic resplit existed. The registry IS the CTC configuration (Fig 5 CTC panel), so a
#: drift in any of these changes CTC results; adding a profile must not move one.
_REGISTRY_TRACK_DEFAULTS = {
    "track_allow_division": "True",
    "track_anisotropy": "True",
    "track_appearance_weight": "0.03",
    "track_bead_fiducial_max_drift_um": "3.0",
    "track_bead_fiducial_min_nucleus_dist_um": "10.0",
    "track_bead_filter": "false",
    "track_bead_image_folder": "",
    "track_bead_keep_fiducials": "5",
    "track_bead_max_motion_um": "2.5",
    "track_bead_max_um3": "600",
    "track_bead_min_intensity": "0",
    "track_bead_min_run": "3",
    "track_bead_min_track_frames": "10",
    "track_color_by": "track_id",
    "track_compact_ids": "",
    "track_continuation_max_dist_um": "15.0",
    "track_continuation_max_gap": "2",
    "track_continuation_ratio_hi": "1.4",
    "track_continuation_ratio_lo": "0.7",
    "track_daughter_max_distance_factor": "2.0",
    "track_daughter_volume_ratio_max": "3.0",
    "track_debug": "False",
    "track_dist_weight_in_cost": "0.10",
    "track_division_recovery": "False",
    "track_division_recovery_conservation_hi": "1.25",
    "track_division_recovery_conservation_lo": "0.6",
    "track_division_recovery_max_dist_um": "11.0",
    "track_division_recovery_ratio_max": "1.5",
    "track_dump_diagnostics": "False",
    "track_end_after": "0",
    "track_export_geff": "True",
    "track_fps": "10",
    "track_fragment_correction": "false",
    "track_fragment_max_frames": "5",
    "track_fragment_max_um3": "600",
    "track_fragment_rejoin": "false",
    "track_fragment_union_max_um3": "1600",
    "track_gap_closing": "True",
    "track_gap_frames": "2",
    "track_global_window": "6",
    "track_gpu_auto_tune": "True",
    "track_gpu_device": "auto",
    "track_gpu_devices": "auto",
    "track_gpu_slots_per_device": "1",
    "track_input_source": "",
    "track_intensity_image_folder": "",
    "track_link_model": "default",
    "track_mask_channel_index": "",
    "track_masks_folder": "",
    "track_max_displacement": "0.0",
    "track_max_gap": "3",
    "track_max_gap_dist": "100.0",
    "track_max_gap_dist_um": "50.0",
    "track_max_gap_frac": "1.0",
    "track_max_jump_factor": "1.5",
    "track_max_length": "0",
    "track_max_z_step": "5.0",
    "track_merge_continuations": "False",
    "track_merge_split": "false",
    "track_merge_split_min_history": "5",
    "track_merge_split_min_own_median": "1.4",
    "track_method": "overlap",
    "track_metrics": "track_length,velocity",
    "track_min_displacement": "0.0",
    "track_min_division_separation": "5",
    "track_min_length": "1",
    "track_min_overlap_fraction": "0.03",
    "track_min_track_length_for_mitosis": "3",
    "track_min_volume_um3": "0.0",
    "track_mitosis_cost_threshold": "0.7",
    "track_mitosis_detection": "True",
    "track_mitosis_phenotype_validation": "False",
    "track_mitosis_volume_percentile": "25.0",
    "track_motion_weight": "0.0",
    "track_ooc": "False",
    "track_ooc_ram_gb": "8.0",
    "track_outlier_k_sigma": "3.0",
    "track_output_folder": "",
    "track_output_format": "csv",
    "track_physical_units": "False",
    "track_profile": "auto",
    "track_remove_div_artifacts": "False",
    "track_remove_edge": "False",
    "track_remove_incomplete": "False",
    "track_save_merged_masks": "False",
    "track_save_mitosis_masks": "False",
    "track_save_tracked_masks": "True",
    "track_search_radius": "auto",
    "track_search_radius_um": "25.0",
    "track_show_ids": "False",
    "track_size_weight": "0.3",
    "track_skip_existing": "False",
    "track_split_on_outlier_step": "True",
    "track_start_before": "0",
    "track_tail": "10",
    "track_use_gpu": "True",
    "track_workers": "8",
}

#: The Figure 5 lattice settings, pinned: a lattice run must stay byte-identical.
_LATTICE_SETTINGS = {
    "track_physical_units": True,
    "track_search_radius_um": 9.5,
    "track_max_jump_factor": 1.8,
    "track_max_z_step": 10.0,
    "track_min_overlap_fraction": 0.05,
    "track_dist_weight_in_cost": 0.03,
    "track_size_weight": 0.5,
    "track_min_length": 3,
    "track_max_gap": 6,
    "track_max_gap_frac": 0.2,
    "track_fragment_rejoin": True,
    "track_merge_split": True,
    "track_merge_continuations": True,
    "track_division_recovery": True,
    "track_output_format": "parquet",
}

_MOUSE_ORGANOID_SETTINGS = {
    "track_fragment_correction": True,
    "track_fragment_max_um3": 150,
    "track_fragment_union_max_um3": 500,
    "track_fragment_rejoin": True,
    "track_link_model": "none",
    "track_merge_split": True,
    "track_max_z_step": 10.0,
    "track_mitosis_cost_threshold": 0.9,
    "track_daughter_max_distance_factor": 3.0,
    "track_min_volume_um3": 100,
    "track_merge_continuations": True,
    "track_division_recovery": True,
    "track_division_birth_order": True,
    "track_mitotic_resplit": True,
}


@pytest.mark.unit
def test_the_registry_and_the_lattice_profile_are_unchanged_by_the_mouse_organoid_profile():
    """CTC runs track on the registry and lattice runs on the lattice profile: neither may move."""
    track_rows = {k: v for k, v in REGISTRY.items() if k.startswith("track_")}

    added = (
        "track_mitotic_resplit",
        "track_mitotic_resplit_image_folder",
        "track_lineage_override_csv",
        "track_division_birth_order",
        "track_sister_refusion_max_frames",
        "track_reclaim_stolen_daughters",
        "track_reclaim_lag_frames",
        "track_merge_hidden_max_frames",
        "track_merge_hidden_newborn_daughters",
        "track_merge_split_next_frame",
        "track_merge_split_backward",
        "track_merge_split_clean_cut",
        "track_write_corrected_masks",
    )
    assert {k: v for k, v in track_rows.items() if k not in added} == _REGISTRY_TRACK_DEFAULTS
    assert track_rows["track_sister_refusion_max_frames"] == "1", "only one-frame daughters unless a project asks"
    assert track_rows["track_reclaim_stolen_daughters"] == "False", "the stolen-daughter repair is off unless asked"
    assert track_rows["track_reclaim_lag_frames"] == "0", "the repair reads the birth frame only unless asked"
    assert track_rows["track_merge_hidden_max_frames"] == "2", "the merge-hidden window stays at two frames"
    assert track_rows["track_merge_hidden_newborn_daughters"] == "False", "newborn rejoins are off unless asked"
    for key in (
        "track_merge_split_next_frame",
        "track_merge_split_backward",
        "track_merge_split_clean_cut",
        "track_write_corrected_masks",
    ):
        assert track_rows[key] == "false", key  # off by default: no existing run changes
    assert track_rows["track_mitotic_resplit"] == "false"
    assert track_rows["track_mitotic_resplit_image_folder"] == ""
    assert track_rows["track_division_birth_order"] == "False", "the birth-order cleanup is off unless a profile asks"
    assert track_rows["track_lineage_override_csv"] == "", "the lineage override is off unless a file is named"
    for profile in TRACKING_PROFILES.values():
        assert "track_lineage_override_csv" not in profile["settings"]
    assert TRACKING_PROFILES["lattice"]["settings"] == _LATTICE_SETTINGS
    assert not any(k.startswith("track_mitotic") for k in TRACKING_PROFILES["lattice"]["settings"])
    assert "track_division_birth_order" not in TRACKING_PROFILES["lattice"]["settings"]


@pytest.mark.unit
def test_the_mouse_organoid_profile_is_the_validated_run_plus_the_mitotic_resplit():
    from bfs2.tracking.profiles import same_setting

    settings = TRACKING_PROFILES["mouse_organoid"]["settings"]
    assert settings == _MOUSE_ORGANOID_SETTINGS
    for key, value in settings.items():
        assert key in REGISTRY, f"{key} is not a registered parameter"
        assert not same_setting(REGISTRY[key], value), f"{key}={value!r} is already the registry default"


@pytest.mark.unit
def test_the_mitotic_gate_is_on_only_when_the_mouse_organoid_profile_is_chosen(tmp_path):
    """Never detected: a fresh project stays on the defaults; choosing the profile turns it on."""
    from bfs2.tracking.profiles import apply_profile, tracking_profile_setup

    for metadata in ({}, {"Microscope": "Lattice Lightsheet"}, {"Microscope": "Celldiscoverer 7"}):
        assert tracking_profile_setup(metadata, dict(REGISTRY)).profile != "mouse_organoid"
    lattice = {**REGISTRY, "voxel_xy_um": VOXEL, "voxel_z_um": VOXEL}
    lattice.update({k: str(v) for k, v in tracking_profile_setup(LATTICE_META, lattice).updates.items()})
    assert params_to_tracking_request(lattice, tmp_path / "m", tmp_path / "o").mitotic_resplit is False
    assert params_to_tracking_request(dict(REGISTRY), tmp_path / "m", tmp_path / "o").mitotic_resplit is False

    setup = apply_profile("mouse_organoid", dict(REGISTRY))
    assert setup.updates == {**_MOUSE_ORGANOID_SETTINGS, "track_profile": "mouse_organoid"}
    chosen = {**REGISTRY, **{k: str(v) for k, v in setup.updates.items()}}
    request = params_to_tracking_request(chosen, tmp_path / "m", tmp_path / "o")
    assert request.mitotic_resplit is True
    assert (request.fragment_correction, request.merge_split, request.link_model) == (True, True, "none")


_MOUSE_ORGANOID_MITOTIC_SETTINGS = {
    **{
        k: v for k, v in _MOUSE_ORGANOID_SETTINGS.items() if k not in ("track_fragment_rejoin", "track_mitotic_resplit")
    },
    "_validated": True,
    "track_fragment_rejoin": False,
    "track_mitotic_resplit": False,
    "track_fragment_max_um3": 150.0,
    "track_fragment_union_max_um3": 500.0,
    "track_merge_split_next_frame": True,
    "track_merge_split_backward": True,
    "track_merge_split_clean_cut": True,
    "track_write_corrected_masks": True,
    "track_dist_weight_in_cost": 0.4,
    "track_size_weight": 0.15,
    "track_sister_refusion_max_frames": 10,
    "track_reclaim_stolen_daughters": True,
    "track_reclaim_lag_frames": 1,
    "track_merge_hidden_max_frames": 10,
    "track_merge_hidden_newborn_daughters": True,
}
# Named at their defaults on purpose: switching from mouse_organoid on the Track page turns them off.
_SWITCHED_OFF = ("track_fragment_rejoin", "track_mitotic_resplit")


@pytest.mark.unit
def test_the_mitotic_correction_profile_is_the_validated_figure_arm(tmp_path):
    """The run scored against the gold divisions and the reviewed lineage, every value registered and
    off its default (but the two it switches off), never detected, and reaching the tracking request."""
    from bfs2.tracking.profiles import apply_profile, profile_settings, same_setting, tracking_profile_setup

    assert TRACKING_PROFILES["mouse_organoid_mitotic"]["settings"] == _MOUSE_ORGANOID_MITOTIC_SETTINGS
    for key, value in profile_settings("mouse_organoid_mitotic").items():
        assert key in REGISTRY, f"{key} is not a registered parameter"
        assert (key in _SWITCHED_OFF) == same_setting(REGISTRY[key], value), key
    for metadata in ({}, {"Microscope": "Lattice Lightsheet"}, {"Microscope": "Celldiscoverer 7"}):
        assert tracking_profile_setup(metadata, dict(REGISTRY)).profile != "mouse_organoid_mitotic"
    setup = apply_profile("mouse_organoid_mitotic", dict(REGISTRY))
    chosen = {**REGISTRY, **{k: str(v) for k, v in setup.updates.items()}}
    request = params_to_tracking_request(chosen, tmp_path / "m", tmp_path / "o")
    assert (request.sister_refusion_max_frames, request.reclaim_stolen_daughters) == (10, True)
    assert request.reclaim_lag_frames == 1
    assert (request.mitotic_resplit, request.fragment_rejoin) == (False, False)


@pytest.mark.unit
def test_auto_tune_keeps_a_validated_profiles_values_over_its_own_estimates():
    """Estimates from the data win over an ordinary profile, never over a validated one."""
    from bfs2.tracking.auto_tuner import Confidence, ParameterEstimate, _merge_profile

    def estimates():
        return {
            "track_dist_weight_in_cost": ParameterEstimate("track_dist_weight_in_cost", 0.05, Confidence.HIGH, "data")
        }

    ordinary = estimates()
    _merge_profile(ordinary, "mouse_organoid")
    assert ordinary["track_dist_weight_in_cost"].value == 0.05
    assert ordinary["track_mitotic_resplit"].value is True
    validated = estimates()
    _merge_profile(validated, "mouse_organoid_mitotic")
    assert validated["track_dist_weight_in_cost"].value == 0.4
    assert "_validated" not in validated


@pytest.mark.unit
def test_every_tracking_profile_can_be_chosen_on_the_track_page():
    source = (Path(__file__).parents[2] / "bfs2/ui/streamlit_app/pages/track.py").read_text(encoding="utf-8")
    for name in TRACKING_PROFILES:
        assert f'"{name} - ' in source, f"profile {name!r} has no option on the Track page"
