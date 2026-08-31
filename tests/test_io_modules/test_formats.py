"""Tests for the supported-format registry (bfs2/io/formats.py)."""

from __future__ import annotations

from pathlib import Path

import pytest

from bfs2.io import formats


@pytest.mark.unit
@pytest.mark.parametrize("ext", sorted(formats.NEVER_IMAGE_EXTENSIONS))
def test_is_supported_image_path_never_image_extension_returns_false(ext):
    """Test that data/config files are never accepted as image inputs."""
    assert formats.is_supported_image_path(f"some_file{ext}") is False


@pytest.mark.unit
@pytest.mark.parametrize("ext", sorted(formats.NEVER_IMAGE_EXTENSIONS))
def test_detect_file_type_never_image_extension_returns_unknown(ext):
    """Test that data/config files classify as unknown, not as an image type."""
    assert formats.detect_file_type(f"some_file{ext}") == "unknown"


@pytest.mark.unit
def test_never_image_extensions_disjoint_from_supported_extensions():
    """Test that the denylist and allowlist can never contradict each other."""
    overlap = set(formats.NEVER_IMAGE_EXTENSIONS) & set(formats.SUPPORTED_EXTENSIONS)
    assert overlap == set(), f"extension in both allow and deny lists: {overlap}"


@pytest.mark.unit
def test_is_supported_image_path_bfs_own_outputs_returns_false():
    """Test that BFS2's own output files are not mistaken for inputs."""
    for name in ("processing_parameters.csv", "manifest.json", "features.parquet"):
        assert formats.is_supported_image_path(name) is False


@pytest.mark.unit
@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("plate.nd2", "nd2"),
        ("slide.czi", "czi"),
        ("stack.ome.tiff", "ome_tiff"),
        ("stack.ome.tif", "ome_tiff"),
        ("plain.tiff", "tiff"),
        ("plain.tif", "tiff"),
        ("zeiss.lsm", "tiff"),
        ("leica.lif", "lif"),
        ("deltavision.dv", "dv"),
        ("deltavision.r3d", "dv"),
        ("olympus.oir", "bioformats"),
        ("imaris.ims", "bioformats"),
        ("bundle.sldy", "sldy"),
        ("store.zarr", "zarr"),
        ("store.ome.zarr", "ome_zarr"),
    ],
)
def test_detect_file_type_known_extension_returns_expected_type(path, expected):
    """Test that each supported extension maps to its documented file type."""
    assert formats.detect_file_type(path) == expected


@pytest.mark.unit
def test_matched_extension_multi_suffix_prefers_longest():
    """Test that .ome.tiff wins over .tiff so OME-TIFF is not seen as plain TIFF."""
    assert formats.matched_extension("img.ome.tiff") == ".ome.tiff"
    assert formats.matched_extension("img.tiff") == ".tiff"
    assert formats.matched_extension("store.ome.zarr") == ".ome.zarr"


@pytest.mark.unit
def test_matched_extension_is_case_insensitive():
    """Test that uppercase names from Windows acquisition machines still match."""
    assert formats.matched_extension("PLATE.ND2") == ".nd2"
    assert formats.is_supported_image_path("SAMPLE.LIF") is True


@pytest.mark.unit
def test_missing_plugin_hint_native_format_returns_none():
    """Test that formats BFS2 reads without a plugin produce no install hint."""
    for path in ("plate.nd2", "slide.czi", "stack.ome.tiff", "plain.tif"):
        assert formats.missing_plugin_hint(path) is None


@pytest.mark.unit
def test_missing_plugin_hint_unrecognized_extension_returns_none():
    """Test that a non-image path yields no hint (it needs no plugin)."""
    assert formats.missing_plugin_hint("notes.txt") is None
    assert formats.missing_plugin_hint("archive.zip") is None


@pytest.mark.unit
def test_missing_plugin_hint_uninstalled_format_names_install_target():
    """Test that an unsupported format's hint names the exact pip target."""
    hint = formats.missing_plugin_hint("olympus.oir")
    assert hint is not None
    assert "bfs2[bioformats]" in hint
    assert "pip install" in hint


@pytest.mark.unit
def test_missing_plugin_hint_never_echoes_the_path():
    """Test that the hint omits the path: presigned URLs carry credentials."""
    url = "https://example.com/secret-bucket/scan.oir?X-Amz-Signature=deadbeef"
    hint = formats.missing_plugin_hint(url)
    assert hint is not None
    assert "deadbeef" not in hint
    assert "secret-bucket" not in hint
    assert "example.com" not in hint


@pytest.mark.unit
def test_plugin_extensions_values_are_installable_targets():
    """Test that every hint target is something a user can actually pip install."""
    for ext, target in formats.PLUGIN_EXTENSIONS.items():
        assert target.startswith(("bioio-", "bfs2[")), (ext, target)


@pytest.mark.unit
def test_supported_extensions_ordered_longest_first():
    """Test the ordering invariant that makes endswith() matching correct."""
    lengths = [len(ext) for ext in formats.SUPPORTED_EXTENSIONS]
    assert lengths == sorted(lengths, reverse=True)


@pytest.mark.unit
def test_default_input_patterns_exclude_directory_formats():
    """Test that directory-shaped inputs are not offered as file globs."""
    for ext in formats.DIRECTORY_EXTENSIONS:
        assert f"*{ext}" not in formats.DEFAULT_INPUT_PATTERNS


@pytest.mark.unit
def test_is_directory_format_identifies_store_and_bundle_inputs():
    """Test that zarr stores and .sldy bundles are recognised as directories."""
    assert formats.is_directory_format("store.zarr") is True
    assert formats.is_directory_format("store.ome.zarr") is True
    assert formats.is_directory_format("bundle.sldy") is True
    assert formats.is_directory_format("plate.nd2") is False


@pytest.mark.unit
def test_iter_supported_files_returns_only_image_inputs(tmp_path):
    """Test that a BFS2 output directory yields only its real image inputs."""
    for name in (
        "sample.lif",
        "img.dv",
        "plate.nd2",
        "processing_parameters.csv",
        "manifest.json",
        "features.parquet",
        "notes.txt",
        "meta.xml",
        "tool.cfg",
        "raw.dat",
    ):
        (tmp_path / name).touch()
    (tmp_path / "store.zarr").mkdir()

    # Path(...).name, not a "/" split: iter_supported_files uses os.path.join,
    # so paths come back with backslashes on Windows.
    found = {Path(p).name for p in formats.iter_supported_files(str(tmp_path))}
    assert found == {"sample.lif", "img.dv", "plate.nd2"}


@pytest.mark.unit
def test_describe_installed_plugins_reports_name_version_extensions():
    """Test that plugin introspection returns usable rows for `bfs formats`."""
    pytest.importorskip("bioio")
    rows = formats.describe_installed_plugins()
    assert rows, "expected at least one installed bioio reader plugin"
    for name, version, exts in rows:
        assert isinstance(name, str) and name
        assert isinstance(version, str)
        assert all(ext.startswith(".") for ext in exts)


@pytest.mark.unit
def test_missing_plugin_hint_installed_plugin_returns_none():
    """Test that a format whose plugin IS installed produces no install hint."""
    pytest.importorskip("bioio_lif")
    assert formats.missing_plugin_hint("sample.lif") is None


@pytest.mark.unit
def test_detect_file_type_zarr_directory_without_suffix_returns_zarr(tmp_path):
    """Test that a zarr store is recognised even without a .zarr suffix."""
    store = tmp_path / "acquisition"
    store.mkdir()
    (store / "zarr.json").write_text("{}")
    assert formats.detect_file_type(str(store)) == "zarr"


@pytest.mark.unit
def test_detect_file_type_remote_url_skips_filesystem_probe():
    """Test that an unrecognised URL returns unknown without touching disk."""
    assert formats.detect_file_type("https://example.com/data/thing") == "unknown"


@pytest.mark.unit
def test_reader_installed_without_bioio_returns_false(monkeypatch):
    """Test that plugin lookup degrades to False when bioio is absent."""
    monkeypatch.setitem(__import__("sys").modules, "bioio", None)
    assert formats._reader_installed(".oir") is False


@pytest.mark.unit
def test_describe_installed_plugins_without_bioio_returns_empty(monkeypatch):
    """Test that `bfs formats` degrades gracefully when bioio is absent."""
    monkeypatch.setitem(__import__("sys").modules, "bioio", None)
    assert formats.describe_installed_plugins() == []


@pytest.mark.unit
def test_iter_supported_files_missing_directory_returns_empty(tmp_path):
    """Test that an unreadable or missing directory yields no inputs."""
    assert formats.iter_supported_files(str(tmp_path / "does_not_exist")) == []


@pytest.mark.unit
def test_default_input_patterns_cover_only_default_install_formats():
    """Test that discovery globs stay scoped to readers a stock install has.

    Expanding these to every registered extension would multiply directory
    discovery cost (one glob per pattern, per subdirectory) and advertise
    patterns for readers that are not installed.
    """
    assert "*.oir" not in formats.DEFAULT_INPUT_PATTERNS
    assert "*.lif" not in formats.DEFAULT_INPUT_PATTERNS
    assert "*.sldy" not in formats.DEFAULT_INPUT_PATTERNS
    for expected in ("*.nd2", "*.czi", "*.tif", "*.tiff", "*.ome.tiff", "*.dv"):
        assert expected in formats.DEFAULT_INPUT_PATTERNS


@pytest.mark.unit
def test_missing_plugin_hint_lif_names_the_opt_in_extra(monkeypatch):
    """Test that LIF points at bfs2[lif]: bioio-lif pulls GPLv3 readlif."""
    monkeypatch.setattr(formats, "_reader_installed", lambda ext: False)
    hint = formats.missing_plugin_hint("sample.lif")
    assert hint is not None
    assert "bfs2[lif]" in hint


@pytest.mark.unit
def test_describe_installed_plugins_survives_a_malformed_plugin_entry(monkeypatch):
    """Test that a plugin entry with an unexpected shape does not crash `bfs formats`."""
    pytest.importorskip("bioio")
    from bioio import plugins

    class _Broken:
        @property
        def entrypoint(self):
            raise AttributeError("third-party plugin with an unexpected shape")

    monkeypatch.setattr(plugins, "get_plugins", lambda use_cache=True: {".xyz": [_Broken()]})
    assert formats.describe_installed_plugins() == []


@pytest.mark.unit
def test_sldy_bundle_reaches_the_plugin_hint_not_the_tiff_folder_path(tmp_path, monkeypatch):
    """Test that a .sldy directory reports the install command, not a TIFF-folder error.

    Regression: .sldy is directory-shaped and contains no ND2/CZI, so the
    TIFF-folder fast path in extract_metadata used to claim it and fail with an
    unrelated voxel-sampling error instead of naming `bfs2[sldy]`.
    """
    from bfs2.io import metadata_extractor

    bundle = tmp_path / "capture.sldy"
    (bundle / "inner").mkdir(parents=True)
    (bundle / "inner" / "frame.npy").write_bytes(b"")

    monkeypatch.setattr(metadata_extractor, "missing_plugin_hint", lambda p: "install bfs2[sldy]")
    with pytest.raises(ImportError, match=r"bfs2\[sldy\]"):
        metadata_extractor.extract_metadata(str(bundle))


@pytest.mark.unit
def test_convert_single_file_names_the_missing_plugin(tmp_path, monkeypatch):
    """Test that OME-Zarr conversion of a plugin-backed format names the extra.

    Without this the conversion fails inside BioImage with bioio's generic
    "no reader found", not the actionable pip command.
    """
    oc = pytest.importorskip("bfs2.postprocessing.omezarr_converter")

    monkeypatch.setattr(oc, "missing_plugin_hint", lambda p: "install bfs2[bioformats]")
    monkeypatch.setattr(oc, "HAVE_BIOIO", True)
    src = tmp_path / "scan.oir"
    src.write_bytes(b"")

    with pytest.raises(ImportError, match=r"bfs2\[bioformats\]"):
        oc.convert_single_file(str(src), str(tmp_path / "out"))
