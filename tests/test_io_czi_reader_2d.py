"""CZIReader on files without a Z (or T) dimension.

A 2-D CZI -- e.g. the stitched well overviews in the public
``s3://allencell/aics/hipsc_12x_overview_image_dataset/`` -- declares only C and S.
CZIReader used to send libCZI the plane coordinate ``"C0 Z0 T0"`` regardless,
which libCZI rejects with ``Coordinate for dimension 'Z' is not expected``, and
``extract_metadata`` refused the file because it records no Z spacing.

Fixtures are written by libCZI itself (``pylibCZIrw.czi.create_czi``). Its writer
always adds T/Z/C to the plane, so the 2-D fixture overrides that one helper to
write a C-only plane -- the same dimension layout the real overview file has.
"""

import numpy as np
import pytest

pyczi = pytest.importorskip("pylibCZIrw.czi")

from bfs2.io.czi_reader import CZIReader, clear_czi_metadata_cache  # noqa: E402
from bfs2.io.metadata_extractor import extract_metadata  # noqa: E402

Y, X = 24, 40


@pytest.fixture(autouse=True)
def _fresh_metadata_cache():
    clear_czi_metadata_cache()
    yield
    clear_czi_metadata_cache()


@pytest.fixture
def czi_2d(tmp_path, monkeypatch):
    """A CZI with C and S only -- no Z, no T -- and XY scaling but no Z scaling."""
    path = tmp_path / "overview_2d.czi"
    expected = np.arange(Y * X, dtype=np.uint16).reshape(Y, X)
    monkeypatch.setattr(
        pyczi.CziWriter,
        "_create_plane",
        staticmethod(lambda plane, scene: {"C": (plane or {}).get("C", 0), "S": scene}),
    )
    with pyczi.create_czi(str(path)) as writer:
        writer.write(data=expected[..., None], plane={"C": 0})
        writer.write_metadata(scale_x=0.5e-6, scale_y=0.5e-6)
    return path, expected


@pytest.fixture
def czi_3d(tmp_path):
    """A T/C/Z CZI with full XYZ scaling -- the layout that always worked."""
    path = tmp_path / "stack_3d.czi"
    rng = np.random.default_rng(0)
    expected = rng.integers(0, 60000, (2, 2, 3, Y, X), dtype=np.uint16)
    with pyczi.create_czi(str(path)) as writer:
        for t in range(2):
            for c in range(2):
                for z in range(3):
                    writer.write(data=expected[t, c, z][..., None], plane={"T": t, "C": c, "Z": z})
        writer.write_metadata(scale_x=0.5e-6, scale_y=0.5e-6, scale_z=2e-6)
    return path, expected


@pytest.mark.integration
def test_read_zstack_2d_file_returns_single_plane(czi_2d):
    """Test a file with no Z dimension reads as one plane instead of raising."""
    path, expected = czi_2d
    with CZIReader(str(path)) as reader:
        assert (reader.num_timepoints, reader.num_channels, reader.num_z) == (1, 1, 1)
        np.testing.assert_array_equal(reader.read_frame(0, 0, 0), expected)
        stack = reader.read_zstack(0, 0)
    assert stack.shape == (1, Y, X)
    np.testing.assert_array_equal(stack[0], expected)


@pytest.mark.integration
def test_read_frame_2d_file_nonzero_z_raises(czi_2d):
    """Test asking for a plane the file cannot have fails instead of returning plane 0."""
    path, _ = czi_2d
    with CZIReader(str(path)) as reader, pytest.raises(IndexError, match="no Z dimension"):
        reader.read_frame(0, 0, 3)


@pytest.mark.integration
def test_read_frame_2d_file_cached_metadata_still_omits_z(czi_2d):
    """Test a second reader built from the metadata cache reads the same way."""
    path, expected = czi_2d
    with CZIReader(str(path)):
        pass
    with CZIReader(str(path)) as cached:
        np.testing.assert_array_equal(cached.read_frame(0, 0, 0), expected)


@pytest.mark.integration
def test_extract_metadata_2d_file_reports_z_spacing_unknown(czi_2d):
    """Test a 2-D file is accepted with Z spacing None -- never an invented value."""
    path, _ = czi_2d
    meta = extract_metadata(str(path))
    assert meta.voxel_size_z_um is None
    assert meta.voxel_size_x_um == pytest.approx(0.5)
    assert meta.voxel_size_y_um == pytest.approx(0.5)
    assert meta.shape == (1, 1, 1, Y, X)
    assert "unknown" in str(meta)


@pytest.mark.integration
def test_read_zstack_3d_file_unchanged(czi_3d):
    """Test a full T/C/Z file still reads every plane and sends the same coordinate string."""
    path, expected = czi_3d
    with CZIReader(str(path)) as reader:
        assert reader._plane_spec(1, 0, 2) == "C0 Z2 T1"
        for t in range(2):
            for c in range(2):
                np.testing.assert_array_equal(reader.read_zstack(t, c), expected[t, c])
    meta = extract_metadata(str(path))
    assert meta.voxel_size_z_um == pytest.approx(2.0)
    assert meta.shape == (2, 2, 3, Y, X)


@pytest.mark.integration
def test_extract_metadata_3d_file_without_z_spacing_still_refused(tmp_path):
    """Test a multi-plane file with no Z spacing is still refused, not reported as unknown."""
    path = tmp_path / "stack_no_z_scale.czi"
    with pyczi.create_czi(str(path)) as writer:
        for z in range(3):
            writer.write(data=np.zeros((Y, X, 1), dtype=np.uint16), plane={"T": 0, "C": 0, "Z": z})
        writer.write_metadata(scale_x=0.5e-6, scale_y=0.5e-6)
    with pytest.raises(ValueError, match="missing physical voxel size for axes: Z"):
        extract_metadata(str(path))
