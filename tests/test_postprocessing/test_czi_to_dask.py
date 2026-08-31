"""CZI -> OME-Zarr through pylibczirw instead of bioio-czi (#590).

Two things are fixed here, and the second is not in the issue title:

1. Licensing -- ``bioio-czi``/``aicspylibczi`` are GPL-3.0 behind the opt-in ``[czi]``
   extra (#586). ``CZIReader`` wraps pylibczirw (LGPLv3).
2. The path was BROKEN. ``BioImage`` returns UPPERCASE dims ('T','C','Z','Y','X') and
   ``ensure_axes_order`` rejects those, so ``convert_single_file`` raised
   "ValueError: axes don't match array" for every CZI.

Fixtures are generated rather than vendored so these run in CI: each is a few KB and
pylibCZIrw is already a dependency of the code under test.
"""

import numpy as np
import pytest

pyczi = pytest.importorskip("pylibCZIrw.czi")

from bfs2.postprocessing.omezarr_converter import czi_to_dask  # noqa: E402

T, C, Z, Y, X = 3, 2, 5, 32, 32


@pytest.fixture(scope="module")
def multi_czi(tmp_path_factory):
    """A multi-T / multi-C / multi-Z CZI -- the shape #590's acceptance criterion names."""
    path = tmp_path_factory.mktemp("czi") / "multi.czi"
    rng = np.random.default_rng(0)
    expected = rng.integers(0, 200, (T, C, Z, Y, X), dtype=np.uint8)
    with pyczi.create_czi(str(path)) as writer:
        for t in range(T):
            for c in range(C):
                for z in range(Z):
                    writer.write(data=expected[t, c, z][..., None], plane={"T": t, "C": c, "Z": z})
    return path, expected


@pytest.fixture(scope="module")
def mixed_czi(tmp_path_factory):
    """A CZI whose channels carry DIFFERENT pixel types (Gray8 + Gray16)."""
    path = tmp_path_factory.mktemp("czi") / "mixed.czi"
    rng = np.random.default_rng(1)
    with pyczi.create_czi(str(path)) as writer:
        writer.write(
            data=rng.integers(0, 200, (Y, X), dtype=np.uint8)[..., None],
            plane={"T": 0, "C": 0, "Z": 0},
        )
        writer.write(
            data=rng.integers(0, 30000, (Y, X), dtype=np.uint16)[..., None],
            plane={"T": 0, "C": 1, "Z": 0},
        )
    return path


@pytest.mark.integration
def test_returns_lowercase_tczyx_dims(multi_czi):
    """Test the dims contract ensure_axes_order actually accepts.

    Regression: bioio returned ('T','C','Z','Y','X') and ensure_axes_order raised
    "axes don't match array", so no CZI could be converted at all.
    """
    _, dims = czi_to_dask(str(multi_czi[0]))
    assert dims == ("t", "c", "z", "y", "x")


@pytest.mark.integration
def test_shape_and_dtype_match_the_file(multi_czi):
    """Test the lazy array reports the file's real extent before any compute."""
    darr, _ = czi_to_dask(str(multi_czi[0]))
    assert darr.shape == (T, C, Z, Y, X)
    assert darr.dtype == np.uint8


@pytest.mark.integration
def test_array_is_lazy_with_one_block_per_tc_pair(multi_czi):
    """Test blocks are per (t, c) z-stack, so a store is written a stack at a time."""
    darr, _ = czi_to_dask(str(multi_czi[0]))
    assert darr.chunksize[:2] == (1, 1), "t and c must be chunked one at a time"
    assert darr.npartitions == T * C


@pytest.mark.integration
def test_content_round_trips_every_plane(multi_czi):
    """Test each (t, c, z) plane survives the write/read cycle unaltered.

    Catches a transposed or off-by-one plane index, which would otherwise show up only
    as subtly wrong images far downstream.
    """
    path, expected = multi_czi
    got = np.asarray(czi_to_dask(str(path))[0])
    assert got.shape == expected.shape
    assert np.array_equal(got, expected)


@pytest.mark.integration
def test_does_not_import_bioio_czi(multi_czi):
    """Test the GPL extra is genuinely unnecessary: the path must not reach bioio_czi.

    Guards the whole point of #590 -- an accidental fallback would restore the GPL
    dependency with no visible symptom.
    """
    import builtins

    real_import = builtins.__import__
    blocked: list[str] = []

    def deny_gpl(name, *args, **kwargs):
        if name.split(".")[0] in {"bioio_czi", "aicspylibczi"}:
            blocked.append(name)
            raise ImportError(f"blocked for this test: {name}")
        return real_import(name, *args, **kwargs)

    builtins.__import__ = deny_gpl
    try:
        darr, _ = czi_to_dask(str(multi_czi[0]))
        np.asarray(darr[0, 0])  # force a real read, not just the graph
    finally:
        builtins.__import__ = real_import
    assert not blocked, f"the CZI path reached a GPL module: {blocked}"


@pytest.mark.integration
def test_mixed_channel_pixel_types_warn(mixed_czi, caplog):
    """Test the lossy narrowing is announced rather than discovered from the output.

    CZIReader takes its dtype from channel 0, so a Gray16 channel beside a Gray8 one is
    read down-shifted. (The bioio path was worse: it returned such a channel as zeros.)
    """
    with caplog.at_level("WARNING"):
        darr, _ = czi_to_dask(str(mixed_czi))
    assert any("mixed per-channel pixel types" in r.message for r in caplog.records)

    # The warning alone does not prove what happened to the data. Assert the actual
    # narrowing: the Gray16 channel must still carry signal (the bioio path this
    # replaced returned it as ALL ZEROS), read at the array's single dtype.
    assert darr.dtype == np.uint8, "dtype comes from channel 0, which is Gray8"
    gray16_channel = np.asarray(darr[0, 1])
    assert gray16_channel.any(), "the Gray16 channel was dropped, not narrowed"

    from pylibCZIrw import czi as _pyczi

    with _pyczi.open_czi(str(mixed_czi)) as czi:
        truth = np.asarray(czi.read(plane={"C": 1}))[..., 0]
    assert truth.dtype == np.uint16 and truth.max() > 255, "fixture is not really Gray16"
    assert np.array_equal(gray16_channel[0], (truth >> 8).astype(np.uint8)), (
        "expected an 8-bit right-shift of the true Gray16 values"
    )


@pytest.mark.integration
def test_uniform_pixel_types_do_not_warn(multi_czi, caplog):
    """Test the warning is specific -- an ordinary CZI must convert quietly."""
    with caplog.at_level("WARNING"):
        czi_to_dask(str(multi_czi[0]))
    assert not any("mixed per-channel pixel types" in r.message for r in caplog.records)


# NOTE: an in-process http-server test for the remote path was tried and removed.
# libCZI issues many concurrent range requests through curl, and a ThreadingHTTPServer
# running in the same process deadlocks against them -- the test hung rather than
# failed, which is worse than no test. The remote path was instead verified manually
# against a standalone Range-capable server (S3 answers 206 the same way):
#
#   czi_to_dask("http://.../c2_gray8_t3_z5.czi")  ->  byte-identical to the local read
#   convert_single_file(...) over http            ->  written zarr matches the source
#   bfs2.io.czi_reader._remote_reader_pool        ->  13 parked readers under 1 key,
#                                                     i.e. per-block opens reuse a
#                                                     pooled curl reader instead of
#                                                     re-parsing the subblock directory
#
# python -m http.server is NOT usable for this: it ignores Range and answers 200 with
# the whole body, which fails as "Error reading FileHeaderSegment".
