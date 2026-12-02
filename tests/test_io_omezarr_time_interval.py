"""The frame interval of an OME-Zarr comes from its time axis' scale.

Seen live: ``extract_metadata`` on a lightsheet-fusion ``fused.ome.zarr`` (zarr v3,
NGFF 0.5) reported ``time_interval_ms=None`` although its ``zarr.json`` declares
``t`` as a time axis in seconds with a level-0 scale of 300. The voxel sizes were
read from that same scale vector; the time entry beside them was dropped, so the
assistant told the user the file records no frame interval.
"""

from __future__ import annotations

from typing import Any

import pytest

AXES_TCZYX = [
    {"name": "t", "type": "time", "unit": "second"},
    {"name": "c", "type": "channel"},
    {"name": "z", "type": "space", "unit": "micrometer"},
    {"name": "y", "type": "space", "unit": "micrometer"},
    {"name": "x", "type": "space", "unit": "micrometer"},
]


def _multiscale(axes: list[Any] | None = None, scale: list[float] | None = None, **extra: Any) -> dict[str, Any]:
    return {
        "axes": AXES_TCZYX if axes is None else axes,
        "datasets": [
            {
                "path": "0",
                "coordinateTransformations": [
                    {"type": "scale", "scale": [300.0, 1.0, 2.0, 0.26, 0.26] if scale is None else scale}
                ],
            }
        ],
        **extra,
    }


def _ngff_05(*multiscales: dict[str, Any]) -> dict[str, Any]:
    return {"ome": {"version": "0.5", "multiscales": list(multiscales)}}


def _ngff_04(*multiscales: dict[str, Any]) -> dict[str, Any]:
    return {"multiscales": [{"version": "0.4", **m} for m in multiscales]}


def _interval(attrs: Any, scene_index: int = 0) -> float | None:
    from bfs2.io.metadata_extractor import ngff_time_interval_ms

    return ngff_time_interval_ms(attrs, scene_index)


@pytest.mark.unit
@pytest.mark.parametrize("layout", [_ngff_05, _ngff_04], ids=["ngff-0.5", "ngff-0.4"])
def test_ngff_time_interval_ms_reads_the_time_axis_scale_in_ms(layout):
    assert _interval(layout(_multiscale())) == 300_000.0


@pytest.mark.unit
@pytest.mark.parametrize(
    ("unit", "expected_ms"),
    [("millisecond", 300.0), ("second", 300_000.0), ("minute", 18_000_000.0), ("hour", 1_080_000_000.0)],
)
def test_ngff_time_interval_ms_converts_the_axis_unit(unit, expected_ms):
    axes = [dict(AXES_TCZYX[0], unit=unit), *AXES_TCZYX[1:]]
    assert _interval(_ngff_05(_multiscale(axes))) == expected_ms


@pytest.mark.unit
def test_ngff_time_interval_ms_finds_the_time_axis_by_type_not_position_or_name():
    axes = [
        {"name": "c", "type": "channel"},
        {"name": "frame", "type": "time", "unit": "minute"},
        *AXES_TCZYX[2:],
    ]
    assert _interval(_ngff_05(_multiscale(axes, [1.0, 5.0, 2.0, 0.26, 0.26]))) == 300_000.0


@pytest.mark.unit
def test_ngff_time_interval_ms_composes_the_multiscale_level_scale():
    """NGFF applies multiscales[].coordinateTransformations after each dataset's."""
    multiscale = _multiscale(
        scale=[2.0, 1.0, 2.0, 0.26, 0.26],
        coordinateTransformations=[{"type": "scale", "scale": [150.0, 1.0, 1.0, 1.0, 1.0]}],
    )
    assert _interval(_ngff_05(multiscale)) == 300_000.0


@pytest.mark.unit
def test_ngff_time_interval_ms_skips_a_translation_to_reach_the_scale():
    multiscale = _multiscale()
    multiscale["datasets"][0]["coordinateTransformations"].append(
        {"type": "translation", "translation": [7.0, 0.0, 0.0, 0.0, 0.0]}
    )
    assert _interval(_ngff_05(multiscale)) == 300_000.0


@pytest.mark.unit
def test_ngff_time_interval_ms_reads_the_selected_scene():
    attrs = _ngff_05(_multiscale(), _multiscale(scale=[60.0, 1.0, 2.0, 0.26, 0.26]))
    assert _interval(attrs, 0) == 300_000.0
    assert _interval(attrs, 1) == 60_000.0
    assert _interval(attrs, 2) is None


@pytest.mark.unit
@pytest.mark.parametrize(
    "axes",
    [
        [{"name": "t", "type": "time"}, *AXES_TCZYX[1:]],
        [{"name": "t", "type": "time", "unit": "fortnight"}, *AXES_TCZYX[1:]],
        [{"name": "t", "type": "time", "unit": ""}, *AXES_TCZYX[1:]],
    ],
    ids=["no-unit", "unknown-unit", "empty-unit"],
)
def test_ngff_time_interval_ms_refuses_to_guess_a_unit(axes):
    assert _interval(_ngff_05(_multiscale(axes))) is None


BFS_WRITER = {"metadata": {"method": "bfs2.postprocessing.omezarr_converter.downsample_volume"}}


@pytest.mark.unit
def test_ngff_time_interval_ms_treats_bfs_converter_identity_time_scale_as_unknown():
    """BFS's own converter writes t scale 1.0 with unit "second" whatever the real
    cadence: a placeholder, not a one-second acquisition."""
    identity = [1.0, 1.0, 2.0, 0.26, 0.26]
    assert _interval(_ngff_05(_multiscale(scale=identity, **BFS_WRITER))) is None
    assert _interval(_ngff_04(_multiscale(scale=identity, **BFS_WRITER))) is None


@pytest.mark.unit
def test_ngff_time_interval_ms_keeps_another_writers_declared_unit_interval():
    """A third-party store's scale 1.0 with unit "minute" is a real 1 min/frame cadence."""
    axes = [{"name": "t", "type": "time", "unit": "minute"}, *AXES_TCZYX[1:]]
    assert _interval(_ngff_05(_multiscale(axes, [1.0, 1.0, 2.0, 0.26, 0.26]))) == 60_000.0


@pytest.mark.unit
@pytest.mark.parametrize(
    "attrs",
    [
        None,
        {},
        _ngff_05(_multiscale(AXES_TCZYX[1:], [1.0, 2.0, 0.26, 0.26])),  # no time axis
        _ngff_05(_multiscale(["t", "c", "z", "y", "x"])),  # NGFF 0.3 string axes carry no type/unit
        _ngff_05(_multiscale(scale=[300.0, 1.0, 2.0])),  # scale shorter than the axes
        _ngff_05(_multiscale(scale=[0.0, 1.0, 2.0, 0.26, 0.26])),
        _ngff_05(_multiscale(scale=[-300.0, 1.0, 2.0, 0.26, 0.26])),
        _ngff_05(_multiscale(scale=["fast", 1.0, 2.0, 0.26, 0.26])),
        _ngff_05({"axes": AXES_TCZYX, "datasets": []}),
        _ngff_05({"axes": AXES_TCZYX, "datasets": [{"path": "0"}]}),  # NGFF requires a dataset scale
    ],
    ids=[
        "none",
        "empty",
        "no-time-axis",
        "string-axes",
        "short-scale",
        "zero",
        "negative",
        "non-numeric",
        "no-datasets",
        "no-dataset-scale",
    ],
)
def test_ngff_time_interval_ms_returns_none_without_a_usable_interval(attrs):
    assert _interval(attrs) is None


def _write_store(path, zarr_format: int, attrs: dict[str, Any]) -> str:
    zarr = pytest.importorskip("zarr")
    group = zarr.open_group(str(path), mode="w", zarr_format=zarr_format)
    group.create_array("0", shape=(3, 1, 2, 8, 8), chunks=(1, 1, 2, 8, 8), dtype="uint16")
    group.attrs.update(attrs)
    return str(path)


@pytest.fixture(params=[(3, _ngff_05), (2, _ngff_04)], ids=["zarr-v3-ngff-0.5", "zarr-v2-ngff-0.4"])
def store_300s(request, tmp_path):
    pytest.importorskip("bioio_ome_zarr")
    zarr_format, layout = request.param
    return _write_store(tmp_path / "fused.ome.zarr", zarr_format, layout(_multiscale()))


@pytest.mark.integration
def test_extract_metadata_reports_the_omezarr_frame_interval(store_300s):
    from bfs2.io.metadata_extractor import extract_metadata

    meta = extract_metadata(store_300s)
    assert meta.voxel_size_x_um == pytest.approx(0.26)  # the spatial entries of the same scale
    assert meta.time_interval_ms == 300_000.0


@pytest.mark.integration
def test_extract_metadata_leaves_a_unitless_omezarr_interval_unknown(tmp_path):
    pytest.importorskip("bioio_ome_zarr")
    from bfs2.io.metadata_extractor import extract_metadata

    axes = [{"name": "t", "type": "time"}, *AXES_TCZYX[1:]]
    store = _write_store(tmp_path / "img.ome.zarr", 3, _ngff_05(_multiscale(axes)))
    assert extract_metadata(store).time_interval_ms is None


@pytest.mark.integration
def test_load_data_page_reads_the_same_omezarr_interval_as_extract_metadata(store_300s):
    pytest.importorskip("streamlit")
    from bfs2.config.param_resolution import ui_metadata
    from bfs2.io.metadata_extractor import extract_metadata
    from bfs2.ui.streamlit_app.pages.load_data import get_cached_metadata

    get_cached_metadata.clear()
    page = get_cached_metadata(store_300s)
    assert page is not None
    assert page.get("time_interval_ms") == ui_metadata(extract_metadata(store_300s))["time_interval_ms"] == 300_000.0
