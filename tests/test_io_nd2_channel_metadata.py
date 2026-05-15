"""Tests for bfs2.io.nd2_channel_metadata.

Exercises the ND2 metadata parser using mock nd2 file objects (no real
ND2 files required) and the merge helper that splices parsed channel data
onto user-supplied labels.
"""

from __future__ import annotations

import sys
from unittest.mock import MagicMock, patch

import pytest

from bfs2.io.nd2_channel_metadata import (
    ND2AcquisitionMetadata,
    ND2ChannelMetadata,
    _extract_camera_from_raw_metadata,
    _parse_acquisition_date,
    _parse_channels,
    _parse_instrument,
    _parse_nd2_file,
    _parse_objective,
    extract_nd2_metadata,
    merge_nd2_channel_metadata,
)

# ---------------------------------------------------------------------------
# Dataclass / to_dict tests
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_nd2_channel_metadata_to_dict_strips_none():
    """``to_dict`` omits ``None`` keys so writers can splice cleanly."""
    ch = ND2ChannelMetadata(
        index=0,
        label="488",
        excitation_wavelength=488.0,
        fluor=None,
        exposure_time_ms=None,
    )
    d = ch.to_dict()
    assert d == {"label": "488", "excitation_wavelength": 488.0}
    assert "fluor" not in d
    assert "exposure_time_ms" not in d


@pytest.mark.unit
def test_nd2_channel_metadata_to_dict_all_fields():
    """``to_dict`` includes all non-None fields."""
    ch = ND2ChannelMetadata(
        index=1,
        label="EGFP",
        fluor="EGFP",
        excitation_wavelength=488.0,
        emission_wavelength=525.0,
        exposure_time_ms=30.0,
        detector_gain=100.0,
        laser_power=0.1,
        pinhole_size_um=1.2,
    )
    d = ch.to_dict()
    assert d["label"] == "EGFP"
    assert d["fluor"] == "EGFP"
    assert d["excitation_wavelength"] == 488.0
    assert d["emission_wavelength"] == 525.0
    assert d["exposure_time_ms"] == 30.0
    assert d["detector_gain"] == 100.0
    assert d["laser_power"] == 0.1
    assert d["pinhole_size_um"] == 1.2


@pytest.mark.unit
def test_nd2_acquisition_metadata_to_dict_strips_none():
    """``ND2AcquisitionMetadata.to_dict`` omits None fields."""
    acq = ND2AcquisitionMetadata(objective="Plan Apo 40x", instrument=None, acquisition_date=None)
    d = acq.to_dict()
    assert d == {"objective": "Plan Apo 40x"}
    assert "instrument" not in d
    assert "acquisition_date" not in d
    assert "channels" not in d


@pytest.mark.unit
def test_nd2_acquisition_metadata_to_dict_includes_channels():
    """``to_dict`` serialises channels list."""
    acq = ND2AcquisitionMetadata(
        channels=[ND2ChannelMetadata(index=0, label="DAPI", excitation_wavelength=405.0)]
    )
    d = acq.to_dict()
    assert len(d["channels"]) == 1
    assert d["channels"][0]["label"] == "DAPI"


# ---------------------------------------------------------------------------
# merge_nd2_channel_metadata tests
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_merge_nd2_channel_metadata_by_index():
    """Merge overlays ND2 fields onto base labels by index."""
    base = ["preproc_488", "preproc_561", "preproc_640"]
    nd2_chs = [
        ND2ChannelMetadata(
            index=0, label="EGFP", fluor="EGFP", excitation_wavelength=488.0, emission_wavelength=525.0
        ),
        ND2ChannelMetadata(index=1, label="mScarlet3", fluor="mScarlet3", excitation_wavelength=561.0),
    ]
    merged = merge_nd2_channel_metadata(base, nd2_chs)

    assert len(merged) == 3
    assert merged[0]["label"] == "preproc_488"  # base label kept
    assert merged[0]["fluor"] == "EGFP"
    assert merged[0]["excitation_wavelength"] == 488.0
    assert merged[1]["label"] == "preproc_561"
    assert merged[1]["fluor"] == "mScarlet3"
    # Channel 2 has no ND2 data — label only
    assert merged[2] == {"label": "preproc_640"}


@pytest.mark.unit
def test_merge_nd2_channel_metadata_handles_empty_nd2():
    """Empty ND2 channel list still returns one entry per base label."""
    base = ["a", "b"]
    merged = merge_nd2_channel_metadata(base, [])
    assert merged == [{"label": "a"}, {"label": "b"}]


@pytest.mark.unit
def test_merge_nd2_channel_metadata_extra_nd2_dropped():
    """ND2 channels beyond len(base_labels) are silently dropped."""
    base = ["only_one"]
    nd2_chs = [
        ND2ChannelMetadata(index=0, label="EGFP", fluor="EGFP"),
        ND2ChannelMetadata(index=1, label="mScarlet3", fluor="mScarlet3"),
    ]
    merged = merge_nd2_channel_metadata(base, nd2_chs)
    assert len(merged) == 1
    assert merged[0]["fluor"] == "EGFP"


# ---------------------------------------------------------------------------
# extract_nd2_metadata: import / file-error fallbacks
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_extract_nd2_metadata_no_nd2_library_returns_empty():
    """Returns an empty instance when the nd2 library is not installed."""
    with patch.dict(sys.modules, {"nd2": None}):
        acq = extract_nd2_metadata("fake.nd2")
    assert isinstance(acq, ND2AcquisitionMetadata)
    assert acq.channels == []
    assert acq.objective is None


@pytest.mark.unit
def test_extract_nd2_metadata_file_error_returns_empty():
    """Returns an empty instance when nd2.open raises an exception."""
    mock_nd2_mod = MagicMock()
    mock_nd2_mod.open.side_effect = OSError("file not found")
    with patch.dict(sys.modules, {"nd2": mock_nd2_mod}):
        acq = extract_nd2_metadata("nonexistent.nd2")
    assert isinstance(acq, ND2AcquisitionMetadata)
    assert acq.channels == []


# ---------------------------------------------------------------------------
# _parse_nd2_file with mock nd2 file objects
# ---------------------------------------------------------------------------


def _make_mock_channel(
    name: str = "EGFP",
    excitation: float | None = 488.0,
    emission: float | None = 525.0,
    objective_name: str | None = "Plan Apo Lambda 40x Oil",
    magnification: float | None = 40.0,
    na: float | None = 1.3,
    pinhole: float | None = None,
) -> MagicMock:
    """Build a mock nd2 ChannelMeta object."""
    ch = MagicMock()
    ch.channel.name = name
    ch.channel.excitationLambdaNm = excitation
    ch.channel.emissionLambdaNm = emission
    ch.microscope.objectiveName = objective_name
    ch.microscope.objectiveMagnification = magnification
    ch.microscope.objectiveNumericalAperture = na
    ch.microscope.pinholeDiameterUm = pinhole
    return ch


@pytest.mark.unit
def test_parse_nd2_file_full_metadata():
    """_parse_nd2_file extracts objective, instrument, date, and channels."""
    mock_file = MagicMock()
    mock_file.text_info = {
        "date": "2025-11-18T10:20:30Z",
        "capturing": "Microscope: Ti2-E\nObjective: Plan Apo 40x",
    }
    mock_file.metadata.channels = [
        _make_mock_channel("EGFP", 488.0, 525.0),
        _make_mock_channel("mScarlet3", 561.0, 600.0, objective_name=None),
    ]
    mock_file.experiment = []

    acq = _parse_nd2_file(mock_file)

    assert acq.acquisition_date == "2025-11-18T10:20:30Z"
    assert acq.instrument == "Ti2-E"
    assert acq.objective == "Plan Apo Lambda 40x Oil"
    assert len(acq.channels) == 2
    ch0 = acq.channels[0]
    assert ch0.label == "EGFP"
    assert ch0.fluor == "EGFP"
    assert ch0.excitation_wavelength == 488.0
    assert ch0.emission_wavelength == 525.0
    ch1 = acq.channels[1]
    assert ch1.label == "mScarlet3"
    assert ch1.fluor == "mScarlet3"


@pytest.mark.unit
def test_parse_nd2_file_no_channels_returns_empty_list():
    """Handles an nd2 file that reports zero channels."""
    mock_file = MagicMock()
    mock_file.text_info = {}
    mock_file.metadata.channels = []
    mock_file.experiment = []

    acq = _parse_nd2_file(mock_file)
    assert acq.channels == []


@pytest.mark.unit
def test_parse_nd2_file_metadata_exception_returns_empty():
    """Handles nd2 files where metadata.channels raises."""
    mock_file = MagicMock()
    mock_file.text_info = {}
    type(mock_file.metadata).channels = property(lambda self: (_ for _ in ()).throw(RuntimeError("bad")))
    mock_file.experiment = []

    acq = _parse_nd2_file(mock_file)
    assert acq.channels == []


# ---------------------------------------------------------------------------
# _parse_objective
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_parse_objective_uses_descriptive_name():
    """Prefers objectiveName when present."""
    mock_file = MagicMock()
    mock_file.metadata.channels = [_make_mock_channel(objective_name="Plan Apo Lambda 40x Oil")]
    assert _parse_objective(mock_file) == "Plan Apo Lambda 40x Oil"


@pytest.mark.unit
def test_parse_objective_builds_from_components_when_name_missing():
    """Falls back to building from magnification + NA."""
    mock_file = MagicMock()
    ch = _make_mock_channel(objective_name=None, magnification=40.0, na=1.3)
    mock_file.metadata.channels = [ch]
    obj = _parse_objective(mock_file)
    assert obj is not None
    assert "40x" in obj
    assert "1.3" in obj


@pytest.mark.unit
def test_parse_objective_returns_none_when_no_channels():
    """Returns None when metadata has no channels."""
    mock_file = MagicMock()
    mock_file.metadata.channels = []
    assert _parse_objective(mock_file) is None


# ---------------------------------------------------------------------------
# _parse_instrument
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_parse_instrument_from_microscope_key():
    """Extracts instrument name from 'Microscope:' line in capturing text."""
    mock_file = MagicMock()
    mock_file.text_info = {"capturing": "Camera: Hamamatsu\nMicroscope: Ti2-E\nExposure: 30 ms"}
    assert _parse_instrument(mock_file) == "Ti2-E"


@pytest.mark.unit
def test_parse_instrument_from_system_key():
    """Extracts instrument name from 'System:' line."""
    mock_file = MagicMock()
    mock_file.text_info = {"capturing": "System: Nikon ECLIPSE Ti2\nObjective: 40x"}
    assert _parse_instrument(mock_file) == "Nikon ECLIPSE Ti2"


@pytest.mark.unit
def test_parse_instrument_returns_none_when_absent():
    """Returns None when text_info has no recognisable system name."""
    mock_file = MagicMock()
    mock_file.text_info = {"capturing": "Camera: Hamamatsu\nExposure: 30 ms"}
    assert _parse_instrument(mock_file) is None


# ---------------------------------------------------------------------------
# _parse_acquisition_date
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_parse_acquisition_date_from_date_key():
    """Reads date from text_info['date']."""
    mock_file = MagicMock()
    mock_file.text_info = {"date": "2025-11-18T10:20:30Z"}
    assert _parse_acquisition_date(mock_file) == "2025-11-18T10:20:30Z"


@pytest.mark.unit
def test_parse_acquisition_date_returns_none_when_absent():
    """Returns None when text_info has no date key."""
    mock_file = MagicMock()
    mock_file.text_info = {}
    assert _parse_acquisition_date(mock_file) is None


# ---------------------------------------------------------------------------
# _extract_camera_from_raw_metadata
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_extract_camera_from_raw_metadata_cam_loop():
    """Extracts exposure_time_ms from a CAM loop (eType=6)."""
    raw = {
        "SLxExperiment": {
            "eType": "6",
            "uLoopPars": {
                "pPlanes": {
                    "0": {"uiExposureTime": 30000},  # 30 ms
                    "1": {"uiExposureTime": 50000},  # 50 ms
                }
            },
        }
    }
    result: dict = {}
    _extract_camera_from_raw_metadata(raw, result)
    assert result[0]["exposure_time_ms"] == pytest.approx(30.0)
    assert result[1]["exposure_time_ms"] == pytest.approx(50.0)


@pytest.mark.unit
def test_extract_camera_from_raw_metadata_nested_cam_loop():
    """Walks ppNextLevelEx to find nested CAM loops."""
    raw = {
        "SLxExperiment": {
            "eType": "1",  # TimeLoop wrapping a CAM loop
            "ppNextLevelEx": {
                "0": {
                    "eType": "6",
                    "uLoopPars": {
                        "pPlanes": {
                            "0": {"uiExposureTime": 20000},
                        }
                    },
                }
            },
        }
    }
    result: dict = {}
    _extract_camera_from_raw_metadata(raw, result)
    assert result[0]["exposure_time_ms"] == pytest.approx(20.0)


@pytest.mark.unit
def test_extract_camera_from_raw_metadata_missing_slx_experiment():
    """Returns empty dict when SLxExperiment is absent."""
    result: dict = {}
    _extract_camera_from_raw_metadata({}, result)
    assert result == {}


# ---------------------------------------------------------------------------
# _parse_channels: fluor assignment
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_parse_channels_sets_fluor_for_named_channels():
    """Named channels (EGFP, DAPI…) get fluor == label."""
    mock_file = MagicMock()
    mock_file.metadata.channels = [
        _make_mock_channel("EGFP"),
        _make_mock_channel("DAPI", excitation=405.0, emission=450.0),
    ]
    channels = _parse_channels(mock_file, {})
    assert channels[0].fluor == "EGFP"
    assert channels[1].fluor == "DAPI"


@pytest.mark.unit
def test_parse_channels_no_fluor_for_fallback_name():
    """Auto-generated C0/C1 names do not propagate to the fluor field."""
    mock_file = MagicMock()
    ch = MagicMock()
    ch.channel.name = None  # triggers fallback C0
    ch.channel.excitationLambdaNm = None
    ch.channel.emissionLambdaNm = None
    ch.microscope.pinholeDiameterUm = None
    mock_file.metadata.channels = [ch]
    channels = _parse_channels(mock_file, {})
    assert channels[0].label == "C0"
    assert channels[0].fluor is None


@pytest.mark.unit
def test_parse_channels_injects_camera_data():
    """Camera data (exposure, gain) is merged into channel entries."""
    mock_file = MagicMock()
    mock_file.metadata.channels = [_make_mock_channel("EGFP")]
    camera_data = {0: {"exposure_time_ms": 30.0, "detector_gain": 200.0}}
    channels = _parse_channels(mock_file, camera_data)
    assert channels[0].exposure_time_ms == 30.0
    assert channels[0].detector_gain == 200.0
