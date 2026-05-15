"""Tests for bfs2.io.czi_channel_metadata.

Exercises the XML parser against both namespaced (Zen 3.x+) and
legacy CZI metadata blocks, and the merge helper that splices parsed
channel data onto user-supplied labels.
"""

from __future__ import annotations

import pytest

from bfs2.io.czi_channel_metadata import (
    CZIAcquisitionMetadata,
    CZIChannelMetadata,
    merge_channel_metadata,
    parse_czi_xml_metadata,
)

_ZEN_NS_XML = """<Metadata xmlns="http://www.zeiss.com/2019/01/01">
  <Information>
    <Document>
      <CreationDate>2025-11-18T10:20:30Z</CreationDate>
    </Document>
    <Image>
      <AcquisitionDateAndTime>2025-11-18T10:20:30Z</AcquisitionDateAndTime>
      <Dimensions>
        <Channels>
          <Channel Name="EGFP">
            <Fluor>EGFP</Fluor>
            <ExcitationWavelength>488</ExcitationWavelength>
            <EmissionWavelength>525</EmissionWavelength>
            <ExposureTime>30000</ExposureTime>
            <PinholeSize>1e-06</PinholeSize>
            <DetectorSettings><Gain>700</Gain></DetectorSettings>
            <LightSourcesSettings>
              <LightSourceSettings><Intensity>0.25</Intensity></LightSourceSettings>
            </LightSourcesSettings>
          </Channel>
          <Channel Name="mScarlet3">
            <Fluor>mScarlet3</Fluor>
            <ExcitationWavelength>561</ExcitationWavelength>
            <EmissionWavelength>600</EmissionWavelength>
            <ExposureTime>50000</ExposureTime>
          </Channel>
        </Channels>
      </Dimensions>
    </Image>
  </Information>
  <Instrument>
    <Objectives>
      <Objective>
        <Model>Plan-Apochromat</Model>
        <NominalMagnification>40.0</NominalMagnification>
        <LensNA>1.3</LensNA>
        <ImmersionType>Oil</ImmersionType>
      </Objective>
    </Objectives>
    <Microscopes>
      <Microscope Name="Nikon1"/>
    </Microscopes>
  </Instrument>
</Metadata>"""


_LEGACY_XML = """<Metadata>
  <Information>
    <Image>
      <Dimensions>
        <Channels>
          <Channel Name="DAPI">
            <ExcitationWavelength>405</ExcitationWavelength>
            <EmissionWavelength>450</EmissionWavelength>
          </Channel>
        </Channels>
      </Dimensions>
    </Image>
  </Information>
</Metadata>"""


@pytest.mark.unit
def test_parse_czi_xml_empty_returns_empty_acquisition():
    """Empty XML input returns an empty acquisition record, not an error."""
    acq = parse_czi_xml_metadata("")
    assert isinstance(acq, CZIAcquisitionMetadata)
    assert acq.channels == []
    assert acq.objective is None
    assert acq.instrument is None


@pytest.mark.unit
def test_parse_czi_xml_malformed_returns_empty():
    """Malformed XML is swallowed and yields an empty record."""
    acq = parse_czi_xml_metadata("<not-valid<xml>")
    assert isinstance(acq, CZIAcquisitionMetadata)
    assert acq.channels == []


@pytest.mark.unit
def test_parse_czi_xml_zen_namespaced_extracts_channels():
    """Parser handles the Zen 3.x+ namespaced XML and pulls rich per-channel data."""
    acq = parse_czi_xml_metadata(_ZEN_NS_XML)

    assert acq.objective == "Plan-Apochromat 40x NA 1.3 Oil"
    assert acq.instrument == "Nikon1"
    assert acq.acquisition_date == "2025-11-18T10:20:30Z"
    assert len(acq.channels) == 2

    egfp = acq.channels[0]
    assert egfp.label == "EGFP"
    assert egfp.fluor == "EGFP"
    assert egfp.excitation_wavelength == 488.0
    assert egfp.emission_wavelength == 525.0
    assert egfp.exposure_time_ms == 30.0  # 30000 us -> 30 ms
    assert egfp.detector_gain == 700.0
    assert egfp.laser_power == 0.25
    assert egfp.pinhole_size_um == 1.0  # 1e-6 m -> 1 um

    scarlet = acq.channels[1]
    assert scarlet.label == "mScarlet3"
    assert scarlet.excitation_wavelength == 561.0
    assert scarlet.exposure_time_ms == 50.0
    # Missing fields remain None — not zero
    assert scarlet.detector_gain is None
    assert scarlet.pinhole_size_um is None


@pytest.mark.unit
def test_parse_czi_xml_legacy_non_namespaced():
    """Parser handles legacy (non-namespaced) CZI XML."""
    acq = parse_czi_xml_metadata(_LEGACY_XML)
    assert len(acq.channels) == 1
    c0 = acq.channels[0]
    assert c0.label == "DAPI"
    assert c0.excitation_wavelength == 405.0
    assert c0.emission_wavelength == 450.0


@pytest.mark.unit
def test_czi_channel_metadata_to_dict_strips_none():
    """``to_dict`` omits ``None`` keys so writers can splice cleanly."""
    ch = CZIChannelMetadata(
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
def test_merge_channel_metadata_by_index():
    """merge_channel_metadata overlays CZI fields onto base labels by index."""
    base = ["preproc_488", "preproc_561", "preproc_640"]
    czi = [
        CZIChannelMetadata(index=0, label="EGFP", fluor="EGFP", excitation_wavelength=488.0, emission_wavelength=525.0),
        CZIChannelMetadata(index=1, label="mScarlet3", fluor="mScarlet3", excitation_wavelength=561.0),
    ]
    merged = merge_channel_metadata(base, czi)

    assert len(merged) == 3
    assert merged[0]["label"] == "preproc_488"  # base label kept
    assert merged[0]["fluor"] == "EGFP"
    assert merged[0]["excitation_wavelength"] == 488.0
    assert merged[1]["label"] == "preproc_561"
    assert merged[1]["fluor"] == "mScarlet3"
    assert merged[1]["excitation_wavelength"] == 561.0
    # Channel 2 has no CZI data — label only
    assert merged[2] == {"label": "preproc_640"}


@pytest.mark.unit
def test_merge_channel_metadata_handles_empty_czi():
    """Empty CZI metadata still returns one entry per base label."""
    base = ["a", "b"]
    merged = merge_channel_metadata(base, [])
    assert merged == [{"label": "a"}, {"label": "b"}]
