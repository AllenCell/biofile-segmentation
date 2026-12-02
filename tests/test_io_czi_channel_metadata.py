"""Tests for bfs2.io.czi_channel_metadata.

Exercises the XML parser against both namespaced (Zen 3.x+) and
legacy CZI metadata blocks, and the merge helper that splices parsed
channel data onto user-supplied labels.
"""

from __future__ import annotations

from xml.etree import ElementTree

import pytest

from bfs2.io.czi_channel_metadata import (
    CZIAcquisitionMetadata,
    CZIChannelMetadata,
    CZIObjectiveMetadata,
    merge_channel_metadata,
    parse_czi_scene_names,
    parse_czi_xml_metadata,
    select_detection_objective,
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
            <ExposureTime>30000000</ExposureTime>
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
            <ExposureTime>50000000</ExposureTime>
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
    assert egfp.exposure_time_ms == 30.0  # 30000000 ns -> 30 ms
    assert egfp.detector_gain == 700.0
    assert egfp.laser_power == 0.25
    assert egfp.pinhole_size_um == 1.0  # 1e-6 m -> 1 um

    scarlet = acq.channels[1]
    assert scarlet.label == "mScarlet3"
    assert scarlet.excitation_wavelength == 561.0
    assert scarlet.exposure_time_ms == 50.0  # 50000000 ns -> 50 ms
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


_SCENES_XML = """<ImageDocument><Metadata><Information><Image><Dimensions>
  <S><Scenes>
    <Scene Index="65" Name="P1"><Shape Name="D9"/></Scene>
    <Scene Index="66" Name="P2"/>
    <Scene Index="67"/>
  </Scenes></S>
</Dimensions></Image></Information></Metadata></ImageDocument>"""


@pytest.mark.unit
def test_parse_czi_scene_names_maps_non_zero_based_indices():
    """Names resolve by the file's real scene Index, not list position."""
    names = parse_czi_scene_names(_SCENES_XML, [65, 66])
    assert names == ["P1-D9", "P2"]


@pytest.mark.unit
def test_parse_czi_scene_names_keeps_placeholder_for_unnamed_scenes():
    """A Scene with no Name keeps its positional placeholder."""
    names = parse_czi_scene_names(_SCENES_XML, [65, 67])
    assert names == ["P1-D9", "Scene 1"]


@pytest.mark.unit
def test_parse_czi_scene_names_handles_wrapped_and_bare_roots():
    """Some CZI documents omit the ImageDocument wrapper; the tag fallback finds Scenes."""
    bare = _SCENES_XML.replace("<ImageDocument><Metadata>", "<Metadata>").replace(
        "</Metadata></ImageDocument>", "</Metadata>"
    )
    assert parse_czi_scene_names(bare, [65, 66]) == ["P1-D9", "P2"]


@pytest.mark.unit
@pytest.mark.parametrize("namespace", ["", ' xmlns="http://www.zeiss.com/2019/01/01"'])
def test_parse_czi_scene_names_skips_scenes_outside_the_image_dimensions(namespace):
    """A decoy Scenes block (experiment template / display settings) must not win.

    Parametrized over the namespaced form because Zen 3.x declares a default
    namespace: a bare ``root.find`` never matches there, so the lookup would
    silently degrade to the unscoped tag search and pick the decoy.
    """
    decoyed = _SCENES_XML.replace(
        "<Metadata>",
        "<Metadata><Experiment><Scenes>"
        '<Scene Index="65" Name="TEMPLATE"/><Scene Index="66" Name="TEMPLATE"/>'
        "</Scenes></Experiment>",
        1,
    ).replace("<ImageDocument>", f"<ImageDocument{namespace}>", 1)

    assert parse_czi_scene_names(decoyed, [65, 66]) == ["P1-D9", "P2"]


@pytest.mark.unit
@pytest.mark.parametrize("namespace", ["", ' xmlns="http://www.zeiss.com/2019/01/01"'])
def test_parse_czi_scene_names_skips_the_decoy_on_a_bare_metadata_root(namespace):
    """The decoy must lose on a bare ``Metadata`` root too.

    ``get_xml_metadata`` can return the ``Metadata`` element itself rather than
    the ``ImageDocument`` wrapper. Only the wrapped path was scoped, so a bare
    root fell through to the unscoped tag search and picked the preceding
    experiment-template block.
    """
    decoyed = _SCENES_XML.replace(
        "<ImageDocument><Metadata>",
        f"<Metadata{namespace}><Experiment><Scenes>"
        '<Scene Index="65" Name="TEMPLATE"/><Scene Index="66" Name="TEMPLATE"/>'
        "</Scenes></Experiment>",
        1,
    ).replace("</Metadata></ImageDocument>", "</Metadata>", 1)

    assert parse_czi_scene_names(decoyed, [65, 66]) == ["P1-D9", "P2"]


@pytest.mark.unit
def test_parse_czi_scene_names_falls_back_to_an_unscoped_search():
    """A Scenes block under neither scoped path is still found.

    Both scoped paths now cover the document shapes Zen emits, so this last
    resort is only reached by a layout we have not seen. Keep it — it is
    strictly better than returning placeholders — and pin it, since with no
    decoy present there is nothing for the unscoped search to get wrong.
    """
    odd_layout = (
        "<ImageDocument><Metadata><Information><SomeOtherContainer>"
        '<Scenes><Scene Index="65" Name="P1"/></Scenes>'
        "</SomeOtherContainer></Information></Metadata></ImageDocument>"
    )
    assert parse_czi_scene_names(odd_layout, [65]) == ["P1"]


@pytest.mark.unit
def test_parse_czi_scene_names_keeps_placeholder_for_scenes_absent_from_the_xml():
    """A declared scene with no Scene element at all still gets a placeholder.

    CZIReader can report more scenes than the XML describes (sparse or
    unacquired scenes), so the result must stay aligned with scene_indices
    rather than skipping the missing entry and shifting later names up.
    """
    names = parse_czi_scene_names(_SCENES_XML, [65, 99, 66])
    assert names == ["P1-D9", "Scene 1", "P2"]


@pytest.mark.unit
@pytest.mark.parametrize("xml", ["", "<not-xml", "<ImageDocument/>"])
def test_parse_czi_scene_names_returns_placeholders_on_unusable_xml(xml):
    """Empty, malformed, or scene-less XML degrades to placeholders, never raises."""
    assert parse_czi_scene_names(xml, [0, 1, 2]) == ["Scene 0", "Scene 1", "Scene 2"]


# ---------------------------------------------------------------------------
# Detection-objective selection
# ---------------------------------------------------------------------------

#: Shaped like the lattice file that exposed the bug: two populated objectives
#: (illumination first in document order, detection second), one empty
#: placeholder, an ``ObjectiveSettings`` ref naming the detection objective, and
#: a per-channel ``IlluminationObjectiveSettings`` ref naming the other — the
#: decoy a ``.//ObjectiveRef`` search finds first.
_LLS_TWO_OBJECTIVE_XML = """<Metadata>
  <Information>
    <Image>
      <ObjectiveSettings>
        <ObjectiveRef Id="Objective:0"/>
        <Medium>Water</Medium>
      </ObjectiveSettings>
      <Dimensions>
        <Channels>
          <Channel Name="EGFP">
            <ExposureTime>10000000</ExposureTime>
            <SPIMIlluminationSettings>
              <IlluminationObjectiveSettings>
                <ObjectiveRef Id="Objective:1"/>
              </IlluminationObjectiveSettings>
            </SPIMIlluminationSettings>
          </Channel>
        </Channels>
      </Dimensions>
    </Image>
  </Information>
  <Instrument>
    <Objectives>
      <Objective Id="Objective:1" Name="Objective Reflected Light">
        <Immersion>Water</Immersion>
        <ImmersionRefractiveIndex>1.33</ImmersionRefractiveIndex>
        <LensNA>0.44</LensNA>
        <Manufacturer><Model>Objective Reflected Light</Model></Manufacturer>
        <NominalMagnification>13.3</NominalMagnification>
        <WorkingDistance>280</WorkingDistance>
      </Objective>
      <Objective Id="Objective:0" Name="Objective Observation">
        <Immersion>Water</Immersion>
        <ImmersionRefractiveIndex>1.33</ImmersionRefractiveIndex>
        <LensNA>1</LensNA>
        <Manufacturer><Model>Objective Observation</Model></Manufacturer>
        <NominalMagnification>44.83</NominalMagnification>
        <WorkingDistance>280</WorkingDistance>
      </Objective>
      <Objective Id="Objective:2" />
    </Objectives>
  </Instrument>
</Metadata>"""


def _root(xml: str) -> ElementTree.Element:
    """Parse XML to an element for the objective selector."""
    return ElementTree.fromstring(xml)


@pytest.mark.unit
def test_select_detection_objective_follows_the_image_objective_ref():
    """Test that the objective ZEN says the image was taken through is chosen.

    Document order puts the illumination objective first; taking it reported
    13.3x NA 0.44 for an image detected at 44.83x NA 1.0.
    """
    objective = select_detection_objective(_root(_LLS_TWO_OBJECTIVE_XML))

    assert objective is not None
    assert objective.id == "Objective:0"
    assert objective.name == "Objective Observation"
    assert objective.lens_na == 1.0
    assert objective.nominal_magnification == 44.83
    assert objective.immersion == "Water"
    assert objective.refractive_index == 1.33
    assert objective.working_distance_um == 280.0


@pytest.mark.unit
def test_select_detection_objective_ignores_the_illumination_objective_ref():
    """Test that the per-channel illumination ObjectiveRef is not mistaken for the image's.

    ``.//ObjectiveRef`` matches the channel's illumination reference first, which
    is the wrong objective; the lookup must be scoped to
    ``Information/Image/ObjectiveSettings``.
    """
    xml = _LLS_TWO_OBJECTIVE_XML.replace(
        '<ObjectiveRef Id="Objective:0"/>\n        <Medium>Water</Medium>', "<Medium>Water</Medium>"
    )
    objective = select_detection_objective(_root(xml))

    # With no image-level ref, the highest-NA objective wins — still the
    # detection optics, never the illumination ref the decoy would have given.
    assert objective is not None
    assert objective.id == "Objective:0"
    assert objective.lens_na == 1.0


@pytest.mark.unit
def test_select_detection_objective_skips_empty_placeholders():
    """Test that Zeiss's empty ``<Objective Id="Objective:2" />`` is never chosen."""
    xml = """<Metadata><Instrument><Objectives>
        <Objective Id="Objective:2" />
        <Objective Id="Objective:0"><LensNA>1.4</LensNA></Objective>
    </Objectives></Instrument></Metadata>"""
    objective = select_detection_objective(_root(xml))

    assert objective is not None
    assert objective.id == "Objective:0"


@pytest.mark.unit
def test_select_detection_objective_returns_none_when_nothing_is_declared():
    """Test that a file with only empty objective placeholders yields None."""
    xml = """<Metadata><Instrument><Objectives>
        <Objective Id="Objective:2" />
    </Objectives></Instrument></Metadata>"""

    assert select_detection_objective(_root(xml)) is None


@pytest.mark.unit
def test_channel_exposure_time_is_read_as_nanoseconds():
    """Test that Information/Image/Channel/ExposureTime is nanoseconds, not microseconds.

    A lattice file records 10000000 for an exposure ZEN's own UI shows as 10 ms.
    The previous ``/1000`` made that 10 s per plane — 951 planes x 2 channels
    would be 5.3 hours per timepoint, against a measured 309 s cadence.
    """
    acq = parse_czi_xml_metadata(_LLS_TWO_OBJECTIVE_XML)

    assert acq.channels[0].exposure_time_ms == 10.0


@pytest.mark.unit
def test_czi_objective_metadata_describe_omits_absent_fields():
    """Test that ``describe`` builds a summary from whatever fields are present."""
    assert CZIObjectiveMetadata(model="Plan-Apo", nominal_magnification=40.0).describe() == "Plan-Apo 40x"
    assert CZIObjectiveMetadata(lens_na=1.3).describe() == "NA 1.3"
    assert CZIObjectiveMetadata().describe() is None
