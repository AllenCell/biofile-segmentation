"""The CLI, the GUI and the segmentation orchestrator must resolve a stage input identically.

They did not. `find_all_input_files` searched only a top-level ``Denoised/`` and
``Raw/`` — a layout the TIFF-folder pipeline never writes, since it produces
``preprocessed/<chain>_Crop/<scene>/`` — so a headless segmentation run fell
through to the raw acquisition folder and aborted on filenames carrying no ``_T``
token, while the GUI resolved the very same project without trouble. The CLI
also carried its own private copies of the two helpers.
"""

import pytest


class TestOneSharedImplementation:
    """Duplicated resolvers are how the paths drifted apart in the first place."""

    @pytest.mark.unit
    def test_the_cli_imports_the_shared_helpers_rather_than_redefining_them(self):
        """Test that cli.py and folder_naming expose the SAME function objects."""
        from bfs2.cli import _folder_present, _sole_denoised_folder
        from bfs2.utils.folder_naming import folder_present, sole_denoised_folder

        assert _folder_present is folder_present
        assert _sole_denoised_folder is sole_denoised_folder

    @pytest.mark.unit
    def test_the_orchestrator_accepts_the_same_three_resolution_inputs(self):
        """Test that batch discovery takes the source/crop/scene the CLI resolves with."""
        import inspect

        from bfs2.segmentation.orchestrator import find_all_input_files

        params = inspect.signature(find_all_input_files).parameters

        assert {"input_source", "use_cropped", "scene"} <= set(params)


class TestStageInputResolution:
    """`resolve_stage_input_dir` is the single rule both paths run."""

    @staticmethod
    def _project(tmp_path, *folders, scene="stem_S0", files=("stem_S0_C1_T0001.tif",)):
        pre = tmp_path / "preprocessed"
        for f in folders:
            d = pre / f / scene
            d.mkdir(parents=True)
            for name in files:
                (d / name).touch()
        return tmp_path

    @pytest.mark.unit
    def test_it_descends_into_the_scene_subdirectory(self, tmp_path):
        """Test that the resolved dir is the scene folder, not its parent.

        Every stage globs one directory non-recursively, so returning the parent
        finds nothing.
        """
        from bfs2.utils.folder_naming import resolve_stage_input_dir

        root = self._project(tmp_path, "Raw_Crop")

        resolved = resolve_stage_input_dir(root, "Raw")

        assert resolved is not None
        assert resolved.name == "stem_S0"
        assert list(resolved.glob("*_C1_*.tif"))

    @pytest.mark.unit
    def test_a_mislabelled_denoised_source_falls_back_to_the_sole_denoised_folder(self, tmp_path):
        """Test the real-project case: the label names a chain that never ran.

        A fixed-offset run writes FixedOffsetCorrected_AttenuationCorrected_Denoised,
        while the UI label "Black Ref + Attenuation + Denoised" maps to
        BROffsetCorrected_... . One denoised folder exists, so it is unambiguous.
        """
        from bfs2.utils.folder_naming import resolve_stage_input_dir

        root = self._project(tmp_path, "FixedOffsetCorrected_AttenuationCorrected_Denoised_Crop")

        resolved = resolve_stage_input_dir(root, "Black Ref + Attenuation + Denoised")

        assert resolved is not None
        assert resolved.parent.name == "FixedOffsetCorrected_AttenuationCorrected_Denoised_Crop"

    @pytest.mark.unit
    def test_two_denoised_folders_stay_unresolved_rather_than_guessing(self, tmp_path):
        """Test that an ambiguous choice is an error the user resolves, not a guess."""
        from bfs2.utils.folder_naming import resolve_stage_input_dir

        root = self._project(
            tmp_path,
            "FixedOffsetCorrected_AttenuationCorrected_Denoised_Crop",
            "BROffsetCorrected_AttenuationCorrected_Denoised_Crop",
        )

        assert resolve_stage_input_dir(root, "Attenuation + Denoised") is None

    @pytest.mark.unit
    def test_distinct_sources_resolve_to_distinct_chains(self, tmp_path):
        """Test that the denoised fallback never hijacks a non-denoised source."""
        from bfs2.utils.folder_naming import resolve_stage_input_dir

        root = self._project(tmp_path, "Raw_Crop", "FixedOffsetCorrected_AttenuationCorrected_Denoised_Crop")

        raw = resolve_stage_input_dir(root, "Raw")
        den = resolve_stage_input_dir(root, "Black Ref + Attenuation + Denoised")

        assert raw is not None and den is not None
        assert raw.parent.name == "Raw_Crop"
        assert den.parent.name == "FixedOffsetCorrected_AttenuationCorrected_Denoised_Crop"

    @pytest.mark.unit
    def test_an_unknown_source_with_no_matching_folder_resolves_to_nothing(self, tmp_path):
        """Test that a junk source does not silently land on some other stage."""
        from bfs2.utils.folder_naming import resolve_stage_input_dir

        root = self._project(tmp_path, "Raw_Crop")

        assert resolve_stage_input_dir(root, "NoSuchStage") is None

    @pytest.mark.unit
    def test_a_literal_folder_name_is_accepted(self, tmp_path):
        """Test that a hand-edited CSV naming the folder directly still resolves."""
        from bfs2.utils.folder_naming import resolve_stage_input_dir

        root = self._project(tmp_path, "AttenuationCorrected_Crop")

        resolved = resolve_stage_input_dir(root, "AttenuationCorrected")

        assert resolved is not None
        assert resolved.parent.name == "AttenuationCorrected_Crop"

    @pytest.mark.unit
    def test_a_missing_preprocessed_tree_resolves_to_nothing(self, tmp_path):
        """Test that an unprocessed project does not raise."""
        from bfs2.utils.folder_naming import resolve_stage_input_dir

        assert resolve_stage_input_dir(tmp_path, "Raw") is None


class TestBatchDiscoveryUsesOneResolutionForBothChannels:
    @pytest.mark.unit
    def test_cyto_discovery_gets_the_same_source_crop_and_scene_as_nuclei(self, tmp_path, monkeypatch):
        """Test that cyto files are looked up in the stage folder the nuclei files came from.

        Without the three inputs cyto discovery skipped the preprocessed layout and fell
        through to Denoised/, Raw/ or the raw acquisition folder, which then failed the
        nuclei/cyto pairing check.
        """
        from pathlib import Path

        from bfs2.segmentation import orchestrator

        calls = []

        class _Stop(Exception):
            pass

        def fake_find(**kwargs):
            calls.append(kwargs)
            if len(calls) == 2:
                raise _Stop
            return [Path("stem_S0_C0_T0001.tif")]

        monkeypatch.setattr(orchestrator, "find_all_input_files", fake_find)
        params = {
            "seg_run_cyto": "True",
            "seg_nuclei_input_source": "AttenuationCorrected",
            "crop_enabled": "True",
            "scene": "S0",
        }
        with pytest.raises(_Stop):
            orchestrator.run_segmentation_batch("raw", str(tmp_path), params, nuclei_channel=0, cyto_channel=1)

        nuclei_call, cyto_call = calls
        for key in ("input_source", "use_cropped", "scene"):
            assert cyto_call.get(key) == nuclei_call[key], key
        assert cyto_call["channel_index"] == 1


@pytest.mark.unit
@pytest.mark.parametrize("selector", ["1", "S1", "s1", "plate_S1", "1,0", " S1 , S0"])
def test_resolve_stage_input_dir_normalizes_the_scene_selector(tmp_path, selector):
    """Test that bare, S-prefixed, full-name and comma-listed selectors pick their scene."""
    from bfs2.utils.folder_naming import resolve_stage_input_dir

    stage = tmp_path / "preprocessed" / "Raw_Crop"
    for name in ("plate_S0", "plate_S1"):
        (stage / name).mkdir(parents=True)

    resolved = resolve_stage_input_dir(tmp_path, "Raw", scene=selector)

    assert resolved == stage / "plate_S1"
