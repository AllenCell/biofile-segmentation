"""Stage folder names must carry the FULL processing chain.

BFS2 has two preprocessing implementations. The CZI/ND2 path composes the chain
into each stage's folder name; the TIFF-folder path hardcoded
``"AttenuationCorrected"``. That matters because the naming is *positional* —
every later stage rebuilds the chain by string-matching its INPUT folder's name.
Dropping one prefix erased the upstream correction from the record, so a
fixed-offset chain denoised into ``Raw_AttenuationCorrected_Denoised_Crop`` and
read as though the offset step had never run. The pixels were correct; only the
label lied, which is worse — it is invisible until someone audits the data.
"""

import inspect
from pathlib import Path

import pytest

from bfs2.preprocessing.orchestrator import _attenuation_base_name


class TestAttenuationBaseName:
    @pytest.mark.unit
    @pytest.mark.parametrize(
        ("black_reference", "mode", "expected"),
        [
            (True, "offset", "FixedOffsetCorrected_AttenuationCorrected"),
            (True, "image", "BROffsetCorrected_AttenuationCorrected"),
            (False, "offset", "Raw_AttenuationCorrected"),
            (False, "image", "Raw_AttenuationCorrected"),
            (False, "", "Raw_AttenuationCorrected"),
        ],
    )
    def test_chain_is_composed_from_the_upstream_stage(self, black_reference, mode, expected):
        """Test that the attenuation folder records which correction preceded it."""
        assert _attenuation_base_name(black_reference, mode) == expected

    @pytest.mark.unit
    def test_it_never_returns_the_bare_unqualified_name(self):
        """Test that the chain prefix can never be dropped.

        A bare "AttenuationCorrected" is what made the downstream chain parser
        fall through to "Raw".
        """
        for br in (True, False):
            for mode in ("offset", "image", "", "auto"):
                assert _attenuation_base_name(br, mode) != "AttenuationCorrected"


class TestBothPreprocessingPathsAgree:
    @pytest.mark.unit
    def test_the_tiff_path_no_longer_hardcodes_the_attenuation_folder(self):
        """Test that the TIFF-folder path composes the name instead of hardcoding it."""
        from bfs2.preprocessing.orchestrator import _process_tiff_directory

        source = inspect.getsource(_process_tiff_directory)

        assert 'get_output_folder_name_with_crop("AttenuationCorrected", params)' not in source
        assert "_attenuation_base_name_for_input(current_input, black_reference, black_reference_mode)" in source
        assert "_zatt_output_folder_name(" in source

    @pytest.mark.unit
    def test_the_czi_path_and_the_helper_produce_the_same_names(self):
        """Test that the helper matches the CZI/ND2 path's `auto_output_base` literals.

        The two implementations must not drift; this pins the TIFF path's helper
        against the names the CZI path has always written.
        """
        source = Path("bfs2/preprocessing/orchestrator.py").read_text(encoding="utf-8")

        for name in (
            "FixedOffsetCorrected_AttenuationCorrected",
            "BROffsetCorrected_AttenuationCorrected",
            "Raw_AttenuationCorrected",
        ):
            assert f'auto_output_base = "{name}"' in source, f"CZI path no longer writes {name}"
            assert name in {
                _attenuation_base_name(True, "offset"),
                _attenuation_base_name(True, "image"),
                _attenuation_base_name(False, "auto"),
            }


class TestDownstreamChainReconstruction:
    """The denoise stage rebuilds the chain from its input folder's name."""

    @staticmethod
    def _denoise_folder(input_folder_name: str) -> str:
        """Replicate the orchestrator's chain-parsing rules for a given input name."""
        name = input_folder_name.lower()
        if "fixedoffsetcorrected" in name:
            base = "FixedOffsetCorrected"
        elif "brcorrected" in name or "broffsetcorrected" in name:
            base = "BROffsetCorrected"
        else:
            base = "Raw"
        return f"{base}_AttenuationCorrected_Denoised" if "attenuationcorrected" in name else f"{base}_Denoised"

    @pytest.mark.unit
    def test_the_fixed_offset_chain_survives_into_the_denoise_name(self):
        """Test the exact case that shipped wrong: fixed offset -> attenuation -> denoise."""
        za_folder = _attenuation_base_name(True, "offset")

        assert self._denoise_folder(za_folder) == "FixedOffsetCorrected_AttenuationCorrected_Denoised"

    @pytest.mark.unit
    def test_the_old_bare_name_is_what_produced_the_wrong_label(self):
        """Test that the pre-fix name really did mislabel the chain as Raw.

        Documents the failure this fix prevents rather than asserting new behaviour.
        """
        assert self._denoise_folder("AttenuationCorrected_Crop") == "Raw_AttenuationCorrected_Denoised"

    @pytest.mark.unit
    def test_the_br_image_chain_survives_too(self):
        """Test that a real black-reference image chain is recorded distinctly."""
        za_folder = _attenuation_base_name(True, "image")

        assert self._denoise_folder(za_folder) == "BROffsetCorrected_AttenuationCorrected_Denoised"


class TestReaderFormatsReachTheMaturePath:
    """The preprocessing dispatcher hardcoded 3 of the 45 extensions BFS2 advertises.

    `bfs2/io/formats.py` is the documented single source of truth for input
    extensions, but `is_raw_format` carried its own `[".nd2", ".czi", ".zarr"]`
    list. Anything it did not recognise fell through to the TIFF-folder branch
    (or to a ValueError), so `.sldy` — a DIRECTORY bundle — was scanned as though
    it were a folder of TIFFs, and `.lif`/`.dv` could not preprocess at all.
    """

    @pytest.mark.unit
    @pytest.mark.parametrize("ext", [".czi", ".nd2", ".zarr", ".sldy", ".lif", ".dv", ".ims"])
    def test_every_reader_format_routes_to_the_single_file_path(self, ext):
        """Test that reader-backed inputs do not land on the TIFF-folder path."""
        from bfs2.preprocessing.orchestrator import is_raw_format

        assert is_raw_format(Path(f"sample{ext}")) is True

    @pytest.mark.unit
    @pytest.mark.parametrize("name", ["stack.tif", "stack.tiff", "stack.ome.tif", "stack.ome.tiff"])
    def test_tiffs_stay_on_the_tiff_folder_path(self, name):
        """Test that the TIFF family is excluded by suffix family, not set difference.

        `.ome.tif` ends with `.tif`, so a set difference against {".tif"} leaves it
        behind — the exact trap CLAUDE.md records for this module.
        """
        from bfs2.preprocessing.orchestrator import is_raw_format

        assert is_raw_format(Path(name)) is False

    @pytest.mark.unit
    def test_sldy_is_recognised_before_any_is_dir_routing(self):
        """Test that a directory-shaped reader format is claimed as a reader input.

        `.sldy` is a directory on disk, so `input_path.is_dir()` matches it; the
        reader test must win, or a Slidebook bundle is read as a TIFF folder.
        """
        from bfs2.io.formats import is_directory_format
        from bfs2.preprocessing.orchestrator import is_raw_format

        assert is_directory_format("run.sldy") is True
        assert is_raw_format(Path("run.sldy")) is True

    @pytest.mark.unit
    def test_the_dispatcher_no_longer_carries_its_own_extension_list(self):
        """Test that format knowledge is not duplicated in the orchestrator."""
        import ast
        import inspect
        import textwrap

        from bfs2.preprocessing.orchestrator import is_raw_format

        # Strip the docstring with ast: it legitimately QUOTES the old hardcoded
        # list while explaining why it was removed, so a plain substring search
        # over the source fails on the very comment that documents the fix.
        tree = ast.parse(textwrap.dedent(inspect.getsource(is_raw_format)))
        func = tree.body[0]
        if isinstance(func.body[0], ast.Expr) and isinstance(func.body[0].value, ast.Constant):
            func.body = func.body[1:]
        code = ast.unparse(func)

        assert ".nd2" not in code, "the dispatcher must not carry its own extension list"
        assert ".czi" not in code
        assert "is_supported_image_path" in code

    @pytest.mark.unit
    def test_a_non_image_is_still_refused(self):
        """Test that the widened routing did not start accepting arbitrary files."""
        from bfs2.preprocessing.orchestrator import is_raw_format

        assert is_raw_format(Path("processing_parameters.csv")) is False
        assert is_raw_format(Path("manifest.json")) is False


class TestZattInputSourceParity:
    """The TIFF path honoured `denoise_input_source` but not `zatt_input_source`."""

    @pytest.mark.unit
    def test_an_existing_override_folder_redirects_the_input(self, tmp_path):
        """Test that z-attenuation's input can be redirected on the TIFF path."""
        from bfs2.preprocessing.orchestrator import resolve_zatt_input_override

        previous = tmp_path / "BROffsetCorrected"
        previous.mkdir()
        override = tmp_path / "Raw"
        override.mkdir()

        resolved = resolve_zatt_input_override(tmp_path, previous, {"zatt_input_source": "raw"})

        assert resolved == override

    @pytest.mark.unit
    @pytest.mark.parametrize(
        "params",
        [
            {"zatt_input_source": "auto"},
            {"zatt_input_source": "raw"},  # folder does not exist
            {"zatt_input_source": "not_a_source"},
            {},
        ],
    )
    def test_the_override_falls_back_to_the_previous_stage(self, tmp_path, params):
        """Test that an absent or unknown override keeps the previous stage's output."""
        from bfs2.preprocessing.orchestrator import resolve_zatt_input_override

        previous = tmp_path / "BROffsetCorrected"
        previous.mkdir()

        assert resolve_zatt_input_override(tmp_path, previous, params) == previous

    @pytest.mark.unit
    @pytest.mark.parametrize(
        ("folder", "expected"),
        [
            ("FixedOffsetCorrected_Crop", "FixedOffsetCorrected_AttenuationCorrected"),
            ("BROffsetCorrected_Crop", "BROffsetCorrected_AttenuationCorrected"),
            ("Raw_Crop", "Raw_AttenuationCorrected"),
        ],
    )
    def test_a_redirected_input_names_the_chain_after_the_folder(self, folder, expected):
        """Test that the chain label follows the actual input, not the stage toggles.

        A run redirected at Raw_Crop must not be labelled FixedOffsetCorrected
        merely because the black-reference toggle happens to be on.
        """
        from bfs2.preprocessing.orchestrator import _attenuation_base_name_for_input

        assert _attenuation_base_name_for_input(Path(folder), True, "offset") == expected

    @pytest.mark.unit
    def test_an_unrecognised_input_name_falls_back_to_the_toggles(self):
        """Test that the default (un-redirected) case is unchanged."""
        from bfs2.preprocessing.orchestrator import _attenuation_base_name_for_input

        assert _attenuation_base_name_for_input(Path("SomeCustomFolder"), True, "offset") == (
            "FixedOffsetCorrected_AttenuationCorrected"
        )


class TestSceneDirDetectionIsConsistent:
    """All three TIFF stages must agree on what a scene directory is.

    Preprocessed stage folders hold sidecar directories (QC_Diagnostics, roi_viz,
    PreprocessCrops) alongside the scene subdirectories. Treating any subdirectory
    as a scene processes those as data. The ND2/CZI path writes one
    ``<stem>_S<idx>`` folder per scene, and OME-Zarr conversion keys on exactly
    that layout to decide what becomes one store — so a stage that flattens or
    invents scene folders silently breaks conversion downstream.
    """

    @pytest.mark.unit
    def test_sidecar_directories_are_not_treated_as_scenes(self, tmp_path):
        """Test that QC_Diagnostics and friends are skipped."""
        from bfs2.preprocessing.orchestrator import _iter_scene_dirs

        src = tmp_path / "in"
        (src / "stitched_S0").mkdir(parents=True)
        (src / "QC_Diagnostics").mkdir()
        (src / "roi_viz").mkdir()

        pairs = _iter_scene_dirs(src, tmp_path / "out")

        assert [p[0].name for p in pairs] == ["stitched_S0"]

    @pytest.mark.unit
    def test_the_scene_subfolder_is_preserved_into_the_output(self, tmp_path):
        """Test that the per-scene layout survives the stage, as OME-Zarr needs."""
        from bfs2.preprocessing.orchestrator import _iter_scene_dirs

        src = tmp_path / "in"
        (src / "stitched_S0").mkdir(parents=True)
        (src / "stitched_S1").mkdir()
        out = tmp_path / "out"

        pairs = _iter_scene_dirs(src, out)

        assert [p[1].relative_to(out).name for p in pairs] == ["stitched_S0", "stitched_S1"]
        assert all(p[1].is_dir() for p in pairs)

    @pytest.mark.unit
    def test_a_flat_input_still_maps_to_a_flat_output(self, tmp_path):
        """Test the no-scene-subdirectory layout is unchanged."""
        from bfs2.preprocessing.orchestrator import _iter_scene_dirs

        src = tmp_path / "in"
        src.mkdir()
        (src / "a.tif").touch()
        out = tmp_path / "out"

        assert _iter_scene_dirs(src, out) == [(src, out)]


class TestZAttenuationWorkerParity:
    """`run_z_attenuation_correction` defaults to workers=2 — near-serial.

    The single-file path passes `cpu_workers` (default 8) with a comment calling
    that default out by name. The TIFF-folder path passed nothing, so every
    TIFF-folder run silently took the slow default while the ND2/CZI path did not.
    """

    @pytest.mark.unit
    def test_the_default_is_still_the_slow_one(self):
        """Test the premise: the library default really is near-serial.

        If upstream ever raises it, this test fails and the explicit passing
        below can be reconsidered rather than cargo-culted.
        """
        import inspect

        from bfs2.preprocessing.z_attenuation import run_z_attenuation_correction

        assert inspect.signature(run_z_attenuation_correction).parameters["workers"].default == 2

    @pytest.mark.unit
    def test_every_call_site_passes_workers_explicitly(self):
        """Test that no path relies on the slow default."""
        import re

        source = Path("bfs2/preprocessing/orchestrator.py").read_text(encoding="utf-8")
        calls = [m.start() for m in re.finditer(r"run_z_attenuation_correction\(", source)]

        assert len(calls) >= 3, "expected the passthrough plus both processing paths"
        for start in calls:
            window = source[start : start + 2000]
            assert re.search(r"\bworkers=", window), f"call at offset {start} does not pass workers"

    @pytest.mark.unit
    def test_the_tiff_path_uses_the_same_key_as_the_single_file_path(self):
        """Test that both paths read cpu_workers, not two different keys."""
        import inspect

        from bfs2.preprocessing.orchestrator import _process_single_raw_file, _process_tiff_directory

        assert "cpu_workers" in inspect.getsource(_process_single_raw_file)
        assert "cpu_workers" in inspect.getsource(_process_tiff_directory)


@pytest.mark.unit
def test_zatt_output_folder_name_honours_zatt_input_source(tmp_path):
    """The denoise stage's zatt_corrected lookup must find what the stage wrote."""
    from bfs2.preprocessing.orchestrator import _zatt_output_folder_name

    (tmp_path / "Raw").mkdir()
    prev = tmp_path / "FixedOffsetCorrected"
    redirected = _zatt_output_folder_name(tmp_path, prev, {"zatt_input_source": "raw"}, True, "offset")
    default = _zatt_output_folder_name(tmp_path, prev, {"zatt_input_source": "auto"}, True, "offset")

    assert redirected == "Raw_AttenuationCorrected"
    assert default == "FixedOffsetCorrected_AttenuationCorrected"


@pytest.mark.unit
def test_zatt_output_folder_name_follows_the_stage_fallback_input(tmp_path):
    """auto / a missing override fall back to the stage's current input, as the stage does."""
    from bfs2.preprocessing.orchestrator import _zatt_output_folder_name

    raw_input = tmp_path / "Raw"
    auto = _zatt_output_folder_name(tmp_path, raw_input, {"zatt_input_source": "auto"}, True, "offset")
    missing = _zatt_output_folder_name(tmp_path, raw_input, {"zatt_input_source": "br_corrected"}, True, "offset")

    assert auto == missing == "Raw_AttenuationCorrected"
