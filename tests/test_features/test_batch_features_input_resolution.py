"""Regression tests for batch feature-extraction input-source resolution.

The GUI saves `feat_input_source` as a `|`-separated candidate list (and its
features page splits it), but the batch/headless path treated the whole
`A|B|C` string as one literal directory -> "directory not found". It also
didn't account for the `_Crop` suffix that 3D bounding-box cropping appends to
preprocessing output dirs. Both are fixed in `_resolve_raw_dir_with_scene`.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from bfs2.features.batch_features import _resolve_raw_dir_with_scene


@pytest.mark.unit
class TestResolveRawDirWithScene:
    def _make_scene_dir(self, root: Path, dir_name: str, scene: str) -> Path:
        d = root / dir_name / scene
        d.mkdir(parents=True)
        (d / "img_C0_T0001.tif").write_bytes(b"x")
        return d

    def test_pipe_list_resolves_to_existing_crop_variant(self, tmp_path: Path):
        scene = "movie_S0"
        # Only the denoised *_Crop* dir exists (crop enabled).
        target = self._make_scene_dir(
            tmp_path, "preprocessed/BROffsetCorrected_AttenuationCorrected_Denoised_Crop", scene
        )
        # GUI-saved value: '|'-separated candidates, none carrying the _Crop suffix.
        dir_name = (
            "preprocessed/BROffsetCorrected|"
            "preprocessed/BROffsetCorrected_AttenuationCorrected|"
            "preprocessed/BROffsetCorrected_AttenuationCorrected_Denoised"
        )
        resolved = _resolve_raw_dir_with_scene(tmp_path, "movie", scene, dir_name)
        assert resolved == target

    def test_single_explicit_crop_dir_resolves(self, tmp_path: Path):
        scene = "movie_S0"
        target = self._make_scene_dir(tmp_path, "preprocessed/BROffsetCorrected_Crop", scene)
        resolved = _resolve_raw_dir_with_scene(tmp_path, "movie", scene, "preprocessed/BROffsetCorrected_Crop")
        assert resolved == target

    def test_first_existing_candidate_wins(self, tmp_path: Path):
        scene = "movie_S0"
        # Both a non-crop and crop candidate exist; the first candidate in the list
        # that resolves should win.
        first = self._make_scene_dir(tmp_path, "preprocessed/BROffsetCorrected_Crop", scene)
        self._make_scene_dir(tmp_path, "preprocessed/BROffsetCorrected_AttenuationCorrected_Crop", scene)
        dir_name = "preprocessed/BROffsetCorrected|preprocessed/BROffsetCorrected_AttenuationCorrected"
        resolved = _resolve_raw_dir_with_scene(tmp_path, "movie", scene, dir_name)
        assert resolved == first

    def test_none_existing_falls_back_to_first_candidate(self, tmp_path: Path):
        # Nothing on disk: return the first candidate's path so the caller's
        # not-found error names a real candidate (not the whole pipe string).
        dir_name = "preprocessed/BROffsetCorrected|preprocessed/BROffsetCorrected_AttenuationCorrected"
        resolved = _resolve_raw_dir_with_scene(tmp_path, "movie", "movie_S0", dir_name)
        assert resolved == tmp_path / "preprocessed/BROffsetCorrected" / "movie_S0"
