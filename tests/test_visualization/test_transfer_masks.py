"""Resolving the old and new mask for one stack during an annotation transfer."""

from __future__ import annotations

import numpy as np
import pytest
import tifffile

from bfs2.visualization.transfer_masks import find_mask_file, mask_pair_loader


def _write(path, value=1, shape=(2, 6, 6)):
    path.parent.mkdir(parents=True, exist_ok=True)
    mask = np.zeros(shape, dtype=np.uint16)
    mask[0, 1:3, 1:3] = value
    tifffile.imwrite(str(path), mask)
    return path


@pytest.mark.unit
class TestFindMaskFile:
    def test_it_finds_a_per_scene_subdirectory(self, tmp_path):
        _write(tmp_path / "P1" / "img_T0007_cp_masks.tif")
        assert find_mask_file(tmp_path, "P1", 7).name == "img_T0007_cp_masks.tif"

    def test_it_finds_a_flat_layout_by_scene_in_the_name(self, tmp_path):
        _write(tmp_path / "P1_T0007_cp_masks.tif")
        assert find_mask_file(tmp_path, "P1", 7).name == "P1_T0007_cp_masks.tif"

    def test_the_timepoint_token_is_zero_padded(self, tmp_path):
        """T7 must not match T70."""
        _write(tmp_path / "P1" / "img_T0070_cp_masks.tif")
        assert find_mask_file(tmp_path, "P1", 7) is None
        _write(tmp_path / "P1" / "img_T0007_cp_masks.tif")
        assert find_mask_file(tmp_path, "P1", 7).name == "img_T0007_cp_masks.tif"

    def test_a_flat_file_from_another_scene_is_not_matched(self, tmp_path):
        """Same timepoint, different scene: matching it would transfer nonsense."""
        _write(tmp_path / "P9_T0007_cp_masks.tif")
        assert find_mask_file(tmp_path, "P1", 7) is None

    def test_a_missing_directory_is_none(self, tmp_path):
        assert find_mask_file(tmp_path / "nope", "P1", 7) is None


@pytest.mark.unit
class TestMaskPairLoader:
    def test_it_returns_both_masks(self, tmp_path):
        _write(tmp_path / "old" / "P1" / "img_T0007_cp_masks.tif", value=1)
        _write(tmp_path / "new" / "P1" / "img_T0007_cp_masks.tif", value=101)
        pair = mask_pair_loader(tmp_path / "old", tmp_path / "new")("P1", 7)
        assert pair is not None
        old_mask, new_mask = pair
        assert set(np.unique(old_mask)) == {0, 1}
        assert set(np.unique(new_mask)) == {0, 101}

    def test_a_missing_new_mask_is_none_rather_than_a_guess(self, tmp_path):
        """Keeping the old id would look like a successful transfer."""
        _write(tmp_path / "old" / "P1" / "img_T0007_cp_masks.tif")
        assert mask_pair_loader(tmp_path / "old", tmp_path / "new")("P1", 7) is None

    def test_mismatched_shapes_are_refused(self, tmp_path):
        """Different grids cannot be compared voxel for voxel."""
        _write(tmp_path / "old" / "P1" / "img_T0007_cp_masks.tif", shape=(2, 6, 6))
        _write(tmp_path / "new" / "P1" / "img_T0007_cp_masks.tif", shape=(2, 8, 8))
        assert mask_pair_loader(tmp_path / "old", tmp_path / "new")("P1", 7) is None

    def test_an_unreadable_file_does_not_stop_the_rest(self, tmp_path):
        _write(tmp_path / "old" / "P1" / "img_T0007_cp_masks.tif")
        bad = tmp_path / "new" / "P1" / "img_T0007_cp_masks.tif"
        bad.parent.mkdir(parents=True, exist_ok=True)
        bad.write_bytes(b"not a tiff")
        assert mask_pair_loader(tmp_path / "old", tmp_path / "new")("P1", 7) is None


@pytest.mark.unit
class TestSceneTokenMatching:
    """A scene id must match as a whole token, not a substring.

    Found by CodeRabbit: "S1" is a substring of "S10", so a flat-layout lookup
    for scene S1 returned S10's mask and would transfer one scene's annotations
    onto another scene's objects — silently, with plausible ids.
    """

    def test_s1_does_not_match_s10(self, tmp_path):
        _write(tmp_path / "S10_T0001_cp_masks.tif")
        assert find_mask_file(tmp_path, "S1", 1) is None

    def test_s1_still_matches_its_own_file(self, tmp_path):
        _write(tmp_path / "S1_T0001_cp_masks.tif")
        assert find_mask_file(tmp_path, "S1", 1).name == "S1_T0001_cp_masks.tif"

    def test_the_right_file_wins_when_both_exist(self, tmp_path):
        _write(tmp_path / "S10_T0001_cp_masks.tif")
        _write(tmp_path / "S1_T0001_cp_masks.tif")
        assert find_mask_file(tmp_path, "S10", 1).name == "S10_T0001_cp_masks.tif"
        assert find_mask_file(tmp_path, "S1", 1).name == "S1_T0001_cp_masks.tif"

    # The timepoint token is always "_T0001", so only the separator around the
    # SCENE varies here — a name with "-T0001" fails the timepoint check first
    # and would test nothing about scene matching.
    @pytest.mark.parametrize("name", ["P1_T0001.tif", "exp-P1_T0001.tif", "exp.P1_T0001.tif", "run P1_T0001.tif"])
    def test_common_separators_are_token_boundaries(self, tmp_path, name):
        _write(tmp_path / name)
        assert find_mask_file(tmp_path, "P1", 1) is not None

    def test_a_scene_embedded_in_a_longer_word_is_not_a_match(self, tmp_path):
        _write(tmp_path / "PLATE1_T0001.tif")
        assert find_mask_file(tmp_path, "ATE1", 1) is None
