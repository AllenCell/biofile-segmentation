"""Intensity appearance term: a near-tie the masks cannot break, resolved by the image.

Scene (one z-plane band, voxels isotropic): frame 0 has nuclei A and B of equal size, frame 1
has one nucleus C between them, 2 voxels nearer A. With search radius 100 that is a geometric
margin of 0.02 -- a near-tie. C's intensity (mean and spread) matches B, not A. Two bystanders
D and E, identical in both frames, give each frame the spread the term is normalised by.
"""

import json
from pathlib import Path

import numpy as np
import pytest
import tifffile

from bfs2.tracking import cost_functions, nucleus_tracker
from bfs2.tracking.cost_functions import APPEARANCE_CAP, add_appearance_cost, appearance_cost_matrix
from bfs2.tracking.file_utils import (
    _folders_under,
    _routes_under,
    default_intensity_image_folder,
    intensity_volumes_in,
    match_intensity_images,
)
from bfs2.tracking.nucleus_tracker import Nucleus, NucleusTracker, extract_nuclei_from_mask

SHAPE = (4, 64, 64)
# label: (x0, y0, mean, std) -- every nucleus is a 4 x 8 x 8 box at z 0..3
FRAME0 = {1: (10, 10, 100.0, 10.0), 2: (30, 10, 200.0, 20.0), 3: (10, 45, 150.0, 5.0), 4: (40, 45, 120.0, 15.0)}
FRAME1 = {1: (19, 10, 200.0, 20.0), 3: (10, 45, 150.0, 5.0), 4: (40, 45, 120.0, 15.0)}
A, B, C = 1, 2, 1  # label ids: A and B in frame 0, C in frame 1


def _frame(spec: dict, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    mask = np.zeros(SHAPE, dtype=np.uint16)
    image = np.full(SHAPE, 10.0, dtype=np.float32)
    for label, (x0, y0, mean, std) in spec.items():
        box = (slice(0, 4), slice(y0, y0 + 8), slice(x0, x0 + 8))
        mask[box] = label
        values = rng.standard_normal(mask[box].shape)
        image[box] = mean + std * (values - values.mean()) / values.std()
    return mask, image


def _nucleus(mean, std):
    n = Nucleus(1, None, 0, (0.0, 0.0, 0.0), 10)
    n.intensity_mean, n.intensity_std = mean, std
    return n


def _link_of_c(appearance_weight: float, with_images: bool = True) -> int:
    tracker = NucleusTracker(
        search_radius=100.0,
        enable_mitosis=False,
        enable_gap_closing=False,
        global_window=0,
        max_jump_factor=10.0,
        z_scale=1.0,
        dist_weight_in_cost=0.1,
        size_weight=0.0,
        enable_division_splitting=False,
        appearance_weight=appearance_weight,
    )
    for t, spec in enumerate((FRAME0, FRAME1)):
        mask, image = _frame(spec, seed=t)
        nuclei = extract_nuclei_from_mask(mask, t, intensity=image if with_images else None)
        tracker.add_timepoint(t, nuclei, mask)
        tracker.track_timepoint(t)
    by_label = {
        (n.timepoint, n.label_id): n.track_id for n in [*tracker.timepoint_nuclei[0], *tracker.timepoint_nuclei[1]]
    }
    c_track = by_label[(1, C)]
    assert c_track in (by_label[(0, A)], by_label[(0, B)])
    return A if c_track == by_label[(0, A)] else B


@pytest.mark.unit
def test_tracker_near_tie_links_the_intensity_consistent_nucleus():
    assert _link_of_c(0.03) == B


@pytest.mark.unit
def test_tracker_near_tie_without_appearance_links_the_nearer_nucleus():
    assert _link_of_c(0.0) == A
    assert _link_of_c(0.03, with_images=False) == A


@pytest.mark.unit
def test_tracker_rejects_negative_or_nonfinite_appearance_weight():
    for bad in (-0.1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="appearance_weight"):
            NucleusTracker(appearance_weight=bad)


@pytest.mark.unit
@pytest.mark.parametrize("use_gpu", [False, pytest.param(True, marks=pytest.mark.gpu)])
def test_extract_nuclei_from_mask_measures_intensity_mean_and_std(monkeypatch, use_gpu):
    if use_gpu:
        pytest.importorskip("cupy")
        if not nucleus_tracker.USE_GPU:
            pytest.skip("no usable GPU")
    monkeypatch.setattr(nucleus_tracker, "USE_GPU", use_gpu)
    mask, image = _frame(FRAME0, seed=0)
    nuclei = {n.label_id: n for n in extract_nuclei_from_mask(mask, 0, intensity=image)}
    for label, (_x0, _y0, mean, std) in FRAME0.items():
        assert nuclei[label].intensity_mean == pytest.approx(mean, rel=1e-5)
        assert nuclei[label].intensity_std == pytest.approx(std, rel=1e-4)
    assert all(n.intensity_mean is None for n in extract_nuclei_from_mask(mask, 0))


@pytest.mark.unit
def test_extract_nuclei_from_mask_refuses_a_mismatched_intensity_image():
    mask, image = _frame(FRAME0, seed=0)
    with pytest.raises(ValueError, match="does not match mask shape"):
        extract_nuclei_from_mask(mask, 0, intensity=image[:, :32])


@pytest.mark.unit
def test_appearance_cost_matrix_is_scale_free_and_capped():
    prev = [_nucleus(100, 10), _nucleus(200, 20), _nucleus(150, 5), _nucleus(120, 15)]
    curr = [_nucleus(200, 20), _nucleus(150, 5), _nucleus(120, 15)]
    costs = appearance_cost_matrix(prev, curr, 0.03)
    assert costs.shape == (4, 3)
    assert costs[1, 0] == pytest.approx(0.0)
    assert costs.max() == pytest.approx(0.03 * APPEARANCE_CAP)
    scaled = appearance_cost_matrix(
        [_nucleus(10 * n.intensity_mean, 10 * n.intensity_std) for n in prev],
        [_nucleus(10 * n.intensity_mean, 10 * n.intensity_std) for n in curr],
        0.03,
    )
    np.testing.assert_allclose(scaled, costs, rtol=1e-5)


@pytest.mark.unit
def test_appearance_cost_matrix_is_off_when_it_cannot_apply():
    prev = [_nucleus(100, 10), _nucleus(200, 20), _nucleus(150, 5)]
    curr = [_nucleus(200, 20), _nucleus(150, 5), _nucleus(120, 15)]
    assert appearance_cost_matrix(prev, curr, 0.0) is None
    assert appearance_cost_matrix(prev[:2], curr, 0.03) is None  # too few to measure a spread
    assert appearance_cost_matrix([*prev[:2], Nucleus(3, None, 0, (0, 0, 0), 5)], curr, 0.03) is None
    flat = [_nucleus(100, 10), _nucleus(100, 10), _nucleus(100, 10)]
    assert appearance_cost_matrix(flat, flat, 0.03) is None  # zero spread


@pytest.mark.unit
def test_add_appearance_cost_leaves_no_link_entries_alone():
    cost = np.array([[0.4, 2.0], [2.0, 0.5]], dtype=np.float32)
    add_appearance_cost(cost, np.full((2, 2), 0.03, dtype=np.float32), 2.0)
    np.testing.assert_allclose(cost, [[0.43, 2.0], [2.0, 0.53]])
    assert add_appearance_cost(cost, None, 2.0) is cost


@pytest.mark.gpu
def test_gpu_overlap_hungarian_applies_the_appearance_term():
    from bfs2.tracking import iou_matching

    if not iou_matching.GPU_HUNGARIAN_AVAILABLE:
        pytest.skip("no usable GPU")
    masks, nuclei = [], []
    for t, spec in enumerate((FRAME0, FRAME1)):
        mask, image = _frame(spec, seed=t)
        masks.append(mask)
        nuclei.append(extract_nuclei_from_mask(mask, t, intensity=image))
    appearance = cost_functions.appearance_cost_matrix(nuclei[0], nuclei[1], 0.03)
    for n in nuclei[0]:
        n.track_id = n.label_id
    tracks = {n.label_id: [n] for n in nuclei[0]}
    _, _, cost, row_to_curr = iou_matching.gpu_overlap_hungarian(
        masks[0],
        masks[1],
        nuclei[0],
        nuclei[1],
        100.0,
        0.1,
        lambda p, c: True,
        tracks,
        {},
        [10],
        appearance_costs=appearance,
    )
    b_row = next(i for i, n in enumerate(nuclei[0]) if n.label_id == B)
    assert nuclei[1][row_to_curr[b_row]].label_id == C


def _write_project(root: Path) -> Path:
    """A BFS project: preprocessed/Raw/<scene>/<stem>.tif segmented into segmented/Raw_3d_flow."""
    masks_dir = root / "segmented" / "Raw_3d_flow"
    for t, spec in enumerate((FRAME0, FRAME1)):
        mask, image = _frame(spec, seed=t)
        stem = f"plate_S0_C0_T{t:04d}"
        for folder, name, data in (
            (masks_dir / "plate_S0", f"{stem}_cp_masks.tif", mask),
            (root / "preprocessed" / "Raw" / "plate_S0", f"{stem}.tif", image),
        ):
            folder.mkdir(parents=True, exist_ok=True)
            tifffile.imwrite(folder / name, data, photometric="minisblack")
    (root / "preprocessed" / "Raw_Denoised").mkdir()  # a sibling that does not prefix the masks
    return masks_dir


@pytest.mark.unit
def test_default_intensity_image_folder_follows_the_project_layout(tmp_path):
    masks_dir = _write_project(tmp_path)
    assert default_intensity_image_folder(masks_dir) == tmp_path / "preprocessed" / "Raw"
    assert default_intensity_image_folder(masks_dir / "plate_S0") == tmp_path / "preprocessed" / "Raw"
    assert default_intensity_image_folder(tmp_path / "elsewhere") is None


@pytest.mark.unit
def test_match_intensity_images_by_stem_then_by_scene_channel_timepoint(tmp_path):
    images = tmp_path / "img"
    (images / "plate_S0").mkdir(parents=True)
    (images / "plate_S1").mkdir()
    for name in ("plate_C0_T0000.tif", "plate_S0_C0_T0001.tif", "plate_S0_C1_T0001.tif"):
        tifffile.imwrite(images / "plate_S0" / name, np.zeros((2, 2), np.uint8))
    tifffile.imwrite(images / "plate_S1" / "plate_S1_C0_T0001.tif", np.zeros((2, 2), np.uint8))
    masks = [
        tmp_path / "seg" / "plate_S0" / "plate_S0_C0_T0000_cp_masks.tif",  # segmentation added the scene token
        tmp_path / "seg" / "plate_S0" / "plate_S0_C0_T0001_cp_masks.tif",
        tmp_path / "seg" / "plate_S0" / "plate_S0_C0_T0002_cp_masks.tif",  # no image
    ]
    matches = match_intensity_images(masks, images)
    assert matches == {
        str(masks[0]): images / "plate_S0" / "plate_C0_T0000.tif",
        str(masks[1]): images / "plate_S0" / "plate_S0_C0_T0001.tif",
    }


def _symlink_dir_or_skip(link: Path, target: Path) -> None:
    try:
        link.symlink_to(target, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("this platform or account cannot create symlinks")


@pytest.mark.unit
def test_intensity_images_are_found_in_a_symlinked_scene_folder(tmp_path):
    """A scene folder that is a link (to another disk, say) still supplies its volumes."""
    elsewhere = tmp_path / "other_disk" / "plate_S0"
    elsewhere.mkdir(parents=True)
    tifffile.imwrite(elsewhere / "plate_S0_C0_T0001.tif", np.zeros((2, 2), np.uint8))
    images = tmp_path / "img"
    images.mkdir()
    _symlink_dir_or_skip(images / "plate_S0", elsewhere)
    mask = tmp_path / "seg" / "plate_S0" / "plate_S0_C0_T0001_cp_masks.tif"
    image = images / "plate_S0" / "plate_S0_C0_T0001.tif"
    assert match_intensity_images([mask], images) == {str(mask): image}
    assert intensity_volumes_in(images) == [image]


@pytest.mark.unit
def test_intensity_image_search_does_not_follow_a_link_back_to_a_parent(tmp_path):
    """A link that leads back up the tree would list every volume again at each level."""
    images = tmp_path / "img"
    (images / "plate_S0").mkdir(parents=True)
    image = images / "plate_S0" / "plate_S0_C0_T0001.tif"
    tifffile.imwrite(image, np.zeros((2, 2), np.uint8))
    _symlink_dir_or_skip(images / "plate_S0" / "loop", images)
    mask = tmp_path / "seg" / "plate_S0" / "plate_S0_C0_T0001_cp_masks.tif"
    assert [Path(folder) for folder, *_ in _folders_under(images)] == [images, images / "plate_S0"]
    assert [route.path for route in _routes_under(images)] == [image]
    assert match_intensity_images([mask], images) == {str(mask): image}
    assert intensity_volumes_in(images) == [image]


@pytest.mark.unit
def test_intensity_image_search_does_not_circle_through_a_linked_scene_folder(tmp_path):
    """A linked scene folder that links back to the image folder is listed once.

    Its real parent is the other disk, so the way back is not one of its own parents;
    listed again at every level, the volume had several candidates and matched nothing.
    """
    elsewhere = tmp_path / "other_disk" / "plate_S0"
    elsewhere.mkdir(parents=True)
    tifffile.imwrite(elsewhere / "plate_S0_C0_T0001.tif", np.zeros((2, 2), np.uint8))
    images = tmp_path / "img"
    images.mkdir()
    _symlink_dir_or_skip(images / "plate_S0", elsewhere)
    _symlink_dir_or_skip(elsewhere / "back", images)
    mask = tmp_path / "seg" / "plate_S0" / "plate_S0_C0_T0001_cp_masks.tif"
    image = images / "plate_S0" / "plate_S0_C0_T0001.tif"
    assert [Path(folder) for folder, *_ in _folders_under(images)] == [images, images / "plate_S0"]
    assert [route.path for route in _routes_under(images)] == [image]
    assert match_intensity_images([mask], images) == {str(mask): image}
    assert intensity_volumes_in(images) == [image]


@pytest.mark.unit
def test_a_linked_copy_of_a_scene_folder_leaves_its_image_matched(tmp_path):
    """A mask whose image is in a real folder keeps it when a link to that folder sits beside it.

    Entering the link reaches the volume a second time under a folder of the same name; as two
    candidates it matched nothing, where the search that skipped links had matched it. It is
    one file, and the route that enters no link is the one returned.
    """
    images = tmp_path / "img"
    (images / "plate_S0").mkdir(parents=True)
    (images / "archive").mkdir()
    image = images / "plate_S0" / "plate_S0_C0_T0001.tif"
    tifffile.imwrite(image, np.zeros((2, 2), np.uint8))
    _symlink_dir_or_skip(images / "archive" / "plate_S0", images / "plate_S0")
    mask = tmp_path / "seg" / "plate_S0" / "plate_S0_C0_T0001_cp_masks.tif"
    assert match_intensity_images([mask], images) == {str(mask): image}
    assert intensity_volumes_in(images) == [image]


@pytest.mark.unit
def test_real_and_linked_scene_folders_are_both_matched_in_mask_order(tmp_path):
    """One scene in a real folder, one in a linked folder: each mask gets its own image."""
    elsewhere = tmp_path / "other_disk" / "plate_S1"
    elsewhere.mkdir(parents=True)
    tifffile.imwrite(elsewhere / "plate_S1_C0_T0001.tif", np.zeros((2, 2), np.uint8))
    images = tmp_path / "img"
    (images / "plate_S0").mkdir(parents=True)
    tifffile.imwrite(images / "plate_S0" / "plate_S0_C0_T0001.tif", np.zeros((2, 2), np.uint8))
    _symlink_dir_or_skip(images / "plate_S1", elsewhere)
    linked_mask = tmp_path / "seg" / "plate_S1" / "plate_S1_C0_T0001_cp_masks.tif"
    real_mask = tmp_path / "seg" / "plate_S0" / "plate_S0_C0_T0001_cp_masks.tif"
    matches = match_intensity_images([linked_mask, real_mask], images)
    assert list(matches.items()) == [
        (str(linked_mask), images / "plate_S1" / "plate_S1_C0_T0001.tif"),
        (str(real_mask), images / "plate_S0" / "plate_S0_C0_T0001.tif"),
    ]
    assert intensity_volumes_in(images) == [
        images / "plate_S0" / "plate_S0_C0_T0001.tif",
        images / "plate_S1" / "plate_S1_C0_T0001.tif",
    ]


@pytest.mark.unit
def test_a_mask_in_a_linked_scene_is_not_given_the_real_scene_s_image(tmp_path):
    """Two scenes whose volumes share a file name: the folder name decides, linked or not.

    With the linked scene unseen, the real scene's volume was the only candidate and was
    accepted for the other scene's mask.
    """
    elsewhere = tmp_path / "other_disk" / "plate_S1"
    elsewhere.mkdir(parents=True)
    tifffile.imwrite(elsewhere / "sample_C0_T0001.tif", np.ones((2, 2), np.uint8))
    images = tmp_path / "img"
    (images / "plate_S0").mkdir(parents=True)
    tifffile.imwrite(images / "plate_S0" / "sample_C0_T0001.tif", np.zeros((2, 2), np.uint8))
    _symlink_dir_or_skip(images / "plate_S1", elsewhere)
    masks = [tmp_path / "seg" / scene / "sample_C0_T0001_cp_masks.tif" for scene in ("plate_S0", "plate_S1")]
    assert match_intensity_images(masks, images) == {
        str(masks[0]): images / "plate_S0" / "sample_C0_T0001.tif",
        str(masks[1]): images / "plate_S1" / "sample_C0_T0001.tif",
    }


@pytest.mark.unit
def test_scene_folders_that_link_to_other_folders_of_the_image_folder_name_their_scenes(tmp_path):
    """``plate_S0 -> raw_A`` and ``plate_S1 -> raw_B``: the link names are the scene names.

    Both volumes share a file name, so only a folder named like the mask's scene tells them
    apart; with the links unseen neither mask had an image.
    """
    images = tmp_path / "img"
    for raw, value in (("raw_A", 0), ("raw_B", 1)):
        (images / raw).mkdir(parents=True)
        tifffile.imwrite(images / raw / "sample_C0_T0001.tif", np.full((2, 2), value, np.uint8))
    _symlink_dir_or_skip(images / "plate_S0", images / "raw_A")
    _symlink_dir_or_skip(images / "plate_S1", images / "raw_B")
    masks = [tmp_path / "seg" / scene / "sample_C0_T0001_cp_masks.tif" for scene in ("plate_S0", "plate_S1")]
    assert match_intensity_images(masks, images) == {
        str(masks[0]): images / "plate_S0" / "sample_C0_T0001.tif",
        str(masks[1]): images / "plate_S1" / "sample_C0_T0001.tif",
    }
    assert intensity_volumes_in(images) == [
        images / "raw_A" / "sample_C0_T0001.tif",
        images / "raw_B" / "sample_C0_T0001.tif",
    ]


@pytest.mark.unit
def test_two_links_to_one_scene_folder_are_one_image(tmp_path):
    """Two routes to one file are not two candidates; the first route by path is returned."""
    elsewhere = tmp_path / "other_disk" / "plate_S0"
    elsewhere.mkdir(parents=True)
    tifffile.imwrite(elsewhere / "plate_S0_C0_T0001.tif", np.zeros((2, 2), np.uint8))
    images = tmp_path / "img"
    for name in ("a", "b"):
        (images / name).mkdir(parents=True)
        _symlink_dir_or_skip(images / name / "plate_S0", elsewhere)
    mask = tmp_path / "seg" / "plate_S0" / "plate_S0_C0_T0001_cp_masks.tif"
    image = images / "a" / "plate_S0" / "plate_S0_C0_T0001.tif"
    assert match_intensity_images([mask], images) == {str(mask): image}
    assert intensity_volumes_in(images) == [image]


@pytest.mark.unit
def test_a_linked_folder_that_names_no_scene_does_not_unmatch_a_mask(tmp_path):
    """A linked folder holding another volume of the same name, and no folder named like the mask's.

    Nothing says the linked volume is meant, so the mask keeps the image it had before links
    were searched: the one in the folder that is not a link.
    """
    elsewhere = tmp_path / "other_disk" / "old"
    elsewhere.mkdir(parents=True)
    tifffile.imwrite(elsewhere / "sample_C0_T0001.tif", np.ones((2, 2), np.uint8))
    images = tmp_path / "img"
    (images / "scene").mkdir(parents=True)
    image = images / "scene" / "sample_C0_T0001.tif"
    tifffile.imwrite(image, np.zeros((2, 2), np.uint8))
    _symlink_dir_or_skip(images / "other", elsewhere)
    mask = tmp_path / "seg" / "unrelated" / "sample_C0_T0001_cp_masks.tif"
    assert match_intensity_images([mask], images) == {str(mask): image}


@pytest.mark.unit
def test_a_linked_folder_of_another_name_does_not_replace_a_mask_s_image(tmp_path):
    """The scene folder's image stays, though a linked ``archive`` holds a file with the mask's stem.

    The mask carries a scene token its image does not, so the image is found by scene folder,
    channel and timepoint. A file that matches the stem exactly in a linked folder not named
    like the scene is no reason to take that one instead.
    """
    elsewhere = tmp_path / "other_disk" / "old"
    elsewhere.mkdir(parents=True)
    tifffile.imwrite(elsewhere / "sample_S0_C0_T0001.tif", np.ones((2, 2), np.uint8))
    images = tmp_path / "img"
    (images / "plate_S0").mkdir(parents=True)
    image = images / "plate_S0" / "sample_C0_T0001.tif"
    tifffile.imwrite(image, np.zeros((2, 2), np.uint8))
    _symlink_dir_or_skip(images / "archive", elsewhere)
    mask = tmp_path / "seg" / "plate_S0" / "sample_S0_C0_T0001_cp_masks.tif"
    assert match_intensity_images([mask], images) == {str(mask): image}


@pytest.mark.unit
def test_a_mask_whose_scene_folders_disagree_gets_no_image_from_another_scene(tmp_path):
    """Two linked folders named like the mask's scene hold different files of its name.

    Which is meant cannot be told, and the only other candidate is another scene's volume,
    which the search that skipped links had given the mask.
    """
    images = tmp_path / "img"
    (images / "plate_S0").mkdir(parents=True)
    tifffile.imwrite(images / "plate_S0" / "sample_C0_T0001.tif", np.zeros((2, 2), np.uint8))
    for name, value in (("a", 1), ("b", 2)):
        elsewhere = tmp_path / "other_disk" / name
        elsewhere.mkdir(parents=True)
        tifffile.imwrite(elsewhere / "sample_C0_T0001.tif", np.full((2, 2), value, np.uint8))
        (images / name).mkdir()
        _symlink_dir_or_skip(images / name / "plate_S1", elsewhere)
    masks = [tmp_path / "seg" / scene / "sample_C0_T0001_cp_masks.tif" for scene in ("plate_S0", "plate_S1")]
    assert match_intensity_images(masks, images) == {str(masks[0]): images / "plate_S0" / "sample_C0_T0001.tif"}


@pytest.mark.unit
def test_params_csv_keys_reach_the_tracking_request(tmp_path):
    from bfs2.adapters import tracking_tuning_params_from_csv
    from bfs2.adapters.params_adapter import params_to_tracking_request

    csv = {"track_appearance_weight": "0.05", "track_intensity_image_folder": "/data/pre", "anisotropy_ratio": "1"}
    request = params_to_tracking_request(csv, tmp_path / "m", tmp_path / "o", "C0")
    assert request.appearance_weight == pytest.approx(0.05)
    assert request.intensity_image_folder == "/data/pre"
    assert tracking_tuning_params_from_csv(csv)["appearance_weight"] == pytest.approx(0.05)
    assert tracking_tuning_params_from_csv({})["appearance_weight"] == pytest.approx(0.03)


@pytest.mark.unit
def test_tracking_request_rejects_a_negative_appearance_weight(tmp_path):
    from bfs2.types.requests import TrackingRequest

    with pytest.raises(ValueError, match="appearance_weight"):
        TrackingRequest(masks_dir=tmp_path, output_dir=tmp_path / "o", appearance_weight=-1.0)


def _run_app_tracking(masks_dir: Path, out: Path, **overrides) -> dict:
    from bfs2.api import run_tracking
    from bfs2.types.requests import TrackingRequest

    request = TrackingRequest(
        masks_dir=masks_dir,
        output_dir=out,
        search_radius=100.0,
        anisotropy_ratio=1.0,
        max_jump_factor=10.0,
        dist_weight_in_cost=0.1,
        size_weight=0.0,
        global_window=0,
        gap_closing=False,
        allow_division=False,
        split_on_outlier_step=False,
        use_gpu=False,
        num_workers=1,
        voxel_xy_um=1.0,
        voxel_z_um=1.0,
        **overrides,
    )
    result = run_tracking(request)
    assert result.success, result.error_message
    (tracks_json,) = out.rglob("tracking_data.json")
    return json.loads(tracks_json.read_text(encoding="utf-8"))["tracks"]


def _c_follows(tracks: dict) -> int:
    """The frame-0 label whose track continues into frame 1 at C's centroid (x ~ 22.5)."""
    for entries in tracks.values():
        if len(entries) == 2:
            first = entries[0]
            x0 = float(first["centroid"][2] if "centroid" in first else first["x"])
            if 12 < x0 < 36 and abs(x0 - 13.5) < 1:
                return A
            if 12 < x0 < 36 and abs(x0 - 33.5) < 1:
                return B
    raise AssertionError(f"no two-frame track through C in {tracks}")


@pytest.mark.integration
def test_app_tracking_uses_the_project_preprocessed_images_by_default(tmp_path):
    masks_dir = _write_project(tmp_path)
    assert _c_follows(_run_app_tracking(masks_dir, tmp_path / "tracked" / "on")) == B
    assert _c_follows(_run_app_tracking(masks_dir, tmp_path / "tracked" / "off", appearance_weight=0.0)) == A


@pytest.mark.unit
def test_unreadable_or_mismatched_intensity_image_costs_the_frame_only_the_term(tmp_path, caplog):
    from bfs2.tracking.orchestrator import process_position_group

    file_list, images = [], {}
    for t, spec in enumerate((FRAME0, FRAME1)):
        mask, _image = _frame(spec, seed=t)
        path = tmp_path / f"plate_S0_C0_T{t:04d}_cp_masks.tif"
        tifffile.imwrite(path, mask, photometric="minisblack")
        file_list.append((str(path), t))
    tifffile.imwrite(tmp_path / "small.tif", np.zeros((2, 8, 8), np.uint16), photometric="minisblack")
    images[file_list[0][0]] = tmp_path / "missing.tif"
    images[file_list[1][0]] = tmp_path / "small.tif"

    result = process_position_group(
        ("S0", "C0"),
        file_list,
        tmp_path / "out",
        {
            "intensity_images": images,
            "appearance_weight": 0.03,
            "save_tracked_masks": False,
            "write_outputs": False,
            "z_scale": 1.0,
            "voxel_xy_um": 1.0,
            "voxel_z_um": 1.0,
        },
    )
    assert result["files_processed"] == 2
    assert "Cannot read intensity image" in caplog.text
    assert "no appearance term for this frame" in caplog.text


@pytest.mark.unit
@pytest.mark.parametrize(("shape", "refused"), [((64, 4, 64), True), ((1, *SHAPE), False)])
def test_an_intensity_image_is_reshaped_only_across_singleton_axes(tmp_path, caplog, shape, refused):
    """An image of the mask's size laid out differently would reshape into scrambled statistics."""
    from bfs2.tracking.orchestrator import process_position_group

    file_list, images = [], {}
    for t, spec in enumerate((FRAME0, FRAME1)):
        mask, _image = _frame(spec, seed=t)
        path = tmp_path / f"plate_S0_C0_T{t:04d}_cp_masks.tif"
        tifffile.imwrite(path, mask, photometric="minisblack")
        file_list.append((str(path), t))
        images[str(path)] = tmp_path / f"image_T{t}.tif"
        tifffile.imwrite(images[str(path)], np.zeros(shape, np.uint16), photometric="minisblack")

    result = process_position_group(
        ("S0", "C0"),
        file_list,
        tmp_path / "out",
        {
            "intensity_images": images,
            "appearance_weight": 0.03,
            "save_tracked_masks": False,
            "write_outputs": False,
            "z_scale": 1.0,
            "voxel_xy_um": 1.0,
            "voxel_z_um": 1.0,
        },
    )
    assert result["files_processed"] == 2
    assert ("no appearance term for this frame" in caplog.text) is refused
