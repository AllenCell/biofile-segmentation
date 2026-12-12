"""Simulated dim transmitted light for label-free training and held-out copies (labelfree_noise_aug)."""

from __future__ import annotations

import math
import shlex
from pathlib import Path

import numpy as np
import pytest
import tifffile

from bfs2.preprocessing.label_free_z_resample import resample_z
from bfs2.training import labelfree_noise_aug as na
from bfs2.training.labelfree_recipe import build_train_labelfree_command
from bfs2.training.labelfree_trainer import LFSourcePair, holdout_copy_sets, write_epoch_losses
from bfs2.types.requests import LabelFreeTrainingRequest

CAM = na.Camera(offset=101.5, gain=4.4, read_noise=2.1)
OFF, G, SR = CAM
CAM_TEXT = "101.5,4.4,2.1"


@pytest.fixture
def torch():
    """torch, or a skip: the CI environment has none, and only the training-time tile dimming needs it."""
    return pytest.importorskip("torch")


def _gen(torch, seed=0):
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    return g


def _native(shape=(8, 64, 64), seed=1):
    """A structured raw TL stack: smooth background ~3000-12000 counts plus a few dark pixels below the offset."""
    rng = np.random.default_rng(seed)
    z, y, x = np.meshgrid(*[np.linspace(0, 1, s) for s in shape], indexing="ij")
    v = 3000 + 9000 * (0.5 + 0.5 * np.sin(6 * x + 3 * y) * np.cos(4 * z)) + rng.normal(0, 150, shape)
    v[0, 0, :5] = 50  # below the offset: dimmed to read noise only
    return np.clip(np.rint(v), 0, 65535).astype(np.uint16)


def _model_input(native):
    return np.clip(np.rint(resample_z(native, 2 * native.shape[0])), 0, 65535).astype(np.uint16)


@pytest.mark.unit
def test_parse_camera_takes_three_measured_values():
    assert na.parse_camera((101.5, 4.4, 2.1)) == CAM
    with pytest.raises(ValueError, match="three values"):
        na.parse_camera((101.5, 4.4))
    nan, inf = float("nan"), float("inf")
    for bad in [(-1, 4.4, 2.1), (101.5, 0, 2.1), (101.5, 4.4, -0.1), (101.5, nan, 2.1), (101.5, 4.4, inf)]:
        with pytest.raises(ValueError, match="gain > 0"):
            na.parse_camera(bad)


@pytest.mark.unit
def test_dim_factor_for_mean_brings_the_mid_plane_to_the_target():
    raw = np.full((5, 8, 8), 100, np.uint16)
    raw[2] = 10101  # the mid-plane, Z // 2
    assert na.dim_factor_for_mean(raw, 1101.5, CAM) == pytest.approx(1000 / 9999.5)
    for target in (50.0, 20000.0):  # below the camera offset; above the recorded level
        with pytest.raises(ValueError, match="dimming only removes light"):
            na.dim_factor_for_mean(raw, target, CAM)


@pytest.mark.unit
@pytest.mark.parametrize("f", [0.025, 1.0])
def test_dim_volume_mean_scales_by_f_and_variance_is_shot_plus_read_noise(f):
    raw = np.full((4, 500, 500), 5000, np.uint16)
    raw[0, 0, :10] = 40  # below the offset: the offset plus read noise only
    y = na.dim_volume(raw, f, np.random.default_rng(0), CAM)
    assert y.dtype == np.uint16 and y.shape == raw.shape
    lit = y[1:].astype(np.float64)
    var_want = G * f * (5000 - OFF) + SR**2 + 1 / 12  # shot + read noise + rounding
    assert lit.mean() == pytest.approx(OFF + f * (5000 - OFF), abs=5 * math.sqrt(var_want / lit.size))
    assert lit.var() == pytest.approx(var_want, rel=0.02)
    assert abs(float(y[0, 0, :10].mean()) - OFF) < 5 * SR / math.sqrt(10)


@pytest.mark.unit
def test_dim_volume_is_fixed_by_its_generator():
    raw = _native()
    a = na.dim_volume(raw, 0.1, np.random.default_rng([7, 1, 4]), CAM)
    assert np.array_equal(a, na.dim_volume(raw, 0.1, np.random.default_rng([7, 1, 4]), CAM))
    assert not np.array_equal(a, na.dim_volume(raw, 0.1, np.random.default_rng([7, 2, 4]), CAM))


@pytest.mark.unit
@pytest.mark.parametrize("f", [0.025, 0.1, 1.0])
@pytest.mark.parametrize("x0", [5000.0, 600.0])
def test_dim_counts_mean_scales_by_f_and_variance_is_shot_plus_read_noise(torch, f, x0):
    x = torch.full((2_000_000,), x0)
    y = na.dim_counts(x, f, _gen(torch), CAM)
    mean_want = OFF + f * (x0 - OFF)
    var_want = G * f * (x0 - OFF) + SR**2
    se = math.sqrt(var_want / x.numel())
    assert abs(float(y.mean()) - mean_want) < 5 * se
    assert float(y.var()) == pytest.approx(var_want, rel=0.01)


@pytest.mark.unit
def test_dim_counts_below_the_offset_is_offset_plus_read_noise(torch):
    y = na.dim_counts(torch.full((1_000_000,), 40.0), 0.5, _gen(torch), CAM)
    assert float(y.mean()) == pytest.approx(OFF, abs=0.02)
    assert float(y.var()) == pytest.approx(SR**2, rel=0.01)


@pytest.mark.unit
@pytest.mark.parametrize("n_in,n_out", [(7, 14), (5, 11), (106, 212)])
def test_z_resample_taps_reproduce_resample_z(n_in, n_out):
    v = np.random.default_rng(0).integers(0, 60000, (n_in, 3, 4)).astype(np.float32)
    lo, hi, w = na.z_resample_taps(n_in, n_out)
    mine = (1 - w)[:, None, None] * v[lo] + w[:, None, None] * v[hi]
    np.testing.assert_allclose(mine, resample_z(v, n_out), rtol=0, atol=1e-2)


@pytest.mark.unit
def test_build_native_stack_refuses_a_stack_that_is_not_the_inputs_source():
    nat = _native()
    model = _model_input(nat)
    na.build_native_stack(nat, model, CAM)  # the true source passes
    other = nat.copy()
    other[3, 10, 10] += 500
    with pytest.raises(ValueError, match="does not resample"):
        na.build_native_stack(other, model, CAM)
    with pytest.raises(ValueError, match="different crops"):
        na.build_native_stack(nat[:, :32], model, CAM)


@pytest.mark.unit
@pytest.mark.parametrize("f", [0.025, 0.2, 1.0])
def test_a_whole_dimmed_volume_is_z_scored_by_the_closed_form_stats(torch, f):
    """dimmed_crop of the full volume: realised mean ~0 and std ~1, as the trainer's per-volume z-score gives."""
    nat = _native((16, 128, 128))
    ns = na.build_native_stack(nat, _model_input(nat), CAM)
    native = torch.from_numpy(nat.astype(np.float32))
    t = na.dimmed_crop(native, ns, (0, 0, 0), (32, 128, 128), f, _gen(torch, 3), CAM)
    assert t.shape == (1, 32, 128, 128)
    assert float(t.mean()) == pytest.approx(0.0, abs=3e-3)
    assert float(t.std()) == pytest.approx(1.0, abs=3e-3)


@pytest.mark.unit
def test_dimmed_volume_stats_of_f1_is_the_input_level_plus_shot_noise():
    nat = _native()
    model = _model_input(nat).astype(np.float64)
    ns = na.build_native_stack(nat, _model_input(nat), CAM)
    mean, std = na.dimmed_volume_stats(ns, 1.0, CAM)
    clipped_low = (model < OFF).mean()
    assert clipped_low < 1e-3
    assert mean == pytest.approx(model.mean(), rel=1e-4)
    assert std > model.std()  # f = 1 still adds the camera's shot noise


@pytest.mark.unit
def test_dimmed_volume_stats_follow_the_camera():
    nat = _native()
    ns = na.build_native_stack(nat, _model_input(nat), CAM)
    _, std = na.dimmed_volume_stats(ns, 0.05, CAM)
    _, std_noisier = na.dimmed_volume_stats(ns, 0.05, na.Camera(OFF, 4 * G, SR))
    assert std_noisier > std  # four times the counts per electron: four times the shot-noise variance


@pytest.mark.unit
def test_dimmed_crop_noise_is_z_correlated_as_resampling_makes_it(torch):
    """Adjacent model-grid planes share native planes, so their added noise correlates (0.6 / 0.9 for 2x)."""
    flat = np.full((16, 64, 64), 8000, np.uint16)
    ns = na.build_native_stack(flat, _model_input(flat), CAM)
    native = torch.from_numpy(flat.astype(np.float32))
    t = na.dimmed_crop(native, ns, (0, 0, 0), (32, 64, 64), 0.05, _gen(torch, 5), CAM)[0]
    d = (t - t.mean()).numpy()
    corr = [float(np.corrcoef(d[i].ravel(), d[i + 1].ravel())[0, 1]) for i in range(1, 30)]
    assert np.mean(corr[0::2]) == pytest.approx(0.6, abs=0.05)
    assert np.mean(corr[1::2]) == pytest.approx(0.9, abs=0.05)


@pytest.mark.unit
def test_dimmed_crop_past_the_stack_is_replicate_padded(torch):
    nat = _native()
    ns = na.build_native_stack(nat, _model_input(nat), CAM)
    native = torch.from_numpy(nat.astype(np.float32))
    t = na.dimmed_crop(native, ns, (-3, 50, 0), (8, 32, 16), 0.1, _gen(torch), CAM)
    assert t.shape == (1, 8, 32, 16)
    assert torch.equal(t[0, 0], t[0, 3])  # z planes before the stack repeat its first plane
    assert torch.equal(t[0, :, 13], t[0, :, 31])  # y rows past the stack repeat its last row


@pytest.mark.unit
def test_apply_noise_aug_dims_each_tile_with_probability_p_and_log_uniform_f(torch):
    from scipy import stats

    nat = _native((4, 16, 16))
    ns = na.build_native_stack(nat, _model_input(nat), CAM)
    native = torch.from_numpy(nat.astype(np.float32))
    roi = (2, 4, 4)
    n = 4000
    coords = [(0, 0, 0)] * n
    x = torch.randn(n, 1, *roi)
    before = x.clone()
    gen = _gen(torch, 7)
    torch_state = torch.random.get_rng_state()
    x, fs = na.apply_noise_aug(x, coords, native, ns, roi, gen, prob=0.5, f_range=(0.025, 1.0), camera=CAM)
    assert torch.equal(torch.random.get_rng_state(), torch_state)  # only its own generator is drawn from
    dimmed = [i for i, f in enumerate(fs) if f is not None]
    assert abs(len(dimmed) / n - 0.5) < 4 * math.sqrt(0.25 / n)  # binomial, 4 sigma
    kept = [i for i, f in enumerate(fs) if f is None]
    assert torch.equal(x[kept], before[kept])
    assert not torch.equal(x[dimmed[0]], before[dimmed[0]])
    log_f = np.log([fs[i] for i in dimmed])
    assert log_f.min() >= math.log(0.025) and log_f.max() <= 0.0
    lo = math.log(0.025)
    assert stats.kstest((log_f - lo) / -lo, "uniform").pvalue > 1e-3


@pytest.mark.unit
def test_apply_noise_aug_is_deterministic_given_its_generator(torch):
    nat = _native((4, 16, 16))
    ns = na.build_native_stack(nat, _model_input(nat), CAM)
    native = torch.from_numpy(nat.astype(np.float32))
    runs = [
        na.apply_noise_aug(
            torch.zeros(6, 1, 2, 4, 4),
            [(1, 2, 3)] * 6,
            native,
            ns,
            (2, 4, 4),
            _gen(torch, 9),
            prob=0.5,
            f_range=(0.025, 1.0),
            camera=CAM,
        )
        for _ in range(2)
    ]
    assert torch.equal(runs[0][0], runs[1][0]) and runs[0][1] == runs[1][1]


@pytest.mark.unit
def test_find_native_file_needs_exactly_one_match(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir(), b.mkdir()
    (a / "s_C3_T0001.tif").write_bytes(b"x")
    assert na.find_native_file(Path("/elsewhere/s_C3_T0001.tif"), [a, b]) == a / "s_C3_T0001.tif"
    (b / "s_C3_T0001.tif").write_bytes(b"x")
    with pytest.raises(FileNotFoundError, match="exactly one"):
        na.find_native_file(Path("s_C3_T0001.tif"), [a, b])
    with pytest.raises(FileNotFoundError, match="found 0"):
        na.find_native_file(Path("s_C3_T0002.tif"), [a, b])


@pytest.mark.unit
def test_load_native_stacks_keys_by_input_path(tmp_path):
    nat = _native((5, 16, 16))
    (tmp_path / "nat").mkdir()
    tifffile.imwrite(str(tmp_path / "nat" / "s_C3_T0001.tif"), nat)
    tifffile.imwrite(str(tmp_path / "s_C3_T0001.tif"), _model_input(nat))
    pair = LFSourcePair(stem="s_T0001", input_path=tmp_path / "s_C3_T0001.tif", target_path=tmp_path / "t.tif")
    got = na.load_native_stacks([pair], [tmp_path / "nat"], CAM)
    assert list(got) == [pair.input_path] and got[pair.input_path].n_out == 10


def _request(tmp_path, **kw):
    base = {"project_dirs": [tmp_path / "p"], "base_ckpt": tmp_path / "pad_mit50.ckpt", "output_dir": tmp_path / "o"}
    return LabelFreeTrainingRequest(**base, **kw)


@pytest.mark.unit
def test_request_noise_aug_is_off_by_default_and_validated(tmp_path):
    r = _request(tmp_path)
    assert r.noise_aug is False and r.noise_aug_camera is None and r.holdout_copy_dirs == []
    on = {"noise_aug": True, "noise_aug_native_dirs": [tmp_path], "noise_aug_camera": CAM}
    assert _request(tmp_path, **on).noise_aug_camera == tuple(CAM)
    with pytest.raises(ValueError, match="noise_aug_native_dirs"):
        _request(tmp_path, noise_aug=True, noise_aug_camera=CAM)
    with pytest.raises(ValueError, match="noise_aug_camera"):  # a camera is measured: there is no default
        _request(tmp_path, noise_aug=True, noise_aug_native_dirs=[tmp_path])
    with pytest.raises(ValueError, match="three values"):
        _request(tmp_path, noise_aug_camera=(101.5, 4.4))
    with pytest.raises(ValueError, match="f_range"):
        _request(tmp_path, **on, noise_aug_f_range=(0.0, 1.0))
    with pytest.raises(ValueError, match="noise_aug_prob"):
        _request(tmp_path, **on, noise_aug_prob=0.0)
    with pytest.raises(ValueError, match="lo, hi"):
        _request(tmp_path, noise_aug_f_range=(0.5,))
    # It dims the grid tile of one frame: refused where the trainer has neither, before anything is staged.
    with pytest.raises(ValueError, match="patch_sampling='tile' and temporal_context 0"):
        _request(tmp_path, **on, temporal_context=1)
    with pytest.raises(ValueError, match="patch_sampling='tile' and temporal_context 0"):
        _request(tmp_path, **on, patch_sampling="random")


@pytest.mark.unit
def test_recipe_replays_noise_aug_only_when_used(tmp_path):
    assert "--noise-aug" not in build_train_labelfree_command(_request(tmp_path))
    assert "--holdout-copy-dirs" not in build_train_labelfree_command(_request(tmp_path))
    line = build_train_labelfree_command(
        _request(
            tmp_path,
            noise_aug=True,
            noise_aug_camera=CAM,
            noise_aug_native_dirs=[tmp_path / "n"],
            holdout_copy_dirs=[tmp_path / "c"],
        )
    )
    assert "--noise-aug True --noise-aug-prob 0.5 --noise-aug-f-range 0.025,1.0" in line
    assert f"--noise-aug-camera {CAM_TEXT} " in line
    # Paths are shell-quoted when they need it (a Windows path does: it holds backslashes).
    assert f"--noise-aug-native-dirs {shlex.quote(str(tmp_path / 'n'))}" in line
    assert f"--holdout-copy-dirs {shlex.quote(str(tmp_path / 'c'))}" in line


def _capture_requests(monkeypatch):
    import bfs2.cli as cli

    seen: list[LabelFreeTrainingRequest] = []

    class _Result:
        success = True

    monkeypatch.setattr(cli, "run_labelfree_training", lambda request, **_k: seen.append(request) or _Result())
    monkeypatch.setattr(cli, "_print_result", lambda *a, **k: None)
    return cli, seen


@pytest.mark.unit
@pytest.mark.parametrize("f_range", ["0.025,1.0", (0.025, 1.0)])  # Fire hands a bare 0.025,1.0 over as a tuple
@pytest.mark.parametrize("camera", [CAM_TEXT, tuple(CAM)])
def test_cli_train_labelfree_passes_noise_aug(tmp_path, monkeypatch, f_range, camera):
    cli, seen = _capture_requests(monkeypatch)
    rc = cli.BFS2CLI().train_labelfree(
        dataset_dirs=str(tmp_path),
        init="scratch",
        output_dir=str(tmp_path / "out"),
        noise_aug=True,
        noise_aug_f_range=f_range,
        noise_aug_camera=camera,
        noise_aug_native_dirs=f"{tmp_path}/a,{tmp_path}/b",
        holdout_copy_dirs=f"{tmp_path}/c",
    )
    assert rc == 0
    r = seen[0]
    assert r.noise_aug and r.noise_aug_prob == 0.5 and r.noise_aug_f_range == (0.025, 1.0)
    assert r.noise_aug_camera == tuple(CAM)
    assert r.noise_aug_native_dirs == [tmp_path / "a", tmp_path / "b"] and r.holdout_copy_dirs == [tmp_path / "c"]


@pytest.mark.unit
def test_cli_train_labelfree_leaves_noise_aug_off_by_default(tmp_path, monkeypatch):
    cli, seen = _capture_requests(monkeypatch)
    assert (
        cli.BFS2CLI().train_labelfree(dataset_dirs=str(tmp_path), init="scratch", output_dir=str(tmp_path / "o")) == 0
    )
    r = seen[0]
    assert r.noise_aug is False and r.noise_aug_camera is None
    assert r.noise_aug_native_dirs == [] and r.holdout_copy_dirs == []


@pytest.mark.unit
def test_cli_train_labelfree_select_passes_the_same_options_to_every_candidate(tmp_path, monkeypatch):
    """Both commands build their own request, so an option added to one would silently never reach the other."""
    import pandas as pd

    import bfs2.cli as cli

    seen: list[LabelFreeTrainingRequest] = []
    monkeypatch.setattr(
        cli, "run_labelfree_selection", lambda request, *_a, **_k: seen.append(request) or pd.DataFrame()
    )
    rc = cli.BFS2CLI().train_labelfree_select(
        project_dirs=str(tmp_path),
        output_dir=str(tmp_path / "out"),
        noise_aug=True,
        noise_aug_prob=0.25,
        noise_aug_f_range=(0.05, 1.0),
        noise_aug_camera=CAM_TEXT,
        noise_aug_native_dirs=f"{tmp_path}/a",
        holdout_copy_dirs=f"{tmp_path}/c,{tmp_path}/d",
        ema_decay=0.999,
    )
    assert rc == 0
    r = seen[0]
    assert (r.noise_aug, r.noise_aug_prob, r.noise_aug_f_range) == (True, 0.25, (0.05, 1.0))
    assert r.noise_aug_camera == tuple(CAM) and r.noise_aug_native_dirs == [tmp_path / "a"]
    assert r.holdout_copy_dirs == [tmp_path / "c", tmp_path / "d"] and r.ema_decay == 0.999


@pytest.mark.unit
def test_cli_camera_and_f_range_options_refuse_what_is_not_numbers():
    import bfs2.cli as cli

    assert cli._f_range_option("0.025,1.0") == (0.025, 1.0) and cli._f_range_option((0.1, 0.5)) == (0.1, 0.5)
    assert cli._camera_option("") is None and cli._camera_option((101.5, 4.4, 2.1)) == tuple(CAM)
    for bad in ("0.5", "lo,hi", "0.1,0.5,1.0"):
        with pytest.raises(ValueError, match="two numbers 'lo,hi'"):
            cli._f_range_option(bad)
    with pytest.raises(ValueError, match="'offset,gain,read_noise' numbers"):
        cli._camera_option("dark,4.4,2.1")
    with pytest.raises(ValueError, match="three values"):
        cli._camera_option("101.5,4.4")


def _project(root: Path, timepoints, value) -> Path:
    (root / "configs").mkdir(parents=True, exist_ok=True)
    (root / "configs" / "processing_parameters.csv").write_text(
        "Parameter,Value,Stage,Description\nnuclei_channel_index,1,io,N\ncyto_channel_index,0,io,C\n"
        "bf_channel_index,3,io,BF\nchannel_count,4,io,Ch\n",
        encoding="utf-8",
    )
    raw = root / "preprocessed" / "Raw_Crop" / "exp_S0"
    deep = root / "preprocessed" / "BROffsetCorrected_AttenuationCorrected_Denoised_Crop" / "exp_S0"
    raw.mkdir(parents=True)
    deep.mkdir(parents=True)
    for t in timepoints:
        tifffile.imwrite(str(raw / f"exp_S0_C3_T{t:04d}.tif"), np.full((5, 8, 8), value, np.uint16))
        tifffile.imwrite(str(deep / f"exp_S0_C1_T{t:04d}.tif"), np.ones((5, 8, 8), np.uint16))
    return root


@pytest.mark.unit
def test_holdout_copy_sets_pairs_each_copy_with_the_held_out_stems(tmp_path):
    from bfs2.training.labelfree_project import discover_project_pairs

    test = discover_project_pairs(
        _project(tmp_path / "s0", [4, 22], 100), "nuclei", "BROffsetCorrected_AttenuationCorrected_Denoised_Crop"
    )
    d1 = _project(tmp_path / "s0_D1", [22, 4], 50)
    sets = holdout_copy_sets([d1], test, "nuclei", "BROffsetCorrected_AttenuationCorrected_Denoised_Crop")
    assert [n for n, _ in sets] == ["s0_D1"]
    assert [p.stem for p in sets[0][1]] == [p.stem for p in test]
    assert all(p.input_path.parent.parts[-4] == "s0_D1" for p in sets[0][1])
    assert holdout_copy_sets([], test, "nuclei", "x") == []
    with pytest.raises(ValueError, match="must be the same"):
        holdout_copy_sets(
            [_project(tmp_path / "bad", [4], 50)],
            test,
            "nuclei",
            "BROffsetCorrected_AttenuationCorrected_Denoised_Crop",
        )
    with pytest.raises(ValueError, match="needs a held-out set"):
        holdout_copy_sets([d1], [], "nuclei", "BROffsetCorrected_AttenuationCorrected_Denoised_Crop")
    with pytest.raises(ValueError, match="distinct folder names"):  # the name is the copy's column in the loss table
        other = _project(tmp_path / "elsewhere" / "s0_D1", [4, 22], 50)
        holdout_copy_sets([d1, other], test, "nuclei", "BROffsetCorrected_AttenuationCorrected_Denoised_Crop")


@pytest.mark.unit
def test_holdout_copy_sets_refuse_held_out_frames_that_share_a_file_name(tmp_path):
    """Two pooled projects can both hold exp_S0_T0004. A copy is matched to a frame by that name alone, so one copy
    frame would be scored for both of them and the selection loss would count it twice."""
    from bfs2.training.labelfree_project import discover_project_pairs

    fl = "BROffsetCorrected_AttenuationCorrected_Denoised_Crop"
    held_out = [
        *discover_project_pairs(_project(tmp_path / "plate_a", [4, 22], 100), "nuclei", fl),
        *discover_project_pairs(_project(tmp_path / "plate_b", [4], 200), "nuclei", fl),
    ]
    copy = _project(tmp_path / "copy_D1", [4, 22], 50)
    with pytest.raises(ValueError, match=r"more than one held-out frame is named \['exp_S0_T0004'\]"):
        holdout_copy_sets([copy], held_out, "nuclei", fl)


@pytest.mark.unit
def test_holdout_copy_sets_give_each_copy_its_own_temporal_context(tmp_path):
    """A model with temporal context takes 2k+1 frames: a copy scored with one frame would fail at its first batch."""
    from bfs2.training.labelfree_project import discover_project_pairs
    from bfs2.training.labelfree_trainer import attach_temporal_context

    fl = "BROffsetCorrected_AttenuationCorrected_Denoised_Crop"
    held_out = attach_temporal_context(
        discover_project_pairs(_project(tmp_path / "s0", [4, 5, 6], 100), "nuclei", fl), 1
    )
    copy = _project(tmp_path / "s0_D1", [4, 5, 6], 50)
    ((_name, pairs),) = holdout_copy_sets([copy], held_out, "nuclei", fl, temporal_context=1)
    assert [[c.name for c in p.context_paths] for p in pairs] == [
        ["exp_S0_C3_T0004.tif", "exp_S0_C3_T0004.tif", "exp_S0_C3_T0005.tif"],
        ["exp_S0_C3_T0004.tif", "exp_S0_C3_T0005.tif", "exp_S0_C3_T0006.tif"],
        ["exp_S0_C3_T0005.tif", "exp_S0_C3_T0006.tif", "exp_S0_C3_T0006.tif"],
    ]
    assert all(c.parents[3].name == "s0_D1" for p in pairs for c in p.context_paths)  # the copy's frames, not the set's
    ((_name, plain),) = holdout_copy_sets([copy], held_out, "nuclei", fl)
    assert all(p.context_paths == () for p in plain)


@pytest.mark.unit
def test_write_epoch_losses(tmp_path):
    p = write_epoch_losses(tmp_path / "x" / "l.csv", ["held_out", "D1", "D2", "mean"], [[2, 0.4, 0.5, 0.6, 0.5]])
    assert p.read_bytes() == b"epoch,held_out,D1,D2,mean\n2,0.40000000,0.50000000,0.60000000,0.50000000\n"
