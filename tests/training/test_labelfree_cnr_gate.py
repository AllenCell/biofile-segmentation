"""Unit tests for the low-CNR crop rejection gate (label-free training)."""

from __future__ import annotations

import math

import numpy as np
import pytest
import tifffile

from bfs2.training.labelfree_cnr_gate import (
    _discover_target_map,
    _load_3d,
    apply_cnr_gate,
    compute_zslice_cnr,
    evaluate_crop_gate,
    write_crop_cnr_gate_csv,
)
from bfs2.training.labelfree_trainer import LFSourcePair
from bfs2.types import LabelFreeTrainingRequest

_OBJ = (slice(5, 11), slice(5, 11))  # a 6x6 in-plane object footprint


def _volume(z=8, shape=(16, 16), bg=10.0, fg=1000.0, fade_from=None, seed=0):
    """Synthetic (Z, Y, X) fluorescence volume with a centered object.

    ``fade_from`` (a z index) makes the object intensity drop to ~background at and above that
    slice, emulating high-z attenuation. Background carries small noise so bg_std > 0.
    """
    rng = np.random.default_rng(seed)
    vol = (bg + rng.normal(0, 2.0, size=(z, *shape))).astype(np.float32)
    for zi in range(z):
        value = bg + 2.0 if (fade_from is not None and zi >= fade_from) else fg
        vol[zi][_OBJ] = value
    return vol


def _mask(z=8, shape=(16, 16)):
    """Full-z label mask marking the object footprint on every slice (label 1)."""
    m = np.zeros((z, *shape), dtype=np.uint16)
    m[:, _OBJ[0], _OBJ[1]] = 1
    return m


# --------------------------------------------------------------------------------------
# compute_zslice_cnr
# --------------------------------------------------------------------------------------
@pytest.mark.unit
def test_compute_zslice_cnr_reports_every_mask_slice():
    """Every z-slice that carries mask foreground gets a CNR entry."""
    prof = compute_zslice_cnr(_volume(), _mask())
    assert prof.z_indices == list(range(8))
    assert len(prof.z_cnr) == 8
    assert prof.bg_std > 0


@pytest.mark.unit
def test_compute_zslice_cnr_decays_with_depth_when_signal_fades():
    """A signal that fades in the top slices produces a CNR that collapses with depth."""
    prof = compute_zslice_cnr(_volume(fade_from=4), _mask())
    assert prof.z_cnr[0] > 5  # bright shallow slice
    assert prof.z_cnr[7] < 5  # faded deep slice
    assert prof.z_cnr[0] > prof.z_cnr[7]


@pytest.mark.unit
def test_compute_zslice_cnr_zero_variance_background_uses_unit_denominator():
    """A zero-variance background does not divide by zero (denom falls back to 1)."""
    vol = np.zeros((3, 8, 8), dtype=np.float32)
    vol[:, _OBJ[0], _OBJ[1]] = 100.0
    prof = compute_zslice_cnr(vol, _mask(z=3, shape=(8, 8)))
    assert prof.bg_std == 0.0
    assert all(math.isclose(c, 100.0, rel_tol=1e-6) for c in prof.z_cnr)


@pytest.mark.unit
def test_compute_zslice_cnr_shape_mismatch_raises():
    """Signal and mask must share a shape."""
    with pytest.raises(ValueError, match="!= mask shape"):
        compute_zslice_cnr(np.zeros((4, 8, 8), np.float32), _mask(z=3, shape=(8, 8)))


@pytest.mark.unit
def test_compute_zslice_cnr_casts_integer_volume():
    """An integer TIFF is cast to float before summing (no truncation/overflow)."""
    prof = compute_zslice_cnr(_volume().astype(np.uint16), _mask())
    assert prof.z_indices == list(range(8))
    assert prof.z_cnr[0] > 5


@pytest.mark.unit
def test_compute_zslice_cnr_subsamples_large_background():
    """A small max_bg_samples exercises the strided background subsample without changing the verdict."""
    prof = compute_zslice_cnr(_volume(), _mask(), max_bg_samples=10)
    assert prof.bg_std > 0
    assert len(prof.z_cnr) == 8


@pytest.mark.unit
def test_load_3d_rejects_non_3d(tmp_path):
    """A 2D TIFF is rejected with an actionable error."""
    path = tmp_path / "flat.tif"
    tifffile.imwrite(str(path), np.zeros((8, 8), np.uint16))
    with pytest.raises(ValueError, match="3D volume"):
        _load_3d(path)


@pytest.mark.unit
def test_discover_target_map_none_on_discovery_error(tmp_path, monkeypatch):
    """A discovery FAILURE (e.g. suffix-mode dir / non-project) yields the None sentinel, not a raise
    and not an empty {} (which would be indistinguishable from a successful-but-empty discovery)."""

    def boom(*a, **k):
        raise FileNotFoundError("no preprocessed/ folder")

    monkeypatch.setattr("bfs2.training.labelfree_project.discover_project_pairs", boom)
    assert _discover_target_map(tmp_path, "nuclei", "raw", "auto") is None


@pytest.mark.unit
def test_discover_target_map_empty_dict_on_successful_but_empty_discovery(tmp_path, monkeypatch):
    """A successful discovery that matched no pairs returns an empty dict (distinct from None)."""
    monkeypatch.setattr("bfs2.training.labelfree_project.discover_project_pairs", lambda *a, **k: [])
    assert _discover_target_map(tmp_path, "nuclei", "raw", "auto") == {}


# --------------------------------------------------------------------------------------
# evaluate_crop_gate
# --------------------------------------------------------------------------------------
@pytest.mark.unit
def test_evaluate_crop_gate_bright_everywhere_passes():
    """A crop bright across all slices clears the gate with good_z_fraction == 1."""
    gate = evaluate_crop_gate(_volume(), _mask(), cnr_min=5.0, min_good_fraction=0.7)
    assert gate.passed is True
    assert gate.evaluated is True
    assert gate.good_z_fraction == 1.0
    assert gate.deepest_good_z == gate.deepest_mask_z == 7


@pytest.mark.unit
def test_evaluate_crop_gate_faded_tail_is_rejected():
    """A crop whose top half fades below CNR 5 fails the 0.7 good-fraction gate."""
    gate = evaluate_crop_gate(_volume(fade_from=4), _mask(), cnr_min=5.0, min_good_fraction=0.7)
    assert gate.passed is False
    assert gate.good_z_fraction == pytest.approx(0.5)
    assert gate.deepest_good_z < gate.deepest_mask_z  # an attenuated high-z tail


@pytest.mark.unit
def test_evaluate_crop_gate_no_mask_foreground_is_unevaluable_but_kept():
    """A crop with no mask foreground cannot be judged: evaluated=False, passed=True."""
    gate = evaluate_crop_gate(_volume(), np.zeros((8, 16, 16), np.uint16), cnr_min=5.0, min_good_fraction=0.7)
    assert gate.evaluated is False
    assert gate.passed is True
    assert gate.n_mask_slices == 0
    assert math.isnan(gate.good_z_fraction)


@pytest.mark.unit
def test_evaluate_crop_gate_min_good_fraction_zero_never_rejects():
    """A min_good_fraction of 0 is a report-only dry run: nothing is rejected."""
    gate = evaluate_crop_gate(_volume(fade_from=1), _mask(), cnr_min=5.0, min_good_fraction=0.0)
    assert gate.passed is True


# --------------------------------------------------------------------------------------
# apply_cnr_gate (orchestration; discovery + mask resolution monkeypatched)
# --------------------------------------------------------------------------------------
def _wire_project(tmp_path, monkeypatch, *, fade):
    """Write good/bad signal+mask TIFFs and patch discovery/mask-resolution to serve them."""
    project = tmp_path / "proj"
    project.mkdir()
    signal_by_stem, mask_by_stem = {}, {}
    for stem, fade_from in (("good", None), ("bad", fade)):
        sig = project / f"{stem}.tif"
        msk = project / f"{stem}_mask.tif"
        tifffile.imwrite(str(sig), _volume(fade_from=fade_from))
        tifffile.imwrite(str(msk), _mask())
        signal_by_stem[stem] = sig
        mask_by_stem[stem] = msk

    def fake_discover(pd, comp, fl_source, use_aligned="auto"):
        return [LFSourcePair(stem=s, input_path=p, target_path=p, dataset_dir=pd) for s, p in signal_by_stem.items()]

    def fake_resolve(mask_src, project_dir, compartment="nuclei"):
        for s, p in signal_by_stem.items():
            if p == mask_src:
                return mask_by_stem[s]
        return None

    monkeypatch.setattr("bfs2.training.labelfree_project.discover_project_pairs", fake_discover)
    monkeypatch.setattr("bfs2.training.labelfree_seg_eval.resolve_gold_mask_path", fake_resolve)

    pairs = [LFSourcePair(stem=s, input_path=p, target_path=p, dataset_dir=project) for s, p in signal_by_stem.items()]
    return project, pairs


def _request(project, **kw):
    return LabelFreeTrainingRequest(
        project_dirs=[project],
        output_dir=project,
        from_scratch=True,
        compartment="nuclei",
        cnr_gate=True,
        **kw,
    )


@pytest.mark.unit
def test_apply_cnr_gate_rejects_attenuated_crop(tmp_path, monkeypatch):
    """The faded crop is rejected; the bright crop is kept."""
    project, pairs = _wire_project(tmp_path, monkeypatch, fade=4)
    result = apply_cnr_gate(pairs, _request(project, cnr_gate_min=5.0, cnr_gate_min_good_fraction=0.7))
    assert [p.stem for p in result.kept] == ["good"]
    assert [p.stem for p in result.rejected] == ["bad"]
    assert result.n_unevaluable == 0


@pytest.mark.unit
def test_apply_cnr_gate_dry_run_keeps_all(tmp_path, monkeypatch):
    """min_good_fraction=0 keeps every crop but still records a report row each."""
    project, pairs = _wire_project(tmp_path, monkeypatch, fade=1)
    result = apply_cnr_gate(pairs, _request(project, cnr_gate_min=5.0, cnr_gate_min_good_fraction=0.0))
    assert len(result.kept) == 2
    assert result.rejected == []
    assert {r["stem"] for r in result.rows} == {"good", "bad"}


@pytest.mark.unit
def test_apply_cnr_gate_unresolved_masks_keep_crops(tmp_path, monkeypatch):
    """When no gold mask resolves, crops are kept and counted as unevaluable (never dropped)."""
    project, pairs = _wire_project(tmp_path, monkeypatch, fade=4)
    monkeypatch.setattr("bfs2.training.labelfree_seg_eval.resolve_gold_mask_path", lambda *a, **k: None)
    result = apply_cnr_gate(pairs, _request(project, cnr_gate_min=5.0, cnr_gate_min_good_fraction=0.7))
    assert len(result.kept) == 2
    assert result.rejected == []
    assert result.n_unevaluable == 2
    # Unresolved compartments are still RECORDED as evaluated=0 (the crop_cnr_gate.csv "why"),
    # not silently omitted, while the crop stays kept.
    assert result.rows, "unresolved compartments must appear in the report, not be dropped"
    assert all(r["evaluated"] == 0 and r["crop_kept"] == 1 for r in result.rows)
    assert {r["stem"] for r in result.rows} == {p.stem for p in pairs}


@pytest.mark.unit
def test_apply_cnr_gate_shape_mismatch_keeps_crop(tmp_path, monkeypatch):
    """A mask whose shape differs from its signal cannot be judged, so the crop is kept."""
    project, pairs = _wire_project(tmp_path, monkeypatch, fade=4)
    # Corrupt the faded crop's mask to a different shape -> keep (never drop what we can't measure).
    tifffile.imwrite(str(project / "bad_mask.tif"), _mask(z=5, shape=(12, 12)))
    result = apply_cnr_gate(pairs, _request(project, cnr_gate_min=5.0, cnr_gate_min_good_fraction=0.7))
    assert "bad" in {p.stem for p in result.kept}
    assert result.n_unevaluable >= 1


@pytest.mark.unit
def test_apply_cnr_gate_cross_source_rejects_crop_absent_from_reference(tmp_path, monkeypatch):
    """Cross-source gating (judge crops on the denoised source, train on raw): a crop that is absent
    from the reference source is REJECTED, so raw- and denoised-trained models use the same crops."""
    project = tmp_path / "proj"
    project.mkdir()
    sig, msk = {}, {}
    for stem, fade in (("good", None), ("extra", None)):  # both bright; 'extra' only in the train source
        s, m = project / f"{stem}.tif", project / f"{stem}_mask.tif"
        tifffile.imwrite(str(s), _volume(fade_from=fade))
        tifffile.imwrite(str(m), _mask())
        sig[stem], msk[stem] = s, m
    reference_fl, train_fl = "denoised", "raw"

    def fake_discover(pd, comp, fl_source, use_aligned="auto"):
        stems = ["good"] if fl_source == reference_fl else ["good", "extra"]  # 'extra' missing from reference
        return [LFSourcePair(stem=s, input_path=sig[s], target_path=sig[s], dataset_dir=pd) for s in stems]

    def fake_resolve(mask_src, project_dir, compartment="nuclei"):
        return next((msk[s] for s, p in sig.items() if p == mask_src), None)

    monkeypatch.setattr("bfs2.training.labelfree_project.discover_project_pairs", fake_discover)
    monkeypatch.setattr("bfs2.training.labelfree_seg_eval.resolve_gold_mask_path", fake_resolve)
    pairs = [
        LFSourcePair(stem=s, input_path=sig[s], target_path=sig[s], dataset_dir=project) for s in ("good", "extra")
    ]
    result = apply_cnr_gate(
        pairs,
        _request(
            project,
            fl_source=train_fl,
            cnr_gate_fl_source=reference_fl,
            cnr_gate_min=5.0,
            cnr_gate_min_good_fraction=0.7,
        ),
    )
    assert "extra" in {p.stem for p in result.rejected}  # absent from reference -> rejected
    assert "good" in {p.stem for p in result.kept}  # present + bright -> kept


@pytest.mark.unit
def test_apply_cnr_gate_cross_source_keeps_crops_when_reference_unavailable(tmp_path, monkeypatch):
    """Cross-source gating must NOT reject crops when the reference source is UNAVAILABLE (discovery
    raises -> None sentinel) -- an unavailable/broken reference can't drop the whole training set."""
    project = tmp_path / "proj"
    project.mkdir()
    sig, msk = {}, {}
    for stem in ("good", "extra"):
        s, m = project / f"{stem}.tif", project / f"{stem}_mask.tif"
        tifffile.imwrite(str(s), _volume(fade_from=None))
        tifffile.imwrite(str(m), _mask())
        sig[stem], msk[stem] = s, m
    reference_fl, train_fl = "denoised", "raw"

    def fake_discover(pd, comp, fl_source, use_aligned="auto"):
        if fl_source == reference_fl:
            raise FileNotFoundError("reference source unavailable")  # -> None sentinel, keep crops
        return [LFSourcePair(stem=s, input_path=sig[s], target_path=sig[s], dataset_dir=pd) for s in ("good", "extra")]

    def fake_resolve(mask_src, project_dir, compartment="nuclei"):
        return next((msk[s] for s, p in sig.items() if p == mask_src), None)

    monkeypatch.setattr("bfs2.training.labelfree_project.discover_project_pairs", fake_discover)
    monkeypatch.setattr("bfs2.training.labelfree_seg_eval.resolve_gold_mask_path", fake_resolve)
    pairs = [
        LFSourcePair(stem=s, input_path=sig[s], target_path=sig[s], dataset_dir=project) for s in ("good", "extra")
    ]
    result = apply_cnr_gate(
        pairs,
        _request(
            project,
            fl_source=train_fl,
            cnr_gate_fl_source=reference_fl,
            cnr_gate_min=5.0,
            cnr_gate_min_good_fraction=0.7,
        ),
    )
    assert result.rejected == []  # unavailable reference (None) -> nothing rejected (contract preserved)
    assert {p.stem for p in result.kept} == {"good", "extra"}
    assert result.n_unevaluable == 2


@pytest.mark.unit
def test_apply_cnr_gate_cross_source_report_only_never_rejects(tmp_path, monkeypatch):
    """Report-only (cnr_gate_min_good_fraction=0): a crop absent from the reference source is NOT
    rejected -- the synthetic 'evaluated failure' must be marked passed so report-only never drops."""
    project = tmp_path / "proj"
    project.mkdir()
    sig, msk = {}, {}
    for stem in ("good", "extra"):
        s, m = project / f"{stem}.tif", project / f"{stem}_mask.tif"
        tifffile.imwrite(str(s), _volume(fade_from=None))
        tifffile.imwrite(str(m), _mask())
        sig[stem], msk[stem] = s, m
    reference_fl, train_fl = "denoised", "raw"

    def fake_discover(pd, comp, fl_source, use_aligned="auto"):
        stems = ["good"] if fl_source == reference_fl else ["good", "extra"]  # 'extra' absent from reference
        return [LFSourcePair(stem=s, input_path=sig[s], target_path=sig[s], dataset_dir=pd) for s in stems]

    def fake_resolve(mask_src, project_dir, compartment="nuclei"):
        return next((msk[s] for s, p in sig.items() if p == mask_src), None)

    monkeypatch.setattr("bfs2.training.labelfree_project.discover_project_pairs", fake_discover)
    monkeypatch.setattr("bfs2.training.labelfree_seg_eval.resolve_gold_mask_path", fake_resolve)
    pairs = [
        LFSourcePair(stem=s, input_path=sig[s], target_path=sig[s], dataset_dir=project) for s in ("good", "extra")
    ]
    result = apply_cnr_gate(
        pairs,
        _request(
            project,
            fl_source=train_fl,
            cnr_gate_fl_source=reference_fl,
            cnr_gate_min=5.0,
            cnr_gate_min_good_fraction=0.0,  # report-only
        ),
    )
    assert result.rejected == []  # report-only never rejects, even for a reference-absent crop
    assert {p.stem for p in result.kept} == {"good", "extra"}


@pytest.mark.unit
def test_apply_cnr_gate_unreadable_mask_keeps_crop(tmp_path, monkeypatch):
    """A gold mask that resolves to a missing file is a read failure -> the crop is kept."""
    project, pairs = _wire_project(tmp_path, monkeypatch, fade=4)
    monkeypatch.setattr(
        "bfs2.training.labelfree_seg_eval.resolve_gold_mask_path",
        lambda *a, **k: project / "does_not_exist.tif",
    )
    result = apply_cnr_gate(pairs, _request(project, cnr_gate_min=5.0, cnr_gate_min_good_fraction=0.7))
    assert len(result.kept) == 2
    assert result.n_unevaluable == 2


@pytest.mark.unit
def test_write_crop_cnr_gate_csv_has_header_and_lf(tmp_path, monkeypatch):
    """The report CSV carries the header row and LF line endings."""
    project, pairs = _wire_project(tmp_path, monkeypatch, fade=4)
    result = apply_cnr_gate(pairs, _request(project))
    out = write_crop_cnr_gate_csv(result.rows, tmp_path / "crop_cnr_gate.csv")
    raw = out.read_bytes()
    assert b"\r\n" not in raw
    assert (
        raw.decode().splitlines()[0]
        == "stem,compartment,good_z_fraction,n_mask_slices,deepest_good_z,deepest_mask_z,min_cnr,evaluated,passed,crop_kept"
    )
