"""N31/N33 — per-pair oversample resolution and header-only volume shapes."""

from __future__ import annotations

import numpy as np
import pytest
import tifffile

from bfs2.training.labelfree_trainer import (
    LFSourcePair,
    _load_volume,
    _volume_shape,
    resolve_oversample_sources,
)

pytestmark = pytest.mark.unit


def _make_project(root, name, *, with_predictions=True):
    """A project dir with (optionally) a classifier predictions CSV."""
    proj = root / name
    proj.mkdir(parents=True, exist_ok=True)
    if with_predictions:
        csv = proj / "classifier_predictions" / "run1" / "predictions.csv"
        csv.parent.mkdir(parents=True, exist_ok=True)
        csv.write_text("label,predicted_class\n1,interphase\n")
    return proj


def _pair(stem, project):
    return LFSourcePair(
        stem=stem,
        input_path=(project / f"{stem}_bf.tif"),
        target_path=(project / "segmented" / f"{stem}_fl.tif"),
        dataset_dir=project,
    )


# --------------------------------------------------------------------------
# N31 — every stack resolves against its OWN project
# --------------------------------------------------------------------------


def test_each_pair_resolves_its_own_project(tmp_path):
    """Test that a pooled multi-plate run keeps each stack on its own plate.

    Selecting one project for the run (the old ``next(iter(set))``) mapped two of
    these three stacks onto a foreign plate's gold masks and predictions.
    """
    projects = [_make_project(tmp_path, f"plate{n}") for n in "ABC"]
    pairs = [_pair(f"s{i}", proj) for i, proj in enumerate(projects)]

    sources = resolve_oversample_sources(pairs, fallback_project=None, explicit_predictions_csv=None)

    assert len(sources) == 3
    for pair, project, csv in sources:
        assert project == pair.dataset_dir
        assert csv.parent.parent.parent == pair.dataset_dir


def test_pair_without_dataset_dir_uses_the_fallback_project(tmp_path):
    """Test that legacy pairs with no dataset_dir fall back to project_dirs[0]."""
    proj = _make_project(tmp_path, "plateA")
    pair = LFSourcePair(stem="s0", input_path=tmp_path / "a.tif", target_path=tmp_path / "b.tif")

    sources = resolve_oversample_sources([pair], fallback_project=proj, explicit_predictions_csv=None)

    assert [s[1] for s in sources] == [proj]


def test_pair_without_project_or_fallback_is_dropped(tmp_path, caplog):
    """Test that an unresolvable stack is skipped, not attached to a neighbour."""
    proj = _make_project(tmp_path, "plateA")
    good = _pair("good", proj)
    orphan = LFSourcePair(stem="orphan", input_path=tmp_path / "a.tif", target_path=tmp_path / "b.tif")

    with caplog.at_level("WARNING"):
        sources = resolve_oversample_sources([good, orphan], fallback_project=None, explicit_predictions_csv=None)

    assert [s[0].stem for s in sources] == ["good"]
    assert "orphan" in caplog.text


def test_project_without_predictions_csv_is_dropped_not_borrowed(tmp_path, caplog):
    """Test that a plate lacking predictions does not borrow another plate's CSV.

    This is the N31 failure inverted: the old code ran every stack against one
    plate's CSV, so a plate with no classifier output was scored on foreign
    predictions instead of being reported as unweighted.
    """
    proj_a = _make_project(tmp_path, "plateA", with_predictions=True)
    proj_b = _make_project(tmp_path, "plateB", with_predictions=False)
    pairs = [_pair("a0", proj_a), _pair("b0", proj_b)]

    with caplog.at_level("WARNING"):
        sources = resolve_oversample_sources(pairs, fallback_project=None, explicit_predictions_csv=None)

    assert [(s[0].stem, s[1]) for s in sources] == [("a0", proj_a)]
    assert "plateB" in caplog.text


def test_explicit_predictions_csv_overrides_every_project(tmp_path):
    """Test that an explicit CSV is used for all stacks regardless of project."""
    projects = [_make_project(tmp_path, f"plate{n}", with_predictions=False) for n in "AB"]
    explicit = tmp_path / "explicit.csv"
    explicit.write_text("label,predicted_class\n")
    pairs = [_pair(f"s{i}", p) for i, p in enumerate(projects)]

    sources = resolve_oversample_sources(pairs, fallback_project=None, explicit_predictions_csv=explicit)

    assert len(sources) == 2
    assert {s[2] for s in sources} == {explicit}
    assert {s[1] for s in sources} == set(projects)


def test_repeated_project_resolves_predictions_csv_once(tmp_path, monkeypatch):
    """Test that the CSV lookup is cached per project, not repeated per stack."""
    import bfs2.training.labelfree_oversample as lo

    proj = _make_project(tmp_path, "plateA")
    calls = []
    real = lo.resolve_predictions_csv

    def counting(project_dir, explicit):
        calls.append(project_dir)
        return real(project_dir, explicit)

    monkeypatch.setattr(lo, "resolve_predictions_csv", counting)

    pairs = [_pair(f"s{i}", proj) for i in range(4)]
    sources = resolve_oversample_sources(pairs, fallback_project=None, explicit_predictions_csv=None)

    assert len(sources) == 4
    assert calls == [proj]


def test_empty_pairs_resolve_to_nothing(tmp_path):
    """Test that no stacks resolves to an empty plan (caller trains unweighted)."""
    assert resolve_oversample_sources([], fallback_project=None, explicit_predictions_csv=None) == []


# --------------------------------------------------------------------------
# N33 — read the shape from the TIFF header
# --------------------------------------------------------------------------


@pytest.mark.parametrize("shape", [(5, 8, 9), (1, 4, 4, 6), (3, 2, 7)])
def test_volume_shape_matches_loaded_volume_shape(tmp_path, shape):
    """Test that the header-only shape equals the fully decoded volume's shape."""
    path = tmp_path / "v.tif"
    tifffile.imwrite(str(path), np.arange(int(np.prod(shape)), dtype=np.uint16).reshape(shape))

    assert _volume_shape(path) == _load_volume(path).shape


def test_volume_shape_rejects_non_3d_like_load_volume(tmp_path):
    """Test that a 2D volume raises the same actionable error as _load_volume."""
    path = tmp_path / "flat.tif"
    tifffile.imwrite(str(path), np.zeros((4, 5), dtype=np.uint16))

    with pytest.raises(ValueError, match="Expected a 3D volume"):
        _volume_shape(path)
    with pytest.raises(ValueError, match="Expected a 3D volume"):
        _load_volume(path)


def test_volume_shape_does_not_decode_pixel_data(tmp_path, monkeypatch):
    """Test that reading a shape never calls tifffile.imread.

    Decoding the stack is the whole cost N33 is about; a shape helper that still
    calls imread would pass the equality test above while fixing nothing.
    """
    import bfs2.training.labelfree_trainer as mod

    path = tmp_path / "v.tif"
    tifffile.imwrite(str(path), np.zeros((6, 8, 8), dtype=np.uint16))

    def boom(*a, **k):
        raise AssertionError("tifffile.imread must not be called to read a shape")

    monkeypatch.setattr(mod.tifffile, "imread", boom)
    assert _volume_shape(path) == (6, 8, 8)


# --------------------------------------------------------------------------
# Oversampling flags are keyed by pair identity, not by the (non-unique) stem
# --------------------------------------------------------------------------


def test_two_projects_can_produce_the_same_stem(tmp_path):
    """Test the precondition the flag keying has to survive.

    ``collect_lf_pairs`` derives the stem from the file name across every
    ``dataset_dir``, so two plates holding the same scene name yield two distinct
    pairs that share a stem. Their ``input_path`` values stay distinct.
    """
    from bfs2.training.labelfree_trainer import collect_lf_pairs

    dirs = []
    for name in ("plateA", "plateB"):
        d = tmp_path / name
        d.mkdir()
        (d / "scene0_bf.tif").write_bytes(b"")
        (d / "scene0_fl.tif").write_bytes(b"")
        dirs.append(d)

    pairs = collect_lf_pairs(dirs, input_suffix="_bf.tif", target_suffix="_fl.tif")

    assert len({p.stem for p in pairs}) == 1  # stems collide
    assert len({p.input_path for p in pairs}) == 2  # input paths do not


def test_oversample_flags_are_keyed_by_input_path_not_stem():
    """Test that the flag map cannot let one stack's tiles boost another's.

    Full training needs torch + real gold masks (``_stack_oversample_flags`` is
    ``pragma: no cover``), so this asserts the wiring in the source of
    ``finetune_labelfree``: the map is declared, written and read by
    ``input_path``, and no ``oversample_flags`` access goes through ``.stem``.
    """
    import inspect

    from bfs2.training import labelfree_trainer

    src = inspect.getsource(labelfree_trainer.finetune_labelfree)

    assert "oversample_flags: dict[Path, list[bool]] = {}" in src
    assert "oversample_flags[pair.input_path] = flags" in src
    assert "oversample_flags.get(p.input_path, [])" in src
    assert "oversample_flags.get(pair.input_path)" in src
    accesses = [ln.strip() for ln in src.splitlines() if "oversample_flags" in ln and ".stem" in ln]
    assert accesses == [], accesses
