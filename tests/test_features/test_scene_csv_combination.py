"""Combining per-scene feature CSVs must never silently drop a scene (#654).

An observed run combined 13 of 25 scenes and exited 0. Per-scene CSVs are appended to
``scene_csvs`` immediately after being written, so a path that is missing or unreadable
at combine time means that scene's features were lost -- not that the scene was empty.
"""

import pytest

pd = pytest.importorskip("pandas")

from bfs2.features.batch_processor import _read_scene_csvs  # noqa: E402


def _write(path, rows=2):
    pd.DataFrame({"object_id": range(rows), "Volume": [1.0] * rows}).to_csv(path, index=False)
    return path


@pytest.mark.unit
def test_all_scenes_present_returns_every_frame(tmp_path):
    """Test the happy path: every CSV readable, one DataFrame each."""
    scene_csvs = [(i, _write(tmp_path / f"_scene_tmp_{i:04d}.csv")) for i in range(4)]
    dfs = _read_scene_csvs(scene_csvs)
    assert len(dfs) == 4
    assert all(len(d) == 2 for d in dfs)


@pytest.mark.unit
def test_missing_scene_csv_raises_instead_of_silently_dropping(tmp_path):
    """Test the reported failure: a missing CSV must abort, not shrink the output.

    This is the 13-of-25 case. Previously the `if safe_path_exists(...)` guard skipped
    the file with no message at all and the run reported success.
    """
    scene_csvs = [(i, _write(tmp_path / f"_scene_tmp_{i:04d}.csv")) for i in range(4)]
    scene_csvs[2][1].unlink()  # scene 2's features vanish
    with pytest.raises(RuntimeError) as exc:
        _read_scene_csvs(scene_csvs)
    msg = str(exc.value)
    assert "would drop 1 of 4 scene(s)" in msg
    assert "_scene_tmp_0002.csv" in msg, "the error must name the lost scene"
    assert "re-run" in msg, "the error must state the recovery step"


@pytest.mark.unit
def test_unreadable_scene_csv_raises(tmp_path):
    """Test that a corrupt CSV aborts too -- it was previously only a [warn]."""
    scene_csvs = [(i, _write(tmp_path / f"_scene_tmp_{i:04d}.csv")) for i in range(3)]
    scene_csvs[1][1].write_bytes(b"")  # truncated by a full disk -> EmptyDataError
    with pytest.raises(RuntimeError, match="would drop 1 of 3"):
        _read_scene_csvs(scene_csvs)


@pytest.mark.unit
def test_error_counts_missing_and_unreadable_together(tmp_path):
    """Test that both loss modes are reported in one error, not one at a time."""
    scene_csvs = [(i, _write(tmp_path / f"_scene_tmp_{i:04d}.csv")) for i in range(5)]
    scene_csvs[0][1].unlink()
    scene_csvs[3][1].write_bytes(b"")  # truncated write
    with pytest.raises(RuntimeError) as exc:
        _read_scene_csvs(scene_csvs)
    msg = str(exc.value)
    assert "would drop 2 of 5 scene(s), keeping only 3" in msg
    assert "missing:" in msg and "unreadable:" in msg


@pytest.mark.unit
def test_empty_input_is_not_an_error(tmp_path):
    """Test that no scenes at all is a caller-level condition, not a loss."""
    assert _read_scene_csvs([]) == []


@pytest.mark.unit
def test_many_losses_are_truncated_with_a_count(tmp_path):
    """Test the message stays readable when most of a large run is lost."""
    scene_csvs = [(i, _write(tmp_path / f"_scene_tmp_{i:04d}.csv")) for i in range(30)]
    for _, path in scene_csvs[:25]:
        path.unlink()
    with pytest.raises(RuntimeError) as exc:
        _read_scene_csvs(scene_csvs)
    msg = str(exc.value)
    assert "would drop 25 of 30" in msg
    assert "and 5 more" in msg
