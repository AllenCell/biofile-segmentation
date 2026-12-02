"""Tests for bfs2/utils/trt_cache.py — the BFS2_TRT_CACHE_DIR engine cache."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import pytest

from bfs2.utils import trt_cache
from bfs2.utils.trt_cache import (
    TRT_CACHE_DIR_ENV,
    label_free_trt_cache_dir,
    shared_trt_cache_dir,
    weights_cache_key,
)


@pytest.fixture(autouse=True)
def _fresh_digest_memo():
    trt_cache._WEIGHTS_DIGESTS.clear()
    yield
    trt_cache._WEIGHTS_DIGESTS.clear()


@pytest.mark.unit
def test_shared_trt_cache_dir_unset_returns_none(monkeypatch: pytest.MonkeyPatch) -> None:
    """Unset (the desktop default) every engine kind keeps its own folder."""
    monkeypatch.delenv(TRT_CACHE_DIR_ENV, raising=False)
    assert shared_trt_cache_dir("denoise") is None


@pytest.mark.unit
def test_shared_trt_cache_dir_blank_returns_none(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(TRT_CACHE_DIR_ENV, "  ")
    assert shared_trt_cache_dir("segmentation") is None


@pytest.mark.unit
def test_shared_trt_cache_dir_set_returns_kind_subfolder(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv(TRT_CACHE_DIR_ENV, str(tmp_path))
    assert shared_trt_cache_dir("denoise") == tmp_path / "denoise"
    assert shared_trt_cache_dir("segmentation") == tmp_path / "segmentation"


@pytest.mark.unit
def test_shared_trt_cache_dir_with_weights_gets_a_folder_per_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Two checkpoints with the same file name must not share engines."""
    monkeypatch.setenv(TRT_CACHE_DIR_ENV, str(tmp_path / "cache"))
    a = tmp_path / "model_a" / "cell" / "best.ckpt"
    b = tmp_path / "model_b" / "cell" / "best.ckpt"
    for weights in (a, b):
        weights.parent.mkdir(parents=True)
        weights.write_bytes(f"weights of {weights.parts[-3]}".encode())

    dir_a = shared_trt_cache_dir("labelfree", a)
    dir_b = shared_trt_cache_dir("labelfree", b)
    assert dir_a is not None and dir_b is not None
    assert dir_a.parent == dir_b.parent == tmp_path / "cache" / "labelfree"
    assert dir_a != dir_b
    assert dir_a.name.startswith("best-")


@pytest.mark.unit
def test_weights_cache_key_is_stable_for_the_same_file(tmp_path: Path) -> None:
    weights = tmp_path / "cpsam_custom"
    weights.write_bytes(b"weights")
    assert weights_cache_key(weights) == weights_cache_key(str(weights))


@pytest.mark.unit
def test_weights_cache_key_changes_when_replaced_weights_keep_size_and_mtime(tmp_path: Path) -> None:
    """A copy that preserves size and mtime (``cp -p``, rsync -t) must not load the old engine."""
    weights = tmp_path / "cpsam_custom"
    weights.write_bytes(b"weights-v1")
    stat = weights.stat()
    before = weights_cache_key(weights)
    trt_cache._WEIGHTS_DIGESTS.clear()  # a new process: the in-process memo is gone

    weights.write_bytes(b"weights-v2")
    os.utime(weights, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert weights.stat().st_size == stat.st_size
    assert weights.stat().st_mtime_ns == stat.st_mtime_ns
    assert weights_cache_key(weights) != before


@pytest.mark.unit
def test_weights_cache_key_keeps_the_folder_when_only_the_mtime_changes(tmp_path: Path) -> None:
    """Same bytes, same engine: touching or re-copying identical weights does not rebuild."""
    weights = tmp_path / "cpsam_custom"
    weights.write_bytes(b"weights")
    before = weights_cache_key(weights)
    stat = weights.stat()
    os.utime(weights, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
    assert weights_cache_key(weights) == before


@pytest.mark.unit
def test_weights_cache_key_reads_each_file_once_per_process(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Weights are 0.1-1.2 GB and every pooled model slot asks for its cache folder."""
    weights = tmp_path / "cpsam_custom"
    weights.write_bytes(b"weights")
    reads: list[str] = []
    real_file_digest = trt_cache.hashlib.file_digest

    def counting_file_digest(handle, digest):
        reads.append(handle.name)
        return real_file_digest(handle, digest)

    monkeypatch.setattr(trt_cache.hashlib, "file_digest", counting_file_digest)
    assert weights_cache_key(weights) == weights_cache_key(str(weights)) == weights_cache_key(weights)
    assert reads == [str(weights.resolve())]


@pytest.mark.unit
def test_weights_cache_key_is_readable_and_names_the_content(tmp_path: Path) -> None:
    weights = tmp_path / "cpsam_custom"
    weights.write_bytes(b"weights")
    assert weights_cache_key(weights) == f"cpsam_custom-{hashlib.sha256(b'weights').hexdigest()[:12]}"


@pytest.mark.unit
def test_weights_cache_key_tolerates_a_missing_file(tmp_path: Path) -> None:
    gone = weights_cache_key(tmp_path / "a" / "gone.ckpt")
    assert gone.startswith("gone-")
    assert weights_cache_key(tmp_path / "b" / "gone.ckpt") != gone


@pytest.mark.unit
def test_label_free_cache_dir_is_the_checkpoint_folder_when_unset(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv(TRT_CACHE_DIR_ENV, raising=False)
    ckpt = tmp_path / "nucleus" / "epoch_090.ckpt"
    ckpt.parent.mkdir()
    ckpt.write_bytes(b"weights")
    assert label_free_trt_cache_dir(ckpt) == ckpt.parent


@pytest.mark.unit
def test_label_free_cache_dir_is_the_weights_folder_in_the_shared_cache(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv(TRT_CACHE_DIR_ENV, str(tmp_path / "cache"))
    ckpt = tmp_path / "nucleus" / "epoch_090.ckpt"
    ckpt.parent.mkdir()
    ckpt.write_bytes(b"weights")
    assert label_free_trt_cache_dir(ckpt) == tmp_path / "cache" / "labelfree" / weights_cache_key(ckpt)


@pytest.mark.unit
@pytest.mark.parametrize("shared", [False, True])
def test_label_free_cache_dir_of_an_engine_only_folder_is_the_folder(
    shared: bool, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """No weights to key on, so the engines shipped in the folder are the only ones."""
    if shared:
        monkeypatch.setenv(TRT_CACHE_DIR_ENV, str(tmp_path / "cache"))
    else:
        monkeypatch.delenv(TRT_CACHE_DIR_ENV, raising=False)
    model_dir = tmp_path / "nucleus"
    model_dir.mkdir()
    assert label_free_trt_cache_dir(model_dir) == model_dir
