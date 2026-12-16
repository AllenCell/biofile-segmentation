"""Tests for the installer taking an https:// or s3:// URL of a models .zip.

The GUI/exe installer (bfs2_installer.py) and the install.sh / install.ps1 scripts all accept
``--models-path`` / ``-ModelsPath``. A URL value is downloaded first and then treated like a local zip.
"""

from __future__ import annotations

import sys
import urllib.parse
import zipfile
from pathlib import Path
from unittest.mock import MagicMock

import pytest

try:
    import tkinter  # noqa: F401
except Exception:
    for _tk_mod in ["tkinter", "tkinter.ttk", "tkinter.filedialog", "tkinter.messagebox", "tkinter.scrolledtext"]:
        if _tk_mod not in sys.modules:
            sys.modules[_tk_mod] = MagicMock()

import install.bfs2_installer as inst_mod  # noqa: E402

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("https://host/models.zip", "https://host/models.zip"),
        ("HTTP://host/a/models.ZIP?x=1", "HTTP://host/a/models.ZIP?x=1"),
        ("s3://my-bucket/models/bfs models.zip", "https://my-bucket.s3.amazonaws.com/models/bfs%20models.zip"),
        ("s3://my-bucket/models.zip", "https://my-bucket.s3.amazonaws.com/models.zip"),
        ("s3://my-bucket/pub/models/", "https://my-bucket.s3.amazonaws.com/pub/models/"),
        ("s3://my-bucket/", "https://my-bucket.s3.amazonaws.com/"),
        ("https://host/pub/models/", "https://host/pub/models/"),
        ("C:\\models.zip", None),
        ("/mnt/d/models", None),
        ("relative/models.zip", None),
    ],
)
def test_models_download_url(value, expected):
    assert inst_mod.models_download_url(value) == expected


@pytest.mark.parametrize("value", ["s3://bucket", "s3:///key.zip", "https://host/models", "s3://b/models.tar"])
def test_models_download_url_rejects_bad_urls(value):
    with pytest.raises(ValueError):
        inst_mod.models_download_url(value)


def _installer(tmp_path: Path, models_path) -> inst_mod.BFS2Installer:
    (tmp_path / "BFS").mkdir(exist_ok=True)
    return inst_mod.BFS2Installer(
        install_dir=tmp_path, install_cp3=False, models_path=models_path, log_fn=lambda _m: None
    )


def test_url_is_kept_out_of_models_path(tmp_path):
    installer = _installer(tmp_path, "s3://bkt/models.zip")
    assert installer.models_path is None
    assert installer.models_url == "https://bkt.s3.amazonaws.com/models.zip"
    local = _installer(tmp_path, str(tmp_path / "models"))
    assert local.models_url is None
    assert local.models_path == tmp_path / "models"


def test_copy_models_downloads_zip_and_copies(tmp_path, monkeypatch):
    installer = _installer(tmp_path, "https://example.test/models.zip")
    seen = {}

    def fake_download(url, dest, *, timeout=120):
        seen["url"] = url
        with zipfile.ZipFile(dest, "w") as zf:
            zf.writestr("models/segmentation_models/nuclei/a.pt", b"x")
            zf.writestr("models/labelfree/V/nuclei/m.ckpt", b"y")

    monkeypatch.setattr(installer, "_download_file", fake_download)
    installer._step_copy_models()
    assert seen["url"] == "https://example.test/models.zip"
    assert (tmp_path / "BFS/models/segmentation_models/nuclei/a.pt").read_bytes() == b"x"
    assert (tmp_path / "BFS/models/labelfree/V/nuclei/m.ckpt").read_bytes() == b"y"
    # The downloaded archive itself must not be copied into the models folder.
    assert not list((tmp_path / "BFS/models").rglob("*.zip"))


def test_copy_models_download_failure_names_url(tmp_path, monkeypatch):
    installer = _installer(tmp_path, "https://example.test/models.zip")

    def boom(url, dest, *, timeout=120):
        raise OSError("HTTP Error 403: Forbidden")

    monkeypatch.setattr(installer, "_download_file", boom)
    with pytest.raises(RuntimeError, match=r"example\.test/models\.zip.*403"):
        installer._step_copy_models()


HASH_A = "a" * 64


def _sums(files: dict[str, bytes]) -> str:
    import hashlib

    return "".join(f"{hashlib.sha256(b).hexdigest()}  {rel}\n" for rel, b in files.items())


def test_models_url_is_folder():
    assert inst_mod.models_url_is_folder("https://h/p/models/")
    assert not inst_mod.models_url_is_folder("https://h/p/models.zip")
    assert not inst_mod.models_url_is_folder("https://h/p/models.zip?x=/")


def test_parse_sha256sums():
    text = f"{HASH_A}  labelfree/V/nuclei/m.ckpt\n\n{HASH_A.upper()} *a.txt\n"
    assert inst_mod.parse_sha256sums(text) == [(HASH_A, "labelfree/V/nuclei/m.ckpt"), (HASH_A, "a.txt")]


@pytest.mark.parametrize(
    "line",
    [
        f"{HASH_A}  ../evil",
        f"{HASH_A}  /abs/path",
        f"{HASH_A}  a/../../b",
        f"{HASH_A}  C:/x",
        f"{HASH_A}  a\\b",
        "nothex  file",
        "",
    ],
)
def test_parse_sha256sums_rejects(line):
    with pytest.raises(ValueError):
        inst_mod.parse_sha256sums(line)


def _folder_downloader(files: dict[str, bytes], sums: str | None = None, base="https://h/pub/models/"):
    served = {base + "SHA256SUMS": (sums if sums is not None else _sums(files)).encode()}
    served.update({base + urllib.parse.quote(rel, safe="/"): data for rel, data in files.items()})

    def fake(url, dest, *, timeout=120):
        if url not in served:
            raise OSError(f"HTTP Error 404: {url}")
        dest.write_bytes(served[url])

    return fake


def test_copy_models_downloads_a_folder_and_verifies(tmp_path, monkeypatch):
    files = {"segmentation_models/nuclei/a.pt": b"x", "labelfree/V name/nuclei/m.ckpt": b"y"}
    installer = _installer(tmp_path, "https://h/pub/models/")
    monkeypatch.setattr(installer, "_download_file", _folder_downloader(files))
    installer._step_copy_models()
    assert (tmp_path / "BFS/models/segmentation_models/nuclei/a.pt").read_bytes() == b"x"
    assert (tmp_path / "BFS/models/labelfree/V name/nuclei/m.ckpt").read_bytes() == b"y"
    assert not (tmp_path / "BFS/models/SHA256SUMS.download").exists()


def test_copy_models_folder_checksum_mismatch(tmp_path, monkeypatch):
    files = {"a.pt": b"x"}
    installer = _installer(tmp_path, "https://h/pub/models/")
    monkeypatch.setattr(installer, "_download_file", _folder_downloader(files, sums=f"{HASH_A}  a.pt\n"))
    with pytest.raises(RuntimeError, match="Checksum mismatch for a.pt"):
        installer._step_copy_models()


def test_copy_models_folder_missing_manifest(tmp_path, monkeypatch):
    installer = _installer(tmp_path, "https://h/pub/models/")

    def forbidden(url, dest, *, timeout=120):
        raise OSError("HTTP Error 403")

    monkeypatch.setattr(installer, "_download_file", forbidden)
    with pytest.raises(RuntimeError, match=r"SHA256SUMS.*must end in /"):
        installer._step_copy_models()


def test_copy_models_folder_missing_file(tmp_path, monkeypatch):
    files = {"a.pt": b"x"}
    dl = _folder_downloader(files, sums=_sums(files) + f"{HASH_A}  gone.pt\n")
    installer = _installer(tmp_path, "https://h/pub/models/")
    monkeypatch.setattr(installer, "_download_file", dl)
    with pytest.raises(RuntimeError, match=r"Could not download .*gone\.pt"):
        installer._step_copy_models()


# --- default models URL ---------------------------------------------------


def test_default_models_url_is_a_public_folder_url():
    assert inst_mod.DEFAULT_MODELS_URL.startswith("s3://") and inst_mod.DEFAULT_MODELS_URL.endswith("/")
    assert inst_mod.models_url_is_folder(inst_mod.models_download_url(inst_mod.DEFAULT_MODELS_URL))


def test_default_models_only_when_none_given(tmp_path):
    (tmp_path / "BFS").mkdir(exist_ok=True)

    def make(**kw):
        return inst_mod.BFS2Installer(install_dir=tmp_path, install_cp3=False, log_fn=lambda _m: None, **kw)

    on = make(default_models=True)
    assert on.models_url_is_default and on.models_url == inst_mod.models_download_url(inst_mod.DEFAULT_MODELS_URL)
    assert not make().models_url and not make().models_url_is_default
    explicit = make(models_path="https://h/m.zip", default_models=True)
    assert not explicit.models_url_is_default and explicit.models_url == "https://h/m.zip"


def test_default_models_failure_only_warns(tmp_path, monkeypatch):
    logs = []
    (tmp_path / "BFS").mkdir(exist_ok=True)
    installer = inst_mod.BFS2Installer(
        install_dir=tmp_path, install_cp3=False, default_models=True, log_fn=logs.append
    )

    def boom(url, dest, *, timeout=120):
        raise OSError("HTTP Error 404: Not Found")

    monkeypatch.setattr(installer, "_download_file", boom)
    installer._step_copy_models()  # must not raise
    assert any("WARNING" in m and "default models" in m for m in logs)


def test_default_models_success_installs(tmp_path, monkeypatch):
    files = {"labelfree/x/m.ckpt": b"y"}
    (tmp_path / "BFS").mkdir(exist_ok=True)
    installer = inst_mod.BFS2Installer(
        install_dir=tmp_path, install_cp3=False, default_models=True, log_fn=lambda _m: None
    )
    monkeypatch.setattr(
        installer,
        "_download_file",
        _folder_downloader(files, base=inst_mod.models_download_url(inst_mod.DEFAULT_MODELS_URL)),
    )
    installer._step_copy_models()
    assert (tmp_path / "BFS/models/labelfree/x/m.ckpt").read_bytes() == b"y"
