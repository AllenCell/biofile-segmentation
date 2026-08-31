"""Tests for the installer redirecting uv's Python/cache/temp dirs.

On locked-down domain workstations, uv's default AppData locations are blocked
by group policy (os error 1260). The exe/GUI installer must pin uv's Python
install dir, cache dir, and scratch/temp into the chosen install path before
any uv command runs, mirroring install.sh / install.ps1.
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

# Mock tkinter only when it's actually unavailable (e.g., headless CI), so we
# don't replace a real tkinter and leak MagicMocks into unrelated tests.
try:
    import tkinter  # noqa: F401
except Exception:
    for _tk_mod in ["tkinter", "tkinter.ttk", "tkinter.filedialog", "tkinter.messagebox", "tkinter.scrolledtext"]:
        if _tk_mod not in sys.modules:
            sys.modules[_tk_mod] = MagicMock()

import install.bfs2_installer as inst_mod  # noqa: E402


@pytest.mark.unit
def test__uv_dir_env_points_into_install_path_not_appdata():
    """uv dir env vars resolve under the install dir, never AppData/Roaming."""
    bfs_dir = Path("/opt/bfs/BFS")
    env = inst_mod._uv_dir_env(bfs_dir)

    assert set(env) == {"UV_PYTHON_INSTALL_DIR", "UV_CACHE_DIR", "TMP", "TEMP", "TMPDIR"}
    for value in env.values():
        assert Path(value) == bfs_dir or bfs_dir in Path(value).parents
        assert "AppData" not in value
        assert "Roaming" not in value


@pytest.mark.unit
def test__redirect_uv_dirs_sets_environ_and_creates_dirs(tmp_path, monkeypatch):
    """_redirect_uv_dirs_into_install_path mutates os.environ and makes dirs."""
    monkeypatch.setattr(inst_mod.os, "environ", {})

    installer = inst_mod.BFS2Installer(
        install_dir=tmp_path,
        install_cp3=False,
        log_fn=lambda _msg: None,
    )
    installer._redirect_uv_dirs_into_install_path()

    bfs_dir = tmp_path.resolve() / "BFS"
    assert inst_mod.os.environ["UV_PYTHON_INSTALL_DIR"] == str(bfs_dir / ".uv-python")
    assert inst_mod.os.environ["UV_CACHE_DIR"] == str(bfs_dir / ".uv-cache")
    assert inst_mod.os.environ["TMP"] == str(bfs_dir / ".uv-tmp")
    assert inst_mod.os.environ["TEMP"] == str(bfs_dir / ".uv-tmp")
    assert inst_mod.os.environ["TMPDIR"] == str(bfs_dir / ".uv-tmp")

    assert (bfs_dir / ".uv-python").is_dir()
    assert (bfs_dir / ".uv-cache").is_dir()
    assert (bfs_dir / ".uv-tmp").is_dir()


@pytest.mark.unit
def test__redirect_uv_dirs_repoints_tempfile_on_a_second_install(tmp_path, monkeypatch):
    """A second install in the same process must not reuse the first .uv-tmp.

    tempfile caches gettempdir() in a module global on first use and never
    re-reads TMP/TEMP/TMPDIR, and the GUI stays alive between installs — so
    updating os.environ alone left wheel downloads and the uv --overrides file
    going into the PREVIOUS install dir (and raising FileNotFoundError once it
    was deleted).
    """
    monkeypatch.setattr(inst_mod.os, "environ", {})
    monkeypatch.setattr(inst_mod.tempfile, "tempdir", None)

    first, second = tmp_path / "install_3.13", tmp_path / "install_3.14"
    for install_dir in (first, second):
        installer = inst_mod.BFS2Installer(
            install_dir=install_dir,
            install_cp3=False,
            log_fn=lambda _msg: None,
        )
        installer._redirect_uv_dirs_into_install_path()
        # Consume the cache the way a real install does, so a stale value would stick.
        assert inst_mod.tempfile.gettempdir() == str(install_dir.resolve() / "BFS" / ".uv-tmp")

    with inst_mod.tempfile.TemporaryDirectory(prefix="probe_") as tmpdir:
        assert Path(tmpdir).parent == second.resolve() / "BFS" / ".uv-tmp"


@pytest.mark.unit
def test__redirect_uv_dirs_forces_python_preference_managed(tmp_path, monkeypatch):
    """A machine pinned to only-system is overridden to uv's default preference.

    only-system makes uv refuse the managed interpreter it just downloaded, which
    breaks 3.14/3.14t outright (no system build of either exists).
    """
    monkeypatch.setattr(inst_mod.os, "environ", {"UV_PYTHON_PREFERENCE": "only-system"})

    installer = inst_mod.BFS2Installer(install_dir=tmp_path, install_cp3=False, log_fn=lambda _msg: None)
    installer._redirect_uv_dirs_into_install_path()

    assert inst_mod.os.environ["UV_PYTHON_PREFERENCE"] == "managed"


@pytest.mark.unit
def test__redirect_uv_dirs_drops_conflicting_managed_python_env_vars(tmp_path, monkeypatch):
    """UV_MANAGED_PYTHON / UV_NO_MANAGED_PYTHON must be removed, not just overridden.

    uv treats them as mutually exclusive with --python-preference and hard-errors
    on their *presence* regardless of value ("the argument '--python-preference'
    cannot be used with '--no-managed-python'"). Leaving either one set would break
    every uv command the installer runs, not just venv creation.
    """
    monkeypatch.setattr(
        inst_mod.os,
        "environ",
        {"UV_NO_MANAGED_PYTHON": "1", "UV_MANAGED_PYTHON": "0"},
    )

    installer = inst_mod.BFS2Installer(install_dir=tmp_path, install_cp3=False, log_fn=lambda _msg: None)
    installer._redirect_uv_dirs_into_install_path()

    assert "UV_NO_MANAGED_PYTHON" not in inst_mod.os.environ
    assert "UV_MANAGED_PYTHON" not in inst_mod.os.environ
    assert inst_mod.os.environ["UV_PYTHON_PREFERENCE"] == "managed"


@pytest.mark.unit
def test__redirect_uv_dirs_logs_overridden_python_preference(tmp_path, monkeypatch):
    """The override names the previous value — the missing clue in the field report."""
    monkeypatch.setattr(inst_mod.os, "environ", {"UV_PYTHON_PREFERENCE": "only-system"})
    log: list[str] = []

    installer = inst_mod.BFS2Installer(install_dir=tmp_path, install_cp3=False, log_fn=log.append)
    installer._redirect_uv_dirs_into_install_path()

    message = " ".join(log)
    assert "UV_PYTHON_PREFERENCE" in message
    assert "only-system" in message


def _installer(tmp_path, log):
    return inst_mod.BFS2Installer(
        install_dir=tmp_path,
        install_cp3=False,
        log_fn=log.append,
    )


@pytest.mark.unit
def test_report_copied_models_reports_legacy_cellpose_tree(tmp_path):
    """A legacy `cellpose/` bundle is reported at its installed path, not skipped."""
    source = tmp_path / "src" / "models"
    nuclei = source / "cellpose" / "nuclei"
    nuclei.mkdir(parents=True)
    (nuclei / "cpsam_finetuned").touch()
    (nuclei / ".hidden").touch()
    dest = tmp_path / "BFS" / "models"
    log: list[str] = []

    _installer(tmp_path, log)._report_copied_models(source, dest)

    installed = dest / "cellpose" / "nuclei"
    assert any(f"Found 1 nuclei model(s) at {installed}" in line for line in log)
    assert not any("WARNING" in line for line in log)


@pytest.mark.unit
def test_report_copied_models_warns_when_source_has_no_role_dirs(tmp_path):
    """A source that flattened away the role folders warns instead of staying silent."""
    source = tmp_path / "src" / "models"
    source.mkdir(parents=True)
    (source / "cpsam_finetuned").touch()
    log: list[str] = []

    _installer(tmp_path, log)._report_copied_models(source, tmp_path / "BFS" / "models")

    assert any("WARNING: no nuclei/cell models found" in line for line in log)


@pytest.mark.unit
def test_report_copied_models_ignores_empty_role_dir(tmp_path):
    """An empty role dir contributes no count and still triggers the warning."""
    source = tmp_path / "src" / "models"
    (source / "segmentation_models" / "nuclei").mkdir(parents=True)
    log: list[str] = []

    _installer(tmp_path, log)._report_copied_models(source, tmp_path / "BFS" / "models")

    assert any("WARNING: no nuclei/cell models found" in line for line in log)


@pytest.mark.unit
def test_report_copied_models_ignores_stale_destination_models(tmp_path):
    """Models left by a previous install are never reported as freshly copied.

    The copy merges into the destination, so scanning it would let an empty
    source inherit a prior install's models and look successful.
    """
    source = tmp_path / "src" / "models"
    source.mkdir(parents=True)
    dest = tmp_path / "BFS" / "models"
    stale = dest / "segmentation_models" / "nuclei"
    stale.mkdir(parents=True)
    (stale / "model_from_previous_install").touch()
    log: list[str] = []

    _installer(tmp_path, log)._report_copied_models(source, dest)

    assert any("WARNING: no nuclei/cell models found" in line for line in log)
    assert not any("Found" in line for line in log)


@pytest.mark.unit
def test_install_ps1_is_utf8_with_bom_so_windows_powershell_decodes_it():
    """install.bat launches Windows PowerShell 5.1, which decodes a BOM-less file using the
    system code page. install.ps1 carries non-ASCII (em dashes) inside user-facing Write-Host
    error strings, so without the BOM those messages render as mojibake on a stock Windows box.
    """
    raw = (Path(__file__).resolve().parents[1] / "install" / "install.ps1").read_bytes()

    assert raw.startswith(b"\xef\xbb\xbf"), "install.ps1 must be saved as UTF-8 with BOM"
    raw.decode("utf-8-sig")  # raises if the bytes are not valid UTF-8


@pytest.mark.unit
def test_install_ps1_enforces_an_explicitly_requested_python_variant():
    """No CI job runs PowerShell, so this contract is asserted statically.

    Find-SystemPython used $PreferVersion only to order candidates and then accepted any
    interpreter >= MinVersion, so an explicit `-PythonVersion 3.14t` could silently produce a
    GIL-enabled 3.14 — or a 3.13 — environment. Every call site must opt into the exact match.
    """
    ps1 = (Path(__file__).resolve().parents[1] / "install" / "install.ps1").read_text(encoding="utf-8-sig")

    assert "[switch]$RequireExact" in ps1
    assert "function Test-PythonFreeThreaded" in ps1
    assert "Py_GIL_DISABLED" in ps1, "free-threading must be probed, not inferred from --version"
    # A 3.14t request has to consider the t-suffixed install dir, which was never in the list.
    assert "Python${prefVer}t\\python.exe" in ps1

    call_sites = [line for line in ps1.splitlines() if "Find-SystemPython -MinVersion" in line]
    assert call_sites, "expected Find-SystemPython call sites"
    for line in call_sites:
        assert "-RequireExact:$script:PythonVersionExplicit" in line, f"unguarded call site: {line.strip()}"


@pytest.mark.unit
def test_install_ps1_builds_the_cp3_venv_without_free_threading():
    """Cellpose 3 gains nothing from free-threading and cp314t wheel coverage is far thinner,
    so a 3.14t main env must not drag .venv-cp3 onto the same ABI. install.sh already strips
    the suffix (`CP3_PYTHON="${USED_PYTHON%t}"`); install.ps1 passed it through unchanged.
    """
    ps1 = (Path(__file__).resolve().parents[1] / "install" / "install.ps1").read_text(encoding="utf-8-sig")

    assert "$cp3Requested = $script:UsedPython" in ps1
    assert "RequestedPython = $cp3Requested" in ps1, ".venv-cp3 must use the stripped interpreter"
    # $script:UsedPython arrives either as a version string ("3.14t") or as a resolved path
    # ending in python.exe. Only the former carries a strippable suffix, so the path form has
    # to be probed — otherwise a free-threaded interpreter path reaches CP3 untouched.
    assert "Test-PythonFreeThreaded $cp3Requested" in ps1, "the resolved-path case must be probed too"
    assert "sys.version_info.major" in ps1, "a free-threaded path must be mapped back to a version string"
    # If that probe fails the interpreter is still CONFIRMED free-threaded, so warning and
    # forwarding it would build the very cp314t env this block prevents. It must fail away.
    assert '$cp3Requested = "3.13"' in ps1, "a failed version probe must fall back to a GIL version"
