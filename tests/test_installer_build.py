"""Tests for installer build and version-aware update logic.

Covers:
- build_installer.patch_installer_constants() patches BFS2_BRANCH
- bfs2_installer._read_installed_version() parses pyproject.toml
- bfs2_installer._step_clone_repo() version-mismatch detection
"""

from __future__ import annotations

import fnmatch
import hashlib
import io
import os
import re
import ssl
import subprocess
import sys
import textwrap
import types
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

# Mock tkinter before importing bfs2_installer (not available in headless CI)
for _tk_mod in ["tkinter", "tkinter.ttk", "tkinter.filedialog", "tkinter.messagebox", "tkinter.scrolledtext"]:
    if _tk_mod not in sys.modules:
        sys.modules[_tk_mod] = MagicMock()

import install.bfs2_installer as inst_mod  # noqa: E402

# ---------------------------------------------------------------------------
# patch_installer_constants tests
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestPatchInstallerConstants:
    """Test that build_installer.patch_installer_constants patches all constants."""

    FAKE_INSTALLER_SOURCE = textwrap.dedent("""\
        BFS2_VERSION = "__VERSION__"
        BFS2_REPO_URL = "https://github.com/AllenCell/biofile-segmentation.git"
        BFS2_BRANCH = "main"
        BFS2_BASE_DEPS = []  # __BASE_DEPS__
        BFS2_OPTIONAL_DEPS = {}  # __OPTIONAL_DEPS__
        BFS2_OVERRIDE_DEPS = []  # __OVERRIDE_DEPS__
    """)

    def _patch_and_return(self, version: str, repo_url: str, branch: str) -> str:
        """Run patch_installer_constants with faked file reads."""
        import install.build_installer as build_mod

        with (
            patch.object(Path, "read_text", return_value=self.FAKE_INSTALLER_SOURCE),
            patch("tomllib.loads") as mock_loads,
        ):
            mock_loads.return_value = {
                "project": {
                    "dependencies": ["numpy>=1.24"],
                    "optional-dependencies": {"dev": ["pytest"]},
                },
                "tool": {"uv": {"override-dependencies": ["napari[pyside6]>=0.8"]}},
            }
            return build_mod.patch_installer_constants(version, repo_url, branch)

    def test_patch_installer_constants_version_replaced(self):
        """Test that __VERSION__ placeholder is replaced with concrete version."""
        result = self._patch_and_return("2.6.0", "https://example.com/repo.git", "v2.6.0")
        assert 'BFS2_VERSION = "2.6.0"' in result
        assert "__VERSION__" not in result

    def test_patch_installer_constants_repo_url_replaced(self):
        """Test that BFS2_REPO_URL is replaced with the provided URL."""
        result = self._patch_and_return("2.6.0", "https://example.com/custom.git", "v2.6.0")
        assert 'BFS2_REPO_URL = "https://example.com/custom.git"' in result

    def test_patch_installer_constants_branch_set_to_tag(self):
        """Test that BFS2_BRANCH is patched from 'main' to a release tag."""
        result = self._patch_and_return("2.6.0", "https://example.com/repo.git", "v2.6.0")
        assert 'BFS2_BRANCH = "v2.6.0"' in result
        assert 'BFS2_BRANCH = "main"' not in result

    def test_patch_installer_constants_branch_custom_value(self):
        """Test that BFS2_BRANCH accepts arbitrary branch names."""
        result = self._patch_and_return("2.6.0", "https://example.com/repo.git", "release/2.6")
        assert 'BFS2_BRANCH = "release/2.6"' in result

    def test_patch_installer_constants_base_deps_injected(self):
        """Test that BFS2_BASE_DEPS is replaced with actual dependencies."""
        result = self._patch_and_return("2.6.0", "https://example.com/repo.git", "v2.6.0")
        assert "numpy>=1.24" in result
        assert "# __BASE_DEPS__" not in result

    def test_patch_installer_constants_optional_deps_injected(self):
        """Test that BFS2_OPTIONAL_DEPS is replaced with actual optional groups."""
        result = self._patch_and_return("2.6.0", "https://example.com/repo.git", "v2.6.0")
        assert "pytest" in result
        assert "# __OPTIONAL_DEPS__" not in result

    def test_patch_installer_constants_override_deps_injected(self):
        """Test that [tool.uv] override-dependencies is carried into the bundle."""
        result = self._patch_and_return("2.6.0", "https://example.com/repo.git", "v2.6.0")
        assert "napari[pyside6]>=0.8" in result
        assert "# __OVERRIDE_DEPS__" not in result

    def test_patch_installer_constants_override_deps_missing_table(self):
        """A pyproject with no [tool.uv] table patches to an empty list, not a crash."""
        import install.build_installer as build_mod

        with (
            patch.object(Path, "read_text", return_value=self.FAKE_INSTALLER_SOURCE),
            patch("tomllib.loads") as mock_loads,
        ):
            mock_loads.return_value = {"project": {"dependencies": [], "optional-dependencies": {}}}
            result = build_mod.patch_installer_constants("2.6.0", "https://example.com/repo.git", "v2.6.0")
        assert "BFS2_OVERRIDE_DEPS = []" in result
        assert "# __OVERRIDE_DEPS__" not in result


# ---------------------------------------------------------------------------
# _read_installed_version tests (exercises real BFS2Installer method)
# ---------------------------------------------------------------------------


def _make_installer() -> inst_mod.BFS2Installer:
    """Create a BFS2Installer with mocked GUI dependencies."""
    with patch.object(inst_mod.BFS2Installer, "__init__", lambda self, *a, **k: None):
        installer = inst_mod.BFS2Installer.__new__(inst_mod.BFS2Installer)
    # __init__ is bypassed above, so seed the state fork pre-installs record into.
    installer._preinstalled_dist_names = set()
    installer._unavailable_dist_names = set()
    installer.shortcuts = False
    return installer


@pytest.mark.unit
class TestInstallCpdinoBackbone:
    """_install_cpdino_backbone installs dinov3 from the archive URL, non-fatally."""

    def _installer(self):
        installer = _make_installer()
        installer._uv = "uv"
        installer.log = MagicMock()
        installer._venv_python = MagicMock(return_value="python")
        return installer

    def test_installs_from_archive_url_not_git(self, tmp_path):
        installer = self._installer()
        ok = subprocess.CompletedProcess([], 0, stdout="", stderr="")
        with patch.object(inst_mod, "_run", return_value=ok) as mock_run:
            installer._install_cpdino_backbone(tmp_path, tmp_path)
        cmd = mock_run.call_args.args[0]
        assert inst_mod.DINOV3_ARCHIVE_URL in cmd
        # Archive URL avoids a git-on-PATH dependency.
        assert "git+" not in inst_mod.DINOV3_ARCHIVE_URL
        assert inst_mod.DINOV3_ARCHIVE_URL.endswith(".zip")

    def test_archive_url_is_pinned_to_a_commit_not_floating_main(self):
        # Reproducible + force-push safe: the archive must reference a commit SHA,
        # never the floating `refs/heads/main` branch.
        assert "refs/heads/main" not in inst_mod.DINOV3_ARCHIVE_URL
        assert inst_mod.DINOV3_COMMIT in inst_mod.DINOV3_ARCHIVE_URL
        assert re.fullmatch(r"[0-9a-f]{40}", inst_mod.DINOV3_COMMIT)

    def test_failure_is_non_fatal_and_warns(self, tmp_path):
        installer = self._installer()
        fail = subprocess.CompletedProcess([], 1, stdout="boom", stderr="boom")
        with patch.object(inst_mod, "_run", return_value=fail):
            # Must not raise — a dinov3 hiccup can't abort the whole install.
            installer._install_cpdino_backbone(tmp_path, tmp_path)
        warned = " ".join(str(c.args[0]) for c in installer.log.call_args_list)
        assert "dinov3 install failed" in warned

    def test_run_exception_is_non_fatal_and_warns(self, tmp_path):
        # A _run watchdog timeout (or Popen OSError) must be swallowed, not
        # propagated — otherwise it aborts the whole BFS install.
        installer = self._installer()
        with patch.object(inst_mod, "_run", side_effect=subprocess.TimeoutExpired("uv", 1800)):
            installer._install_cpdino_backbone(tmp_path, tmp_path)
        warned = " ".join(str(c.args[0]) for c in installer.log.call_args_list)
        assert "dinov3 install failed" in warned


@pytest.mark.unit
class TestReadInstalledVersion:
    """Test BFS2Installer._read_installed_version against real pyproject.toml files."""

    def test_read_installed_version_standard_parses_correctly(self, tmp_path):
        """Test that a standard pyproject.toml version is read correctly."""
        (tmp_path / "pyproject.toml").write_text('[project]\nname = "bfs2"\nversion = "2.6.0"\n')
        installer = _make_installer()
        assert installer._read_installed_version(tmp_path) == "2.6.0"

    def test_read_installed_version_missing_pyproject_returns_none(self, tmp_path):
        """Test that a missing pyproject.toml returns None."""
        installer = _make_installer()
        assert installer._read_installed_version(tmp_path) is None

    def test_read_installed_version_no_field_returns_none(self, tmp_path):
        """Test that a pyproject.toml without version field returns None."""
        (tmp_path / "pyproject.toml").write_text('[project]\nname = "bfs2"\n')
        installer = _make_installer()
        assert installer._read_installed_version(tmp_path) is None

    def test_read_installed_version_multiple_versions_parsed(self, tmp_path):
        """Test that various version formats are parsed correctly."""
        installer = _make_installer()
        for ver in ["1.0.0", "2.4.0", "3.0.0-rc1"]:
            (tmp_path / "pyproject.toml").write_text(f'[project]\nname = "bfs2"\nversion = "{ver}"\n')
            assert installer._read_installed_version(tmp_path) == ver

    def test_read_installed_version_extra_whitespace_parsed(self, tmp_path):
        """Test that version lines with extra whitespace are still parsed."""
        (tmp_path / "pyproject.toml").write_text('[project]\nname = "bfs2"\nversion  =  "2.6.0"\n')
        installer = _make_installer()
        assert installer._read_installed_version(tmp_path) == "2.6.0"

    def test_read_installed_version_empty_file_returns_none(self, tmp_path):
        """Test that an empty pyproject.toml returns None."""
        (tmp_path / "pyproject.toml").write_text("")
        installer = _make_installer()
        assert installer._read_installed_version(tmp_path) is None

    def test_read_installed_version_malformed_toml_returns_none(self, tmp_path):
        """Test that a malformed pyproject.toml returns None instead of crashing."""
        (tmp_path / "pyproject.toml").write_text("this is not valid toml [[[")
        installer = _make_installer()
        assert installer._read_installed_version(tmp_path) is None


# ---------------------------------------------------------------------------
# Version mismatch detection (exercises real _step_clone_repo logic)
# ---------------------------------------------------------------------------


def _version_needs_update(installed_version: str | None, bfs2_version: str) -> bool:
    """Reproduce the version comparison from _step_clone_repo.

    This mirrors the exact condition: ``expected and installed != expected``.
    """
    expected_version = bfs2_version if bfs2_version != "__VERSION__" else None
    return bool(expected_version and installed_version != expected_version)


@pytest.mark.unit
class TestStepCloneRepoVersionCheck:
    """Test the version comparison logic used in _step_clone_repo."""

    def test_step_clone_repo_stale_version_triggers_update(self):
        """Test that older installed version triggers source update."""
        assert _version_needs_update("2.4.0", "2.6.0") is True

    def test_step_clone_repo_matching_version_skips_update(self):
        """Test that matching version skips update."""
        assert _version_needs_update("2.6.0", "2.6.0") is False

    def test_step_clone_repo_dev_mode_skips_check(self):
        """Test that __VERSION__ (dev mode) skips version check entirely."""
        assert _version_needs_update("2.4.0", "__VERSION__") is False

    def test_step_clone_repo_none_version_triggers_update(self):
        """Test that unreadable version (None) triggers update when expected is concrete."""
        assert _version_needs_update(None, "2.6.0") is True

    def test_step_clone_repo_newer_installed_triggers_update(self):
        """Test that even a newer installed version triggers update to match expected."""
        assert _version_needs_update("2.7.0", "2.6.0") is True

    def test_step_clone_repo_prerelease_mismatch_triggers_update(self):
        """Test that pre-release vs release mismatch triggers update."""
        assert _version_needs_update("2.6.0-rc1", "2.6.0") is True

    def test_step_clone_repo_dev_mode_none_version_skips_check(self):
        """Test that None installed + dev mode does not trigger update."""
        assert _version_needs_update(None, "__VERSION__") is False


# ---------------------------------------------------------------------------
# _update_existing_clone verification fallback test
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestUpdateExistingCloneFallback:
    """Test that _update_existing_clone falls back to re-clone on verification failure."""

    def test_update_existing_clone_verify_failure_triggers_reclone(self, tmp_path):
        """Test that _verify_source_tree failure falls through to re-clone."""
        installer = _make_installer()
        installer.log = MagicMock()

        bfs_dir = tmp_path / "BFS"
        bfs_dir.mkdir()

        # Make fetch+checkout succeed but verify fail
        def fake_run(cmd, **kwargs):
            result = MagicMock()
            result.returncode = 0
            return result

        def fake_verify(d):
            raise RuntimeError("pyproject.toml missing")

        with (
            patch.object(inst_mod, "_run", side_effect=fake_run),
            patch.object(installer, "_verify_source_tree", side_effect=fake_verify),
            patch.object(inst_mod, "BFS2_BRANCH", "v2.6.0"),
            patch.object(inst_mod, "BFS2_REPO_URL", "https://example.com/repo.git"),
            patch("shutil.rmtree") as mock_rmtree,
        ):
            installer._update_existing_clone(bfs_dir)

        # Should have logged the verification failure and attempted re-clone
        log_messages = [str(c) for c in installer.log.call_args_list]
        assert any("failed verification" in m for m in log_messages)
        mock_rmtree.assert_called_once_with(bfs_dir)


# ---------------------------------------------------------------------------
# UI launcher CWD tests — bundled Cellpose models live under <bfs_dir>/models
# and the CSV default cellpose_model_dir is "models/segmentation_models"
# (relative). The UI launchers must cd into bfs_dir before starting Streamlit,
# otherwise the segmentation page only shows the "(built-in)" fallback.
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestUILaunchersChangeDir:
    """Regression: UI launchers must set CWD to bfs_dir so model discovery works."""

    def _run_launcher_creation(self, tmp_path, platform: str):
        installer = _make_installer()
        installer.log = MagicMock()
        bfs_dir = tmp_path / "BFS"
        (bfs_dir / ".venv" / "Scripts").mkdir(parents=True)
        (bfs_dir / ".venv" / "bin").mkdir(parents=True)
        if platform == "windows":
            installer._create_windows_launchers(bfs_dir)
        else:
            installer._create_linux_launchers(bfs_dir)
        return bfs_dir

    def test_create_windows_launchers_ui_bat_changes_directory_success(self, tmp_path):
        """Verify generated Windows .bat UI launcher changes to bfs_dir before running Streamlit."""
        bfs_dir = self._run_launcher_creation(tmp_path, "windows")
        content = (bfs_dir / "bfs2-ui.bat").read_text()
        assert f'cd /d "{bfs_dir}"' in content

    def test_create_windows_launchers_ui_ps1_sets_location_success(self, tmp_path):
        """Verify generated Windows .ps1 UI launcher sets location to bfs_dir before running Streamlit."""
        bfs_dir = self._run_launcher_creation(tmp_path, "windows")
        content = (bfs_dir / "bfs2-ui.ps1").read_text()
        assert f'Set-Location -LiteralPath "{bfs_dir}"' in content

    def test_create_linux_launchers_ui_sh_changes_directory_success(self, tmp_path):
        """Verify generated Linux .sh UI launcher changes to bfs_dir before running Streamlit."""
        bfs_dir = self._run_launcher_creation(tmp_path, "linux")
        content = (bfs_dir / "bfs2-ui.sh").read_text()
        assert f'cd "{bfs_dir}"' in content


# ---------------------------------------------------------------------------
# _preinstall_pylibczirw_py314 tests — pylibCZIrw is a core dep but
# Zeiss ships no cp314/cp314t wheels, so the installer pre-installs the right
# ABI wheel from the derekthirstrup fork release v6.1.0+py314.
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestPreinstallPylibczirwPy314Cp314:
    """Test the pylibCZIrw cp314 (regular) fork-wheel pre-install path."""

    def test_preinstall_pylibczirw_py314_skips_when_minor_is_3_13(self, tmp_path):
        """Non-3.14 interpreters skip the pre-install entirely."""
        installer = _make_installer()
        installer.log = MagicMock()
        with patch.object(installer, "_detect_venv_python_minor", return_value="3.13"):
            installer._preinstall_pylibczirw_py314(tmp_path, tmp_path)
        assert not any("Pre-installing pylibCZIrw" in str(c) for c in installer.log.call_args_list)

    def test_preinstall_pylibczirw_cp314_skips_when_platform_unsupported(self, tmp_path):
        """Platforms without a fork wheel (e.g. Windows ARM64) log and return."""
        installer = _make_installer()
        installer.log = MagicMock()
        with (
            patch.object(installer, "_detect_venv_python_minor", return_value="3.14"),
            patch.object(inst_mod, "IS_WINDOWS", False),
            patch.object(inst_mod, "IS_LINUX", False),
            patch.object(inst_mod, "IS_MACOS", False),
            patch.object(inst_mod, "IS_X86_64", False),
            patch.object(inst_mod, "IS_ARM64", False),
        ):
            installer._preinstall_pylibczirw_py314(tmp_path, tmp_path)
        log_messages = [str(c) for c in installer.log.call_args_list]
        assert any("Skipping pylibCZIrw cp314" in m for m in log_messages)

    def test_preinstall_pylibczirw_cp314_raises_when_sha_unpinned(self, tmp_path):
        """Empty SHA dict on a supported platform raises with a pointer to the constants block."""
        installer = _make_installer()
        installer.log = MagicMock()
        with (
            patch.object(installer, "_detect_venv_python_minor", return_value="3.14"),
            patch.object(inst_mod, "IS_WINDOWS", True),
            patch.object(inst_mod, "IS_LINUX", False),
            patch.object(inst_mod, "IS_MACOS", False),
            patch.object(inst_mod, "IS_X86_64", True),
            patch.object(inst_mod, "PYLIBCZIRW_CP314_SHA256", {}),
            pytest.raises(RuntimeError, match=r"No SHA256 pinned for pylibCZIrw cp314.*PYLIBCZIRW_CP314_SHA256"),
        ):
            installer._preinstall_pylibczirw_py314(tmp_path, tmp_path)

    def test_preinstall_pylibczirw_cp314_installs_when_sha_matches(self, tmp_path):
        """Supported cp314 platform installs the wheel when pinned SHA matches."""
        import hashlib

        installer = _make_installer()
        installer.log = MagicMock()
        installer._uv = "uv"
        installer._venv_python = lambda _v: "python"  # type: ignore[method-assign]

        wheel_bytes = b"fake-cp314-wheel-bytes"
        expected_sha = hashlib.sha256(wheel_bytes).hexdigest()

        def fake_download(_url, dest):
            Path(dest).write_bytes(wheel_bytes)

        ok = MagicMock()
        ok.returncode = 0
        ok.stderr = ""

        with (
            patch.object(installer, "_detect_venv_python_minor", return_value="3.14"),
            patch.object(inst_mod, "IS_WINDOWS", True),
            patch.object(inst_mod, "IS_LINUX", False),
            patch.object(inst_mod, "IS_MACOS", False),
            patch.object(inst_mod, "IS_X86_64", True),
            patch.object(inst_mod, "PYLIBCZIRW_CP314_SHA256", {"win_amd64": expected_sha}),
            patch.object(installer, "_download_file", side_effect=fake_download),
            patch.object(inst_mod, "_run", return_value=ok) as mock_run,
        ):
            installer._preinstall_pylibczirw_py314(tmp_path, tmp_path)

        assert mock_run.call_count == 1
        called_cmd = mock_run.call_args.args[0]
        assert called_cmd[:3] == ["uv", "pip", "install"]
        assert called_cmd[-1].endswith("pylibczirw-6.1.0+py314.fork-cp314-cp314-win_amd64.whl")
        log_messages = [str(c) for c in installer.log.call_args_list]
        assert any("cp314 wheel for win_amd64" in m for m in log_messages)
        assert any("SHA256 verified" in m for m in log_messages)

    def test_preinstall_pylibczirw_cp314_raises_on_sha_mismatch(self, tmp_path):
        """Wheel whose SHA256 doesn't match the pinned value is rejected."""
        installer = _make_installer()
        installer.log = MagicMock()
        installer._uv = "uv"
        installer._venv_python = lambda _v: "python"  # type: ignore[method-assign]

        wheel_bytes = b"not-a-real-wheel"

        def fake_download(_url, dest):
            Path(dest).write_bytes(wheel_bytes)

        with (
            patch.object(installer, "_detect_venv_python_minor", return_value="3.14"),
            patch.object(inst_mod, "IS_WINDOWS", True),
            patch.object(inst_mod, "IS_LINUX", False),
            patch.object(inst_mod, "IS_MACOS", False),
            patch.object(inst_mod, "IS_X86_64", True),
            patch.object(inst_mod, "PYLIBCZIRW_CP314_SHA256", {"win_amd64": "deadbeef" * 8}),
            patch.object(installer, "_download_file", side_effect=fake_download),
            pytest.raises(RuntimeError, match="cp314 wheel SHA256 mismatch"),
        ):
            installer._preinstall_pylibczirw_py314(tmp_path, tmp_path)


@pytest.mark.unit
class TestPreinstallPylibczirwPy314Cp314t:
    """Test the pylibCZIrw cp314t (free-threaded) fork-wheel pre-install path."""

    def test_preinstall_pylibczirw_cp314t_installs_when_sha_matches(self, tmp_path):
        """Free-threaded 3.14t venv pulls the cp314t-tagged wheel and installs it."""
        import hashlib

        installer = _make_installer()
        installer.log = MagicMock()
        installer._uv = "uv"
        installer._venv_python = lambda _v: "python"  # type: ignore[method-assign]

        wheel_bytes = b"fake-cp314t-wheel-bytes"
        expected_sha = hashlib.sha256(wheel_bytes).hexdigest()

        captured_urls: list[str] = []

        def fake_download(url, dest):
            captured_urls.append(str(url))
            Path(dest).write_bytes(wheel_bytes)

        ok = MagicMock()
        ok.returncode = 0
        ok.stderr = ""

        with (
            patch.object(installer, "_detect_venv_python_minor", return_value="3.14t"),
            patch.object(inst_mod, "IS_WINDOWS", False),
            patch.object(inst_mod, "IS_LINUX", True),
            patch.object(inst_mod, "IS_MACOS", False),
            patch.object(inst_mod, "IS_X86_64", True),
            patch.object(inst_mod, "PYLIBCZIRW_CP314T_SHA256", {"manylinux_2_39_x86_64": expected_sha}),
            patch.object(installer, "_download_file", side_effect=fake_download),
            patch.object(inst_mod, "_run", return_value=ok) as mock_run,
        ):
            installer._preinstall_pylibczirw_py314(tmp_path, tmp_path)

        assert mock_run.call_count == 1
        called_cmd = mock_run.call_args.args[0]
        assert called_cmd[:3] == ["uv", "pip", "install"]
        assert called_cmd[-1].endswith("pylibczirw-6.1.0+py314.fork-cp314-cp314t-manylinux_2_39_x86_64.whl")
        assert captured_urls and "cp314-cp314t-manylinux_2_39_x86_64" in captured_urls[0]
        log_messages = [str(c) for c in installer.log.call_args_list]
        assert any("cp314t wheel for manylinux_2_39_x86_64" in m for m in log_messages)

    def test_preinstall_pylibczirw_cp314t_raises_when_sha_unpinned(self, tmp_path):
        """3.14t on a supported platform with no cp314t SHA pinned points at the cp314t dict."""
        installer = _make_installer()
        installer.log = MagicMock()
        with (
            patch.object(installer, "_detect_venv_python_minor", return_value="3.14t"),
            patch.object(inst_mod, "IS_WINDOWS", True),
            patch.object(inst_mod, "IS_LINUX", False),
            patch.object(inst_mod, "IS_MACOS", False),
            patch.object(inst_mod, "IS_X86_64", True),
            patch.object(inst_mod, "PYLIBCZIRW_CP314T_SHA256", {}),
            pytest.raises(
                RuntimeError,
                match=r"No SHA256 pinned for pylibCZIrw cp314t.*PYLIBCZIRW_CP314T_SHA256",
            ),
        ):
            installer._preinstall_pylibczirw_py314(tmp_path, tmp_path)

    def test_preinstall_pylibczirw_cp314t_raises_on_sha_mismatch(self, tmp_path):
        """cp314t wheel whose SHA doesn't match the pinned value is rejected."""
        installer = _make_installer()
        installer.log = MagicMock()
        installer._uv = "uv"
        installer._venv_python = lambda _v: "python"  # type: ignore[method-assign]

        wheel_bytes = b"not-a-real-cp314t-wheel"

        def fake_download(_url, dest):
            Path(dest).write_bytes(wheel_bytes)

        with (
            patch.object(installer, "_detect_venv_python_minor", return_value="3.14t"),
            patch.object(inst_mod, "IS_WINDOWS", True),
            patch.object(inst_mod, "IS_LINUX", False),
            patch.object(inst_mod, "IS_MACOS", False),
            patch.object(inst_mod, "IS_X86_64", True),
            patch.object(inst_mod, "PYLIBCZIRW_CP314T_SHA256", {"win_amd64": "deadbeef" * 8}),
            patch.object(installer, "_download_file", side_effect=fake_download),
            pytest.raises(RuntimeError, match="cp314t wheel SHA256 mismatch"),
        ):
            installer._preinstall_pylibczirw_py314(tmp_path, tmp_path)

    def test_preinstall_pylibczirw_cp314t_skips_when_platform_unsupported(self, tmp_path):
        """Unsupported platform under 3.14t logs the cp314t-tagged skip message."""
        installer = _make_installer()
        installer.log = MagicMock()
        with (
            patch.object(installer, "_detect_venv_python_minor", return_value="3.14t"),
            patch.object(inst_mod, "IS_WINDOWS", False),
            patch.object(inst_mod, "IS_LINUX", False),
            patch.object(inst_mod, "IS_MACOS", False),
            patch.object(inst_mod, "IS_X86_64", False),
            patch.object(inst_mod, "IS_ARM64", False),
        ):
            installer._preinstall_pylibczirw_py314(tmp_path, tmp_path)
        log_messages = [str(c) for c in installer.log.call_args_list]
        assert any("Skipping pylibCZIrw cp314t" in m for m in log_messages)


# ---------------------------------------------------------------------------
# _preinstall_opencv_py314 tests — opencv-python-headless 4.13.x ships only
# abi3 wheels, which fail to load under cp314t (no python3.dll forwarder on
# Windows free-threaded). We host a real cp314t-tagged build (PR #1051 patch)
# at derekthirstrup/opencv-python and pre-install it before uv's resolver runs.
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.unit
class TestPublicWheelHost:
    """The base install's wheels must come from a host with no credentials.

    WHEEL_RELEASE_REPO is internal: every URL built from it 404s on an end-user
    machine. The frozen installers survive that by bundling, but install.sh has
    no bundled-wheel path, so anything it downloads has to be publicly readable.
    """

    def test_every_prebuilt_wheel_uses_the_public_host(self):
        """No installed wheel may come from a host that needs credentials.

        Every *_RELEASE constant BFS2 downloads a wheel from must be publicly
        readable: install.sh has no bundled-wheel fallback and end-user machines
        send no credentials. The TensorRT stack is included deliberately —
        "non-fatal install" is not the same as "optional", since a missing TRT
        wheel silently costs the GPU acceleration the environment was built for.
        """
        for name in (
            "MAHOTAS_WHEEL_RELEASE",
            "CENTROSOME_WHEEL_RELEASE",
            "FREETHREADED_WHEELS_RELEASE",
            "TENSORRT_CP314T_RELEASE",
        ):
            assert hasattr(inst_mod, name), f"{name} no longer exists — re-point this test"
            assert inst_mod.PUBLIC_WHEEL_REPO in getattr(inst_mod, name), f"{name} must use the public wheel host"

        # Nothing may resolve back to the private source repo or the internal
        # mirror; both 404 without credentials.
        for name in dir(inst_mod):
            if not name.endswith("_RELEASE"):
                continue
            url = getattr(inst_mod, name)
            if not isinstance(url, str) or "github.com" not in url:
                continue
            assert "derekthirstrup/BFS/" not in url, f"{name} points at the private repo"
            assert "biofile-segmentation" not in url, f"{name} points at the internal mirror"

    @pytest.mark.personal_repo_only
    def test_public_host_survives_the_allencell_url_rewriters(self, tmp_path):
        """Both sides must resolve the SAME url, or one of them breaks.

        Runs the real rewriters over a scratch tree rather than re-parsing their
        REWRITES tables: rewrite_urls_for_personal.py builds its entries with
        f-strings, so a regex-based version of this test silently found zero
        rules and passed no matter what.
        """
        repo_root = Path(__file__).resolve().parents[1]
        url = f"https://github.com/{inst_mod.PUBLIC_WHEEL_REPO}/releases/download/x/y.whl"
        canary = "https://github.com/AllenCell/biofile-segmentation/releases/download/x/y.whl"
        for script in ("rewrite_urls_for_allencell.py", "rewrite_urls_for_personal.py"):
            work = tmp_path / script
            work.mkdir()
            target = work / "urls.txt"
            target.write_text(f"{url}\n{canary}\n", encoding="utf-8")
            subprocess.run(
                [sys.executable, str(repo_root / ".github" / "scripts" / script)],
                cwd=work,
                check=True,
                capture_output=True,
            )
            after = target.read_text(encoding="utf-8").splitlines()
            assert after[0] == url, f"{script} rewrote the public wheel host to {after[0]}"
            if script == "rewrite_urls_for_allencell.py":
                # Proves the rewriter actually ran and would have caught a
                # colliding host, so the assertion above is not vacuous.
                assert after[1] != canary, "rewriter did not run — the check above proves nothing"


@pytest.mark.unit
class TestInstallShWheelDownload:
    """install.sh is the one installer with no bundled-wheel fallback."""

    def _install_sh(self) -> str:
        # encoding= is required: install.sh carries non-ASCII (em dashes in
        # comments), and Windows read_text() defaults to the locale codepage.
        return (Path(__file__).resolve().parents[1] / "install" / "install.sh").read_text(encoding="utf-8")

    def test_public_host_comes_from_the_generated_pins(self):
        """Hardcoding it here is how install.sh and the .exe drift apart."""
        sh = self._install_sh()
        assert "$BFS_PUBLIC_WHEEL_REPO" in sh or "${BFS_PUBLIC_WHEEL_REPO}" in sh
        pins = (Path(__file__).resolve().parents[1] / "install" / "fork_wheel_pins.sh").read_text(encoding="utf-8")
        assert f'BFS_PUBLIC_WHEEL_REPO="{inst_mod.PUBLIC_WHEEL_REPO}"' in pins

    def test_no_base_wheel_downloads_from_the_private_repo(self):
        """Those 404 unauthenticated, and uv then source-builds duckdb et al."""
        sh = self._install_sh()
        for tag in ("centrosome-wheels-v", "freethreaded-wheels-v"):
            for line in sh.splitlines():
                if tag in line and "derekthirstrup/BFS/releases" in line:
                    raise AssertionError(f"install.sh still downloads {tag} from the private repo: {line.strip()}")

    def test_download_falls_back_to_gh_for_private_assets(self):
        """The TensorRT stack stays private, so the only credential left is gh.

        Anyone who can run install.sh cloned a private/internal repo, so they
        very likely have gh authenticated — but curl sends none of that.
        """
        sh = self._install_sh()
        assert "gh release download" in sh, "install_verified_wheel needs an authenticated retry"
        assert "command -v gh" in sh, "the gh fallback must degrade when gh is absent"
        assert "%2B" in sh, "the tag is percent-encoded in the URL; gh needs the literal tag"


class TestPreinstallOpencvPy314:
    """Test the opencv-python-headless cp314t fork-wheel pre-install path."""

    def test_preinstall_opencv_skips_when_minor_is_3_13(self, tmp_path):
        """Non-3.14t interpreters skip — upstream PyPI wheels work for 3.13."""
        installer = _make_installer()
        installer.log = MagicMock()
        with patch.object(installer, "_detect_venv_python_minor", return_value="3.13"):
            installer._preinstall_opencv_py314(tmp_path, tmp_path)
        assert not any("Pre-installing opencv-python-headless" in str(c) for c in installer.log.call_args_list)

    def test_preinstall_opencv_skips_when_platform_unsupported(self, tmp_path):
        """Platforms without a fork wheel log and return."""
        installer = _make_installer()
        installer.log = MagicMock()
        with (
            patch.object(installer, "_detect_venv_python_minor", return_value="3.14t"),
            patch.object(inst_mod, "IS_WINDOWS", False),
            patch.object(inst_mod, "IS_LINUX", False),
            patch.object(inst_mod, "IS_MACOS", False),
            patch.object(inst_mod, "IS_X86_64", False),
            patch.object(inst_mod, "IS_ARM64", False),
        ):
            installer._preinstall_opencv_py314(tmp_path, tmp_path)
        log_messages = [str(c) for c in installer.log.call_args_list]
        assert any("Skipping opencv-python-headless cp314t" in m for m in log_messages)

    def test_preinstall_opencv_skips_when_sha_unpinned(self, tmp_path):
        """A supported platform with no pinned SHA skips — it must NOT abort.

        Regression guard: this used to raise, and because
        OPENCV_CP314T_SHA256["manylinux_2_39_x86_64"] is empty, that took down
        every Linux 3.14t install before the free-threaded wheels ran.
        """
        installer = _make_installer()
        installer.log = MagicMock()
        with (
            patch.object(installer, "_detect_venv_python_minor", return_value="3.14t"),
            patch.object(inst_mod, "IS_WINDOWS", False),
            patch.object(inst_mod, "IS_LINUX", True),
            patch.object(inst_mod, "IS_MACOS", False),
            patch.object(inst_mod, "IS_X86_64", True),
            patch.object(inst_mod, "OPENCV_CP314T_SHA256", {}),
            patch.object(inst_mod, "_run") as mock_run,
        ):
            installer._preinstall_opencv_py314(tmp_path, tmp_path)

        log_messages = " ".join(str(c) for c in installer.log.call_args_list)
        assert "Skipping opencv-python-headless cp314t" in log_messages
        assert "source build" in log_messages
        assert "OPENCV_CP314T_SHA256" in log_messages, "must stay actionable for maintainers"
        mock_run.assert_not_called()

    def test_both_shipped_platforms_are_pinned(self):
        """Every platform _preinstall_opencv_py314 can select must have a wheel.

        An unpinned platform falls through to the skip branch, and on cp314t
        that leaves the venv with no opencv at all (uv rejects the PyPI abi3
        wheel), so cv2 imports fail at runtime. Linux sat unpinned until the
        fork workflow grew a manylinux leg.
        """
        assert set(inst_mod.OPENCV_CP314T_SHA256) == {
            "win_amd64",
            inst_mod.OPENCV_CP314T_LINUX_PLATFORM_TAG,
        }
        assert all(inst_mod.OPENCV_CP314T_SHA256.values()), "no platform may be left empty"

    def test_linux_platform_tag_is_the_compound_auditwheel_tag(self):
        """The tag must be the one in the asset filename, or the URL 404s.

        `auditwheel repair --plat manylinux_2_39_x86_64` emits the compound
        `manylinux_2_38_x86_64.manylinux_2_39_x86_64`, not the plain tag it was
        asked for, and the download URL is built from this constant.
        """
        assert "." in inst_mod.OPENCV_CP314T_LINUX_PLATFORM_TAG
        assert inst_mod.OPENCV_CP314T_LINUX_PLATFORM_TAG.endswith("manylinux_2_39_x86_64")

    def test_release_url_carries_the_pinned_version(self):
        """The download URL is built from OPENCV_CP314T_VERSION; a bump must move both.

        Bumping the version without publishing the matching release 404s every
        3.14t install, and moving the release without the version silently
        downloads the old wheel.
        """
        assert f"v{inst_mod.OPENCV_CP314T_VERSION}%2Bpy314" in inst_mod.OPENCV_CP314_RELEASE

    def test_ps1_pins_the_same_opencv_wheel_as_the_installer(self):
        """install.ps1 hardcodes its own copy; nothing else stops it drifting."""
        ps1 = (Path(__file__).resolve().parent.parent / "install" / "install.ps1").read_text(encoding="utf-8-sig")
        assert f'$opencvSha = "{inst_mod.OPENCV_CP314T_SHA256["win_amd64"]}"' in ps1
        assert (
            f'$opencvWheelName = "opencv_python_headless-{inst_mod.OPENCV_CP314T_VERSION}'
            f'-cp314-cp314t-win_amd64.whl"' in ps1
        )
        assert inst_mod.OPENCV_CP314_RELEASE in ps1

    def test_preinstall_opencv_installs_when_sha_matches(self, tmp_path):
        """Supported cp314t platform installs the wheel when pinned SHA matches."""
        import hashlib

        installer = _make_installer()
        installer.log = MagicMock()
        installer._uv = "uv"
        installer._venv_python = lambda _v: "python"  # type: ignore[method-assign]

        wheel_bytes = b"fake-opencv-cp314t-bytes"
        expected_sha = hashlib.sha256(wheel_bytes).hexdigest()

        def fake_download(_url, dest, **_kwargs):
            Path(dest).write_bytes(wheel_bytes)

        ok = MagicMock()
        ok.returncode = 0
        ok.stderr = ""

        with (
            patch.object(installer, "_detect_venv_python_minor", return_value="3.14t"),
            patch.object(inst_mod, "IS_WINDOWS", True),
            patch.object(inst_mod, "IS_LINUX", False),
            patch.object(inst_mod, "IS_MACOS", False),
            patch.object(inst_mod, "IS_X86_64", True),
            patch.object(inst_mod, "OPENCV_CP314T_SHA256", {"win_amd64": expected_sha}),
            patch.object(installer, "_download_file", side_effect=fake_download),
            patch.object(inst_mod, "_run", return_value=ok) as mock_run,
        ):
            installer._preinstall_opencv_py314(tmp_path, tmp_path)

        assert mock_run.call_count == 1
        called_cmd = mock_run.call_args.args[0]
        assert called_cmd[:3] == ["uv", "pip", "install"]
        # PEP 427: dist name 'opencv-python-headless' → 'opencv_python_headless'
        assert called_cmd[-1].endswith(
            f"opencv_python_headless-{inst_mod.OPENCV_CP314T_VERSION}-cp314-cp314t-win_amd64.whl"
        )
        log_messages = [str(c) for c in installer.log.call_args_list]
        assert any("Pre-installing opencv-python-headless" in m for m in log_messages)
        assert any("SHA256 verified" in m for m in log_messages)

    def test_preinstall_opencv_prefers_the_bundled_wheel_over_downloading(self, tmp_path):
        """A bundled wheel installs without touching the network.

        The .exe stages this wheel so a Windows 3.14t install does not depend on
        the fork repo staying reachable. opencv is a core dep and uv cannot fall
        back to the PyPI abi3 wheel on cp314t, so a download-only path makes the
        whole install hostage to that host.
        """
        installer = _make_installer()
        installer.log = MagicMock()
        installer._uv = "uv"
        installer._venv_python = lambda _v: "python"  # type: ignore[method-assign]

        payload = b"bundled-opencv-cp314t-bytes"
        wheel_name = f"opencv_python_headless-{inst_mod.OPENCV_CP314T_VERSION}-cp314-cp314t-win_amd64.whl"
        wheel = tmp_path / wheel_name
        wheel.write_bytes(payload)
        ok = subprocess.CompletedProcess(args=[], returncode=0, stdout="", stderr="")

        with (
            patch.object(installer, "_detect_venv_python_minor", return_value="3.14t"),
            patch.object(inst_mod, "IS_WINDOWS", True),
            patch.object(inst_mod, "IS_LINUX", False),
            patch.object(inst_mod, "IS_MACOS", False),
            patch.object(inst_mod, "IS_X86_64", True),
            patch.object(
                inst_mod,
                "OPENCV_CP314T_SHA256",
                {"win_amd64": hashlib.sha256(payload).hexdigest()},
            ),
            patch.object(installer, "_find_bundled_prebuilt_wheel", return_value=wheel),
            patch.object(installer, "_download_file") as mock_download,
            patch.object(inst_mod, "_run", return_value=ok) as mock_run,
        ):
            installer._preinstall_opencv_py314(tmp_path, tmp_path)

        mock_download.assert_not_called()
        assert str(wheel) in mock_run.call_args.args[0]
        assert "opencv-python-headless" in installer._preinstalled_dist_names

    def test_preinstall_opencv_rejects_a_bundled_wheel_with_the_wrong_sha(self, tmp_path):
        """Being inside the .exe is not provenance — the bundled bytes are verified.

        The staging step pulls from a release whose assets can be replaced in
        place, so an unverified bundle is how an unreviewed wheel would ship to
        every user under the expected filename.
        """
        installer = _make_installer()
        installer.log = MagicMock()
        installer._uv = "uv"
        installer._venv_python = lambda _v: "python"  # type: ignore[method-assign]

        wheel = tmp_path / "opencv_python_headless-bundled.whl"
        wheel.write_bytes(b"a-different-build-than-the-pinned-one")

        with (
            patch.object(installer, "_detect_venv_python_minor", return_value="3.14t"),
            patch.object(inst_mod, "IS_WINDOWS", True),
            patch.object(inst_mod, "IS_LINUX", False),
            patch.object(inst_mod, "IS_MACOS", False),
            patch.object(inst_mod, "IS_X86_64", True),
            patch.object(inst_mod, "OPENCV_CP314T_SHA256", {"win_amd64": "deadbeef" * 8}),
            patch.object(installer, "_find_bundled_prebuilt_wheel", return_value=wheel),
            patch.object(inst_mod, "_run") as mock_run,
            pytest.raises(RuntimeError, match="bundled wheel SHA256 mismatch"),
        ):
            installer._preinstall_opencv_py314(tmp_path, tmp_path)

        mock_run.assert_not_called()

    def test_preinstall_opencv_raises_on_sha_mismatch(self, tmp_path):
        """Wheel whose SHA256 doesn't match the pinned value is rejected."""
        installer = _make_installer()
        installer.log = MagicMock()
        installer._uv = "uv"
        installer._venv_python = lambda _v: "python"  # type: ignore[method-assign]

        wheel_bytes = b"not-a-real-opencv-wheel"

        def fake_download(_url, dest, **_kwargs):
            Path(dest).write_bytes(wheel_bytes)

        with (
            patch.object(installer, "_detect_venv_python_minor", return_value="3.14t"),
            patch.object(inst_mod, "IS_WINDOWS", True),
            patch.object(inst_mod, "IS_LINUX", False),
            patch.object(inst_mod, "IS_MACOS", False),
            patch.object(inst_mod, "IS_X86_64", True),
            patch.object(inst_mod, "OPENCV_CP314T_SHA256", {"win_amd64": "deadbeef" * 8}),
            patch.object(installer, "_download_file", side_effect=fake_download),
            pytest.raises(
                RuntimeError,
                match="opencv-python-headless wheel SHA256 mismatch",
            ),
        ):
            installer._preinstall_opencv_py314(tmp_path, tmp_path)


# ---------------------------------------------------------------------------
# _preinstall_pywin32_py314 tests — pywin32 ships cp314 but not cp314t, and a
# retagged cp314 wheel cannot load (its .pyd files import python314.dll). The
# installer pre-installs a wheel source-built under 3.14t. Windows-only.
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestPreinstallPywin32Py314:
    """Test the pywin32 cp314t fork-wheel pre-install path (Windows-only)."""

    def test_preinstall_pywin32_skips_when_minor_is_3_13(self, tmp_path):
        """Non-3.14t interpreters skip — upstream PyPI ships matching wheels."""
        installer = _make_installer()
        installer.log = MagicMock()
        with patch.object(installer, "_detect_venv_python_minor", return_value="3.13"):
            installer._preinstall_pywin32_py314(tmp_path, tmp_path)
        assert not any("Pre-installing pywin32" in str(c) for c in installer.log.call_args_list)

    def test_preinstall_pywin32_skips_silently_on_non_windows(self, tmp_path):
        """pywin32 is Windows-only — Linux/macOS skip silently (no log)."""
        installer = _make_installer()
        installer.log = MagicMock()
        with (
            patch.object(installer, "_detect_venv_python_minor", return_value="3.14t"),
            patch.object(inst_mod, "IS_WINDOWS", False),
            patch.object(inst_mod, "IS_LINUX", True),
            patch.object(inst_mod, "IS_X86_64", True),
        ):
            installer._preinstall_pywin32_py314(tmp_path, tmp_path)
        # No "Pre-installing pywin32" log — silent return on non-Windows.
        assert not any("Pre-installing pywin32" in str(c) for c in installer.log.call_args_list)

    def test_preinstall_pywin32_raises_when_sha_unpinned(self, tmp_path):
        """3.14t on Windows with no SHA pinned raises pointing at the constants."""
        installer = _make_installer()
        installer.log = MagicMock()
        with (
            patch.object(installer, "_detect_venv_python_minor", return_value="3.14t"),
            patch.object(inst_mod, "IS_WINDOWS", True),
            patch.object(inst_mod, "IS_X86_64", True),
            patch.object(inst_mod, "PYWIN32_CP314T_SHA256", {}),
            pytest.raises(
                RuntimeError,
                match=r"No SHA256 pinned for pywin32 cp314t.*PYWIN32_CP314T_SHA256",
            ),
        ):
            installer._preinstall_pywin32_py314(tmp_path, tmp_path)

    def test_preinstall_pywin32_installs_when_sha_matches(self, tmp_path):
        """Windows cp314t installs the repackaged wheel when pinned SHA matches."""
        import hashlib

        installer = _make_installer()
        installer.log = MagicMock()
        installer._uv = "uv"
        installer._venv_python = lambda _v: "python"  # type: ignore[method-assign]

        wheel_bytes = b"fake-pywin32-cp314t-bytes"
        expected_sha = hashlib.sha256(wheel_bytes).hexdigest()

        def fake_download(_url, dest):
            Path(dest).write_bytes(wheel_bytes)

        ok = MagicMock()
        ok.returncode = 0
        ok.stderr = ""

        with (
            patch.object(installer, "_detect_venv_python_minor", return_value="3.14t"),
            patch.object(inst_mod, "IS_WINDOWS", True),
            patch.object(inst_mod, "IS_X86_64", True),
            patch.object(inst_mod, "PYWIN32_CP314T_SHA256", {"win_amd64": expected_sha}),
            patch.object(installer, "_download_file", side_effect=fake_download),
            patch.object(inst_mod, "_run", return_value=ok) as mock_run,
            patch.object(installer, "_verify_pywin32_imports") as mock_verify,
        ):
            installer._preinstall_pywin32_py314(tmp_path, tmp_path)

        assert mock_run.call_count == 1
        mock_verify.assert_called_once_with(tmp_path, tmp_path)
        called_cmd = mock_run.call_args.args[0]
        assert called_cmd[:3] == ["uv", "pip", "install"]
        assert called_cmd[-1].endswith(f"pywin32-{inst_mod.PYWIN32_CP314T_VERSION}-cp314-cp314t-win_amd64.whl")
        log_messages = [str(c) for c in installer.log.call_args_list]
        assert any("Pre-installing pywin32" in m for m in log_messages)
        assert any("SHA256 verified" in m for m in log_messages)

    def test_verify_pywin32_imports_passes_quietly_when_pywin32_loads(self, tmp_path):
        installer = _make_installer()
        installer.log = MagicMock()
        installer._venv_python = lambda _v: "python"  # type: ignore[method-assign]
        ok = subprocess.CompletedProcess([], 0, stdout="", stderr="")
        with patch.object(inst_mod, "_run", return_value=ok) as mock_run:
            assert installer._verify_pywin32_imports(tmp_path, tmp_path) is True
        assert mock_run.call_args.args[0] == ["python", "-c", "import pywintypes, win32job"]
        assert not any("WARNING" in str(c) for c in installer.log.call_args_list)

    def test_verify_pywin32_imports_warns_that_the_assistant_and_napari_will_not_work(self, tmp_path):
        """A retagged GIL-build pywin32 installs on 3.14t but its .pyd files link python314.dll."""
        installer = _make_installer()
        installer.log = MagicMock()
        installer._venv_python = lambda _v: "python"  # type: ignore[method-assign]
        failed = subprocess.CompletedProcess(
            [], 1, stdout="ImportError: DLL load failed while importing _win32sysloader", stderr=""
        )
        with patch.object(inst_mod, "_run", return_value=failed):
            assert installer._verify_pywin32_imports(tmp_path, tmp_path) is False
        [warning] = [str(c) for c in installer.log.call_args_list if "WARNING" in str(c)]
        assert "Claude assistant" in warning and "napari" in warning and "Python 3.13" in warning

    @pytest.mark.parametrize(
        "error", [OSError("python.exe not found"), subprocess.TimeoutExpired(["python"], 1800)], ids=str
    )
    def test_verify_pywin32_imports_warns_instead_of_failing_the_install_when_the_check_cannot_run(
        self, tmp_path, error
    ):
        installer = _make_installer()
        installer.log = MagicMock()
        installer._venv_python = lambda _v: "python"  # type: ignore[method-assign]
        with patch.object(inst_mod, "_run", side_effect=error):
            assert installer._verify_pywin32_imports(tmp_path, tmp_path) is False
        logged = [str(c) for c in installer.log.call_args_list]
        assert any("could not run" in m for m in logged) and any("WARNING" in m for m in logged)

    def test_preinstall_pywin32_raises_on_sha_mismatch(self, tmp_path):
        """Wheel whose SHA256 doesn't match the pinned value is rejected."""
        installer = _make_installer()
        installer.log = MagicMock()
        installer._uv = "uv"
        installer._venv_python = lambda _v: "python"  # type: ignore[method-assign]

        wheel_bytes = b"not-a-real-pywin32-wheel"

        def fake_download(_url, dest):
            Path(dest).write_bytes(wheel_bytes)

        with (
            patch.object(installer, "_detect_venv_python_minor", return_value="3.14t"),
            patch.object(inst_mod, "IS_WINDOWS", True),
            patch.object(inst_mod, "IS_X86_64", True),
            patch.object(inst_mod, "PYWIN32_CP314T_SHA256", {"win_amd64": "deadbeef" * 8}),
            patch.object(installer, "_download_file", side_effect=fake_download),
            pytest.raises(RuntimeError, match="pywin32 cp314t wheel SHA256 mismatch"),
        ):
            installer._preinstall_pywin32_py314(tmp_path, tmp_path)

    def test_preinstall_pywin32_downloads_the_source_built_wheel_from_the_freethreaded_release(self, tmp_path):
        """The wheel comes from build-pywin32's release, not the retag on the cupy fork release."""
        installer = _make_installer()
        installer.log = MagicMock()
        installer._uv = "uv"
        installer._venv_python = lambda _v: "python"  # type: ignore[method-assign]
        wheel_bytes = b"fake-pywin32-cp314t-bytes"
        urls: list[str] = []

        def fake_download(url, dest):
            urls.append(url)
            Path(dest).write_bytes(wheel_bytes)

        ok = subprocess.CompletedProcess([], 0, stdout="", stderr="")
        with (
            patch.object(installer, "_detect_venv_python_minor", return_value="3.14t"),
            patch.object(inst_mod, "IS_WINDOWS", True),
            patch.object(inst_mod, "IS_X86_64", True),
            patch.object(inst_mod, "PYWIN32_CP314T_SHA256", {"win_amd64": hashlib.sha256(wheel_bytes).hexdigest()}),
            patch.object(installer, "_download_file", side_effect=fake_download),
            patch.object(inst_mod, "_run", return_value=ok),
        ):
            installer._preinstall_pywin32_py314(tmp_path, tmp_path)

        assert urls == [f"{inst_mod.FREETHREADED_WHEELS_RELEASE}/pywin32-312-cp314-cp314t-win_amd64.whl"]

    def test_ps1_pins_the_same_pywin32_wheel_as_the_installer(self):
        """install.ps1 hardcodes its own copy; nothing else stops it drifting."""
        ps1 = (Path(__file__).resolve().parent.parent / "install" / "install.ps1").read_text(encoding="utf-8-sig")
        wheel = f"pywin32-{inst_mod.PYWIN32_CP314T_VERSION}-cp314-cp314t-win_amd64.whl"
        assert f'$pywin32Sha = "{inst_mod.PYWIN32_CP314T_SHA256["win_amd64"]}"' in ps1
        assert f'$pywin32WheelName = "{wheel}"' in ps1
        assert f'$pywin32Wheel = "{inst_mod.FREETHREADED_WHEELS_RELEASE}/$pywin32WheelName"' in ps1


@pytest.mark.unit
def test_pywin32_cp314t_version_matches_the_windows_locks():
    """3.14t must run the same pywin32 as the locked 3.13/3.14 Windows installs."""
    locked = Path(__file__).resolve().parent.parent / "install" / "requirements" / "locked"
    for name in ("py313-windows.txt", "py314-windows.txt"):
        pins = re.findall(r"^pywin32==(\S+)", (locked / name).read_text(encoding="utf-8"), re.MULTILINE)
        assert pins == [inst_mod.PYWIN32_CP314T_VERSION], f"{name} pins pywin32 {pins}"


# ---------------------------------------------------------------------------
# _preinstall_pyside6_py314 tests — Qt for Python ships only abi3 wheels, which
# a free-threaded interpreter cannot load (and a retag still fails on import), so
# 3.14t pre-installs shiboken6 + PySide6_Essentials SOURCE-BUILT for cp314t by
# build-freethreaded-wheels.yml. A platform with no pinned build is NON-FATAL:
# pyside6 and napari leave the resolve and the headless install completes.
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_pyside6_cp314t_version_satisfies_pyproject_constraint():
    """The pinned cp314t wheel version must be installable per pyproject's spec.

    pyproject excludes the napari-incompatible 6.11.0/6.11.1; a fork wheel at an
    excluded version would be dropped by the resolver right after pre-install.
    """
    import re
    import tomllib

    pyproject = Path(__file__).resolve().parent.parent / "pyproject.toml"
    deps = tomllib.loads(pyproject.read_text())["project"]["dependencies"]
    spec = next(d for d in deps if d.lower().startswith("pyside6"))

    version = inst_mod.PYSIDE6_CP314T_VERSION
    excluded = set(re.findall(r"!=\s*([0-9][^,;\s]*)", spec))
    lower = re.search(r">=\s*([0-9][^,;\s]*)", spec).group(1)

    def as_tuple(v):
        """Convert a dotted version string into a comparable integer tuple."""
        return tuple(int(p) for p in v.split("."))

    assert version not in excluded, f"PYSIDE6_CP314T_VERSION {version} is excluded by '{spec}'"
    assert as_tuple(version) >= as_tuple(lower), f"PYSIDE6_CP314T_VERSION {version} is below '{spec}'"


@pytest.mark.unit
def test_pyside6_cp314t_version_matches_the_py314_locks():
    """3.14t must run the same PySide6 and shiboken6 the py314 locks give 3.14."""
    import re

    locked = Path(__file__).resolve().parent.parent / "install" / "requirements" / "locked"
    for name in ("py314-windows.txt", "py314-linux.txt"):
        text = (locked / name).read_text(encoding="utf-8")
        for dist in ("pyside6", "shiboken6"):
            pins = re.findall(rf"^{dist}==(\S+)", text, re.MULTILINE)
            assert pins == [inst_mod.PYSIDE6_CP314T_VERSION], f"{name} pins {dist} {pins}"


@pytest.mark.unit
def test_pyproject_caps_pyside6_below_the_next_minor_of_the_cp314t_wheels():
    """A re-lock must not move 3.13/3.14 to a PySide6 minor 3.14t has no wheels for.

    Main's dependency sync re-locked 6.12.0 the day it was released while the
    installer ships source-built cp314t wheels at 6.12.0; only a cap in
    pyproject.toml keeps the next sync from doing it again.
    """
    import tomllib

    from packaging.requirements import Requirement
    from packaging.version import Version

    pyproject = Path(__file__).resolve().parent.parent / "pyproject.toml"
    deps = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]["dependencies"]
    spec = next(Requirement(d).specifier for d in deps if Requirement(d).name == "pyside6")

    version = Version(inst_mod.PYSIDE6_CP314T_VERSION)
    next_minor = f"{version.major}.{version.minor + 1}.0"
    assert spec.contains(str(version)), f"'{spec}' rejects the cp314t wheels' {version}"
    assert not spec.contains(next_minor), f"'{spec}' admits {next_minor}; cap it below that"


@pytest.mark.unit
def test_pylibczirw_cp314_fork_version_satisfies_every_pylibczirw_pin():
    """The cp314/cp314t fork wheel must satisfy the pins the main and CP3 installs resolve.

    A `pylibczirw>=6.1` floor rejected the pre-installed 6.0.1+py314.fork wheel, so uv
    replaced it with the 6.1.0 sdist (no cp314 wheels) and the Windows build failed.
    """
    import tomllib

    from packaging.requirements import Requirement
    from packaging.version import Version

    pyproject = Path(__file__).resolve().parent.parent / "pyproject.toml"
    deps = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]["dependencies"]
    specs = [d for d in deps if Requirement(d).name == "pylibczirw"]
    specs += [d for d in inst_mod.CP3_PACKAGES if Requirement(d).name == "pylibczirw"]
    assert len(specs) == 2, specs

    version = Version(inst_mod.PYLIBCZIRW_CP314_VERSION)
    for spec in specs:
        assert Requirement(spec).specifier.contains(version), (
            f"PYLIBCZIRW_CP314_VERSION {version} does not satisfy '{spec}'"
        )


_PYSIDE6_FAKE_WHEELS = {"shiboken6": b"fake-shiboken6-cp314t", "pyside6_essentials": b"fake-essentials-cp314t"}


def _pyside6_platform(*, windows: bool = False, linux: bool = False, x86_64: bool = True):
    """Patch the platform flags _pyside6_cp314t_platform_tag reads."""
    from contextlib import ExitStack

    stack = ExitStack()
    for name, value in (
        ("IS_WINDOWS", windows),
        ("IS_LINUX", linux),
        ("IS_MACOS", False),
        ("IS_X86_64", x86_64),
        ("IS_ARM64", not x86_64),
    ):
        stack.enter_context(patch.object(inst_mod, name, value))
    return stack


def _pyside6_pins(tag: str, shas: dict[str, str] | None = None) -> dict[str, dict[str, str]]:
    import hashlib

    return {tag: shas or {d: hashlib.sha256(b).hexdigest() for d, b in _PYSIDE6_FAKE_WHEELS.items()}}


@pytest.mark.unit
class TestPyside6Cp314tPlatformTag:
    """_pyside6_cp314t_platform_tag names a platform only when a build is pinned for it."""

    def test_windows_x86_64_with_a_pinned_build_is_win_amd64(self):
        with (
            _pyside6_platform(windows=True),
            patch.object(inst_mod, "PYSIDE6_CP314T_SHA256", _pyside6_pins("win_amd64")),
        ):
            assert inst_mod._pyside6_cp314t_platform_tag() == "win_amd64"

    def test_linux_x86_64_with_a_pinned_build_is_manylinux_2_34(self):
        pins = _pyside6_pins("manylinux_2_34_x86_64")
        with _pyside6_platform(linux=True), patch.object(inst_mod, "PYSIDE6_CP314T_SHA256", pins):
            assert inst_mod._pyside6_cp314t_platform_tag() == "manylinux_2_34_x86_64"

    def test_a_platform_without_a_pinned_build_is_none(self):
        with _pyside6_platform(linux=True), patch.object(inst_mod, "PYSIDE6_CP314T_SHA256", _pyside6_pins("win_amd64")):
            assert inst_mod._pyside6_cp314t_platform_tag() is None

    def test_arm64_is_none(self):
        with (
            _pyside6_platform(windows=True, x86_64=False),
            patch.object(inst_mod, "PYSIDE6_CP314T_SHA256", _pyside6_pins("win_amd64")),
        ):
            assert inst_mod._pyside6_cp314t_platform_tag() is None


@pytest.mark.unit
def test_ps1_pins_the_same_pylibczirw_wheels_as_the_installer():
    """install.ps1 hardcodes its own pylibCZIrw version, URL and SHAs; nothing regenerates them.

    A ps1 left on an older release still downloads (published assets are never
    deleted), installs a wheel the raised floor rejects, and uv then falls back to
    the cp314-less sdist.
    """
    import re

    ps1 = (Path(__file__).resolve().parent.parent / "install" / "install.ps1").read_text(encoding="utf-8-sig")
    version = inst_mod.PYLIBCZIRW_CP314_VERSION

    assert f'$expectedSha = "{inst_mod.PYLIBCZIRW_CP314T_SHA256["win_amd64"]}"' in ps1
    assert f'$expectedSha = "{inst_mod.PYLIBCZIRW_CP314_SHA256["win_amd64"]}"' in ps1
    assert f'$pylibczirwWheel = "{inst_mod.PYLIBCZIRW_CP314_RELEASE}/$pylibczirwWheelName"' in ps1
    assert f'"pylibczirw-{version}-cp314-${{pylibczirwAbi}}-win_amd64.whl"' in ps1
    # Every pylibCZIrw version the ps1 mentions (comment, wheel name, log line) and
    # every fork release tag it downloads from must be the pinned one.
    assert set(re.findall(r"(?i)pylibczirw[- ](\d+\.\d+\.\d+\+py314\.fork)", ps1)) == {version}
    tags = set(re.findall(r"derekthirstrup/pylibczirw/releases/download/([^/\"]+)/", ps1))
    assert tags == {f"v{version.split('+', 1)[0]}%2Bpy314"}


@pytest.mark.unit
class TestPreinstallPyside6Py314:
    """Test the source-built cp314t shiboken6 + PySide6_Essentials pre-install."""

    def _installer(self):
        installer = _make_installer()
        installer.log = MagicMock()
        installer._uv = "uv"
        installer._venv_python = lambda _v: "python"  # type: ignore[method-assign]
        return installer

    def _run_preinstall(self, installer, tmp_path, tag, pins, *, windows, linux, wheels=_PYSIDE6_FAKE_WHEELS):
        downloaded: list[str] = []

        def fake_download(url, dest):
            downloaded.append(url)
            Path(dest).write_bytes(wheels[Path(dest).name.split("-", 1)[0]])

        ok = MagicMock()
        ok.returncode = 0
        ok.stderr = ""
        with (
            patch.object(installer, "_detect_venv_python_minor", return_value="3.14t"),
            _pyside6_platform(windows=windows, linux=linux),
            patch.object(inst_mod, "PYSIDE6_CP314T_SHA256", pins),
            patch.object(installer, "_download_file", side_effect=fake_download),
            patch.object(inst_mod, "_run", return_value=ok) as mock_run,
        ):
            installer._preinstall_pyside6_py314(tmp_path, tmp_path)
        return downloaded, mock_run

    def test_preinstall_pyside6_skips_when_minor_is_3_13(self, tmp_path):
        """Non-3.14t interpreters skip — upstream PyPI wheels work for 3.13."""
        installer = _make_installer()
        installer.log = MagicMock()
        with patch.object(installer, "_detect_venv_python_minor", return_value="3.13"):
            installer._preinstall_pyside6_py314(tmp_path, tmp_path)
        assert not any("Pre-installing PySide6" in str(c) for c in installer.log.call_args_list)
        assert installer._unavailable_dist_names == set()

    def test_preinstall_pyside6_skips_when_platform_unsupported(self, tmp_path):
        """Platforms without a pinned build log and return."""
        installer = _make_installer()
        installer.log = MagicMock()
        with (
            patch.object(installer, "_detect_venv_python_minor", return_value="3.14t"),
            _pyside6_platform(x86_64=False),
        ):
            installer._preinstall_pyside6_py314(tmp_path, tmp_path)
        log_messages = [str(c) for c in installer.log.call_args_list]
        assert any("Skipping PySide6 pre-install" in m for m in log_messages)
        # A skipped pre-install must NOT record pyside6 as pre-installed...
        assert "pyside6" not in installer._preinstalled_dist_names
        # ...but it IS unavailable here: 3.14t has no PySide6 artifact for this
        # platform either, so leaving it in the resolve means a qmake source
        # build that fails the whole install.
        assert installer._unavailable_dist_names == {"pyside6", "napari"}

    def test_preinstall_pyside6_skips_when_sha_unpinned(self, tmp_path):
        """No published cp314t build logs and returns instead of failing the install."""
        installer = _make_installer()
        installer.log = MagicMock()
        with (
            patch.object(installer, "_detect_venv_python_minor", return_value="3.14t"),
            _pyside6_platform(windows=True),
            patch.object(inst_mod, "PYSIDE6_CP314T_SHA256", {}),
        ):
            installer._preinstall_pyside6_py314(tmp_path, tmp_path)
        log_messages = [str(c) for c in installer.log.call_args_list]
        assert any("no genuine cp314t PySide6 build" in m for m in log_messages)
        # The old message told users to retag the abi3 wheel, which cannot work.
        assert not any("rewritten" in m or "repackage" in m for m in log_messages)
        assert "pyside6" not in installer._preinstalled_dist_names
        # Skipping alone is not enough: pyside6/napari must also leave the
        # resolve, or uv attempts a qmake source build and fails the install.
        assert installer._unavailable_dist_names == {"pyside6", "napari"}

    def test_preinstall_pyside6_unavailable_drops_qt_from_resolve(self, tmp_path):
        """The no-wheel path leaves headless deps intact but removes the Qt stack."""
        installer = _make_installer()
        installer.log = MagicMock()
        with (
            patch.object(installer, "_detect_venv_python_minor", return_value="3.14t"),
            _pyside6_platform(windows=True),
            patch.object(inst_mod, "PYSIDE6_CP314T_SHA256", {}),
        ):
            installer._preinstall_pyside6_py314(tmp_path, tmp_path)

        kept = installer._drop_preinstalled_requirements(
            ["numpy>=2.4", "pyside6>=6.10,!=6.11.0,!=6.11.1", "napari[pyside6]>=0.8", "cellpose>=4.2"]
        )
        assert kept == ["numpy>=2.4", "cellpose>=4.2"]

    @pytest.mark.parametrize(
        ("tag", "windows", "linux"),
        [("win_amd64", True, False), ("manylinux_2_34_x86_64", False, True)],
    )
    def test_preinstall_pyside6_installs_both_wheels_when_shas_match(self, tmp_path, tag, windows, linux):
        """shiboken6 and PySide6_Essentials come from the freethreaded release, verified, in one install."""
        installer = self._installer()
        downloaded, mock_run = self._run_preinstall(
            installer, tmp_path, tag, _pyside6_pins(tag), windows=windows, linux=linux
        )

        version = inst_mod.PYSIDE6_CP314T_VERSION
        names = [f"shiboken6-{version}-cp314-cp314t-{tag}.whl", f"pyside6_essentials-{version}-cp314-cp314t-{tag}.whl"]
        assert downloaded == [f"{inst_mod.FREETHREADED_WHEELS_RELEASE}/{n}" for n in names]
        assert mock_run.call_count == 1
        called_cmd = mock_run.call_args.args[0]
        assert called_cmd[:3] == ["uv", "pip", "install"]
        # --no-deps: Essentials' shiboken6==X must not pull PyPI's abi3 shiboken6.
        assert "--no-deps" in called_cmd
        assert [Path(c).name for c in called_cmd[-2:]] == names
        log_messages = [str(c) for c in installer.log.call_args_list]
        assert any("Pre-installing PySide6" in m for m in log_messages)
        assert sum("SHA256 verified" in m for m in log_messages) == 2
        # Recorded so the main resolve keeps them and resolves napari without its Qt extra.
        assert {"pyside6", "shiboken6", "pyside6-essentials"} <= installer._preinstalled_dist_names
        assert installer._unavailable_dist_names == set()

    def test_preinstall_pyside6_raises_on_sha_mismatch(self, tmp_path):
        """Either wheel failing its pinned SHA256 is rejected before anything installs."""
        installer = self._installer()
        pins = _pyside6_pins("win_amd64")
        pins["win_amd64"]["pyside6_essentials"] = "deadbeef" * 8
        with pytest.raises(RuntimeError, match="PySide6 cp314t wheel SHA256 mismatch"):
            self._run_preinstall(installer, tmp_path, "win_amd64", pins, windows=True, linux=False)
        assert "pyside6" not in installer._preinstalled_dist_names


@pytest.mark.unit
class TestDevInstallersPyside6Cp314t:
    """install.ps1 and install.sh pre-install the same cp314t PySide6 pair as bfs2_installer.py."""

    INSTALL = Path(__file__).resolve().parent.parent / "install"

    def test_ps1_pins_the_same_win_amd64_wheels_as_the_installer(self):
        ps1 = (self.INSTALL / "install.ps1").read_text(encoding="utf-8-sig")
        pins = inst_mod.PYSIDE6_CP314T_SHA256["win_amd64"]
        assert f'$pysideVersion = "{inst_mod.PYSIDE6_CP314T_VERSION}"' in ps1
        for dist in inst_mod.PYSIDE6_CP314T_DISTS:
            assert f'"{dist}" = "{pins[dist]}"' in ps1
        assert f'$wheelUrl = "{inst_mod.FREETHREADED_WHEELS_RELEASE}/$wheelName"' in ps1
        assert "& uv pip install --no-deps @pysideFiles" in ps1

    def test_sh_pins_the_same_manylinux_wheels_as_the_installer(self):
        sh = (self.INSTALL / "install.sh").read_text(encoding="utf-8")
        pins = inst_mod.PYSIDE6_CP314T_SHA256["manylinux_2_34_x86_64"]
        assert f'pyside_version="{inst_mod.PYSIDE6_CP314T_VERSION}"' in sh
        assert f'pyside_base="{inst_mod.FREETHREADED_WHEELS_RELEASE}"' in sh
        for dist in inst_mod.PYSIDE6_CP314T_DISTS:
            assert f'"{pins[dist]}" --no-deps' in sh

    @pytest.mark.parametrize("script", ["install.ps1", "install.sh"])
    def test_with_essentials_installed_only_pyside6_leaves_the_resolve(self, script):
        """napari stays; dropping it too would remove the viewer the pre-install just enabled."""
        text = (self.INSTALL / script).read_text(encoding="utf-8-sig")
        block = text[text.index("PySide6_Essentials is pre-installed.") :]
        block = block[: block.index("pyside6 ; python_version") + 60]
        assert 'pyside6 ; python_version < "0"' in block
        assert 'napari ; python_version < "0"' not in block


@pytest.mark.unit
def test_install_sh_never_downloads_a_wheel_to_a_mktemp_filename():
    """uv parses a wheel's filename, so ``mktemp ...XXXXXX.whl`` cannot be installed.

    install_verified_wheel was fixed for this, and the pylibCZIrw cp314/cp314t
    pre-install kept the old pattern, so install.sh exited on 3.14 and 3.14t
    ("The wheel filename "pylibczirw_cp314.UctlrQ.whl" is invalid: Must have a version").
    """
    text = (Path(__file__).resolve().parent.parent / "install" / "install.sh").read_text(encoding="utf-8")
    code = [line for line in text.splitlines() if not line.lstrip().startswith("#")]
    offenders = [line.strip() for line in code if re.search(r"mktemp\b[^)]*\.whl", line)]
    assert not offenders, f"download to a temp DIRECTORY under the real wheel name instead: {offenders}"


@pytest.mark.unit
@pytest.mark.skipif(sys.platform == "win32" or not Path("/bin/bash").exists(), reason="needs a POSIX bash")
def test_install_sh_verified_wheel_keeps_the_wheel_filename(tmp_path):
    """uv refuses a wheel whose filename does not parse, so the temp copy must keep the real name.

    The helper used to download to ``mktemp <label>.XXXXXX.whl``, which uv
    rejects ("The wheel filename ... is invalid: Must have a version"), so every
    non-fatal cp314t pre-install in install.sh failed and warned.
    """
    text = (Path(__file__).resolve().parent.parent / "install" / "install.sh").read_text(encoding="utf-8")
    start = text.index("install_verified_wheel() {")
    helper = text[start : text.index("\n}\n", start) + 3]
    payload = tmp_path / "payload.whl"
    payload.write_bytes(b"wheel-bytes")
    sha = hashlib.sha256(b"wheel-bytes").hexdigest()
    bindir = tmp_path / "bin"
    bindir.mkdir()
    # curl: copy the payload to the -o path. uv: record the wheel path and its args.
    (bindir / "curl").write_text(f'#!/bin/bash\nwhile [ "$1" != -o ]; do shift; done\ncp "{payload}" "$2"\n')
    (bindir / "uv").write_text(f'#!/bin/bash\necho "$@" > "{tmp_path}/uv_args"\n')
    for tool in ("curl", "uv"):
        (bindir / tool).chmod(0o755)
    url = "https://github.com/derekthirstrup/bfs2-wheels/releases/download/freethreaded-wheels-v1/shiboken6-6.11.2-cp314-cp314t-manylinux_2_34_x86_64.whl"
    script = f'BLUE=; GREEN=; RED=; YELLOW=; NC=\n{helper}\ninstall_verified_wheel shiboken6_cp314t "{url}" "{sha}" --no-deps\n'
    env = {**os.environ, "PATH": f"{bindir}:/usr/bin:/bin", "TMPDIR": str(tmp_path)}
    result = subprocess.run(["bash", "-c", script], capture_output=True, text=True, env=env)
    assert result.returncode == 0, result.stdout + result.stderr
    wheel_arg, *rest = (tmp_path / "uv_args").read_text().split()[2:]
    assert Path(wheel_arg).name == "shiboken6-6.11.2-cp314-cp314t-manylinux_2_34_x86_64.whl"
    assert rest == ["--no-deps"]
    assert not Path(wheel_arg).parent.exists(), "the temp directory must be removed"


# ---------------------------------------------------------------------------
# Path-entry helpers — keep the leading characters of long paths (e.g. the
# ``\\`` of a UNC share) visible after paste / browse instead of letting the
# entry scroll to the cursor.
# ---------------------------------------------------------------------------


def _make_gui() -> inst_mod.InstallerGUI:
    """Create an InstallerGUI without running __init__ (no real Tk root)."""
    with patch.object(inst_mod.InstallerGUI, "__init__", lambda self, *a, **k: None):
        return inst_mod.InstallerGUI.__new__(inst_mod.InstallerGUI)


@pytest.mark.unit
@pytest.mark.gui
class TestSetPathVar:
    """_set_path_var must update the StringVar AND reset cursor/view to position 0."""

    def test_set_path_var_updates_var_and_resets_view(self):
        """Sets the StringVar value and resets entry cursor/xview to position 0."""
        gui = _make_gui()
        var = MagicMock()
        entry = MagicMock()

        gui._set_path_var(var, entry, r"\\allen\aics\lumenoid\bfs_models\models")

        var.set.assert_called_once_with(r"\\allen\aics\lumenoid\bfs_models\models")
        entry.icursor.assert_called_once_with(0)
        entry.xview_moveto.assert_called_once_with(0)

    def test_set_path_var_preserves_leading_unc_backslashes(self):
        """Regression: the leading \\ of a UNC path must reach the StringVar untouched."""
        gui = _make_gui()
        var = MagicMock()
        entry = MagicMock()

        unc = r"\\allen\aics\lumenoid\bfs_models\models"
        gui._set_path_var(var, entry, unc)

        (passed_value,) = var.set.call_args.args
        assert passed_value.startswith(r"\\")
        assert passed_value == unc


@pytest.mark.unit
@pytest.mark.gui
class TestBindPathEntry:
    """_bind_path_entry wires <<Paste>> and <FocusOut>; both must xview to 0."""

    def test_bind_path_entry_registers_paste_and_focusout_with_add(self):
        """Binds <<Paste>> and <FocusOut>, both with add='+' so default handlers keep firing."""
        gui = _make_gui()
        entry = MagicMock()

        gui._bind_path_entry(entry)

        events_bound = [call.args[0] for call in entry.bind.call_args_list]
        assert "<<Paste>>" in events_bound
        assert "<FocusOut>" in events_bound
        for call in entry.bind.call_args_list:
            assert call.kwargs.get("add") == "+", "bind must use add='+' so the existing default handler still runs"

    def test_bind_path_entry_paste_callback_scrolls_to_start(self):
        """<<Paste>> callback defers via after_idle and then scrolls xview to 0."""
        gui = _make_gui()
        entry = MagicMock()

        gui._bind_path_entry(entry)

        # Find the callback registered for <<Paste>> and invoke it.
        paste_call = next(c for c in entry.bind.call_args_list if c.args[0] == "<<Paste>>")
        paste_callback = paste_call.args[1]
        paste_callback(MagicMock())  # simulate the event

        # Callback schedules the scroll via after_idle; run the deferred fn now.
        entry.after_idle.assert_called_once()
        deferred = entry.after_idle.call_args.args[0]
        deferred()

        entry.xview_moveto.assert_called_once_with(0)

    def test_bind_path_entry_focusout_callback_scrolls_to_start(self):
        """<FocusOut> callback defers via after_idle and then scrolls xview to 0."""
        gui = _make_gui()
        entry = MagicMock()

        gui._bind_path_entry(entry)

        focusout_call = next(c for c in entry.bind.call_args_list if c.args[0] == "<FocusOut>")
        focusout_callback = focusout_call.args[1]
        focusout_callback(MagicMock())

        entry.after_idle.assert_called_once()
        deferred = entry.after_idle.call_args.args[0]
        deferred()

        entry.xview_moveto.assert_called_once_with(0)


# ---------------------------------------------------------------------------
# _normalize_requested_python_version tests
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestNormalizeRequestedPythonVersion:
    """The 3.14t note must describe what the install actually ends up with."""

    def _log_for(self, python_version: str, sha256: dict) -> str:
        installer = _make_installer()
        installer.python_version = python_version
        installer.log = MagicMock()
        with _pyside6_platform(windows=True), patch.object(inst_mod, "PYSIDE6_CP314T_SHA256", sha256):
            installer._normalize_requested_python_version()
        return "\n".join(str(c) for c in installer.log.call_args_list)

    def test_314t_warns_the_viewer_is_unavailable_when_no_wheel_is_pinned(self):
        """An empty SHA dict means _preinstall_pyside6_py314 drops pyside6 + napari."""
        output = self._log_for("3.14t", {})
        assert "napari viewer will be unavailable" in output
        # The pre-install list must not advertise a PySide6 wheel that can't be fetched.
        assert not re.search(r"pre-installed:[^\"]*PySide6", output)

    def test_314t_omits_the_viewer_warning_once_a_wheel_is_pinned(self):
        output = self._log_for("3.14t", _pyside6_pins("win_amd64"))
        assert "napari viewer will be unavailable" not in output
        assert f"PySide6 {inst_mod.PYSIDE6_CP314T_VERSION} for the napari viewer" in output

    def test_314t_warns_on_a_platform_whose_build_is_not_pinned(self):
        """A Linux-only pin still leaves the Windows viewer unavailable."""
        output = self._log_for("3.14t", _pyside6_pins("manylinux_2_34_x86_64"))
        assert "napari viewer will be unavailable" in output

    def test_313_emits_no_free_threaded_notes(self):
        output = self._log_for("3.13", {})
        assert "3.14" not in output
        assert "napari viewer will be unavailable" not in output


# ---------------------------------------------------------------------------
# _validate_venv_python tests
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestValidateVenvPython:
    """Test BFS2Installer._validate_venv_python catches broken interpreters."""

    def _make_installer_with_version(self, python_version: str) -> inst_mod.BFS2Installer:
        installer = _make_installer()
        installer.python_version = python_version
        installer.log = lambda _msg: None
        return installer

    @staticmethod
    def _assert_probe_invocation(mock_run, expected_interpreter: str) -> None:
        """Verify _validate_venv_python called _run with the documented probe contract.

        Regressions that drop one of the imports or change the invocation
        shape would otherwise slip past the outcome-only assertions.
        """
        mock_run.assert_called_once()
        call = mock_run.call_args
        assert call.args[0] == [expected_interpreter, "-c", "import socket, ssl, ctypes"]
        # log_fn is passed as a keyword to silence streaming output; just
        # verify it's wired up so the probe runs quietly.
        assert "log_fn" in call.kwargs and callable(call.kwargs["log_fn"])

    def test_validate_venv_python_returns_silently_when_probe_succeeds(self, tmp_path):
        """Healthy interpreter (returncode 0) should pass with no exception."""
        installer = self._make_installer_with_version("3.13")
        ok = subprocess.CompletedProcess(args=[], returncode=0, stdout="", stderr="")
        with patch.object(inst_mod, "_run", return_value=ok) as mock_run:
            installer._validate_venv_python(tmp_path)
        self._assert_probe_invocation(mock_run, installer._venv_python(tmp_path))

    def test_validate_venv_python_raises_with_remediation_on_failure(self, tmp_path):
        """Broken interpreter must raise RuntimeError naming the path and remediation."""
        installer = self._make_installer_with_version("3.14t")
        broken_stdout = (
            "Traceback (most recent call last):\n"
            '  File "<string>", line 1, in <module>\n'
            '  File ".../socket.py", line 52, in <module>\n'
            "    import _socket\n"
            "ImportError: DLL load failed while importing _socket: "
            "The specified module could not be found."
        )
        broken = subprocess.CompletedProcess(args=[], returncode=1, stdout=broken_stdout, stderr=broken_stdout)
        with patch.object(inst_mod, "_run", return_value=broken) as mock_run:
            with pytest.raises(RuntimeError) as excinfo:
                installer._validate_venv_python(tmp_path)

        expected_interpreter = installer._venv_python(tmp_path)
        self._assert_probe_invocation(mock_run, expected_interpreter)

        msg = str(excinfo.value)
        assert "_socket" in msg
        assert "3.14t" in msg
        assert "uv python uninstall 3.14t" in msg
        assert f"--python {inst_mod.DEFAULT_PYTHON}" in msg
        assert "python.org" in msg
        # CodeRabbit #307: remediation must acknowledge either uv-managed or
        # system Python can be the broken interpreter.
        assert "uv-managed or system Python" in msg
        assert expected_interpreter in msg

    def test_validate_venv_python_handles_empty_probe_output(self, tmp_path):
        """Non-zero exit with no captured output should still raise with placeholder text."""
        installer = self._make_installer_with_version("3.14t")
        empty = subprocess.CompletedProcess(args=[], returncode=1, stdout="", stderr="")
        with patch.object(inst_mod, "_run", return_value=empty) as mock_run:
            with pytest.raises(RuntimeError) as excinfo:
                installer._validate_venv_python(tmp_path)
        self._assert_probe_invocation(mock_run, installer._venv_python(tmp_path))
        assert "(no output)" in str(excinfo.value)


# ---------------------------------------------------------------------------
# _preinstall_mahotas tests — cp_measure pulls in mahotas, which has no
# cp313/cp314 win_amd64 wheel on PyPI. The installer pre-installs a prebuilt
# wheel so Windows workstations don't need the MSVC C++ Build Tools. Unlike the
# fork pre-installs, an unpinned SHA degrades gracefully (lets uv source-build)
# instead of hard-failing.
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestPreinstallMahotasAbiSelection:
    """Test mahotas ABI/filename selection and SHA verification.

    Distinct from TestPreinstallMahotas below (platform gate, bundled-wheel
    preference, download failure). The two classes shared a name until this
    was caught, which silently shadowed these six tests out of collection.
    """

    def test_preinstall_mahotas_skips_when_platform_unsupported(self, tmp_path):
        """Non-Windows-x86_64 platforms return without touching the interpreter."""
        installer = _make_installer()
        installer.log = MagicMock()
        with (
            patch.object(inst_mod, "IS_WINDOWS", False),
            patch.object(inst_mod, "IS_X86_64", True),
            patch.object(installer, "_detect_venv_python_minor") as mock_detect,
        ):
            installer._preinstall_mahotas(tmp_path, tmp_path)
        mock_detect.assert_not_called()

    def test_preinstall_mahotas_skips_when_minor_has_wheels(self, tmp_path):
        """Python 3.12 (upstream wheels exist) skips the pre-install entirely."""
        installer = _make_installer()
        installer.log = MagicMock()
        with (
            patch.object(inst_mod, "IS_WINDOWS", True),
            patch.object(inst_mod, "IS_X86_64", True),
            patch.object(installer, "_detect_venv_python_minor", return_value="3.12"),
        ):
            installer._preinstall_mahotas(tmp_path, tmp_path)
        assert not any("Pre-installing mahotas" in str(c) for c in installer.log.call_args_list)

    def test_preinstall_mahotas_unpinned_sha_logs_and_falls_through(self, tmp_path):
        """Unpinned SHA does NOT raise — it logs and lets uv source-build."""
        installer = _make_installer()
        installer.log = MagicMock()
        with (
            patch.object(inst_mod, "IS_WINDOWS", True),
            patch.object(inst_mod, "IS_X86_64", True),
            patch.object(installer, "_detect_venv_python_minor", return_value="3.13"),
            patch.object(inst_mod, "MAHOTAS_SHA256", {"cp313": {"win_amd64": ""}}),
        ):
            installer._preinstall_mahotas(tmp_path, tmp_path)  # must not raise
        log_messages = [str(c) for c in installer.log.call_args_list]
        assert any("No prebuilt mahotas cp313 wheel pinned" in m for m in log_messages)

    def test_preinstall_mahotas_installs_when_sha_matches(self, tmp_path):
        """Supported platform installs the wheel when the pinned SHA matches."""
        import hashlib

        installer = _make_installer()
        installer.log = MagicMock()
        installer._uv = "uv"
        installer._venv_python = lambda _v: "python"  # type: ignore[method-assign]

        wheel_bytes = b"fake-mahotas-wheel"
        expected_sha = hashlib.sha256(wheel_bytes).hexdigest()

        ok = MagicMock()
        ok.returncode = 0
        ok.stderr = ""

        with (
            patch.object(inst_mod, "IS_WINDOWS", True),
            patch.object(inst_mod, "IS_X86_64", True),
            patch.object(installer, "_detect_venv_python_minor", return_value="3.14"),
            patch.object(inst_mod, "MAHOTAS_SHA256", {"cp314": {"win_amd64": expected_sha}}),
            patch.object(inst_mod.urllib.request, "urlopen", return_value=io.BytesIO(wheel_bytes)),
            patch.object(inst_mod, "_run", return_value=ok) as mock_run,
        ):
            installer._preinstall_mahotas(tmp_path, tmp_path)

        install_cmd = mock_run.call_args[0][0]
        assert install_cmd[:3] == ["uv", "pip", "install"]
        assert install_cmd[-1].endswith("mahotas-1.4.18-cp314-cp314-win_amd64.whl")

    def test_preinstall_mahotas_freethreaded_uses_cp314t_wheel(self, tmp_path):
        """3.14t resolves to the cp314-cp314t free-threaded wheel filename."""
        import hashlib

        installer = _make_installer()
        installer.log = MagicMock()
        installer._uv = "uv"
        installer._venv_python = lambda _v: "python"  # type: ignore[method-assign]

        wheel_bytes = b"fake-mahotas-ft-wheel"
        expected_sha = hashlib.sha256(wheel_bytes).hexdigest()

        ok = MagicMock()
        ok.returncode = 0
        ok.stderr = ""

        with (
            patch.object(inst_mod, "IS_WINDOWS", True),
            patch.object(inst_mod, "IS_X86_64", True),
            patch.object(installer, "_detect_venv_python_minor", return_value="3.14t"),
            patch.object(inst_mod, "MAHOTAS_SHA256", {"cp314t": {"win_amd64": expected_sha}}),
            patch.object(inst_mod.urllib.request, "urlopen", return_value=io.BytesIO(wheel_bytes)),
            patch.object(inst_mod, "_run", return_value=ok) as mock_run,
        ):
            installer._preinstall_mahotas(tmp_path, tmp_path)

        install_cmd = mock_run.call_args[0][0]
        assert install_cmd[-1].endswith("mahotas-1.4.18-cp314-cp314t-win_amd64.whl")

    def test_preinstall_mahotas_raises_on_sha_mismatch(self, tmp_path):
        """A downloaded wheel whose SHA doesn't match the pin is rejected."""
        installer = _make_installer()
        installer.log = MagicMock()
        installer._uv = "uv"
        installer._venv_python = lambda _v: "python"  # type: ignore[method-assign]

        with (
            patch.object(inst_mod, "IS_WINDOWS", True),
            patch.object(inst_mod, "IS_X86_64", True),
            patch.object(installer, "_detect_venv_python_minor", return_value="3.13"),
            patch.object(inst_mod, "MAHOTAS_SHA256", {"cp313": {"win_amd64": "deadbeef" * 8}}),
            patch.object(inst_mod.urllib.request, "urlopen", return_value=io.BytesIO(b"tampered-wheel")),
            pytest.raises(RuntimeError, match="mahotas cp313 wheel SHA256 mismatch"),
        ):
            installer._preinstall_mahotas(tmp_path, tmp_path)


# ---------------------------------------------------------------------------
# _install_tensorrt_stack tests — TensorRT optimization stack is always
# installed on GPU installs via a dedicated post-resolve step (onnx + tensorrt).
# NVIDIA's sdist-stub packaging keeps it out of the locked core deps, so it is
# installed like torch with its own index. torch-tensorrt is not installed (no
# release supports torch 2.15 + TensorRT 11.4) and a stale copy is uninstalled.
# ---------------------------------------------------------------------------


def _is_stale_torch_tensorrt_uninstall(cmd: list[str]) -> bool:
    return cmd[:3] == ["uv", "pip", "uninstall"] and cmd[-1] == "torch-tensorrt"


@pytest.mark.unit
class TestInstallTensorrtStack:
    """Test the always-install TensorRT stack step."""

    def _make(self, *, gpu: bool):
        installer = _make_installer()
        installer.log = MagicMock()
        installer.gpu = gpu
        installer._uv = "uv"
        installer._venv_python = lambda _v: "python"  # type: ignore[method-assign]
        installer._select_torch_index = lambda: inst_mod.PYTORCH_CU134_INDEX  # type: ignore[method-assign]
        return installer

    def test_install_tensorrt_stack_cpu_install_only_removes_stale_torch_tensorrt(self, tmp_path):
        """CPU-only installs never install the (CUDA-only) TensorRT stack, but still drop torch-tensorrt."""
        installer = self._make(gpu=False)
        ok = subprocess.CompletedProcess(args=[], returncode=0, stdout="", stderr="")
        with patch.object(inst_mod, "_run", return_value=ok) as mock_run:
            installer._install_tensorrt_stack(tmp_path, tmp_path)
        assert [_is_stale_torch_tensorrt_uninstall(c.args[0]) for c in mock_run.call_args_list] == [True]

    def test_install_tensorrt_stack_py313_uses_the_nvidia_index_and_no_torch_tensorrt(self, tmp_path):
        """py3.13 removes a stale torch-tensorrt, then installs onnx + tensorrt 11.4 from PyPI + pypi.nvidia.com."""
        installer = self._make(gpu=True)
        ok = subprocess.CompletedProcess(args=[], returncode=0, stdout="", stderr="")
        with (
            patch.object(installer, "_detect_venv_python_minor", return_value="3.13"),
            patch.object(inst_mod, "_run", return_value=ok) as mock_run,
        ):
            installer._install_tensorrt_stack(tmp_path, tmp_path)
        uninstall, install = (c.args[0] for c in mock_run.call_args_list)
        assert _is_stale_torch_tensorrt_uninstall(uninstall)
        assert install[:3] == ["uv", "pip", "install"]
        assert inst_mod.NVIDIA_PYPI_INDEX in install
        assert inst_mod.PYTORCH_CU134_INDEX not in install, "nothing in the stack depends on torch"
        assert "unsafe-best-match" in install
        # falls back to pinned specs when BFS2_OPTIONAL_DEPS is unpopulated (dev run)
        assert not any("torch-tensorrt" in c for c in install)
        assert f"tensorrt=={inst_mod.TENSORRT_CP314_VERSION}" in install

    def test_install_tensorrt_stack_py313_failure_non_fatal(self, tmp_path):
        """A failed TRT install logs a warning and does NOT raise (graceful fallback)."""
        installer = self._make(gpu=True)
        fail = subprocess.CompletedProcess(args=[], returncode=1, stdout="", stderr="boom")
        with (
            patch.object(installer, "_detect_venv_python_minor", return_value="3.13"),
            patch.object(inst_mod, "_run", return_value=fail),
        ):
            installer._install_tensorrt_stack(tmp_path, tmp_path)  # must not raise
        logged = " ".join(str(c) for c in installer.log.call_args_list)
        assert "TensorRT stack install failed" in logged
        assert "stale torch-tensorrt uninstall failed (non-fatal)" in logged

    def test_install_tensorrt_stack_uninstall_raising_is_non_fatal(self, tmp_path):
        """A uv that cannot even be spawned for the stale-copy check must not abort the install."""
        installer = self._make(gpu=False)
        with patch.object(inst_mod, "_run", side_effect=OSError("uv not found")):
            installer._install_tensorrt_stack(tmp_path, tmp_path)  # must not raise
        assert any("could not check for a stale torch-tensorrt" in str(c) for c in installer.log.call_args_list)

    def test_install_tensorrt_stack_py314_resolves_upstream_wheels(self, tmp_path):
        """py3.14 (GIL) resolves the stack upstream: TRT 11.4 ships cp314."""
        installer = self._make(gpu=True)
        ok = subprocess.CompletedProcess(args=[], returncode=0, stdout="", stderr="")
        with (
            patch.object(installer, "_detect_venv_python_minor", return_value="3.14"),
            patch.object(inst_mod, "_run", return_value=ok) as mock_run,
            patch.object(installer, "_preinstall_tensorrt_py314") as mock_bind,
        ):
            installer._install_tensorrt_stack(tmp_path, tmp_path)
        cmd = mock_run.call_args.args[0]
        assert inst_mod.NVIDIA_PYPI_INDEX in cmd
        assert not any(c.startswith("torch-tensorrt") for c in cmd)
        mock_bind.assert_not_called()

    def test_install_tensorrt_stack_py314t_routes_onnx_and_the_bindings_preinstall(self, tmp_path):
        """py3.14t installs onnx from PyPI, then defers the bindings to the BFS-built wheel."""
        installer = self._make(gpu=True)
        ok = subprocess.CompletedProcess(args=[], returncode=0, stdout="", stderr="")
        with (
            patch.object(installer, "_detect_venv_python_minor", return_value="3.14t"),
            patch.object(inst_mod, "_run", return_value=ok) as mock_run,
            patch.object(installer, "_preinstall_tensorrt_py314") as mock_bind,
        ):
            installer._install_tensorrt_stack(tmp_path, tmp_path)
        # the only direct uv install on the 3.14t path is onnx
        onnx_cmd = mock_run.call_args.args[0]
        assert any(c.startswith("onnx") for c in onnx_cmd)
        assert inst_mod.NVIDIA_PYPI_INDEX not in onnx_cmd
        mock_bind.assert_called_once()
        assert not hasattr(installer, "_preinstall_torchtensorrt_py314")


@pytest.mark.unit
class TestInstallCupyCtkHeaders:
    """Test the Windows-only CUDA header install that enables CuPy's NVRTC JIT."""

    def _make(self, *, gpu: bool):
        installer = _make_installer()
        installer.log = MagicMock()
        installer.gpu = gpu
        installer._uv = "uv"
        installer._venv_python = lambda _v: "python"  # type: ignore[method-assign]
        return installer

    def test_install_cupy_ctk_headers_windows_gpu_installs_ctk(self, tmp_path):
        """Windows GPU install pulls cupy's [ctk] header set via a single uv install."""
        installer = self._make(gpu=True)
        ok = subprocess.CompletedProcess(args=[], returncode=0, stdout="", stderr="")
        with (
            patch.object(inst_mod, "IS_WINDOWS", True),
            patch.object(inst_mod, "_run", return_value=ok) as mock_run,
        ):
            installer._install_cupy_ctk_headers(tmp_path, tmp_path)
        assert mock_run.call_count == 1
        cmd = mock_run.call_args.args[0]
        assert cmd[:3] == ["uv", "pip", "install"]
        assert cmd[-1] == inst_mod.CUPY_CTK_HEADER_SPEC
        assert "cuda-toolkit[" in inst_mod.CUPY_CTK_HEADER_SPEC

    def test_install_cupy_ctk_headers_linux_skipped(self, tmp_path):
        """Linux gets CUDA headers via torch's cuda-toolkit dep — this step is a no-op."""
        installer = self._make(gpu=True)
        with (
            patch.object(inst_mod, "IS_WINDOWS", False),
            patch.object(inst_mod, "_run") as mock_run,
        ):
            installer._install_cupy_ctk_headers(tmp_path, tmp_path)
        mock_run.assert_not_called()

    def test_install_cupy_ctk_headers_cpu_skipped(self, tmp_path):
        """CPU-only installs have no CuPy, so the header step never runs."""
        installer = self._make(gpu=False)
        with (
            patch.object(inst_mod, "IS_WINDOWS", True),
            patch.object(inst_mod, "_run") as mock_run,
        ):
            installer._install_cupy_ctk_headers(tmp_path, tmp_path)
        mock_run.assert_not_called()

    def test_install_cupy_ctk_headers_failure_non_fatal(self, tmp_path):
        """A failed header install warns and does NOT raise (CuPy degrades to CPU JIT)."""
        installer = self._make(gpu=True)
        fail = subprocess.CompletedProcess(args=[], returncode=1, stdout="", stderr="boom")
        with (
            patch.object(inst_mod, "IS_WINDOWS", True),
            patch.object(inst_mod, "_run", return_value=fail),
        ):
            installer._install_cupy_ctk_headers(tmp_path, tmp_path)  # must not raise
        assert any("CUDA header install failed" in str(c) for c in installer.log.call_args_list)

    @pytest.mark.parametrize(
        "exc",
        [OSError("uv not found"), subprocess.TimeoutExpired(cmd=["uv"], timeout=1800)],
    )
    def test_install_cupy_ctk_headers_run_raises_non_fatal(self, tmp_path, exc):
        """If _run raises (missing uv / watchdog timeout), the step stays non-fatal."""
        installer = self._make(gpu=True)
        with (
            patch.object(inst_mod, "IS_WINDOWS", True),
            patch.object(inst_mod, "_run", side_effect=exc),
        ):
            installer._install_cupy_ctk_headers(tmp_path, tmp_path)  # must not raise
        assert any("CUDA header install failed" in str(c) for c in installer.log.call_args_list)


@pytest.mark.unit
class TestPreinstallTensorrtForkPy314:
    """Test the py3.14t BFS-built wheel pre-install steps for the TRT stack."""

    def _make(self):
        installer = _make_installer()
        installer.log = MagicMock()
        installer._uv = "uv"
        installer._venv_python = lambda _v: "python"  # type: ignore[method-assign]
        return installer

    def test_preinstall_tensorrt_py314_cp314t_unpinned_skips_with_warning(self, tmp_path):
        """cp314t has no prebuilt wheel => skip with a NOTE, never raise."""
        installer = self._make()
        with (
            patch.object(inst_mod, "IS_WINDOWS", False),
            patch.object(inst_mod, "IS_LINUX", True),
            patch.object(inst_mod, "IS_X86_64", True),
            patch.object(inst_mod, "TENSORRT_CP314T_SHA256", {}),
            patch.object(inst_mod, "_run") as mock_run,
        ):
            installer._preinstall_tensorrt_py314(tmp_path, tmp_path, "3.14t")
        mock_run.assert_not_called()
        assert any("no prebuilt tensorrt wheel for cp314t/linux_x86_64" in str(c) for c in installer.log.call_args_list)

    def test_preinstall_tensorrt_py314_cp314t_installs_with_nvidia_index(self, tmp_path):
        """cp314t installs the BFS-built wheel + adds the NVIDIA index for tensorrt-cu13-libs."""
        installer = self._make()
        wheel_bytes = b"fake-tensorrt-wheel"
        expected_sha = hashlib.sha256(wheel_bytes).hexdigest()
        ok = subprocess.CompletedProcess(args=[], returncode=0, stdout="", stderr="")

        with (
            patch.object(inst_mod, "IS_WINDOWS", False),
            patch.object(inst_mod, "IS_LINUX", True),
            patch.object(inst_mod, "IS_X86_64", True),
            patch.object(inst_mod, "TENSORRT_CP314T_SHA256", {"linux_x86_64": expected_sha}),
            patch.object(inst_mod.urllib.request, "urlopen", return_value=io.BytesIO(wheel_bytes)),
            patch.object(inst_mod, "_run", return_value=ok) as mock_run,
        ):
            installer._preinstall_tensorrt_py314(tmp_path, tmp_path, "3.14t")
        cmd = mock_run.call_args.args[0]
        assert cmd[:3] == ["uv", "pip", "install"]
        assert cmd[-2:] == ["--extra-index-url", inst_mod.NVIDIA_PYPI_INDEX]
        assert any(c.endswith(f"tensorrt-{inst_mod.TENSORRT_CP314_VERSION}-cp314-cp314t-linux_x86_64.whl") for c in cmd)
        assert any("SHA256 verified" in str(c) for c in installer.log.call_args_list)

    def test_preinstall_tensorrt_py314_cp314t_sha_mismatch_non_fatal(self, tmp_path):
        """A SHA mismatch warns but does not raise.

        Non-fatal to the INSTALL, not inconsequential: the warning has to name
        what the environment loses, or a GPU user silently ends up on plain
        PyTorch after asking for a GPU build.
        """
        installer = self._make()

        with (
            patch.object(inst_mod, "IS_WINDOWS", True),
            patch.object(inst_mod, "IS_LINUX", False),
            patch.object(inst_mod, "IS_X86_64", True),
            patch.object(inst_mod, "TENSORRT_CP314T_SHA256", {"win_amd64": "de" * 32}),
            patch.object(inst_mod.urllib.request, "urlopen", return_value=io.BytesIO(b"tampered")),
        ):
            installer._preinstall_tensorrt_py314(tmp_path, tmp_path, "3.14t")  # must not raise
        logged = " ".join(str(c) for c in installer.log.call_args_list)
        assert "FAILED" in logged, "the warning must be unmissable"
        assert "install continues" in logged, "must say the install is not aborted"
        assert "PyTorch" in logged, "must name the consequence, not just 'non-fatal'"


@pytest.mark.unit
class TestForkWheelBundledCopy:
    """A wheel bundled into the .exe must win over the download.

    Every wheel-release host we use is unreadable without credentials, so the
    runtime download 404s on end-user machines and the whole TensorRT stack went
    uninstalled on 3.14. The bundled copy is the delivery path; the download is
    only a fallback.
    """

    def _make(self):
        installer = _make_installer()
        installer.log = MagicMock()
        installer._uv = "uv"
        installer._venv_python = lambda _v: "python"  # type: ignore[method-assign]
        return installer

    def _bundle(self, tmp_path, name: str, payload: bytes) -> Path:
        wheel = tmp_path / name
        wheel.write_bytes(payload)
        return wheel

    def test_bundled_wheel_is_installed_without_downloading(self, tmp_path):
        installer = self._make()
        payload = b"bundled-trt-wheel"
        wheel = self._bundle(tmp_path, "tensorrt-11.1.0.106-cp314-cp314t-win_amd64.whl", payload)
        ok = subprocess.CompletedProcess(args=[], returncode=0, stdout="", stderr="")

        with (
            patch.object(installer, "_find_bundled_prebuilt_wheel", return_value=wheel),
            patch.object(inst_mod.urllib.request, "urlopen") as mock_urlopen,
            patch.object(inst_mod, "_run", return_value=ok) as mock_run,
        ):
            installer._install_fork_wheel(
                tmp_path,
                tmp_path,
                label="tensorrt",
                wheel_url=f"https://example.invalid/{wheel.name}",
                expected_sha=hashlib.sha256(payload).hexdigest(),
                pip_extra_args=["--extra-index-url", inst_mod.NVIDIA_PYPI_INDEX],
            )

        mock_urlopen.assert_not_called()
        cmd = mock_run.call_args.args[0]
        assert str(wheel) in cmd
        assert cmd[-2:] == ["--extra-index-url", inst_mod.NVIDIA_PYPI_INDEX]
        assert "tensorrt" in installer._preinstalled_dist_names

    def test_bundled_wheel_sha_mismatch_raises(self, tmp_path):
        """Bundling a different build than the pins describe must fail loudly."""
        installer = self._make()
        wheel = self._bundle(tmp_path, "triton_windows-3.9.0.post30-cp314-cp314t-win_amd64.whl", b"other-build")

        with (
            patch.object(installer, "_find_bundled_prebuilt_wheel", return_value=wheel),
            patch.object(inst_mod, "_run") as mock_run,
            pytest.raises(RuntimeError, match="bundled wheel SHA256 mismatch"),
        ):
            installer._install_fork_wheel(
                tmp_path,
                tmp_path,
                label="triton-windows",
                wheel_url=f"https://example.invalid/{wheel.name}",
                expected_sha="ab" * 32,
            )
        mock_run.assert_not_called()

    def test_bundled_sha_mismatch_stays_non_fatal_for_the_trt_stack(self, tmp_path):
        """The caller's wrapper turns a bad bundle into 'no TensorRT', not a crash."""
        installer = self._make()
        wheel = self._bundle(tmp_path, "tensorrt-11.1.0.106-cp314-cp314t-win_amd64.whl", b"other-build")

        with (
            patch.object(inst_mod, "IS_WINDOWS", True),
            patch.object(inst_mod, "IS_LINUX", False),
            patch.object(inst_mod, "IS_X86_64", True),
            patch.object(inst_mod, "TENSORRT_CP314T_SHA256", {"win_amd64": "ab" * 32}),
            patch.object(installer, "_find_bundled_prebuilt_wheel", return_value=wheel),
            patch.object(inst_mod, "_run") as mock_run,
        ):
            installer._preinstall_tensorrt_py314(tmp_path, tmp_path, "3.14t")  # must not raise

        mock_run.assert_not_called()
        logged = " ".join(str(c) for c in installer.log.call_args_list)
        assert "FAILED" in logged, "the warning must be unmissable"
        assert "install continues" in logged, "must say the install is not aborted"
        assert "PyTorch" in logged, "must name the consequence, not just 'non-fatal'"

    def test_prebuilt_bundled_wheel_sha_is_verified(self, tmp_path):
        """mahotas/centrosome go through _preinstall_prebuilt_wheel, which also
        installs from the bundle — being inside the .exe is not provenance."""
        installer = self._make()
        wheel = self._bundle(tmp_path, "mahotas-1.4.18-cp314-cp314-win_amd64.whl", b"swapped-build")

        with (
            patch.object(installer, "_find_bundled_prebuilt_wheel", return_value=wheel),
            patch.object(inst_mod, "_run") as mock_run,
            pytest.raises(RuntimeError, match="bundled wheel SHA256 mismatch"),
        ):
            installer._preinstall_prebuilt_wheel(
                tmp_path,
                tmp_path,
                label="mahotas",
                version="1.4.18",
                abi_tag="cp314",
                platform_tag="win_amd64",
                release_url="https://example.invalid/rel",
                expected_sha="ab" * 32,
                sha_constant="MAHOTAS_SHA256",
            )
        mock_run.assert_not_called()

    def test_prebuilt_bundled_wheel_installs_when_the_sha_matches(self, tmp_path):
        installer = self._make()
        payload = b"the-reviewed-build"
        wheel = self._bundle(tmp_path, "centrosome-1.3.3-cp314-cp314-win_amd64.whl", payload)
        ok = subprocess.CompletedProcess(args=[], returncode=0, stdout="", stderr="")

        with (
            patch.object(installer, "_find_bundled_prebuilt_wheel", return_value=wheel),
            patch.object(inst_mod.urllib.request, "urlopen") as mock_urlopen,
            patch.object(inst_mod, "_run", return_value=ok) as mock_run,
        ):
            installer._preinstall_prebuilt_wheel(
                tmp_path,
                tmp_path,
                label="centrosome",
                version="1.3.3",
                abi_tag="cp314",
                platform_tag="win_amd64",
                release_url="https://example.invalid/rel",
                expected_sha=hashlib.sha256(payload).hexdigest(),
                sha_constant="CENTROSOME_SHA256",
            )
        mock_urlopen.assert_not_called()
        assert str(wheel) in mock_run.call_args.args[0]
        assert "centrosome" in installer._preinstalled_dist_names

    def test_download_still_used_when_nothing_is_bundled(self, tmp_path):
        installer = self._make()
        payload = b"downloaded-trt-wheel"
        ok = subprocess.CompletedProcess(args=[], returncode=0, stdout="", stderr="")

        with (
            patch.object(installer, "_find_bundled_prebuilt_wheel", return_value=None),
            patch.object(inst_mod.urllib.request, "urlopen", return_value=io.BytesIO(payload)) as mock_urlopen,
            patch.object(inst_mod, "_run", return_value=ok),
        ):
            installer._install_fork_wheel(
                tmp_path,
                tmp_path,
                label="tensorrt",
                wheel_url="https://example.invalid/tensorrt-11.1.0.106-cp314-cp314t-win_amd64.whl",
                expected_sha=hashlib.sha256(payload).hexdigest(),
            )
        mock_urlopen.assert_called_once()


@pytest.mark.unit
class TestTensorrtWheelBundlingCoverage:
    """Every SHA-pinned TRT wheel must be staged by build-installer.yml.

    The pins describe wheels that only exist on hosts an end-user machine cannot
    read, so a pin with no bundling entry is a wheel that will 404 in the field
    — the exact regression this guards.
    """

    def _staging_step(self) -> str:
        wf = (Path(__file__).resolve().parent.parent / ".github" / "workflows" / "build-installer.yml").read_text(
            encoding="utf-8"
        )
        start = wf.index("Stage prebuilt dependency wheels for bundling")
        return wf[start : wf.index("- name: Build installer", start)]

    def test_gil_trt_wheels_are_not_staged(self):
        """cp313/cp314 resolve the TRT stack from PyPI, so only cp314t is staged."""
        step = self._staging_step()
        assert "NevermindNilas" not in step
        assert not hasattr(inst_mod, "TENSORRT_CP314_RELEASE")
        assert "-cp314-cp314-" not in "".join(re.findall(r"\|(tensorrt-\*[^|]*\.whl)\|", step))
        assert "torch_tensorrt" not in step, "torch-tensorrt is not installed until it supports torch 2.15"

    def test_every_cp314t_trt_wheel_has_a_staging_entry(self):
        """Checked against the platforms the installer serves, not the pins.

        The SHA tables are empty between a version bump and the first build, so
        iterating them would pass vacuously exactly when a staging entry is
        easiest to lose.
        """
        step = self._staging_step()
        for glob in (
            "tensorrt-*-cp314-cp314t-win_amd64.whl",
            "tensorrt-*-cp314-cp314t-linux_x86_64.whl",
        ):
            assert glob in step, f"no staging entry for {glob}"

    def test_staged_globs_match_the_filenames_the_installer_looks_up(self):
        """_find_bundled_prebuilt_wheel matches on the exact filename.

        A glob that stages an asset under a name the installer never asks for
        bundles the wheel and still downloads it.
        """
        step = self._staging_step()
        wanted = [
            f"tensorrt-{inst_mod.TENSORRT_CP314_VERSION}-cp314-cp314t-win_amd64.whl",
            f"tensorrt-{inst_mod.TENSORRT_CP314_VERSION}-cp314-cp314t-linux_x86_64.whl",
        ]
        globs = re.findall(r"\|(tensorrt-\*[^|]*\.whl)\|", step)
        for filename in wanted:
            assert any(fnmatch.fnmatch(filename, g) for g in globs), f"no staging glob matches {filename}"

    def test_every_freethreaded_wheel_has_a_staging_entry(self):
        """FREETHREADED_WHEELS_RELEASE is on the same unreachable host."""
        step = self._staging_step()
        globs = re.findall(r"\|([a-z0-9_]+-[^-|]+-cp314-cp314t-[^|]*\.whl)\|", step)
        for pkg, cfg in inst_mod.FREETHREADED_WHEELS.items():
            dist = pkg.replace("-", "_")
            for platform_tag in cfg["sha256"]:
                filename = f"{dist}-{cfg['version']}-cp314-cp314t-{platform_tag}.whl"
                assert any(fnmatch.fnmatch(filename, g) for g in globs), f"no staging glob matches {filename}"

    def test_freethreaded_staging_globs_match_only_the_pinned_version(self):
        """freethreaded-wheels-v1 keeps old versions; a version wildcard stages both and the SHA gate fails."""
        step = self._staging_step()
        for pkg, cfg in inst_mod.FREETHREADED_WHEELS.items():
            if cfg.get("release"):
                continue  # its own per-version release tag (centrosome)
            dist = pkg.replace("-", "_")
            entries = re.findall(rf"\|freethreaded-wheels-v1\|({dist}-[^|]*\.whl)\|", step)
            assert entries, f"no staging entry for {pkg}"
            for glob in entries:
                stale = f"{dist}-0.0.0-cp314-cp314t-win_amd64.whl"
                assert glob.startswith(f"{dist}-{cfg['version']}-"), f"{glob} does not pin {pkg} {cfg['version']}"
                assert not fnmatch.fnmatch(stale, glob), f"{glob} also matches other versions"

    def test_every_centrosome_staging_entry_uses_the_pinned_release_tag(self):
        """Stage centrosome from the release the installer SHA-verifies against.

        CENTROSOME_WHEEL_RELEASE is the -pillow12 tag. The plain
        centrosome-wheels-v{VERSION} and freethreaded-wheels-v1 releases still
        hold the OLD pre-pillow12 assets: identical code, rewritten METADATA,
        so different hashes. Staging from either bundles a wheel the installer
        refuses at install time, and the staging SHA check reports it as "the
        release asset was rebuilt" when nothing was rebuilt — which is what
        prompted #702 to re-pin two correct Linux hashes to the wrong assets.
        """
        step = self._staging_step()
        expected_tag = inst_mod.CENTROSOME_WHEEL_RELEASE.rsplit("/", 1)[-1].replace(
            inst_mod.CENTROSOME_VERSION, "{CENTROSOME_VERSION}"
        )
        entries = re.findall(r"\|(centrosome-[^|]*)\|(centrosome-\*[^|]*\.whl)\|", step)
        assert entries, "no centrosome staging entries found"
        for tag, glob in entries:
            assert tag == expected_tag, f"centrosome glob {glob} stages from {tag}, not {expected_tag}"

    def test_centrosome_staging_globs_are_abi_exact(self):
        """The -pillow12 tag carries cp313, cp314 and cp314t together.

        A loose `centrosome-*win_amd64.whl` matches all three, so the staged
        file is whichever the download happened to write last and the SHA check
        becomes a coin flip.
        """
        step = self._staging_step()
        globs = re.findall(r"\|(centrosome-\*[^|]*\.whl)\|", step)
        for abi, linux_tag in (
            ("cp313-cp313", inst_mod.CENTROSOME_CP313_LINUX_PLATFORM_TAG),
            ("cp314-cp314", inst_mod.CENTROSOME_LINUX_PLATFORM_TAG),
            ("cp314-cp314t", inst_mod.CENTROSOME_LINUX_PLATFORM_TAG),
        ):
            for platform_tag in ("win_amd64", linux_tag):
                filename = f"centrosome-{inst_mod.CENTROSOME_VERSION}-{abi}-{platform_tag}.whl"
                matches = [g for g in globs if fnmatch.fnmatch(filename, g)]
                assert len(matches) == 1, f"{filename} matched {len(matches)} staging globs: {matches}"

    def test_every_pinned_centrosome_wheel_has_a_staging_entry(self):
        """A pinned wheel with no staging entry 404s in the field.

        CENTROSOME_WHEEL_RELEASE is a private repo, so an unstaged pin means the
        runtime download fails and centrosome source-builds — which needs a
        C/C++ compiler. DEFAULT_PYTHON is 3.13, so the cp313 pins are the
        default install path, not an edge case.
        """
        step = self._staging_step()
        globs = re.findall(r"\|(centrosome-\*[^|]*\.whl)\|", step)
        wanted = [
            f"centrosome-{inst_mod.CENTROSOME_VERSION}-{abi_tag}-{abi_tag}-{platform_tag}.whl"
            for abi_tag, table in inst_mod.CENTROSOME_SHA256.items()
            for platform_tag in table
        ]
        ft = inst_mod.FREETHREADED_WHEELS["centrosome"]
        wanted += [f"centrosome-{ft['version']}-cp314-cp314t-{platform_tag}.whl" for platform_tag in ft["sha256"]]
        for filename in wanted:
            assert any(fnmatch.fnmatch(filename, g) for g in globs), f"no staging glob matches {filename}"

    def test_opencv_cp314t_windows_wheel_is_staged_from_the_fork_release(self):
        """The .exe must not depend on the fork repo being reachable at install time.

        opencv is a core dep and uv cannot fall back to the PyPI abi3 wheel on
        cp314t, so if the download host ever goes away an unbundled wheel takes
        every Windows 3.14t install down with it. The glob has to match the exact
        filename _find_bundled_prebuilt_wheel asks for, and the tag has to be the
        fork release's, `+py314` included.
        """
        step = self._staging_step()
        assert "derekthirstrup/opencv-python|v{OPENCV_CP314T_VERSION}+py314" in step, (
            "opencv must be staged from the fork release, at the pinned version"
        )

        filename = f"opencv_python_headless-{inst_mod.OPENCV_CP314T_VERSION}-cp314-cp314t-win_amd64.whl"
        globs = re.findall(r"\|(opencv_python_headless-\*[^|]*\.whl)\|", step)
        assert any(fnmatch.fnmatch(filename, g) for g in globs), f"no staging glob matches {filename}"

    def test_opencv_cp314t_linux_wheel_is_not_staged(self):
        """Linux keeps downloading: install.sh has no bundled-wheel path at all.

        Staging it would bloat the Linux installer with a wheel only the frozen
        .exe can find, while the shell installer -- the one Linux users actually
        run -- still downloads. The fork host is public, so that download works.
        """
        step = self._staging_step()
        assert "opencv_python_headless-*-cp314-cp314t-manylinux" not in step

    def test_triton_cp314t_is_staged_at_the_pinned_version(self):
        """The release also holds a stale 3.6.0 triton; the glob must exclude it."""
        step = self._staging_step()
        assert "triton_windows-{TRITON_WINDOWS_VERSION}-cp314-cp314t-win_amd64.whl" in step
        glob = f"triton_windows-{inst_mod.TRITON_WINDOWS_VERSION}-cp314-cp314t-win_amd64.whl"
        assert not fnmatch.fnmatch("triton_windows-3.6.0+git16c8545cpost26-cp314-cp314t-win_amd64.whl", glob)

    def test_freethreaded_centrosome_glob_cannot_match_the_gil_wheel(self):
        """The GIL and free-threaded centrosome come from different releases."""
        gil = f"centrosome-{inst_mod.CENTROSOME_VERSION}-cp314-cp314-win_amd64.whl"
        step = self._staging_step()
        freethreaded_globs = re.findall(r"\|(centrosome-\*-cp314-cp314t-[^|]*\.whl)\|", step)
        assert freethreaded_globs
        assert not any(fnmatch.fnmatch(gil, g) for g in freethreaded_globs)


@pytest.mark.unit
class TestBaseInstallExtras:
    """The always-installed extras must include the headless processing bundle
    and stay in sync with the locked resolve, so core paths never silently lose
    their deps the way the optional tensorrt did (parquet feature output,
    structured logging, cp_measure texture features)."""

    def test_base_install_extras_includes_headless_bundle(self):
        for extra in ("label-free", "logging", "features", "analytics"):
            assert extra in inst_mod.BASE_INSTALL_EXTRAS

    def test_base_install_extras_subset_of_lock_extras(self):
        # Every always-installed extra must also be in LOCK_EXTRAS so bundled-wheel
        # installs resolve the same packages the live `uv pip install .[...]` does.
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
        import sync_deps

        for extra in inst_mod.BASE_INSTALL_EXTRAS:
            assert extra in sync_deps.LOCK_EXTRAS


@pytest.mark.unit
class TestPreinstallFreethreaded:
    """Prebuilt cp314t wheels for compiled deps PyPI lacks (zstandard, duckdb,
    centrosome, google-crc32c)."""

    def _make(self):
        installer = _make_installer()
        installer.log = MagicMock()
        installer._uv = "uv"
        installer._venv_python = lambda _v: "python"  # type: ignore[method-assign]
        return installer

    def test_install_ps1_preinstalls_every_freethreaded_wheel_at_its_pin(self):
        """install.ps1 keeps its own list; a package missing there is source-built on Windows 3.14t."""
        ps1 = (Path(__file__).resolve().parent.parent / "install" / "install.ps1").read_text(encoding="utf-8")
        listed = {
            m.group(1): (m.group(2), m.group(3))
            for m in re.finditer(r'@\{ Name = "([^"]+)"; Version = "([^"]+)"; Sha = "([0-9a-f]*)"', ps1)
        }
        for pkg, cfg in inst_mod.FREETHREADED_WHEELS.items():
            assert listed.get(pkg) == (cfg["version"], cfg["sha256"]["win_amd64"]), f"install.ps1 out of step for {pkg}"

    def test_freethreaded_config_covers_the_audited_gaps(self):
        assert set(inst_mod.FREETHREADED_WHEELS) == {"zstandard", "duckdb", "centrosome", "google-crc32c"}
        for cfg in inst_mod.FREETHREADED_WHEELS.values():
            # Each package declares its own Linux platform tag + version, and its
            # SHA dict is keyed by exactly that linux_tag and win_amd64.
            assert "version" in cfg and "linux_tag" in cfg
            assert set(cfg["sha256"]) == {cfg["linux_tag"], "win_amd64"}

    def test_skips_entirely_on_non_freethreaded(self, tmp_path):
        """3.14 (GIL) / 3.13 get upstream wheels — this step must be a no-op."""
        installer = self._make()
        with (
            patch.object(installer, "_detect_venv_python_minor", return_value="3.14"),
            patch.object(installer, "_install_fork_wheel") as mock_install,
        ):
            installer._preinstall_freethreaded(tmp_path, tmp_path)
        mock_install.assert_not_called()

    def test_unpinned_skips_with_warning_never_raises(self, tmp_path):
        """Empty SHA => warn + fall through (uv source-builds), never raise."""
        installer = self._make()
        empty = {"zstandard": {"version": "0.25.0", "linux_tag": "manylinux_2_39_x86_64", "sha256": {}}}
        with (
            patch.object(installer, "_detect_venv_python_minor", return_value="3.14t"),
            patch.object(inst_mod, "IS_WINDOWS", False),
            patch.object(inst_mod, "IS_LINUX", True),
            patch.object(inst_mod, "IS_X86_64", True),
            patch.object(inst_mod, "FREETHREADED_WHEELS", empty),
            patch.object(installer, "_install_fork_wheel") as mock_install,
        ):
            installer._preinstall_freethreaded(tmp_path, tmp_path)
        mock_install.assert_not_called()
        assert any("source-build zstandard" in str(c) for c in installer.log.call_args_list)

    def test_pinned_installs_expected_linux_wheel(self, tmp_path):
        """Pinned SHA => install the cp314-cp314t wheel with the package's linux_tag."""
        installer = self._make()
        tag = "manylinux_2_34_x86_64.manylinux_2_39_x86_64"
        cfg = {"zstandard": {"version": "0.25.0", "linux_tag": tag, "sha256": {tag: "a" * 64}}}
        captured = {}
        with (
            patch.object(installer, "_detect_venv_python_minor", return_value="3.14t"),
            patch.object(inst_mod, "IS_WINDOWS", False),
            patch.object(inst_mod, "IS_LINUX", True),
            patch.object(inst_mod, "IS_X86_64", True),
            patch.object(inst_mod, "FREETHREADED_WHEELS", cfg),
            patch.object(
                installer,
                "_install_fork_wheel",
                side_effect=lambda *a, **k: captured.update(k),
            ),
        ):
            installer._preinstall_freethreaded(tmp_path, tmp_path)
        assert captured["wheel_url"].endswith(f"zstandard-0.25.0-cp314-cp314t-{tag}.whl")
        assert captured["expected_sha"] == "a" * 64

    def test_pinned_installs_expected_windows_wheel(self, tmp_path):
        installer = self._make()
        cfg = {
            "zstandard": {
                "version": "0.25.0",
                "linux_tag": "manylinux_2_39_x86_64",
                "sha256": {"win_amd64": "b" * 64},
            }
        }
        captured = {}
        with (
            patch.object(installer, "_detect_venv_python_minor", return_value="3.14t"),
            patch.object(inst_mod, "IS_WINDOWS", True),
            patch.object(inst_mod, "IS_LINUX", False),
            patch.object(inst_mod, "IS_X86_64", True),
            patch.object(inst_mod, "FREETHREADED_WHEELS", cfg),
            patch.object(
                installer,
                "_install_fork_wheel",
                side_effect=lambda *a, **k: captured.update(k),
            ),
        ):
            installer._preinstall_freethreaded(tmp_path, tmp_path)
        assert captured["wheel_url"].endswith("zstandard-0.25.0-cp314-cp314t-win_amd64.whl")

    def test_install_failure_is_non_fatal(self, tmp_path):
        """A failed wheel install warns and continues (uv can source-build)."""
        installer = self._make()
        cfg = {
            "duckdb": {
                "version": "1.5.3",
                "linux_tag": "manylinux_2_39_x86_64",
                "sha256": {"manylinux_2_39_x86_64": "a" * 64},
            }
        }
        with (
            patch.object(installer, "_detect_venv_python_minor", return_value="3.14t"),
            patch.object(inst_mod, "IS_WINDOWS", False),
            patch.object(inst_mod, "IS_LINUX", True),
            patch.object(inst_mod, "IS_X86_64", True),
            patch.object(inst_mod, "FREETHREADED_WHEELS", cfg),
            patch.object(installer, "_install_fork_wheel", side_effect=RuntimeError("boom")),
        ):
            installer._preinstall_freethreaded(tmp_path, tmp_path)  # must not raise
        assert any("non-fatal" in str(c) for c in installer.log.call_args_list)


@pytest.mark.unit
class TestFindBundledPrebuiltWheel:
    """Test BFS2Installer._find_bundled_prebuilt_wheel bundle lookup."""

    def test_find_bundled_prebuilt_wheel_returns_none_when_not_frozen(self):
        """Running from the repo (no _MEIPASS) returns None."""
        installer = _make_installer()
        with patch.object(inst_mod.sys, "_MEIPASS", None, create=True):
            assert installer._find_bundled_prebuilt_wheel("mahotas-1.4.18-cp313-cp313-win_amd64.whl") is None

    def test_find_bundled_prebuilt_wheel_finds_bundled_file(self, tmp_path):
        """A bundled wheel under _MEIPASS/bundled_wheels is returned."""
        installer = _make_installer()
        wheel_dir = tmp_path / "bundled_wheels"
        wheel_dir.mkdir()
        name = "mahotas-1.4.18-cp313-cp313-win_amd64.whl"
        (wheel_dir / name).write_bytes(b"wheel")
        with patch.object(inst_mod.sys, "_MEIPASS", str(tmp_path), create=True):
            found = installer._find_bundled_prebuilt_wheel(name)
        assert found is not None
        assert found.name == name

    def test_find_bundled_prebuilt_wheel_missing_file_returns_none(self, tmp_path):
        """A frozen install without the requested wheel returns None."""
        installer = _make_installer()
        (tmp_path / "bundled_wheels").mkdir()
        with patch.object(inst_mod.sys, "_MEIPASS", str(tmp_path), create=True):
            assert installer._find_bundled_prebuilt_wheel("mahotas-1.4.18-cp313-cp313-win_amd64.whl") is None


@pytest.mark.unit
class TestPreinstallMahotas:
    """Test the mahotas prebuilt-wheel pre-install path."""

    def test_preinstall_mahotas_skips_on_non_windows(self, tmp_path):
        """Linux/macOS get upstream wheels or ship a compiler — skip entirely."""
        installer = _make_installer()
        installer.log = MagicMock()
        with (
            patch.object(inst_mod, "IS_WINDOWS", False),
            patch.object(inst_mod, "IS_X86_64", True),
        ):
            installer._preinstall_mahotas(tmp_path, tmp_path)
        assert not any("mahotas" in str(c) for c in installer.log.call_args_list)

    def test_preinstall_mahotas_prefers_bundled_wheel(self, tmp_path):
        """A bundled wheel is installed directly — no network download attempted."""
        installer = _make_installer()
        installer.log = MagicMock()
        installer._uv = "uv"
        installer._venv_python = lambda _v: "python"  # type: ignore[method-assign]

        bundled = tmp_path / "mahotas-1.4.18-cp313-cp313-win_amd64.whl"
        bundled.write_bytes(b"wheel")
        ok = MagicMock()
        ok.returncode = 0
        ok.stderr = ""

        with (
            patch.object(inst_mod, "IS_WINDOWS", True),
            patch.object(inst_mod, "IS_X86_64", True),
            patch.object(installer, "_detect_venv_python_minor", return_value="3.13"),
            patch.object(installer, "_find_bundled_prebuilt_wheel", return_value=bundled),
            # The bundled copy is SHA-verified, so pin the fake wheel's own hash.
            patch.object(inst_mod, "MAHOTAS_SHA256", {"cp313": {"win_amd64": hashlib.sha256(b"wheel").hexdigest()}}),
            patch.object(inst_mod.urllib.request, "urlopen") as mock_urlopen,
            patch.object(inst_mod, "_run", return_value=ok) as mock_run,
        ):
            installer._preinstall_mahotas(tmp_path, tmp_path)

        mock_urlopen.assert_not_called()
        assert mock_run.call_count == 1
        assert str(bundled) == mock_run.call_args.args[0][-1]
        assert any("bundled mahotas wheel" in str(c) for c in installer.log.call_args_list)

    def test_preinstall_mahotas_download_failure_is_non_fatal(self, tmp_path):
        """With no bundled wheel and an unreachable host, log and fall through (no raise)."""
        installer = _make_installer()
        installer.log = MagicMock()
        installer._uv = "uv"
        installer._venv_python = lambda _v: "python"  # type: ignore[method-assign]

        with (
            patch.object(inst_mod, "IS_WINDOWS", True),
            patch.object(inst_mod, "IS_X86_64", True),
            patch.object(installer, "_detect_venv_python_minor", return_value="3.13"),
            patch.object(installer, "_find_bundled_prebuilt_wheel", return_value=None),
            patch.object(inst_mod, "MAHOTAS_SHA256", {"cp313": {"win_amd64": "a" * 64}}),
            patch.object(
                inst_mod.urllib.request,
                "urlopen",
                side_effect=inst_mod.urllib.error.URLError("HTTP Error 404: Not Found"),
            ),
            patch.object(inst_mod, "_run") as mock_run,
        ):
            installer._preinstall_mahotas(tmp_path, tmp_path)  # must not raise

        mock_run.assert_not_called()
        assert any("download failed" in str(c) for c in installer.log.call_args_list)


@pytest.mark.unit
class TestPreinstallPrebuiltWheel:
    """The generic prebuilt-wheel installer shared by mahotas and centrosome."""

    def _make(self, tmp_path):
        """Build an installer with logging and uv stubbed out."""
        installer = _make_installer()
        installer.log = MagicMock()
        installer._uv = "uv"
        installer._venv_python = lambda _v: "python"  # type: ignore[method-assign]
        return installer

    def _call(self, installer, tmp_path, **overrides):
        """Invoke _preinstall_prebuilt_wheel with a centrosome-shaped default set."""
        kwargs = {
            "label": "centrosome",
            "version": "1.3.3",
            "abi_tag": "cp314",
            "platform_tag": "win_amd64",
            "release_url": "https://example.invalid/rel",
            "expected_sha": "a" * 64,
            "sha_constant": "CENTROSOME_SHA256",
        }
        kwargs.update(overrides)
        installer._preinstall_prebuilt_wheel(tmp_path, tmp_path, **kwargs)

    @staticmethod
    def _sha(payload: bytes) -> str:
        """The bundled path is SHA-verified, so these tests must pin real bytes."""
        return hashlib.sha256(payload).hexdigest()

    def test_prefers_bundled_wheel_and_never_downloads(self, tmp_path):
        """A bundled wheel short-circuits the download entirely."""
        installer = self._make(tmp_path)
        bundled = tmp_path / "centrosome-1.3.3-cp314-cp314-win_amd64.whl"
        bundled.write_bytes(b"wheel")
        ok = MagicMock(returncode=0, stderr="")

        with (
            patch.object(installer, "_find_bundled_prebuilt_wheel", return_value=bundled),
            patch.object(inst_mod.urllib.request, "urlopen") as mock_urlopen,
            patch.object(inst_mod, "_run", return_value=ok) as mock_run,
        ):
            self._call(installer, tmp_path, expected_sha=self._sha(b"wheel"))

        mock_urlopen.assert_not_called()
        assert mock_run.call_args.args[0][-1] == str(bundled)
        assert any("bundled centrosome wheel" in str(c) for c in installer.log.call_args_list)

    def test_gil_abi_uses_the_abi_tag_as_the_interpreter_tag(self, tmp_path):
        """cp314 (GIL) => centrosome-<v>-cp314-cp314-<plat>.whl."""
        installer = self._make(tmp_path)
        with patch.object(installer, "_find_bundled_prebuilt_wheel") as mock_find:
            mock_find.return_value = tmp_path / "x.whl"
            (tmp_path / "x.whl").write_bytes(b"w")
            with patch.object(inst_mod, "_run", return_value=MagicMock(returncode=0, stderr="")):
                self._call(installer, tmp_path, expected_sha=self._sha(b"w"))
        assert mock_find.call_args.args[0] == "centrosome-1.3.3-cp314-cp314-win_amd64.whl"

    def test_freethreaded_abi_keeps_cp314_as_the_interpreter_tag(self, tmp_path):
        """cp314t => <dist>-<v>-cp314-cp314t-<plat>.whl, not cp314t-cp314t."""
        installer = self._make(tmp_path)
        with patch.object(installer, "_find_bundled_prebuilt_wheel") as mock_find:
            mock_find.return_value = tmp_path / "x.whl"
            (tmp_path / "x.whl").write_bytes(b"w")
            with patch.object(inst_mod, "_run", return_value=MagicMock(returncode=0, stderr="")):
                self._call(
                    installer,
                    tmp_path,
                    label="mahotas",
                    version="1.4.18",
                    abi_tag="cp314t",
                    expected_sha=self._sha(b"w"),
                )
        assert mock_find.call_args.args[0] == "mahotas-1.4.18-cp314-cp314t-win_amd64.whl"

    def test_hyphenated_label_is_normalized_to_underscores(self, tmp_path):
        """PEP 427: the dist part of the filename uses '_', the label keeps '-'."""
        installer = self._make(tmp_path)
        with patch.object(installer, "_find_bundled_prebuilt_wheel") as mock_find:
            mock_find.return_value = tmp_path / "x.whl"
            (tmp_path / "x.whl").write_bytes(b"w")
            with patch.object(inst_mod, "_run", return_value=MagicMock(returncode=0, stderr="")):
                self._call(installer, tmp_path, label="foo-bar", version="1.0", expected_sha=self._sha(b"w"))
        assert mock_find.call_args.args[0] == "foo_bar-1.0-cp314-cp314-win_amd64.whl"

    def test_download_failure_is_non_fatal(self, tmp_path):
        """An unreachable host logs and falls through so uv can source-build."""
        installer = self._make(tmp_path)
        with (
            patch.object(installer, "_find_bundled_prebuilt_wheel", return_value=None),
            patch.object(
                inst_mod.urllib.request,
                "urlopen",
                side_effect=inst_mod.urllib.error.URLError("HTTP Error 404: Not Found"),
            ),
            patch.object(inst_mod, "_run") as mock_run,
        ):
            self._call(installer, tmp_path)  # must not raise

        mock_run.assert_not_called()
        assert any("download failed" in str(c) for c in installer.log.call_args_list)

    def test_sha_mismatch_raises_and_names_the_pin_table(self, tmp_path):
        """A wrong artifact is fatal, and the message says which table to update."""
        installer = self._make(tmp_path)
        with (
            patch.object(installer, "_find_bundled_prebuilt_wheel", return_value=None),
            patch.object(inst_mod.urllib.request, "urlopen", return_value=io.BytesIO(b"not-the-wheel")),
            patch.object(inst_mod, "_run") as mock_run,
            pytest.raises(RuntimeError, match="centrosome cp314 wheel SHA256 mismatch") as excinfo,
        ):
            self._call(installer, tmp_path)

        assert "CENTROSOME_SHA256" in str(excinfo.value)
        mock_run.assert_not_called()

    def test_installs_and_marks_preinstalled_so_the_resolve_drops_it(self, tmp_path):
        """A verified wheel is installed and excluded from the main resolve."""
        installer = self._make(tmp_path)
        payload = b"real-wheel-bytes"
        with (
            patch.object(installer, "_find_bundled_prebuilt_wheel", return_value=None),
            patch.object(inst_mod.urllib.request, "urlopen", return_value=io.BytesIO(payload)),
            patch.object(inst_mod, "_run", return_value=MagicMock(returncode=0, stderr="")) as mock_run,
        ):
            self._call(installer, tmp_path, expected_sha=hashlib.sha256(payload).hexdigest())

        assert mock_run.call_count == 1
        assert any("SHA256 verified" in str(c) for c in installer.log.call_args_list)
        assert installer._drop_preinstalled_requirements(["centrosome>=1.3", "numpy>=2.4"]) == ["numpy>=2.4"]

    def test_bundled_install_failure_raises(self, tmp_path):
        """A bundled wheel that fails to install is fatal, not a silent skip."""
        installer = self._make(tmp_path)
        bundled = tmp_path / "centrosome-1.3.3-cp314-cp314-win_amd64.whl"
        bundled.write_bytes(b"wheel")
        with (
            patch.object(installer, "_find_bundled_prebuilt_wheel", return_value=bundled),
            patch.object(inst_mod, "_run", return_value=MagicMock(returncode=1, stderr="boom")),
            pytest.raises(RuntimeError, match="centrosome cp314 bundled wheel install failed"),
        ):
            self._call(installer, tmp_path, expected_sha=self._sha(b"wheel"))


@pytest.mark.unit
class TestPreinstallCentrosome:
    """centrosome has no cp314 wheel on PyPI for ANY platform (its wheels stop at
    cp313), so 3.14 installs need a prebuilt one on Windows *and* Linux."""

    def _make(self):
        """Build an installer with logging and uv stubbed out."""
        installer = _make_installer()
        installer.log = MagicMock()
        installer._uv = "uv"
        installer._venv_python = lambda _v: "python"  # type: ignore[method-assign]
        return installer

    def test_skips_on_unsupported_platform(self, tmp_path):
        """macOS/arm get upstream wheels or ship a compiler — skip entirely."""
        installer = self._make()
        with (
            patch.object(inst_mod, "IS_WINDOWS", False),
            patch.object(inst_mod, "IS_LINUX", False),
            patch.object(inst_mod, "IS_X86_64", True),
            patch.object(installer, "_preinstall_prebuilt_wheel") as mock_pre,
        ):
            installer._preinstall_centrosome(tmp_path, tmp_path)
        mock_pre.assert_not_called()

    def test_pins_3_13_even_though_pypi_has_a_cp313_wheel(self, tmp_path):
        """3.13 is pinned too: the upstream cp313 wheel carries centrosome's pillow<12.

        PyPI does ship a cp313 wheel, but it declares ``pillow>=7.1.0,<12``, which pins
        the environment to a Pillow with ~25 open advisories (#659). Resolving it from
        PyPI would reintroduce them, so 3.13 takes the BFS wheel whose METADATA has that
        bound rewritten out.
        """
        installer = self._make()
        with (
            patch.object(inst_mod, "IS_WINDOWS", True),
            patch.object(inst_mod, "IS_X86_64", True),
            patch.object(installer, "_detect_venv_python_minor", return_value="3.13"),
            patch.object(installer, "_preinstall_prebuilt_wheel") as mock_pre,
        ):
            installer._preinstall_centrosome(tmp_path, tmp_path)
        mock_pre.assert_called_once()
        assert mock_pre.call_args.kwargs["abi_tag"] == "cp313"
        assert mock_pre.call_args.kwargs["platform_tag"] == "win_amd64"

    def test_skips_on_3_12_and_below(self, tmp_path):
        """Only 3.13 and 3.14 are pinned; anything older falls through to uv."""
        installer = self._make()
        with (
            patch.object(inst_mod, "IS_WINDOWS", True),
            patch.object(inst_mod, "IS_X86_64", True),
            patch.object(installer, "_detect_venv_python_minor", return_value="3.12"),
            patch.object(installer, "_preinstall_prebuilt_wheel") as mock_pre,
        ):
            installer._preinstall_centrosome(tmp_path, tmp_path)
        mock_pre.assert_not_called()

    def test_skips_on_3_14t_which_the_freethreaded_path_owns(self, tmp_path):
        """FREETHREADED_WHEELS already installs the cp314t wheel — don't double up."""
        installer = self._make()
        with (
            patch.object(inst_mod, "IS_WINDOWS", True),
            patch.object(inst_mod, "IS_X86_64", True),
            patch.object(installer, "_detect_venv_python_minor", return_value="3.14t"),
            patch.object(installer, "_preinstall_prebuilt_wheel") as mock_pre,
        ):
            installer._preinstall_centrosome(tmp_path, tmp_path)
        mock_pre.assert_not_called()

    def test_unpinned_sha_logs_and_falls_through(self, tmp_path):
        """Empty SHA => warn + let uv source-build, never raise."""
        installer = self._make()
        with (
            patch.object(inst_mod, "IS_WINDOWS", True),
            patch.object(inst_mod, "IS_X86_64", True),
            patch.object(installer, "_detect_venv_python_minor", return_value="3.14"),
            patch.object(inst_mod, "CENTROSOME_SHA256", {"cp314": {"win_amd64": ""}}),
            patch.object(installer, "_preinstall_prebuilt_wheel") as mock_pre,
        ):
            installer._preinstall_centrosome(tmp_path, tmp_path)
        mock_pre.assert_not_called()
        logged = " ".join(str(c) for c in installer.log.call_args_list)
        assert "build-centrosome-wheels.yml" in logged
        assert "CENTROSOME_SHA256" in logged

    def test_windows_uses_the_win_amd64_wheel(self, tmp_path):
        """Windows selects the cp314 GIL win_amd64 wheel and its pinned SHA."""
        installer = self._make()
        with (
            patch.object(inst_mod, "IS_WINDOWS", True),
            patch.object(inst_mod, "IS_X86_64", True),
            patch.object(installer, "_detect_venv_python_minor", return_value="3.14"),
            patch.object(inst_mod, "CENTROSOME_SHA256", {"cp314": {"win_amd64": "a" * 64}}),
            patch.object(installer, "_preinstall_prebuilt_wheel") as mock_pre,
        ):
            installer._preinstall_centrosome(tmp_path, tmp_path)
        kwargs = mock_pre.call_args.kwargs
        assert kwargs["label"] == "centrosome"
        assert kwargs["abi_tag"] == "cp314"
        assert kwargs["platform_tag"] == "win_amd64"
        assert kwargs["expected_sha"] == "a" * 64

    def test_linux_uses_the_compound_auditwheel_platform_tag(self, tmp_path):
        """Linux lacks a cp314 centrosome wheel too, so it is covered as well."""
        installer = self._make()
        tag = inst_mod.CENTROSOME_LINUX_PLATFORM_TAG
        with (
            patch.object(inst_mod, "IS_WINDOWS", False),
            patch.object(inst_mod, "IS_LINUX", True),
            patch.object(inst_mod, "IS_X86_64", True),
            patch.object(installer, "_detect_venv_python_minor", return_value="3.14"),
            patch.object(inst_mod, "CENTROSOME_SHA256", {"cp314": {tag: "b" * 64}}),
            patch.object(installer, "_preinstall_prebuilt_wheel") as mock_pre,
        ):
            installer._preinstall_centrosome(tmp_path, tmp_path)
        assert mock_pre.call_args.kwargs["platform_tag"] == tag
        assert "." in tag, "auditwheel emits a compound manylinux tag; keep it verbatim"


@pytest.mark.unit
class TestCentrosomePinConsistency:
    """The centrosome version and SHA are duplicated across three artifacts."""

    def test_version_matches_the_freethreaded_pin(self):
        """cp314 and cp314t must track the same centrosome release."""
        assert inst_mod.CENTROSOME_VERSION == inst_mod.FREETHREADED_WHEELS["centrosome"]["version"]

    def test_sha_table_covers_every_abi_and_platform_shipped(self):
        """Both pinned ABIs must cover both platforms.

        The table is nested abi -> platform since 3.13 gained a pinned wheel (#659):
        its upstream cp313 wheel exists but carries centrosome's pillow<12 bound. The
        cp313 manylinux tag is upstream's own, which differs from the auditwheel tag on
        the cp314 wheels BFS builds.
        """
        assert set(inst_mod.CENTROSOME_SHA256) == {"cp313", "cp314"}
        assert set(inst_mod.CENTROSOME_SHA256["cp313"]) == {
            "win_amd64",
            inst_mod.CENTROSOME_CP313_LINUX_PLATFORM_TAG,
        }
        assert set(inst_mod.CENTROSOME_SHA256["cp314"]) == {
            "win_amd64",
            inst_mod.CENTROSOME_LINUX_PLATFORM_TAG,
        }
        assert all(len(sha) == 64 for table in inst_mod.CENTROSOME_SHA256.values() for sha in table.values()), (
            "every pin must be a full sha256"
        )

    def test_release_tag_is_the_pillow_relaxed_one(self):
        """The wheels must come from the -pillow12 tag, not the original.

        The original assets are SHA-pinned by already-released installers, which refuse
        to install on a mismatch, so the relaxed wheels had to go under a new tag rather
        than replace them.
        """
        assert inst_mod.CENTROSOME_WHEEL_RELEASE.endswith(f"centrosome-wheels-v{inst_mod.CENTROSOME_VERSION}-pillow12")

    def test_freethreaded_centrosome_uses_the_same_relaxed_release(self):
        """cp314t must not silently fall back to the shared freethreaded tag."""
        assert inst_mod.FREETHREADED_WHEELS["centrosome"]["release"] == inst_mod.CENTROSOME_WHEEL_RELEASE

    def test_release_url_uses_the_public_wheel_host(self):
        """The .exe is mirrored as-is, so the host must be reachable anonymously.

        This used to assert WHEEL_RELEASE_REPO, which is internal — the name was
        aspirational, not true, and install.sh (which has no bundled fallback)
        source-built centrosome as a result.
        """
        assert inst_mod.PUBLIC_WHEEL_REPO in inst_mod.CENTROSOME_WHEEL_RELEASE
        assert f"centrosome-wheels-v{inst_mod.CENTROSOME_VERSION}" in inst_mod.CENTROSOME_WHEEL_RELEASE

    def test_ps1_pins_the_same_centrosome_sha_as_the_installer(self):
        """install.ps1 hardcodes its own SHA; nothing else stops it drifting."""
        ps1 = (Path(__file__).resolve().parent.parent / "install" / "install.ps1").read_text(encoding="utf-8-sig")
        assert f'$centrosomeVersion = "{inst_mod.CENTROSOME_VERSION}"' in ps1
        for abi in ("cp313", "cp314"):
            assert f'$centrosomeSha = "{inst_mod.CENTROSOME_SHA256[abi]["win_amd64"]}"' in ps1, abi

    def test_ps1_block_covers_3_13_and_3_14_but_not_3_14t(self):
        """cp314t centrosome comes from the free-threaded loop, not this block."""
        ps1 = (Path(__file__).resolve().parent.parent / "install" / "install.ps1").read_text(encoding="utf-8-sig")
        assert '($actualPyMinor -eq "3.13") -or ($actualPyMinor -eq "3.14")' in ps1
        assert '$actualPyMinor -eq "3.14t"' not in ps1.split("centrosome")[1][:800]

    def test_ps1_cp314t_entry_matches_the_freethreaded_pin(self):
        """The .ps1 free-threaded array hardcodes its own SHA and release tag.

        Regression: the cp314t centrosome entry was left on freethreaded-wheels-v1 with
        the pre-rewrite SHA while every other consumer moved to -pillow12, so Windows
        3.14t silently kept installing the capped wheel.
        """
        ps1 = (Path(__file__).resolve().parent.parent / "install" / "install.ps1").read_text(encoding="utf-8-sig")
        expected_sha = inst_mod.FREETHREADED_WHEELS["centrosome"]["sha256"]["win_amd64"]
        assert expected_sha in ps1, "cp314t centrosome SHA drifted from FREETHREADED_WHEELS"
        release_tag = str(inst_mod.FREETHREADED_WHEELS["centrosome"]["release"]).rsplit("/", 1)[-1]
        assert f'Release = "{release_tag}"' in ps1, "cp314t centrosome release tag drifted"

    def test_ps1_uses_the_pillow_relaxed_release_tag(self):
        """The .ps1 hardcodes its own URL; nothing else stops it drifting from the pins."""
        ps1 = (Path(__file__).resolve().parent.parent / "install" / "install.ps1").read_text(encoding="utf-8-sig")
        assert "centrosome-wheels-v${centrosomeVersion}-pillow12" in ps1


@pytest.mark.unit
class TestVerifyCp3Env:
    """Test BFS2Installer._verify_cp3_env probes critical CP3 imports."""

    def test_verify_cp3_env_all_imports_present_returns_none(self, tmp_path):
        """A CP3 env where the probe imports succeed passes without raising."""
        installer = _make_installer()
        installer.log = MagicMock()
        installer._venv_python = lambda _v: "cp3-python"  # type: ignore[method-assign]

        ok = subprocess.CompletedProcess(args=[], returncode=0, stdout="", stderr="")
        with patch.object(inst_mod, "_run", return_value=ok) as mock_run:
            installer._verify_cp3_env(tmp_path)  # must not raise

        probe = mock_run.call_args.args[0]
        assert "import tifffile, numpy, cellpose, torch" in probe
        assert any("verified" in str(c) for c in installer.log.call_args_list)

    def test_verify_cp3_env_missing_then_repaired_does_not_raise(self, tmp_path):
        """A failed probe triggers a reinstall; a passing re-probe clears it."""
        installer = _make_installer()
        installer.log = MagicMock()
        installer._venv_python = lambda _v: "cp3-python"  # type: ignore[method-assign]
        installer._reinstall_cp3_core_packages = MagicMock()  # type: ignore[method-assign]

        fail = subprocess.CompletedProcess(args=[], returncode=1, stdout="", stderr="No module named 'tifffile'")
        ok = subprocess.CompletedProcess(args=[], returncode=0, stdout="", stderr="")
        # First probe fails, repair runs, second probe succeeds.
        with patch.object(inst_mod, "_run", side_effect=[fail, ok]):
            installer._verify_cp3_env(tmp_path)  # must not raise

        installer._reinstall_cp3_core_packages.assert_called_once_with(tmp_path)

    def test_verify_cp3_env_still_broken_after_repair_raises(self, tmp_path):
        """If the env is still broken after repair, raise with the fix command."""
        installer = _make_installer()
        installer.log = MagicMock()
        installer._venv_python = lambda _v: "cp3-python"  # type: ignore[method-assign]
        installer._reinstall_cp3_core_packages = MagicMock()  # type: ignore[method-assign]

        fail = subprocess.CompletedProcess(
            args=[],
            returncode=1,
            stdout="",
            stderr="ModuleNotFoundError: No module named 'tifffile'",
        )
        with patch.object(inst_mod, "_run", return_value=fail):
            with pytest.raises(RuntimeError) as exc_info:
                installer._verify_cp3_env(tmp_path)

        installer._reinstall_cp3_core_packages.assert_called_once_with(tmp_path)
        msg = str(exc_info.value)
        assert "tifffile" in msg
        assert "cp3-python" in msg
        assert "pip install" in msg

    def test_reinstall_cp3_core_packages_installs_each_individually(self, tmp_path):
        """Core packages install one-per-command so a failure can't strand others."""
        installer = _make_installer()
        installer.log = MagicMock()
        installer._uv = "uv"
        installer._venv_python = lambda _v: "cp3-python"  # type: ignore[method-assign]

        ok = subprocess.CompletedProcess(args=[], returncode=0, stdout="", stderr="")
        with patch.object(inst_mod, "_run", return_value=ok) as mock_run:
            installer._reinstall_cp3_core_packages(tmp_path)

        specs = [c.args[0][-1] for c in mock_run.call_args_list]
        assert any(s.startswith("tifffile") for s in specs)
        assert any(s.startswith("cellpose") for s in specs)
        # Each package is its own install command (no atomic multi-package batch).
        assert mock_run.call_count == len(specs)
        for call in mock_run.call_args_list:
            cmd = call.args[0]
            assert "torch" not in cmd[-1]
            # Compiled libs are forced to wheels so uv can't build from source.
            assert "--only-binary" in cmd


@pytest.mark.unit
def test_cp3_python_is_312_for_cellpose_numpy_cap():
    """CP3 must run on 3.12: cellpose 3 pins numpy<2.1, which has no cp313 wheel.

    On Python 3.13 the only way to satisfy cellpose's numpy<2.1 cap is to
    compile numpy 2.0.2 from source (no cp313 wheel exists below numpy 2.1),
    which fails on a stock MSVC toolchain. Pinning the CP3 env to 3.12 lets
    the cap resolve to a prebuilt cp312 wheel. Guard against reverting to 3.13.
    """
    assert inst_mod.CP3_PYTHON == "3.12"


@pytest.mark.unit
class TestSelectTorchIndex:
    """One cu134 index for every GPU install; drivers below R580 cannot run CUDA 13."""

    def _make(self, *, gpu: bool = True):
        installer = _make_installer()
        installer.log = MagicMock()
        installer.gpu = gpu
        installer._torch_index_url = None
        return installer

    def test_r580_driver_reporting_cuda_13_0_gets_cu134(self):
        """An R580 driver (CUDA 13.0, the Beaker H200 nodes) runs cu134 via minor version compatibility."""
        installer = self._make()
        smi = subprocess.CompletedProcess(args=[], returncode=0, stdout="580.105.08\n", stderr="")
        with patch.object(inst_mod, "_run", return_value=smi):
            assert installer._select_torch_index() == inst_mod.PYTORCH_CU134_INDEX
        assert any("580.105.08" in str(c) for c in installer.log.call_args_list)

    def test_driver_below_r580_is_refused(self):
        """No CUDA 13 build runs below R580, so the install stops instead of shipping a CPU-only torch."""
        installer = self._make()
        smi = subprocess.CompletedProcess(args=[], returncode=0, stdout="575.64.03\n", stderr="")
        with patch.object(inst_mod, "_run", return_value=smi), pytest.raises(RuntimeError, match="R580"):
            installer._select_torch_index()

    def test_missing_nvidia_smi_defaults_to_cu134(self):
        installer = self._make()
        with patch.object(inst_mod, "_run", side_effect=FileNotFoundError("nvidia-smi")):
            assert installer._select_torch_index() == inst_mod.PYTORCH_CU134_INDEX
        assert any("Could not detect NVIDIA driver" in str(c) for c in installer.log.call_args_list)

    def test_cpu_install_never_probes_the_driver(self):
        installer = self._make(gpu=False)
        with patch.object(inst_mod, "_run") as mock_run:
            assert installer._select_torch_index() == inst_mod.PYTORCH_CU134_INDEX
        mock_run.assert_not_called()

    def test_pins_match_the_pyproject_gpu_extra(self):
        """PYTORCH_PINS is what every installer route installs; it must equal pyproject [gpu]."""
        import tomllib

        pyproject = tomllib.loads((Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(encoding="utf-8"))
        gpu = pyproject["project"]["optional-dependencies"]["gpu"]
        assert set(inst_mod.PYTORCH_PINS) <= set(gpu)


@pytest.mark.unit
class TestVerifyCp3TorchIsCuda:
    """Test BFS2Installer._verify_cp3_torch_is_cuda detects CPU vs CUDA builds."""

    def test_cuda_build_logs_ok_no_warning(self, tmp_path):
        """A torch reporting a cuda tag is accepted without a CPU warning."""
        installer = _make_installer()
        installer.log = MagicMock()
        installer._uv = "uv"
        installer._venv_python = lambda _v: "cp3-python"  # type: ignore[method-assign]

        cuda = subprocess.CompletedProcess(args=[], returncode=0, stdout="13.4", stderr="")
        with patch.object(inst_mod, "_run", return_value=cuda):
            installer._verify_cp3_torch_is_cuda(tmp_path, inst_mod.PYTORCH_CU134_INDEX)

        logs = [str(c) for c in installer.log.call_args_list]
        assert any("CUDA build" in m for m in logs)
        assert not any("CPU-only" in m for m in logs)

    def test_cpu_build_warns_with_reinstall_command(self, tmp_path):
        """An empty cuda tag (CPU wheel) warns with a --reinstall fix command."""
        installer = _make_installer()
        installer.log = MagicMock()
        installer._uv = "uv"
        installer._venv_python = lambda _v: "cp3-python"  # type: ignore[method-assign]

        cpu = subprocess.CompletedProcess(args=[], returncode=0, stdout="", stderr="")
        with patch.object(inst_mod, "_run", return_value=cpu):
            installer._verify_cp3_torch_is_cuda(tmp_path, inst_mod.PYTORCH_CU134_INDEX)

        msg = " ".join(str(c) for c in installer.log.call_args_list)
        assert "CPU-only" in msg
        assert "--reinstall" in msg
        assert "--index-url" in msg
        assert inst_mod.PYTORCH_CU134_INDEX in msg


@pytest.mark.unit
def test_step_create_cp3_env_runs_cuda_check_even_when_torch_install_fails(tmp_path):
    """A failed GPU torch install must NOT skip the CUDA-build check.

    The torch install only WARNs on failure and _verify_cp3_env passes on any
    importable torch (CPU included), so _verify_cp3_torch_is_cuda has to run
    unconditionally for GPU installs to surface a silent GPU->CPU degrade.
    """
    installer = _make_installer()
    installer.log = MagicMock()
    installer._uv = "uv"
    installer.install_dir = tmp_path
    installer.gpu = True
    installer.python_version = "3.12"
    installer._venv_python = lambda _v: "cp3-python"  # type: ignore[method-assign]
    installer._resolve_uv_python_path = lambda _v: None  # type: ignore[method-assign]
    installer._validate_venv_python = MagicMock()  # type: ignore[method-assign]
    installer._warn_if_venv_variant_mismatch = MagicMock()  # type: ignore[method-assign]
    installer._remove_pytorch_packages = MagicMock()  # type: ignore[method-assign]
    installer._select_torch_index = lambda: inst_mod.PYTORCH_CU134_INDEX  # type: ignore[method-assign]
    installer._verify_cp3_env = MagicMock()  # type: ignore[method-assign]
    installer._verify_cp3_torch_is_cuda = MagicMock()  # type: ignore[method-assign]
    installer._update_cp3_config = MagicMock()  # type: ignore[method-assign]

    def fake_run(cmd, *a, **k):
        joined = " ".join(str(x) for x in cmd)
        # Make only the torch install command fail; everything else succeeds.
        rc = 1 if "torchvision" in joined else 0
        return subprocess.CompletedProcess(args=cmd, returncode=rc, stdout="", stderr="boom")

    with patch.object(inst_mod, "_run", side_effect=fake_run):
        installer._step_create_cp3_env()

    installer._verify_cp3_torch_is_cuda.assert_called_once()


@pytest.mark.unit
def test_verify_cp3_env_torch_failure_suggests_torch_reinstall(tmp_path):
    """When torch is the failing import, the raised fix command includes torch."""
    installer = _make_installer()
    installer.log = MagicMock()
    installer._venv_python = lambda _v: "cp3-python"  # type: ignore[method-assign]
    installer._reinstall_cp3_core_packages = MagicMock()  # type: ignore[method-assign]

    fail = subprocess.CompletedProcess(
        args=[], returncode=1, stdout="", stderr="ModuleNotFoundError: No module named 'torch'"
    )
    with patch.object(inst_mod, "_run", return_value=fail):
        with pytest.raises(RuntimeError) as exc_info:
            installer._verify_cp3_env(tmp_path)

    msg = str(exc_info.value)
    assert "torch" in msg
    assert "torchvision" in msg
    assert "cu134" in msg


@pytest.mark.unit
class TestPreinstallTritonPy314:
    """Test _preinstall_triton_py314 (cp314t-retagged triton-windows on Windows)."""

    def test_skips_when_not_gpu(self, tmp_path):
        """Triton is a GPU-only kernel backend — CPU installs skip it entirely."""
        installer = _make_installer()
        installer.gpu = False
        installer.log = MagicMock()
        with (
            patch.object(installer, "_detect_venv_python_minor", return_value="3.14t"),
            patch.object(inst_mod, "IS_WINDOWS", True),
            patch.object(inst_mod, "IS_X86_64", True),
            patch.object(installer, "_install_fork_wheel") as mock_fork,
        ):
            installer._preinstall_triton_py314(tmp_path, tmp_path)
        mock_fork.assert_not_called()

    def test_skips_when_minor_is_3_13(self, tmp_path):
        """Non-free-threaded venvs install triton-windows from PyPI, not here."""
        installer = _make_installer()
        installer.gpu = True
        installer.log = MagicMock()
        with (
            patch.object(installer, "_detect_venv_python_minor", return_value="3.13"),
            patch.object(installer, "_install_fork_wheel") as mock_fork,
        ):
            installer._preinstall_triton_py314(tmp_path, tmp_path)
        mock_fork.assert_not_called()

    def test_skips_on_linux_3_14t(self, tmp_path):
        """Linux 3.14t resolves triton from PyPI — no retagged wheel needed."""
        installer = _make_installer()
        installer.gpu = True
        installer.log = MagicMock()
        with (
            patch.object(installer, "_detect_venv_python_minor", return_value="3.14t"),
            patch.object(inst_mod, "IS_WINDOWS", False),
            patch.object(inst_mod, "IS_X86_64", True),
            patch.object(installer, "_install_fork_wheel") as mock_fork,
        ):
            installer._preinstall_triton_py314(tmp_path, tmp_path)
        mock_fork.assert_not_called()

    def test_skips_with_warning_when_sha_unpinned(self, tmp_path):
        """3.14t Windows with no pinned SHA warns and continues (non-fatal)."""
        installer = _make_installer()
        installer.gpu = True
        installer.log = MagicMock()
        with (
            patch.object(installer, "_detect_venv_python_minor", return_value="3.14t"),
            patch.object(inst_mod, "IS_WINDOWS", True),
            patch.object(inst_mod, "IS_X86_64", True),
            patch.object(inst_mod, "TRITON_CP314T_SHA256", {"win_amd64": ""}),
            patch.object(installer, "_install_fork_wheel") as mock_fork,
        ):
            installer._preinstall_triton_py314(tmp_path, tmp_path)
        mock_fork.assert_not_called()
        log_messages = [str(c) for c in installer.log.call_args_list]
        assert any("No cp314t triton-windows wheel pinned" in m for m in log_messages)

    def test_installs_when_sha_pinned(self, tmp_path):
        """3.14t Windows with a pinned SHA downloads + installs the retagged wheel."""
        installer = _make_installer()
        installer.gpu = True
        installer.log = MagicMock()
        with (
            patch.object(installer, "_detect_venv_python_minor", return_value="3.14t"),
            patch.object(inst_mod, "IS_WINDOWS", True),
            patch.object(inst_mod, "IS_X86_64", True),
            patch.object(inst_mod, "TRITON_WINDOWS_VERSION", "3.7.0.post26"),
            patch.object(inst_mod, "TRITON_CP314T_SHA256", {"win_amd64": "abc123"}),
            patch.object(installer, "_install_fork_wheel") as mock_fork,
        ):
            installer._preinstall_triton_py314(tmp_path, tmp_path)
        mock_fork.assert_called_once()
        kwargs = mock_fork.call_args.kwargs
        assert kwargs["label"] == "triton-windows"
        assert kwargs["expected_sha"] == "abc123"
        assert kwargs["wheel_url"].endswith("triton_windows-3.7.0.post26-cp314-cp314t-win_amd64.whl")

    def test_install_failure_is_non_fatal(self, tmp_path):
        """A download/install error warns but does not raise (torch.compile optional)."""
        installer = _make_installer()
        installer.gpu = True
        installer.log = MagicMock()
        with (
            patch.object(installer, "_detect_venv_python_minor", return_value="3.14t"),
            patch.object(inst_mod, "IS_WINDOWS", True),
            patch.object(inst_mod, "IS_X86_64", True),
            patch.object(inst_mod, "TRITON_CP314T_SHA256", {"win_amd64": "abc123"}),
            patch.object(installer, "_install_fork_wheel", side_effect=RuntimeError("download boom")),
        ):
            installer._preinstall_triton_py314(tmp_path, tmp_path)  # must not raise
        log_messages = [str(c) for c in installer.log.call_args_list]
        assert any("non-fatal" in m for m in log_messages)


@pytest.mark.unit
class TestInstallTritonWindows:
    """Test _install_triton_windows (triton-windows from PyPI on Windows GPU)."""

    def test_skips_when_not_gpu(self, tmp_path):
        installer = _make_installer()
        installer.gpu = False
        installer.log = MagicMock()
        with patch.object(inst_mod, "IS_WINDOWS", True), patch.object(inst_mod, "_run") as mock_run:
            installer._install_triton_windows(tmp_path, tmp_path)
        mock_run.assert_not_called()

    def test_skips_off_windows(self, tmp_path):
        installer = _make_installer()
        installer.gpu = True
        installer.log = MagicMock()
        with patch.object(inst_mod, "IS_WINDOWS", False), patch.object(inst_mod, "_run") as mock_run:
            installer._install_triton_windows(tmp_path, tmp_path)
        mock_run.assert_not_called()

    def test_installs_compile_extra_on_windows_gpu(self, tmp_path):
        installer = _make_installer()
        installer.gpu = True
        installer.log = MagicMock()
        installer._uv = "uv"
        installer._venv_python = lambda _v: "python"  # type: ignore[method-assign]
        ok = MagicMock()
        ok.returncode = 0
        ok.stderr = ""
        spec = "triton-windows==3.7.0.post26; platform_system == 'Windows'"
        with (
            patch.object(inst_mod, "IS_WINDOWS", True),
            patch.object(installer, "_resolve_extra_requirements", return_value=[spec]),
            patch.object(inst_mod, "_run", return_value=ok) as mock_run,
        ):
            installer._install_triton_windows(tmp_path, tmp_path)
        mock_run.assert_called_once()
        cmd = mock_run.call_args.args[0]
        assert cmd[:3] == ["uv", "pip", "install"]
        assert spec in cmd

    def test_install_failure_is_non_fatal(self, tmp_path):
        installer = _make_installer()
        installer.gpu = True
        installer.log = MagicMock()
        installer._uv = "uv"
        installer._venv_python = lambda _v: "python"  # type: ignore[method-assign]
        fail = MagicMock()
        fail.returncode = 1
        fail.stderr = "no cp314t wheel"
        with (
            patch.object(inst_mod, "IS_WINDOWS", True),
            patch.object(installer, "_resolve_extra_requirements", return_value=["triton-windows==3.7.0.post26"]),
            patch.object(inst_mod, "_run", return_value=fail),
        ):
            installer._install_triton_windows(tmp_path, tmp_path)  # must not raise
        log_messages = [str(c) for c in installer.log.call_args_list]
        assert any("non-fatal" in m for m in log_messages)


@pytest.mark.unit
class TestSSLContext:
    """Test the verifying TLS context used for frozen-EXE fork-wheel downloads."""

    def test_make_ssl_context_prefers_env_cert_file(self, tmp_path, monkeypatch):
        """SSL_CERT_FILE, when it points at a real file, wins over everything else."""
        installer = _make_installer()
        installer.log = MagicMock()
        cafile = tmp_path / "corp-ca.pem"
        cafile.write_text("dummy")
        monkeypatch.setenv("SSL_CERT_FILE", str(cafile))
        monkeypatch.delenv("REQUESTS_CA_BUNDLE", raising=False)

        sentinel = ssl.create_default_context()
        with patch.object(inst_mod.ssl, "create_default_context", return_value=sentinel) as mock_ctx:
            result = installer._ssl_context()

        assert result is sentinel
        mock_ctx.assert_called_once_with(cafile=str(cafile))

    def test_make_ssl_context_prefers_truststore(self, tmp_path, monkeypatch):
        """With no env override, the OS trust store (truststore) is used first."""
        installer = _make_installer()
        installer.log = MagicMock()
        monkeypatch.delenv("SSL_CERT_FILE", raising=False)
        monkeypatch.delenv("REQUESTS_CA_BUNDLE", raising=False)

        sentinel = ssl.create_default_context()
        fake_ts = types.ModuleType("truststore")
        fake_ts.SSLContext = lambda _proto: sentinel  # type: ignore[attr-defined]

        with patch.dict(sys.modules, {"truststore": fake_ts}):
            result = installer._ssl_context()

        assert result is sentinel

    def test_make_ssl_context_uses_certifi_when_truststore_absent(self, monkeypatch):
        """When truststore can't be imported, fall back to certifi's CA bundle."""
        certifi = pytest.importorskip("certifi")
        installer = _make_installer()
        installer.log = MagicMock()
        monkeypatch.delenv("SSL_CERT_FILE", raising=False)
        monkeypatch.delenv("REQUESTS_CA_BUNDLE", raising=False)

        sentinel = ssl.create_default_context()
        with (
            patch.dict(sys.modules, {"truststore": None}),
            patch.object(inst_mod.ssl, "create_default_context", return_value=sentinel) as mock_ctx,
        ):
            result = installer._ssl_context()

        assert result is sentinel
        mock_ctx.assert_called_once_with(cafile=certifi.where())

    def test_make_ssl_context_falls_back_to_default_when_no_bundle(self, monkeypatch):
        """No env, no truststore, no certifi → default context + warning."""
        installer = _make_installer()
        installer.log = MagicMock()
        monkeypatch.delenv("SSL_CERT_FILE", raising=False)
        monkeypatch.delenv("REQUESTS_CA_BUNDLE", raising=False)

        with patch.dict(sys.modules, {"truststore": None, "certifi": None}):
            result = installer._ssl_context()

        assert isinstance(result, ssl.SSLContext)
        assert any("system default TLS context" in str(c) for c in installer.log.call_args_list)

    def test_make_ssl_context_is_cached(self, monkeypatch):
        """The context is computed once and reused."""
        installer = _make_installer()
        installer.log = MagicMock()
        monkeypatch.delenv("SSL_CERT_FILE", raising=False)
        monkeypatch.delenv("REQUESTS_CA_BUNDLE", raising=False)

        sentinel = ssl.create_default_context()
        fake_ts = types.ModuleType("truststore")
        calls = []
        fake_ts.SSLContext = lambda _proto: (calls.append(1), sentinel)[1]  # type: ignore[attr-defined]

        with patch.dict(sys.modules, {"truststore": fake_ts}):
            first = installer._ssl_context()
            second = installer._ssl_context()

        assert first is second is sentinel
        assert len(calls) == 1


@pytest.mark.unit
class TestDownloadFile:
    """Test the shared verified-context downloader."""

    def test_download_file_writes_payload_with_verified_context(self, tmp_path):
        """_download_file streams the body to disk and passes a non-None SSL context."""
        installer = _make_installer()
        installer.log = MagicMock()
        sentinel_ctx = ssl.create_default_context()
        payload = b"fork-wheel-payload"
        dest = tmp_path / "out.whl"

        with (
            patch.object(installer, "_ssl_context", return_value=sentinel_ctx),
            patch.object(inst_mod.urllib.request, "urlopen", return_value=io.BytesIO(payload)) as mock_open,
        ):
            installer._download_file("https://example.com/x.whl", dest)

        assert dest.read_bytes() == payload
        assert mock_open.call_args.kwargs["context"] is sentinel_ctx
        assert mock_open.call_args.kwargs["timeout"] == 120

    def test_download_file_honors_timeout_override(self, tmp_path):
        """A caller-supplied timeout is forwarded to urlopen."""
        installer = _make_installer()
        installer.log = MagicMock()
        with (
            patch.object(installer, "_ssl_context", return_value=ssl.create_default_context()),
            patch.object(inst_mod.urllib.request, "urlopen", return_value=io.BytesIO(b"x")) as mock_open,
        ):
            installer._download_file("https://example.com/x.whl", tmp_path / "x.whl", timeout=60)

        assert mock_open.call_args.kwargs["timeout"] == 60


# ---------------------------------------------------------------------------
# _dist_name normalizer + _drop_preinstalled_requirements — the main uv resolve
# must not re-resolve packages the installer already pre-installed from fork
# wheels (their only cp314t artifact is the local wheel), or uv downgrades and
# source-builds them (a Qt binding -> qmake source-build failure).
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestDistName:
    """Test the PEP 503 distribution-name normalizer."""

    @pytest.mark.parametrize(
        ("spec", "expected"),
        [
            ("pyside6>=6.10", "pyside6"),
            ("cupy-cuda13x>=14.0.1,<15", "cupy-cuda13x"),
            ("opencv-python-headless>=4.13", "opencv-python-headless"),
            ("dash-mantine-components>=2,<3", "dash-mantine-components"),
            ("PySide6", "pyside6"),
            ("zstandard", "zstandard"),
            ("  numpy>=2.4  ", "numpy"),
            ("pyside6==6.11.1", "pyside6"),
        ],
    )
    def test_dist_name_normalizes(self, spec, expected):
        """Version specifiers, casing, and separators are stripped/normalized."""
        assert inst_mod._dist_name(spec) == expected


@pytest.mark.unit
class TestDropPreinstalledRequirements:
    """Test that pre-installed fork wheels are dropped from the main resolve."""

    def test_drops_marked_requirements_and_keeps_others(self):
        """A requirement whose name was pre-installed is removed; the rest stay."""
        installer = _make_installer()
        installer.log = MagicMock()
        installer._mark_preinstalled("pyside6")
        installer._mark_preinstalled("cupy-cuda13x")

        requirements = ["numpy>=2.4", "pyside6>=6.10", "cupy-cuda13x>=14.0.1,<15", "pandas>=2.2"]
        kept = installer._drop_preinstalled_requirements(requirements)

        assert kept == ["numpy>=2.4", "pandas>=2.2"]
        log_messages = [str(c) for c in installer.log.call_args_list]
        assert any("Excluding pre-installed fork wheels" in m for m in log_messages)

    def test_no_preinstalled_is_a_noop(self):
        """With nothing pre-installed the list is returned unchanged and unlogged."""
        installer = _make_installer()
        installer.log = MagicMock()

        requirements = ["numpy>=2.4", "pyside6>=6.10"]
        kept = installer._drop_preinstalled_requirements(requirements)

        assert kept == requirements
        assert installer.log.call_count == 0

    def test_mark_preinstalled_normalizes_name(self):
        """_mark_preinstalled stores the normalized name so specs match on filter."""
        installer = _make_installer()
        installer.log = MagicMock()
        installer._mark_preinstalled("opencv-python-headless")

        assert installer._drop_preinstalled_requirements(["opencv-python-headless>=4.13"]) == []


@pytest.mark.unit
class TestInstallResolvedDependencies:
    """Test the shared dependency-install helper used by both install paths."""

    # Class-level rather than a decorator on the new test alone: none of these
    # five carried the marker, so marking one would leave the class
    # inconsistent. They are all mock-only and sub-millisecond.
    pytestmark = pytest.mark.unit

    def test_drops_preinstalled_from_base_install(self, tmp_path):
        """A pre-installed dist is excluded from the base `uv pip install` args."""
        installer = _make_installer()
        installer.log = MagicMock()
        installer._uv = "uv"
        installer.gpu = False
        installer._venv_python = lambda _v: "python"  # type: ignore[method-assign]
        installer._mark_preinstalled("pyside6")
        installer._resolve_dependency_requirements = lambda _extras: ["numpy>=2.4", "pyside6>=6.10"]  # type: ignore[method-assign]

        ok = MagicMock()
        ok.returncode = 0
        ok.stderr = ""
        with patch.object(inst_mod, "_run", return_value=ok) as mock_run:
            installer._install_resolved_dependencies(tmp_path, tmp_path, [])

        assert mock_run.call_count == 1
        cmd = mock_run.call_args.args[0]
        assert "numpy>=2.4" in cmd
        assert "pyside6>=6.10" not in cmd

    def _capture_overrides(self, installer, tmp_path):
        """Run the helper and return (cmd, overrides file body or None).

        The file lives in a TemporaryDirectory that is gone by the time _run
        returns, so the body has to be read from inside the _run side effect.
        """
        seen: dict[str, str] = {}

        def fake_run(cmd, **_kwargs):
            if "--overrides" in cmd:
                seen["body"] = Path(cmd[cmd.index("--overrides") + 1]).read_text(encoding="utf-8")
            result = MagicMock()
            result.returncode = 0
            result.stderr = ""
            return result

        with patch.object(inst_mod, "_run", side_effect=fake_run) as mock_run:
            installer._install_resolved_dependencies(tmp_path, tmp_path, [])
        return mock_run.call_args.args[0], seen.get("body")

    def _base_installer(self):
        installer = _make_installer()
        installer.log = MagicMock()
        installer._uv = "uv"
        installer.gpu = False
        installer._venv_python = lambda _v: "python"  # type: ignore[method-assign]
        installer._resolve_dependency_requirements = lambda _extras: ["numpy>=2.4"]  # type: ignore[method-assign]
        return installer

    def test_passes_project_overrides_to_the_resolve(self, tmp_path):
        """The resolve must carry pyproject's overrides — uv can't read them here.

        The installer resolves in the install directory, which has no
        pyproject.toml, so [tool.uv] override-dependencies does not apply and
        nellie's transitive `napari[all]` otherwise drags in the GPL-3.0 Qt
        binding. Regression test for BFS2 2.29.5 installs.
        """
        installer = self._base_installer()
        with patch.object(inst_mod, "BFS2_OVERRIDE_DEPS", ["napari[pyside6]>=0.8"]):
            cmd, body = self._capture_overrides(installer, tmp_path)

        assert "--overrides" in cmd
        assert body is not None and "napari[pyside6]>=0.8" in body

    def test_overrides_omitted_when_project_declares_none(self, tmp_path):
        """No overrides declared means no --overrides flag, not an empty file."""
        installer = self._base_installer()
        with patch.object(inst_mod, "BFS2_OVERRIDE_DEPS", []):
            cmd, body = self._capture_overrides(installer, tmp_path)

        assert "--overrides" not in cmd
        assert body is None

    def test_unavailable_qt_overrides_drop_napari_from_the_resolve(self, tmp_path):
        """On cp314t the override must remove napari, not rewrite its extras.

        No Qt binding of any licence has a cp314t wheel, so forcing
        `napari[pyside6]` there would send uv into an unsatisfiable resolve.
        """
        installer = self._base_installer()
        installer._mark_unavailable("napari")
        installer._mark_unavailable("pyside6")
        with patch.object(inst_mod, "BFS2_OVERRIDE_DEPS", ["napari[pyside6]>=0.8"]):
            cmd, body = self._capture_overrides(installer, tmp_path)

        assert "--overrides" in cmd
        assert body is not None
        assert 'napari ; python_version < "0"' in body
        assert 'pyside6 ; python_version < "0"' in body
        assert "napari[pyside6]" not in body

    def test_unavailable_qt_overrides_keep_the_non_qt_entries(self, tmp_path):
        """Dropping napari on cp314t must not drop the security overrides with it.

        The Qt branch replaces the napari/pyside6 entries wholesale. If it
        returned only those markers, cp314t would be the one platform where
        centrosome's `pillow<12` cap still applied and the vulnerable pillow 11.x
        came back.
        """
        installer = self._base_installer()
        installer._mark_unavailable("napari")
        installer._mark_unavailable("pyside6")
        with patch.object(inst_mod, "BFS2_OVERRIDE_DEPS", ["napari[pyside6]>=0.8", "pillow>=12.3.0"]):
            cmd, body = self._capture_overrides(installer, tmp_path)

        assert "--overrides" in cmd
        assert body is not None
        assert 'napari ; python_version < "0"' in body
        assert "pillow>=12.3.0" in body

    def test_preinstalled_essentials_overrides_resolve_plain_napari(self, tmp_path):
        """With the cp314t Essentials wheel installed, napari stays but loses its pyside6 extra.

        napari[pyside6] requires the PySide6 meta wheel, which also demands the
        abi3-only PySide6_Addons. Plain napari at the same range keeps the viewer,
        and rewriting nellie's `napari[all]` to it keeps GPL PyQt6 out.
        """
        installer = self._base_installer()
        installer._mark_preinstalled("pyside6")
        with patch.object(inst_mod, "BFS2_OVERRIDE_DEPS", ["napari[pyside6]>=0.9,<0.10", "pillow>=12.3.0"]):
            cmd, body = self._capture_overrides(installer, tmp_path)

        assert "--overrides" in cmd
        assert body is not None
        lines = body.splitlines()
        assert "napari>=0.9,<0.10" in lines
        assert 'pyside6 ; python_version < "0"' in lines
        assert 'napari ; python_version < "0"' not in lines
        assert not any(line.startswith("napari[") for line in lines)
        assert "pillow>=12.3.0" in lines


@pytest.mark.unit
def test_pyproject_declares_the_gpl_qt_binding_override():
    """pyproject must keep an override that rewrites transitive napari requirements.

    nellie depends on `napari[all]`, whose Qt binding is GPL-3.0 and therefore
    incompatible with this project's BSD-3-Clause licence. Everything that keeps
    it out — the locked requirement files, the conda envs, install.sh/install.ps1,
    and the bundled installer — derives from this one declaration.
    """
    import tomllib

    pyproject = tomllib.loads((Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(encoding="utf-8"))
    overrides = pyproject.get("tool", {}).get("uv", {}).get("override-dependencies", [])
    assert any(_dist_name_of(o) == "napari" and "[pyside6]" in o for o in overrides), (
        "pyproject's [tool.uv] override-dependencies must rewrite napari to the "
        "pyside6 extra, or transitive `napari[all]` pulls a GPL-3.0 Qt binding"
    )


@pytest.mark.unit
def test_pyproject_overrides_numcodecs_past_geffs_malformed_marker():
    """pyproject must lift numcodecs to a version with a cp314 wheel.

    geff 1.3.0.1.2 declares `numcodecs<0.16,>=0.13; python_version >
    "3.10,<=3.11"`, whose marker is a STRING comparison — "3.14" sorts after
    "3.10,<=3.11", so the cap wrongly applies on 3.13/3.14 and pins numcodecs
    0.15.1, the last release with no cp314 wheel. Without the override a Windows
    3.14 install source-builds it and dies on "Microsoft Visual C++ 14.0 or
    greater is required".
    """
    import tomllib

    pyproject = tomllib.loads((Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(encoding="utf-8"))
    overrides = pyproject.get("tool", {}).get("uv", {}).get("override-dependencies", [])
    assert any(_dist_name_of(o) == "numcodecs" for o in overrides), (
        "pyproject's [tool.uv] override-dependencies must pin numcodecs>=0.16.4, "
        "or geff's malformed marker caps it at 0.15.1 (no cp314 wheel)"
    )


@pytest.mark.unit
def test_pyproject_overrides_centrosomes_pillow_cap():
    """pyproject must lift pillow past centrosome's blanket upper bound.

    centrosome 1.3.3 (newest release, via cp_measure) declares `pillow<12`,
    which held the whole tree on pillow 11.x and left ~25 advisories unfixable
    (fixed across pillow 12.1.1/12.2.0/12.3.0). The cap is not a real API
    constraint — centrosome's only PIL use is a function-local import in
    `bg_compensate`, which BFS2 never calls and which is already dead under
    numpy 2.
    """
    import tomllib

    from packaging.requirements import Requirement
    from packaging.version import Version

    pyproject = tomllib.loads((Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(encoding="utf-8"))
    overrides = pyproject.get("tool", {}).get("uv", {}).get("override-dependencies", [])
    pillow = next((Requirement(o) for o in overrides if _dist_name_of(o) == "pillow"), None)
    assert pillow is not None, (
        "pyproject's [tool.uv] override-dependencies must pin pillow>=12.3.0, or "
        "centrosome's `pillow<12` cap keeps the known-vulnerable 11.x in every resolve"
    )
    # Assert the property, not the spelling. Checking only that an override
    # *names* pillow would pass for `pillow>=11`, which restores exactly the
    # resolve this override exists to prevent; matching the literal string
    # `pillow>=12.3.0` would instead break on `pillow >= 12.3.0`.
    assert not pillow.specifier.contains(Version("11.3.0")), (
        f"{pillow} still admits pillow 11.3.0, which carries 25 open advisories"
    )
    assert pillow.specifier.contains(Version("12.3.0")), (
        f"{pillow} excludes 12.3.0, the first release with every advisory fixed"
    )


@pytest.mark.unit
def test_gpu_extras_require_the_first_cupy_with_windows_cp314t_wheels():
    """Every installer route resolves cupy-cuda13x from PyPI, 3.14t included.

    The cupy and fastrlock fork-wheel pre-installs for Windows 3.14t were removed
    when cupy-cuda13x 14.2.0 shipped cp314t wheels for win_amd64 and manylinux.
    A floor below 14.2 would let a 3.14t Windows resolve fall back to a cupy with
    no cp314t wheel and source-build it.
    """
    import tomllib

    from packaging.requirements import Requirement
    from packaging.version import Version

    pyproject = tomllib.loads((Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(encoding="utf-8"))
    for extra in ("gpu",):
        deps = pyproject["project"]["optional-dependencies"][extra]
        cupy = next(Requirement(d) for d in deps if _dist_name_of(d) == "cupy-cuda13x")
        assert not cupy.specifier.contains(Version("14.1.1")), (
            f"[{extra}] {cupy} admits a cupy without cp314t Windows wheels"
        )
        assert cupy.specifier.contains(Version("14.2.0")), f"[{extra}] {cupy} excludes cupy 14.2.0"
    # Neither installer may still fetch a cupy fork wheel.
    assert not hasattr(inst_mod.BFS2Installer, "_preinstall_cupy_py314")
    ps1 = (Path(__file__).resolve().parents[1] / "install" / "install.ps1").read_text(encoding="utf-8-sig")
    assert "cupy_cuda13x-" not in ps1


def _dist_name_of(spec: str) -> str:
    """Normalized distribution name from a requirement spec (see _dist_name)."""
    return inst_mod._dist_name(spec)


@pytest.mark.unit
class TestStepInstallNonBundledPath:
    """The non-bundled (source/clone) path must also protect pre-installed wheels."""

    _NOOP_METHODS = [
        "_preinstall_pylibczirw_py314",
        "_preinstall_aicspylibczi_py314",
        "_preinstall_opencv_py314",
        "_preinstall_pywin32_py314",
        "_preinstall_pyside6_py314",
        "_preinstall_triton_py314",
        "_preinstall_mahotas",
        "_preinstall_centrosome",
        "_preinstall_freethreaded",
        "_verify_source_tree",
        "_install_tensorrt_stack",
        "_install_triton_windows",
        "_install_cupy_ctk_headers",
    ]

    def _prep(self, tmp_path, preinstalled):
        installer = _make_installer()
        installer.log = MagicMock()
        installer._uv = "uv"
        installer.gpu = False
        installer.dev = False
        installer.install_dir = tmp_path
        installer._bundled_wheel = None
        installer._using_bundled_source = True
        installer._venv_python = lambda _v: "python"  # type: ignore[method-assign]
        installer._preinstalled_dist_names = set(preinstalled)
        installer._resolve_dependency_requirements = lambda _extras: ["numpy>=2.4", "pyside6>=6.10"]  # type: ignore[method-assign]
        for name in self._NOOP_METHODS:
            setattr(installer, name, MagicMock())
        return installer

    def test_step_install_bfs2_preinstalls_centrosome_before_the_resolve(self, tmp_path):
        """centrosome must be pre-installed, and before uv resolves the deps.

        Ordering matters: uv only skips a source build if the wheel is already
        satisfied when the resolve starts.
        """
        installer = self._prep(tmp_path, set())
        calls: list[str] = []
        installer._preinstall_centrosome = MagicMock(side_effect=lambda *_a: calls.append("preinstall"))
        ok = MagicMock(returncode=0, stderr="")
        with patch.object(inst_mod, "_run", side_effect=lambda *a, **k: calls.append("run") or ok):
            installer._step_install_bfs2()

        assert "preinstall" in calls, "_preinstall_centrosome was never called"
        assert calls.index("preinstall") < calls.index("run")

    def test_uses_no_deps_and_filtered_deps_when_preinstalled(self, tmp_path):
        """With fork wheels pre-installed: install BFS2 --no-deps, then filtered deps."""
        installer = self._prep(tmp_path, {"pyside6"})
        ok = MagicMock()
        ok.returncode = 0
        ok.stderr = ""
        with patch.object(inst_mod, "_run", return_value=ok) as mock_run:
            installer._step_install_bfs2()

        cmds = [c.args[0] for c in mock_run.call_args_list]
        project_cmds = [c for c in cmds if any(str(a).startswith(".") for a in c)]
        assert project_cmds and "--no-deps" in project_cmds[0]
        dep_cmds = [c for c in cmds if "numpy>=2.4" in c]
        assert dep_cmds and "pyside6>=6.10" not in dep_cmds[0]

    def test_plain_install_when_nothing_preinstalled(self, tmp_path):
        """With no pre-installed fork wheels: keep the single `.[extras]` install."""
        installer = self._prep(tmp_path, set())
        ok = MagicMock()
        ok.returncode = 0
        ok.stderr = ""
        with patch.object(inst_mod, "_run", return_value=ok) as mock_run:
            installer._step_install_bfs2()

        cmds = [c.args[0] for c in mock_run.call_args_list]
        project_cmds = [c for c in cmds if any(str(a).startswith(".") for a in c)]
        assert project_cmds
        assert all("--no-deps" not in c for c in project_cmds)
        # No separate filtered-deps install happens on the plain path.
        assert not any("numpy>=2.4" in c for c in cmds)

    def test_uses_filtered_path_when_only_unavailable_marked(self, tmp_path):
        """Unavailable deps alone must still trigger the filtered install path.

        Otherwise the plain `.[extras]` install ignores the filter and uv
        re-resolves the unbuildable Qt stack into a failing source build.
        """
        installer = self._prep(tmp_path, set())
        installer._unavailable_dist_names = {"pyside6", "napari"}
        ok = MagicMock()
        ok.returncode = 0
        ok.stderr = ""
        with patch.object(inst_mod, "_run", return_value=ok) as mock_run:
            installer._step_install_bfs2()

        cmds = [c.args[0] for c in mock_run.call_args_list]
        project_cmds = [c for c in cmds if any(str(a).startswith(".") for a in c)]
        assert project_cmds and "--no-deps" in project_cmds[0]
        dep_cmds = [c for c in cmds if "numpy>=2.4" in c]
        assert dep_cmds and not any("pyside6" in str(a) for a in dep_cmds[0])


# ---------------------------------------------------------------------------
# uv interpreter resolution under a hostile python-preference
#
# Field failure these guard: on a workstation with uv's python-preference pinned
# to "only-system", `uv python install 3.14` succeeds but `uv python list` hides
# every managed install, so the old list-only resolution returned None, the
# caller fell back to the bare "3.14" string, and `uv venv --python 3.14`
# refused the interpreter uv had just downloaded.
# ---------------------------------------------------------------------------


def _make_managed_python(root: Path, key: str, *, windows: bool, exe_name: str) -> Path:
    """Create a fake uv-managed Python tree and return the interpreter path."""
    base = root / key
    exe = base / exe_name if windows else base / "bin" / exe_name
    exe.parent.mkdir(parents=True, exist_ok=True)
    exe.write_text("")
    return exe


@pytest.mark.unit
class TestManagedPythonExecutable:
    """_managed_python_executable finds uv's interpreter without asking uv."""

    def test_windows_gil_returns_python_exe(self, tmp_path):
        exe = _make_managed_python(tmp_path, "cpython-3.14.5-windows-x86_64-none", windows=True, exe_name="python.exe")
        with patch.object(inst_mod, "IS_WINDOWS", True):
            assert inst_mod._managed_python_executable(tmp_path, "3.14") == str(exe)

    def test_windows_freethreaded_falls_back_to_t_suffixed_exe(self, tmp_path):
        """uv omits python.exe from some free-threaded builds; python3.14t.exe is the fallback."""
        exe = _make_managed_python(
            tmp_path,
            "cpython-3.14.5+freethreaded-windows-x86_64-none",
            windows=True,
            exe_name="python3.14t.exe",
        )
        with patch.object(inst_mod, "IS_WINDOWS", True):
            assert inst_mod._managed_python_executable(tmp_path, "3.14t") == str(exe)

    def test_posix_gil_returns_bin_python_minor(self, tmp_path):
        exe = _make_managed_python(tmp_path, "cpython-3.14.5-linux-x86_64-gnu", windows=False, exe_name="python3.14")
        with patch.object(inst_mod, "IS_WINDOWS", False):
            assert inst_mod._managed_python_executable(tmp_path, "3.14") == str(exe)

    def test_posix_freethreaded_returns_t_suffixed_binary(self, tmp_path):
        exe = _make_managed_python(
            tmp_path,
            "cpython-3.14.5+freethreaded-linux-x86_64-gnu",
            windows=False,
            exe_name="python3.14t",
        )
        with patch.object(inst_mod, "IS_WINDOWS", False):
            assert inst_mod._managed_python_executable(tmp_path, "3.14t") == str(exe)

    def test_gil_request_ignores_freethreaded_build(self, tmp_path):
        """Requesting 3.14 must never resolve to the cp314t build.

        That substitution is what put cp314t fork wheels into installs where the
        user had picked the GIL build.
        """
        _make_managed_python(
            tmp_path,
            "cpython-3.14.5+freethreaded-linux-x86_64-gnu",
            windows=False,
            exe_name="python3.14t",
        )
        with patch.object(inst_mod, "IS_WINDOWS", False):
            assert inst_mod._managed_python_executable(tmp_path, "3.14") is None

    def test_freethreaded_request_ignores_gil_build(self, tmp_path):
        _make_managed_python(tmp_path, "cpython-3.14.5-linux-x86_64-gnu", windows=False, exe_name="python3.14")
        with patch.object(inst_mod, "IS_WINDOWS", False):
            assert inst_mod._managed_python_executable(tmp_path, "3.14t") is None

    def test_picks_highest_patch_version(self, tmp_path):
        _make_managed_python(tmp_path, "cpython-3.14.2-linux-x86_64-gnu", windows=False, exe_name="python3.14")
        newest = _make_managed_python(
            tmp_path, "cpython-3.14.10-linux-x86_64-gnu", windows=False, exe_name="python3.14"
        )
        with patch.object(inst_mod, "IS_WINDOWS", False):
            assert inst_mod._managed_python_executable(tmp_path, "3.14") == str(newest)

    def test_prefers_final_release_over_prerelease(self, tmp_path):
        """An older uv resolves "3.14" to an rc; a final build of the same patch wins."""
        _make_managed_python(tmp_path, "cpython-3.14.0rc2-linux-x86_64-gnu", windows=False, exe_name="python3.14")
        final = _make_managed_python(tmp_path, "cpython-3.14.0-linux-x86_64-gnu", windows=False, exe_name="python3.14")
        with patch.object(inst_mod, "IS_WINDOWS", False):
            assert inst_mod._managed_python_executable(tmp_path, "3.14") == str(final)

    def test_resolves_prerelease_when_only_option(self, tmp_path):
        exe = _make_managed_python(tmp_path, "cpython-3.14.0rc2-linux-x86_64-gnu", windows=False, exe_name="python3.14")
        with patch.object(inst_mod, "IS_WINDOWS", False):
            assert inst_mod._managed_python_executable(tmp_path, "3.14") == str(exe)

    def test_prefers_install_subdir_when_present(self, tmp_path):
        """Older python-build-standalone extractions nest under install/."""
        base = tmp_path / "cpython-3.14.5-linux-x86_64-gnu" / "install" / "bin"
        base.mkdir(parents=True)
        (base / "python3.14").write_text("")
        with patch.object(inst_mod, "IS_WINDOWS", False):
            assert inst_mod._managed_python_executable(tmp_path, "3.14") == str(base / "python3.14")

    def test_other_minor_version_returns_none(self, tmp_path):
        _make_managed_python(tmp_path, "cpython-3.13.7-linux-x86_64-gnu", windows=False, exe_name="python3.13")
        with patch.object(inst_mod, "IS_WINDOWS", False):
            assert inst_mod._managed_python_executable(tmp_path, "3.14") is None

    def test_missing_install_dir_returns_none(self, tmp_path):
        assert inst_mod._managed_python_executable(tmp_path / "nope", "3.14") is None


@pytest.mark.unit
class TestIsPythonDiscoveryFailure:
    """_is_python_discovery_failure gates the system-Python fallback."""

    def test_group_policy_returns_true(self):
        assert inst_mod._is_python_discovery_failure("failed to create directory: os error 1260")

    def test_no_interpreter_found_returns_true(self):
        """Verbatim first line from the reported 3.14 failure."""
        assert inst_mod._is_python_discovery_failure(
            "error: No interpreter found for Python 3.14 in search path or registry"
        )

    def test_preference_hint_returns_true(self):
        """Verbatim hint line from the reported 3.14 failure."""
        assert inst_mod._is_python_discovery_failure(
            "hint: A managed Python download is available for Python 3.14, but the "
            "Python preference is set to 'only system'"
        )

    def test_unrelated_error_returns_false(self):
        """A disk/permission error must not divert into the system-Python fallback."""
        assert not inst_mod._is_python_discovery_failure("error: No space left on device (os error 28)")


@pytest.mark.unit
class TestResolveUvPythonPath:
    """_resolve_uv_python_path prefers the on-disk scan over `uv python list`."""

    def _installer(self, tmp_path, monkeypatch):
        installer = _make_installer()
        installer._uv = "uv"
        installer.log = MagicMock()
        monkeypatch.setitem(inst_mod.os.environ, "UV_PYTHON_INSTALL_DIR", str(tmp_path))
        return installer

    def test_prefers_disk_scan_over_uv_list(self, tmp_path, monkeypatch):
        """The disk scan is immune to python-preference filtering; the list is not."""
        installer = self._installer(tmp_path, monkeypatch)
        exe = _make_managed_python(tmp_path, "cpython-3.14.5-linux-x86_64-gnu", windows=False, exe_name="python3.14")
        ok = subprocess.CompletedProcess(args=[], returncode=0, stdout="", stderr="")
        with patch.object(inst_mod, "IS_WINDOWS", False), patch.object(inst_mod, "_run", return_value=ok) as mock_run:
            assert installer._resolve_uv_python_path("3.14") == str(exe)

        cmds = [c.args[0] for c in mock_run.call_args_list]
        assert not any("list" in c for c in cmds), "uv python list must not be needed"

    def test_falls_back_to_uv_list_when_nothing_on_disk(self, tmp_path, monkeypatch):
        installer = self._installer(tmp_path, monkeypatch)
        listed = tmp_path / "elsewhere" / "python3.14"
        listed.parent.mkdir(parents=True)
        listed.write_text("")

        def fake_run(cmd, *a, **k):
            if "list" in cmd:
                return subprocess.CompletedProcess(
                    args=cmd,
                    returncode=0,
                    stdout=f"cpython-3.14.5-linux-x86_64-gnu    {listed}",
                    stderr="",
                )
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")

        with patch.object(inst_mod, "IS_WINDOWS", False), patch.object(inst_mod, "_run", side_effect=fake_run):
            assert installer._resolve_uv_python_path("3.14") == str(listed)

    def test_warns_when_uv_python_install_fails(self, tmp_path, monkeypatch):
        """A failed download must be surfaced, not swallowed — it was invisible before."""
        installer = self._installer(tmp_path, monkeypatch)

        def fake_run(cmd, *a, **k):
            if "install" in cmd:
                return subprocess.CompletedProcess(args=cmd, returncode=1, stdout="boom", stderr="boom")
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")

        with patch.object(inst_mod, "_run", side_effect=fake_run):
            assert installer._resolve_uv_python_path("3.14") is None

        logged = " ".join(str(c) for c in installer.log.call_args_list)
        assert "WARNING" in logged and "uv python install 3.14" in logged

    def test_freethreaded_request_rejects_gil_list_entry(self, tmp_path, monkeypatch):
        installer = self._installer(tmp_path, monkeypatch)

        def fake_run(cmd, *a, **k):
            if "list" in cmd:
                return subprocess.CompletedProcess(
                    args=cmd,
                    returncode=0,
                    stdout="cpython-3.14.5-linux-x86_64-gnu    /usr/bin/python3.14",
                    stderr="",
                )
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")

        with patch.object(inst_mod, "_run", side_effect=fake_run):
            assert installer._resolve_uv_python_path("3.14t") is None

    def test_returns_none_when_no_source_matches(self, tmp_path, monkeypatch):
        installer = self._installer(tmp_path, monkeypatch)
        ok = subprocess.CompletedProcess(args=[], returncode=0, stdout="", stderr="")
        with patch.object(inst_mod, "_run", return_value=ok):
            assert installer._resolve_uv_python_path("3.14") is None

    @pytest.mark.parametrize(
        "requested,dist_id",
        [
            ("3.14", "cpython-3.14.5-windows-x86_64-none"),
            ("3.14t", "cpython-3.14.5+freethreaded-windows-x86_64-none"),
        ],
    )
    def test_list_path_with_spaces_resolves(self, tmp_path, monkeypatch, requested, dist_id):
        """A Windows interpreter under "Python Install\\python.exe" must resolve.

        Splitting the line on whitespace treats "Install\\python.exe" as the
        whole filename and loses the interpreter entirely.
        """
        installer = self._installer(tmp_path, monkeypatch)
        listed = tmp_path / "Python Install" / "python.exe"
        listed.parent.mkdir(parents=True)
        listed.write_text("")

        def fake_run(cmd, *a, **k):
            stdout = f"{dist_id}    {listed}" if "list" in cmd else ""
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout=stdout, stderr="")

        with patch.object(inst_mod, "_run", side_effect=fake_run):
            assert installer._resolve_uv_python_path(requested) == str(listed)

    def test_symlinked_entry_returns_the_listed_path_not_the_target(self, tmp_path, monkeypatch):
        """uv prints "<path> -> <target>" and the target may be relative.

        Verbatim shape of a real `uv python list --only-installed` line. Reading
        the last token yields the bare name "python3.13", which resolves against
        the current directory (a bogus match here) and, when it does not exist,
        sends `uv venv --python` back to loose discovery.
        """
        installer = self._installer(tmp_path, monkeypatch)
        listed = tmp_path / "envs" / "bfs2" / "bin" / "python3"
        listed.parent.mkdir(parents=True)
        listed.write_text("")
        decoy = tmp_path / "python3.13"
        decoy.write_text("")
        monkeypatch.chdir(tmp_path)

        def fake_run(cmd, *a, **k):
            stdout = f"cpython-3.13.13-linux-x86_64-gnu    {listed} -> python3.13" if "list" in cmd else ""
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout=stdout, stderr="")

        with patch.object(inst_mod, "_run", side_effect=fake_run):
            assert installer._resolve_uv_python_path("3.13") == str(listed)

    @pytest.mark.skipif(sys.platform == "win32", reason="'>' cannot appear in a Windows path")
    def test_posix_path_containing_an_arrow_is_checked_whole_before_stripping(self, tmp_path, monkeypatch):
        """A directory may legitimately be named with " -> "; the full path wins over the symlink split."""
        installer = self._installer(tmp_path, monkeypatch)
        listed = tmp_path / "Python -> Install" / "python3.14"
        listed.parent.mkdir(parents=True)
        listed.write_text("")

        def fake_run(cmd, *a, **k):
            stdout = f"cpython-3.14.4-linux-x86_64-gnu    {listed}" if "list" in cmd else ""
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout=stdout, stderr="")

        with patch.object(inst_mod, "_run", side_effect=fake_run):
            assert installer._resolve_uv_python_path("3.14") == str(listed)


@pytest.mark.unit
class TestFindSystemPython:
    """_find_system_python honours the version and floor it is given."""

    def test_uses_passed_version_not_installer_attribute(self, tmp_path):
        """The CP3 env must not be handed the main env's 3.14t interpreter."""
        installer = _make_installer()
        installer.python_version = "3.14t"
        queried: list[str] = []

        def fake_which(name):
            queried.append(name)
            return None

        with (
            patch.object(inst_mod.shutil, "which", side_effect=fake_which),
            patch.object(inst_mod, "IS_WINDOWS", False),
        ):
            assert installer._find_system_python("3.12", (3, 12)) is None

        assert "python3.12" in queried
        assert not any("3.14" in name for name in queried)

    def test_freethreaded_request_tries_t_suffixed_binary_first(self, tmp_path):
        installer = _make_installer()
        queried: list[str] = []

        def fake_which(name):
            queried.append(name)
            return None

        with (
            patch.object(inst_mod.shutil, "which", side_effect=fake_which),
            patch.object(inst_mod, "IS_WINDOWS", False),
        ):
            installer._find_system_python("3.14t", (3, 13))

        assert queried[0] == "python3.14t"
        assert queried[1] == "python3.14"

    def test_rejects_interpreter_below_minimum(self, tmp_path):
        """A 3.12 system Python cannot satisfy the main env (requires-python >=3.13)."""
        installer = _make_installer()
        fake_exe = tmp_path / "python3.12"
        fake_exe.write_text("")

        probe = subprocess.CompletedProcess(args=[], returncode=0, stdout="Python 3.12.7", stderr="")
        with (
            patch.object(inst_mod.shutil, "which", return_value=str(fake_exe)),
            patch.object(inst_mod, "IS_WINDOWS", False),
            patch.object(inst_mod.subprocess, "run", return_value=probe),
        ):
            assert installer._find_system_python("3.13", (3, 13)) is None
            assert installer._find_system_python("3.12", (3, 12)) == str(fake_exe)


# Shared by the venv-fallback test classes below: uv's verbatim refusal when the
# machine pins python-preference to only-system, plus the installer stub both
# need. Module-level so a change to the stubs lands once.
PREFERENCE_FAILURE = (
    "error: No interpreter found for Python 3.14 in search path or registry\n"
    "hint: A managed Python download is available for Python 3.14, but the "
    "Python preference is set to 'only system'"
)


def _fallback_installer(tmp_path, python_version):
    """Installer stubbed down to just the venv-creation path."""
    installer = _make_installer()
    installer.log = MagicMock()
    installer._uv = "uv"
    installer.install_dir = tmp_path
    installer.python_version = python_version
    installer._resolve_uv_python_path = lambda _v: None  # type: ignore[method-assign]
    installer._ensure_pip = MagicMock()  # type: ignore[method-assign]
    installer._validate_venv_python = MagicMock()  # type: ignore[method-assign]
    installer._warn_if_venv_variant_mismatch = MagicMock()  # type: ignore[method-assign]
    return installer


def _preference_failure_run(calls: list[list[str]] | None = None, *, only_first: bool = False):
    """Return a `_run` stub whose venv creation fails with uv's preference refusal.

    `only_first=True` fails just the first venv attempt, so the system-Python
    retry can succeed; the default fails every attempt.
    """

    def fake_run(cmd, *a, **k):
        if calls is not None:
            calls.append(cmd)
        first_attempt = not only_first or len([c for c in (calls or []) if "venv" in c]) == 1
        if "venv" in cmd and first_attempt:
            return subprocess.CompletedProcess(
                args=cmd, returncode=1, stdout=PREFERENCE_FAILURE, stderr=PREFERENCE_FAILURE
            )
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")

    return fake_run


@pytest.mark.unit
class TestVenvCreationFallbackPolicy:
    """Only the default version may be substituted; 3.14/3.14t abort instead."""

    _installer = staticmethod(_fallback_installer)

    def test_step_create_main_env_aborts_without_substituting_for_free_threaded_request(self, tmp_path):
        """A deliberate 3.14t pick must never be silently downgraded to 3.13.

        The user's cp314t wheels would no longer match the environment. The
        search still runs (a real 3.14t may be installed somewhere uv can't
        discover) — what must not happen is a 3.13 being accepted for it.
        """
        installer = self._installer(tmp_path, "3.14t")
        installer._find_system_python = MagicMock(return_value="/usr/bin/python3.13")  # type: ignore[method-assign]
        installer._interpreter_minor_tag = MagicMock(return_value="3.13")  # type: ignore[method-assign]

        calls: list[list[str]] = []

        with (
            patch.object(inst_mod, "_run", side_effect=_preference_failure_run(calls)),
            pytest.raises(RuntimeError, match="UV_PYTHON_PREFERENCE"),
        ):
            installer._step_create_main_env()

        assert not any("/usr/bin/python3.13" in c for c in calls if "venv" in c)

    def test_step_create_main_env_falls_back_to_system_python_for_default_version(self, tmp_path):
        installer = self._installer(tmp_path, inst_mod.DEFAULT_PYTHON)
        installer._find_system_python = MagicMock(return_value="/usr/bin/python3.13")  # type: ignore[method-assign]

        calls: list[list[str]] = []

        def fake_run(cmd, *a, **k):
            calls.append(cmd)
            venv_attempts = [c for c in calls if "venv" in c]
            if "venv" in cmd and len(venv_attempts) == 1:
                return subprocess.CompletedProcess(
                    args=cmd, returncode=1, stdout=PREFERENCE_FAILURE, stderr=PREFERENCE_FAILURE
                )
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")

        with patch.object(inst_mod, "_run", side_effect=fake_run):
            installer._step_create_main_env()

        installer._find_system_python.assert_called_once_with(inst_mod.DEFAULT_PYTHON, (3, 13))
        assert any("/usr/bin/python3.13" in c for c in calls if "venv" in c)

    def test_step_create_main_env_error_names_python_preference_when_no_system_python(self, tmp_path):
        installer = self._installer(tmp_path, inst_mod.DEFAULT_PYTHON)
        installer._find_system_python = MagicMock(return_value=None)  # type: ignore[method-assign]

        with (
            patch.object(inst_mod, "_run", side_effect=_preference_failure_run()),
            pytest.raises(RuntimeError) as excinfo,
        ):
            installer._step_create_main_env()

        message = str(excinfo.value)
        assert "UV_PYTHON_PREFERENCE" in message
        assert "UV_NO_MANAGED_PYTHON" in message
        assert "uv.toml" in message

    def test_step_create_main_env_unrelated_failure_does_not_try_system_python(self, tmp_path):
        installer = self._installer(tmp_path, inst_mod.DEFAULT_PYTHON)
        installer._find_system_python = MagicMock(return_value="/usr/bin/python3.13")  # type: ignore[method-assign]

        def fake_run(cmd, *a, **k):
            if "venv" in cmd:
                return subprocess.CompletedProcess(
                    args=cmd, returncode=1, stdout="error: No space left on device", stderr="disk full"
                )
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")

        with patch.object(inst_mod, "_run", side_effect=fake_run), pytest.raises(RuntimeError):
            installer._step_create_main_env()

        installer._find_system_python.assert_not_called()


@pytest.mark.unit
def test_step_create_cp3_env_requests_cp3_python_for_system_fallback(tmp_path):
    """CP3's fallback asks for 3.12, not the main env's version.

    cellpose 3 caps numpy<2.1, which has no cp313+ wheel — a 3.14t interpreter
    here would defeat the reason the CP3 env is split out at all.
    """
    installer = _make_installer()
    installer.log = MagicMock()
    installer._uv = "uv"
    installer.install_dir = tmp_path
    installer.gpu = False
    installer.python_version = "3.14t"
    installer._venv_python = lambda _v: "cp3-python"  # type: ignore[method-assign]
    installer._resolve_uv_python_path = lambda _v: None  # type: ignore[method-assign]
    installer._validate_venv_python = MagicMock()  # type: ignore[method-assign]
    installer._warn_if_venv_variant_mismatch = MagicMock()  # type: ignore[method-assign]
    installer._remove_pytorch_packages = MagicMock()  # type: ignore[method-assign]
    installer._verify_cp3_env = MagicMock()  # type: ignore[method-assign]
    installer._verify_cp3_torch_is_cuda = MagicMock()  # type: ignore[method-assign]
    installer._update_cp3_config = MagicMock()  # type: ignore[method-assign]
    installer._find_system_python = MagicMock(return_value="/usr/bin/python3.12")  # type: ignore[method-assign]

    calls: list[list[str]] = []

    def fake_run(cmd, *a, **k):
        calls.append(cmd)
        venv_attempts = [c for c in calls if "venv" in c]
        if "venv" in cmd and len(venv_attempts) == 1:
            blocked = "error: No interpreter found for Python 3.12 in search path"
            return subprocess.CompletedProcess(args=cmd, returncode=1, stdout=blocked, stderr=blocked)
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")

    installer._interpreter_minor_tag = MagicMock(return_value=inst_mod.CP3_PYTHON)  # type: ignore[method-assign]

    with patch.object(inst_mod, "_run", side_effect=fake_run):
        installer._step_create_cp3_env()

    installer._find_system_python.assert_called_once_with(inst_mod.CP3_PYTHON, (3, 12))
    assert any("/usr/bin/python3.12" in c for c in calls if "venv" in c)


@pytest.mark.unit
def test_step_create_cp3_env_rejects_system_python_newer_than_cp3_python(tmp_path):
    """A 3.13+ interpreter must never build the CP3 env.

    (3, 12) is only a floor, and _find_system_python's candidate list falls
    through to python3.13/python3/python — so on a box without 3.12 the search
    returns something newer. cellpose 3 caps numpy<2.1, which has no cp313
    wheel, so accepting it would fail much later as an opaque resolve error.
    """
    installer = _make_installer()
    installer.log = MagicMock()
    installer._uv = "uv"
    installer.install_dir = tmp_path
    installer.gpu = False
    installer.python_version = "3.13"
    installer._venv_python = lambda _v: "cp3-python"  # type: ignore[method-assign]
    installer._resolve_uv_python_path = lambda _v: None  # type: ignore[method-assign]
    installer._validate_venv_python = MagicMock()  # type: ignore[method-assign]
    installer._warn_if_venv_variant_mismatch = MagicMock()  # type: ignore[method-assign]
    installer._find_system_python = MagicMock(return_value="/usr/bin/python3.13")  # type: ignore[method-assign]
    installer._interpreter_minor_tag = MagicMock(return_value="3.13")  # type: ignore[method-assign]

    calls: list[list[str]] = []

    def fake_run(cmd, *a, **k):
        calls.append(cmd)
        if "venv" in cmd:
            blocked = "error: No interpreter found for Python 3.12 in search path"
            return subprocess.CompletedProcess(args=cmd, returncode=1, stdout=blocked, stderr=blocked)
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")

    with patch.object(inst_mod, "_run", side_effect=fake_run), pytest.raises(RuntimeError) as excinfo:
        installer._step_create_cp3_env()

    assert not any("/usr/bin/python3.13" in c for c in calls if "venv" in c)
    assert inst_mod.CP3_PYTHON in str(excinfo.value)
    assert "--no-cp3" in str(excinfo.value)


@pytest.mark.unit
class TestVerifiedSystemPythonFallback:
    """A non-default version may still use a system interpreter — if it matches.

    uv's discovery misses the locations _find_system_python probes explicitly
    (C:\\Python314, %LOCALAPPDATA%\\Programs\\Python\\Python314), so aborting
    without looking would strand a user who has the right interpreter installed.
    What must never happen is accepting a *different* version.
    """

    _installer = staticmethod(_fallback_installer)

    def test_step_create_main_env_accepts_system_python_matching_requested_free_threaded(self, tmp_path):
        """A real 3.14t on disk is used — that is not a downgrade."""
        installer = self._installer(tmp_path, "3.14t")
        installer._find_system_python = MagicMock(return_value="/usr/bin/python3.14t")  # type: ignore[method-assign]
        installer._interpreter_minor_tag = MagicMock(return_value="3.14t")  # type: ignore[method-assign]

        calls: list[list[str]] = []
        with patch.object(inst_mod, "_run", side_effect=_preference_failure_run(calls, only_first=True)):
            installer._step_create_main_env()

        installer._find_system_python.assert_called_once_with("3.14t", (3, 13))
        assert any("/usr/bin/python3.14t" in c for c in calls if "venv" in c)

    def test_step_create_main_env_rejects_system_python_of_wrong_abi(self, tmp_path):
        """A GIL 3.14 must not satisfy a 3.14t request — the wheel ABIs differ.

        _find_system_python falls through to plain `python3.14`, and the Windows
        install paths carry no free-threaded marker, so the interpreter itself
        has to be asked.
        """
        installer = self._installer(tmp_path, "3.14t")
        installer._find_system_python = MagicMock(return_value="/usr/bin/python3.14")  # type: ignore[method-assign]
        installer._interpreter_minor_tag = MagicMock(return_value="3.14")  # type: ignore[method-assign]

        calls: list[list[str]] = []
        with (
            patch.object(inst_mod, "_run", side_effect=_preference_failure_run(calls, only_first=True)),
            pytest.raises(RuntimeError, match="UV_PYTHON_PREFERENCE"),
        ):
            installer._step_create_main_env()

        assert not any("/usr/bin/python3.14" in c for c in calls if "venv" in c)

    def test_step_create_main_env_rejects_system_python_that_cannot_be_probed(self, tmp_path):
        """An unprobeable interpreter is not proof of a match, so refuse it."""
        installer = self._installer(tmp_path, "3.14")
        installer._find_system_python = MagicMock(return_value="/usr/bin/python3.14")  # type: ignore[method-assign]
        installer._interpreter_minor_tag = MagicMock(return_value=None)  # type: ignore[method-assign]

        calls: list[list[str]] = []
        with (
            patch.object(inst_mod, "_run", side_effect=_preference_failure_run(calls, only_first=True)),
            pytest.raises(RuntimeError),
        ):
            installer._step_create_main_env()

    def test_step_create_main_env_does_not_probe_for_default_version(self, tmp_path):
        """The default may take any system Python >= 3.13, so no ABI check runs."""
        installer = self._installer(tmp_path, inst_mod.DEFAULT_PYTHON)
        installer._find_system_python = MagicMock(return_value="/usr/bin/python3.13")  # type: ignore[method-assign]
        installer._interpreter_minor_tag = MagicMock(return_value="3.13")  # type: ignore[method-assign]

        calls: list[list[str]] = []
        with patch.object(inst_mod, "_run", side_effect=_preference_failure_run(calls, only_first=True)):
            installer._step_create_main_env()

        installer._interpreter_minor_tag.assert_not_called()


@pytest.mark.unit
class TestPythonUnavailableMessage:
    """The remediation must fit the environment that failed."""

    def test_main_env_suggests_default_version(self):
        installer = _make_installer()
        message = installer._python_unavailable_message("3.14t", "uv said no", is_main_env=True)

        assert f"--python {inst_mod.DEFAULT_PYTHON}" in message
        assert "--no-cp3" not in message

    def test_cp3_does_not_suggest_python_flag(self):
        """--python never reaches the CP3 env; suggesting it sends the user in a circle."""
        installer = _make_installer()
        message = installer._python_unavailable_message(inst_mod.CP3_PYTHON, "uv said no", is_main_env=False)

        assert f"--python {inst_mod.DEFAULT_PYTHON}" not in message
        assert "--no-cp3" in message

    def test_names_every_lockdown_cause(self):
        installer = _make_installer()
        message = installer._python_unavailable_message("3.14", "uv said no", is_main_env=True)

        for cause in ("UV_PYTHON_PREFERENCE", "UV_NO_MANAGED_PYTHON", "uv.toml", "os error 1260"):
            assert cause in message


@pytest.mark.unit
class TestTritonWindowsResolveSkip:
    """The post-resolve triton step must not fight the pre-installed cp314t wheel.

    TRITON_WINDOWS_VERSION is the fork wheel that _preinstall_triton_py314 puts in
    place; pyproject's [compile] extra pins a newer version with no cp314t wheel on
    PyPI. Resolving it on 3.14t could only ever fail, and did — printing a WARNING
    on every free-threaded Windows GPU install while the fork wheel sat there
    working.
    """

    def _installer(self):
        installer = _make_installer()
        installer.log = MagicMock()
        installer._uv = "uv"
        installer.gpu = True
        installer._venv_python = lambda _v: "python"  # type: ignore[method-assign]
        return installer

    def test_skips_when_fork_wheel_already_preinstalled(self, tmp_path):
        installer = self._installer()
        installer._preinstalled_dist_names = {inst_mod._dist_name("triton-windows")}

        with patch.object(inst_mod, "IS_WINDOWS", True), patch.object(inst_mod, "_run") as mock_run:
            installer._install_triton_windows(tmp_path, tmp_path)

        mock_run.assert_not_called()
        assert any("already pre-installed" in str(c) for c in installer.log.call_args_list)

    def test_still_resolves_on_gil_builds(self, tmp_path):
        """3.13 / 3.14 have PyPI wheels and no pre-install, so the resolve must run."""
        installer = self._installer()
        installer._preinstalled_dist_names = set()
        ok = subprocess.CompletedProcess(args=[], returncode=0, stdout="", stderr="")

        with (
            patch.object(inst_mod, "IS_WINDOWS", True),
            patch.object(inst_mod, "BFS2_OPTIONAL_DEPS", {"compile": ["triton-windows==3.7.1.post27"]}),
            patch.object(inst_mod, "_run", return_value=ok) as mock_run,
        ):
            installer._install_triton_windows(tmp_path, tmp_path)

        cmds = [c.args[0] for c in mock_run.call_args_list]
        assert any("triton-windows==3.7.1.post27" in c for c in cmds)

    def test_does_not_fall_back_to_the_fork_version(self, tmp_path):
        """With no [compile] pin, skip — never pin the fork version, PyPI lacks it."""
        installer = self._installer()
        installer._preinstalled_dist_names = set()

        with (
            patch.object(inst_mod, "IS_WINDOWS", True),
            patch.object(inst_mod, "BFS2_OPTIONAL_DEPS", {}),
            patch.object(inst_mod, "_run") as mock_run,
        ):
            installer._install_triton_windows(tmp_path, tmp_path)

        mock_run.assert_not_called()
        logged = " ".join(str(c) for c in installer.log.call_args_list)
        assert inst_mod.TRITON_WINDOWS_VERSION not in logged


@pytest.mark.unit
def test_preinstall_mahotas_bundled_wheel_marks_preinstalled(tmp_path):
    """The bundled path must mark mahotas too, or the main resolve source-builds it.

    Only the download path marked it, so a bundled install left `mahotas>=1.4`
    (features extra) in the resolve — reintroducing the compiler dependency the
    bundled wheel exists to remove.
    """
    installer = _make_installer()
    installer.log = MagicMock()
    installer._uv = "uv"
    installer._venv_python = lambda _v: "python"  # type: ignore[method-assign]

    bundled = tmp_path / "mahotas-1.4.18-cp314-cp314t-win_amd64.whl"
    bundled.write_bytes(b"wheel")
    ok = subprocess.CompletedProcess(args=[], returncode=0, stdout="", stderr="")

    with (
        patch.object(installer, "_detect_venv_python_minor", return_value="3.14t"),
        patch.object(inst_mod, "IS_WINDOWS", True),
        patch.object(inst_mod, "IS_X86_64", True),
        patch.object(installer, "_find_bundled_prebuilt_wheel", return_value=bundled),
        # The bundled copy is SHA-verified, so pin the fake wheel's own hash.
        patch.object(inst_mod, "MAHOTAS_SHA256", {"cp314t": {"win_amd64": hashlib.sha256(b"wheel").hexdigest()}}),
        patch.object(inst_mod, "_run", return_value=ok),
    ):
        installer._preinstall_mahotas(tmp_path, tmp_path)

    assert inst_mod._dist_name("mahotas") in installer._preinstalled_dist_names
    # And the resolve actually drops it as a result.
    assert installer._drop_preinstalled_requirements(["mahotas>=1.4", "numpy>=2.4"]) == ["numpy>=2.4"]


@pytest.mark.unit
def test_find_system_python_prefers_requested_version_over_lower_windows_install():
    """The requested version's install dir must be probed before older ones.

    The Windows locations were collected with `candidates.insert(0, ...)` inside a
    loop over [base, "3.13", "3.12"], which reversed them — so a box with both
    Python314 and Python313 probed 3.13 first, it cleared minimum=(3, 13), and
    _step_create_main_env then rejected it on the exact-tag check and aborted even
    though the requested 3.14 was installed.
    """
    installer = _make_installer()
    installer.python_version = "3.14"
    queried: list[str] = []

    def fake_which(name):
        queried.append(name)
        return None

    # Answer only for the three install-location shapes _find_system_python builds,
    # leaving every other Path.exists call real: a blanket stub would let this test
    # keep passing if the probe ever switched to is_file()/stat() while the ordering
    # silently regressed.
    windows_pythons = {
        str(Path(prefix) / f"Python{v}" / "python.exe")
        for v in ("313", "314")
        for prefix in (
            Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Python",
            Path("C:/"),
            Path("C:/Program Files"),
        )
    }
    real_exists = inst_mod.Path.exists

    def fake_exists(self):
        return str(self) in windows_pythons or real_exists(self)

    with (
        patch.object(inst_mod, "IS_WINDOWS", True),
        patch.object(inst_mod.Path, "exists", fake_exists),
        patch.object(inst_mod.shutil, "which", side_effect=fake_which),
    ):
        installer._find_system_python("3.14", (3, 13))

    windows_probes = [q for q in queried if "Python31" in q]
    assert windows_probes, "expected the Windows install locations to be probed"
    assert "Python314" in windows_probes[0], f"requested 3.14 must be probed first, got {windows_probes[0]}"
    first_313 = next((i for i, q in enumerate(windows_probes) if "Python313" in q), None)
    first_314 = next((i for i, q in enumerate(windows_probes) if "Python314" in q), None)
    assert first_314 is not None and first_313 is not None
    assert first_314 < first_313, "3.14 paths must all precede 3.13 paths"


# ---------------------------------------------------------------------------
# No installer may fetch a GPL wheel
#
# BFS2 is BSD-3-Clause. aicspylibczi is GPL-3.0 with no linking exception, and
# nothing in bfs2/ imports it any more — every CZI path goes through pylibczirw
# (LGPLv3). There are three installers (the .exe/bfs2_installer.py, install.sh,
# install.ps1) plus a generated pin file, and the aicspylibczi pre-install had
# to be removed from all four. Only bfs2_installer.py's constants are checked by
# scripts/sync_deps.py, so nothing else would have caught drift in the shell
# installers — install.ps1 in particular hardcodes its own SHAs.
# ---------------------------------------------------------------------------


def _strip_comments(text: str) -> str:
    """Drop comments so only executable installer code is scanned.

    Handles PowerShell block comments, whole-line comments in every installer
    dialect, and trailing ``#`` comments. The trailing pass is quote-aware: a
    ``#`` inside a string literal is content, not a comment, and stripping it
    would hide a real reference from the guard.
    """
    text = re.sub(r"<#.*?#>", "", text, flags=re.DOTALL)

    kept = []
    for line in text.splitlines():
        if line.lstrip().startswith(("#", "::", "REM ", "rem ")):
            continue
        quote = None
        for i, ch in enumerate(line):
            if quote is not None:
                if ch == quote:
                    quote = None
            elif ch in "\"'":
                quote = ch
            elif ch == "#":
                line = line[:i]
                break
        kept.append(line)
    return "\n".join(kept)


# Every package the default install must not fetch, and why. GPL-3.0 is
# incompatible with this project's BSD-3-Clause licence, so none of these may
# be downloaded or installed by an installer — not even from a fork release we
# host ourselves, which would make this project a distributor of GPL binaries.
GPL_FORBIDDEN_IN_INSTALLERS = [
    "aicspylibczi",
    "bioio-czi",
    "pyqt6",
    # bioio-bioformats pulls bffile (GPL-2.0-or-later) and the GPL-2.0
    # Bio-Formats jars. Opt-in extra only: pip install bfs2[bioformats].
    "bioio-bioformats",
    "bffile",
    # bioio-lif is MIT but requires GPLv3 readlif. Opt-in extra only:
    # pip install bfs2[lif].
    "bioio-lif",
    "readlif",
    # harmonypy (Harmony batch correction) is GPL-3.0-or-later. Opt-in extra only:
    # pip install bfs2[harmony].
    "harmonypy",
]


@pytest.mark.unit
@pytest.mark.parametrize(
    "relpath",
    ["bfs2_installer.py", "install.sh", "install.ps1", "install.bat", "fork_wheel_pins.sh"],
)
@pytest.mark.parametrize("forbidden", GPL_FORBIDDEN_IN_INSTALLERS)
def test_installers_do_not_fetch_gpl_wheels(relpath, forbidden):
    """No installer may download or install a GPL-3.0 package."""
    path = Path(__file__).resolve().parents[1] / "install" / relpath
    if not path.exists():  # pragma: no cover - guards a renamed installer
        pytest.skip(f"{relpath} not present")

    # Comments may still explain why it was removed; executable references may not.
    code = _strip_comments(path.read_text(encoding="utf-8", errors="replace")).lower()
    assert forbidden not in code, (
        f"install/{relpath} still references {forbidden} outside a comment; "
        "GPL-3.0 packages must not be fetched by any installer"
    )


# ---------------------------------------------------------------------------
# install.ps1 must EXCLUDE the Qt stack on cp314t, not merely warn about it
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestInstallPs1QtExclusionOnFreeThreaded:
    """cp314t win_amd64 has no Qt wheel, so the GUI must drop out of the resolve.

    Warning alone is not enough: pyside6 and napari are *core* dependencies, so
    `uv pip install -e .[extras]` would still try to resolve them and abort on
    the missing cp314t wheel — turning "GUI unavailable" into "install failed".
    bfs2_installer.py avoids that by dropping them from the explicit requirement
    list it builds; install.ps1 has no such list, so it uses a uv override whose
    marker can never be true.

    No CI job runs PowerShell, so these assertions are the only thing standing
    between a regression here and a broken free-threaded Windows install.
    """

    @staticmethod
    def _script() -> str:
        return (Path(__file__).resolve().parents[1] / "install" / "install.ps1").read_text(encoding="utf-8")

    def test_overrides_file_marks_both_gui_packages_inapplicable(self):
        script = self._script()
        # Same two names bfs2_installer.py passes to _mark_unavailable().
        assert 'pyside6 ; python_version < "0"' in script
        assert 'napari ; python_version < "0"' in script

    def test_override_is_gated_on_the_interpreter_not_the_arch(self):
        """A normal 3.13/3.14 install keeps its GUI; 3.14t arm64 must not slip through.

        The other cp314t blocks are arch-gated because they fetch win_amd64
        wheels. This one fetches nothing — the reason no binding is installable
        is abi3, which PySide6 ships exclusively and a free-threaded build
        cannot load, on every architecture. An arch gate here would leave 3.14t
        arm64 hitting the same unsatisfiable resolve.
        """
        script = self._script()
        guard = 'if ($actualPyMinor -eq "3.14t") {'
        assert guard in script
        assert script.index(guard) < script.index("bfs2-no-qt-cp314t-overrides.txt")
        # The arch-gated form must not be what wraps this block.
        block = script[script.index("$qtOverrideArgs = @()") : script.index("bfs2-no-qt-cp314t-overrides.txt")]
        assert "$archAMD64" not in block

    def test_editable_install_actually_passes_the_overrides(self):
        """The file is inert unless it reaches uv — the gap CodeRabbit flagged."""
        script = self._script()
        assert script.count("@qtOverrideArgs") >= 2, "both install branches must forward the overrides"
        for branch in ('uv pip install -e ".[$extrasStr]" @qtOverrideArgs', 'uv pip install -e "." @qtOverrideArgs'):
            assert branch in script, branch

    def test_override_args_default_to_empty(self):
        """Every other interpreter must invoke uv exactly as before."""
        script = self._script()
        assert "$qtOverrideArgs = @()" in script
        assert script.index("$qtOverrideArgs = @()") < script.index('$qtOverrideArgs = @("--overrides"')


# ---------------------------------------------------------------------------
# install.sh must exclude the same Qt stack — the gap is not Windows-only
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestInstallShQtExclusionOnFreeThreaded:
    """install.ps1's cp314t Qt fix has to hold for install.sh too.

    PySide6 publishes abi3 wheels only (cp39-abi3), and a free-threaded build
    cannot load those, so there is no installable Qt binding on ANY platform for
    3.14t. install.sh's comment that Linux "gets those from PyPI" does not hold
    on cp314t: the resolve falls through to the PySide6 sdist, which needs a full
    Qt/clang toolchain, and the install fails outright.

    No CI job runs install.sh, so these assertions are the only thing standing
    between a regression here and a broken free-threaded Linux/macOS install.
    """

    @staticmethod
    def _script() -> str:
        return (Path(__file__).resolve().parents[1] / "install" / "install.sh").read_text(encoding="utf-8")

    def test_overrides_file_marks_both_gui_packages_inapplicable(self):
        script = self._script()
        # Same two names install.ps1 writes and bfs2_installer.py marks unavailable.
        assert 'pyside6 ; python_version < "0"' in script
        assert 'napari ; python_version < "0"' in script

    def test_override_is_gated_on_free_threaded(self):
        """A normal 3.13/3.14 install must keep its GUI."""
        script = self._script()
        guard = 'if [ "$ACTUAL_PY_MINOR" = "3.14t" ]; then'
        assert guard in script
        assert script.index(guard) < script.index("bfs2-no-qt-cp314t-overrides")

    def test_editable_install_actually_passes_the_overrides(self):
        """The file is inert unless it reaches uv — the gap CodeRabbit flagged."""
        script = self._script()
        for branch in (
            'uv pip install -e ".[$EXTRAS]" "${qt_override_args[@]}"',
            'uv pip install -e "." "${qt_override_args[@]}"',
        ):
            assert branch in script, branch

    def test_override_args_default_to_empty(self):
        """Every other interpreter must invoke uv exactly as before."""
        script = self._script()
        assert "qt_override_args=()" in script
        assert script.index("qt_override_args=()") < script.index("qt_override_args=(--overrides")

    def test_mktemp_uses_a_portable_positional_template(self):
        """BSD mktemp reads -t as a prefix; only a positional template works on both."""
        script = self._script()
        assert 'mktemp "${TMPDIR:-/tmp}/bfs2-no-qt-cp314t-overrides.XXXXXX"' in script
        assert "mktemp -t bfs2-no-qt" not in script


# ---------------------------------------------------------------------------
# CP3 pins live in exactly one place
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestCp3PackageSpecs:
    """CP3_PACKAGES is the only place a CP3 version is written.

    scripts/sync_deps.py --check diffs CP3_PACKAGES against pyproject.toml, so any
    second hard-coded copy is invisible to that check and can reinstall the very pin
    the check just rejected. The repair path and the manual-fix hint both had one.
    """

    def test_specs_resolve_in_requested_order(self):
        assert inst_mod.cp3_package_specs(("numpy", "cellpose")) == [
            next(s for s in inst_mod.CP3_PACKAGES if s.startswith("numpy")),
            next(s for s in inst_mod.CP3_PACKAGES if s.startswith("cellpose")),
        ]

    def test_unknown_name_raises_instead_of_silently_dropping_a_package(self):
        """A typo must not quietly shrink the repair set — that is the bug being fixed."""
        with pytest.raises(KeyError, match="not in CP3_PACKAGES: scikit-imagee"):
            inst_mod.cp3_package_specs(("numpy", "scikit-imagee"))

    def test_unknown_name_error_names_the_request_and_both_remedies(self):
        """The raise lands on a maintainer editing pins, so it must say how to fix it."""
        with pytest.raises(KeyError) as exc:
            inst_mod.cp3_package_specs(("numpy", "scikit-imagee"))
        message = str(exc.value)
        # The full request, not just the missing entry: a caller passes a tuple
        # constant, and which one is what tells you where to make the edit.
        assert "numpy" in message and "scikit-imagee" in message
        assert "CP3_REPAIR_PACKAGES" in message
        # Both remedies, and the drift gate that proves the second one is complete.
        assert "install/bfs2_installer.py" in message
        assert "scripts/sync_deps.py --check --skip-locks" in message

    def test_repair_subset_is_a_subset_of_cp3_packages(self):
        names = {inst_mod._dist_name(spec) for spec in inst_mod.CP3_PACKAGES}
        assert {inst_mod._dist_name(n) for n in inst_mod.CP3_REPAIR_PACKAGES} <= names
        # Torch has a dedicated, index-aware step; a bare PyPI torch is a CPU build.
        assert "torch" not in {inst_mod._dist_name(n) for n in inst_mod.CP3_REPAIR_PACKAGES}

    def test_repair_command_tracks_a_changed_cp3_pin(self):
        """Bump a pin in CP3_PACKAGES and the repair install must use the new one."""
        bumped = ["scipy>=9.9,<10" if s.startswith("scipy") else s for s in inst_mod.CP3_PACKAGES]
        installer = _make_installer()
        installer._uv = "uv"
        installer.log = MagicMock()
        installer._venv_python = MagicMock(return_value="python")
        ok = subprocess.CompletedProcess([], 0, stdout="", stderr="")

        with (
            patch.object(inst_mod, "CP3_PACKAGES", bumped),
            patch.object(inst_mod, "_run", return_value=ok) as mock_run,
        ):
            installer._reinstall_cp3_core_packages(Path("/tmp/cp3"))

        specs = [call.args[0][-1] for call in mock_run.call_args_list]
        assert "scipy>=9.9,<10" in specs
        assert not any(s.startswith("scipy>=1.17") for s in specs)
        # Every repaired package is installed alone: uv resolves a batch atomically.
        assert len(specs) == len(inst_mod.CP3_REPAIR_PACKAGES)
        for call in mock_run.call_args_list:
            assert inst_mod.CP3_ONLY_BINARY_ARGS[0] in call.args[0]

    def test_incomplete_env_error_quotes_the_current_pins(self):
        """The 'fix it by reinstalling' hint must not name a version we no longer ship."""
        bumped = ["tifffile>=9999.1,<10000" if s.startswith("tifffile") else s for s in inst_mod.CP3_PACKAGES]
        installer = _make_installer()
        installer._uv = "uv"
        installer.log = MagicMock()
        installer._venv_python = MagicMock(return_value="python")
        failed = subprocess.CompletedProcess([], 1, stdout="", stderr="ModuleNotFoundError: tifffile")

        with (
            patch.object(inst_mod, "CP3_PACKAGES", bumped),
            patch.object(inst_mod, "_run", return_value=failed),
            pytest.raises(RuntimeError) as exc,
        ):
            installer._verify_cp3_env(Path("/tmp/cp3"), repair=False)

        assert '"tifffile>=9999.1,<10000"' in str(exc.value)
        assert "tifffile>=2026.2," not in str(exc.value)


# ---------------------------------------------------------------------------
# Branded GUI helpers
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_parse_step_line_reads_the_header_run_all_logs():
    """Test that the progress bar can read run_all()'s "[i/N] <step>..." line."""
    assert inst_mod._parse_step_line("\n[3/7] Creating main environment...") == (3, 7, "Creating main environment")


@pytest.mark.unit
@pytest.mark.parametrize("line", ["$ uv venv", "[1/7] no ellipsis", "Step 1/7...", "[a/7] Bad..."])
def test_parse_step_line_ignores_other_log_lines(line):
    """Test that command echoes and tool output never move the progress bar."""
    assert inst_mod._parse_step_line(line) is None


@pytest.mark.unit
def test_hex_blend_interpolates_between_endpoints():
    """Test that the header gradient runs from the first colour to the second."""
    assert inst_mod._hex_blend("#000000", "#FFFFFF", 0.0) == "#000000"
    assert inst_mod._hex_blend("#000000", "#FFFFFF", 1.0) == "#ffffff"
    assert inst_mod._hex_blend("#000000", "#FF0080", 0.5) == "#800040"


@pytest.mark.unit
def test_brand_asset_prefers_the_pyinstaller_bundle(monkeypatch, tmp_path):
    """Test that a frozen build loads the logo from _MEIPASS/brand."""
    (tmp_path / "brand").mkdir()
    logo = tmp_path / "brand" / "bfs2_logo_64.png"
    logo.write_bytes(b"png")
    monkeypatch.setattr(inst_mod.sys, "_MEIPASS", str(tmp_path), raising=False)
    assert inst_mod._brand_asset("bfs2_logo_64.png") == logo


@pytest.mark.unit
def test_brand_asset_falls_back_to_the_source_tree(monkeypatch):
    """Test that running from source finds install/assets, and a missing name is None."""
    monkeypatch.delattr(inst_mod.sys, "_MEIPASS", raising=False)
    found = inst_mod._brand_asset("bfs2_logo_64.png")
    assert found is not None and found.parent.name == "assets"
    assert inst_mod._brand_asset("does-not-exist.png") is None


@pytest.mark.unit
def test_close_splash_is_a_noop_without_the_bootloader_module(monkeypatch):
    """Test that source and Linux runs, which have no pyi_splash, start normally."""
    monkeypatch.setitem(sys.modules, "pyi_splash", None)
    inst_mod._close_splash()


@pytest.mark.unit
def test_close_splash_closes_the_bootloader_splash(monkeypatch):
    """Test that the Windows splash is dismissed once Python is running."""
    splash = types.ModuleType("pyi_splash")
    splash.close = MagicMock()
    monkeypatch.setitem(sys.modules, "pyi_splash", splash)
    inst_mod._close_splash()
    splash.close.assert_called_once_with()


@pytest.mark.unit
@pytest.mark.gui
def test_log_advances_progress_on_a_step_header():
    """Test that a step header sets the bar to the completed fraction and names the step."""
    gui = _make_gui()
    gui.log_text = MagicMock()
    gui.root = MagicMock()
    gui.progress = MagicMock()
    gui._set_status = MagicMock()

    gui._log("  uv found")
    gui.progress.configure.assert_not_called()

    gui._log("\n[3/4] Installing BFS2...")
    gui.progress.configure.assert_called_once_with(value=50.0)
    gui._set_status.assert_called_once_with("Step 3 of 4: Installing BFS2")


# ---------------------------------------------------------------------------
# Windows Desktop / Start Menu shortcuts
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_ps_quote_doubles_single_quotes():
    """Test that a path with an apostrophe stays one PowerShell literal."""
    assert inst_mod._ps_quote(r"C:\Users\O'Neil\BFS2") == r"'C:\Users\O''Neil\BFS2'"


@pytest.mark.unit
def test_windows_shortcut_script_writes_start_menu_and_desktop_links():
    """Test that the script targets bfs2-ui.exe directly, with the icon, in the real shell folders."""
    script = inst_mod._windows_shortcut_script(
        ui_exe=Path(r"C:\BFS2\BFS\.venv\Scripts\bfs2-ui.exe"),
        cli_bat=Path(r"C:\BFS2\BFS\bfs2-cli.bat"),
        working_dir=Path(r"C:\BFS2\BFS"),
        icon=Path(r"C:\BFS2\BFS\bfs2.ico"),
    )
    # GetFolderPath, not %USERPROFILE%\Desktop: OneDrive redirects the Desktop.
    assert "[Environment]::GetFolderPath('Programs')" in script
    assert "[Environment]::GetFolderPath('Desktop')" in script
    assert "'BFS2.lnk'" in script and "'BFS2 Command Line.lnk'" in script
    assert script.count("bfs2-ui.exe'") == 2  # Start Menu + Desktop
    assert "activate" not in script.lower()  # the console launcher needs no venv activation
    assert r"$l.IconLocation = 'C:\BFS2\BFS\bfs2.ico,0'" in script
    assert f"'{inst_mod.APP_TAGLINE}'" in script


@pytest.mark.unit
def test_windows_shortcut_script_omits_the_icon_when_there_is_none():
    """Test that a missing icon falls back to the target's own icon rather than a broken path."""
    script = inst_mod._windows_shortcut_script(
        ui_exe=Path("ui.exe"), cli_bat=Path("cli.bat"), working_dir=Path("."), icon=None
    )
    assert "IconLocation" not in script


@pytest.mark.unit
class TestCreateWindowsShortcuts:
    """_create_windows_shortcuts copies the icon and runs the script, never failing the install."""

    def _installer(self):
        installer = _make_installer()
        installer.log = MagicMock()
        return installer

    def test_uses_the_installed_icon_and_runs_powershell(self, tmp_path):
        installer = self._installer()
        installer._install_windows_icon(tmp_path)
        assert (tmp_path / "bfs2.ico").is_file()
        ok = subprocess.CompletedProcess([], 0, stdout="", stderr="")
        with patch.object(inst_mod, "_run", return_value=ok) as mock_run:
            installer._create_windows_shortcuts(tmp_path)
        cmd = mock_run.call_args.args[0]
        assert cmd[0] == "powershell" and "-NoProfile" in cmd
        assert str(tmp_path / "bfs2.ico") in cmd[-1]
        assert "Created: Start Menu" in installer.log.call_args.args[0]

    @pytest.mark.parametrize(
        "outcome",
        [OSError("powershell not found"), subprocess.CompletedProcess([], 1, stdout="Access denied", stderr="")],
    )
    def test_failure_is_logged_not_raised(self, tmp_path, outcome):
        installer = self._installer()
        kwargs = {"side_effect": outcome} if isinstance(outcome, Exception) else {"return_value": outcome}
        with patch.object(inst_mod, "_run", **kwargs):
            installer._create_windows_shortcuts(tmp_path)
        assert "WARNING: could not create shortcuts (non-fatal)" in installer.log.call_args.args[0]

    def test_launcher_step_skips_shortcuts_when_disabled(self, tmp_path):
        installer = self._installer()
        (tmp_path / ".venv" / "Scripts").mkdir(parents=True)
        with patch.object(installer, "_create_windows_shortcuts") as mock_shortcuts:
            installer._create_windows_launchers(tmp_path)
            mock_shortcuts.assert_not_called()
            # The icon is installed either way: Settings > Apps shows it too.
            assert (tmp_path / "bfs2.ico").is_file()
            installer.shortcuts = True
            installer._create_windows_launchers(tmp_path)
            mock_shortcuts.assert_called_once_with(tmp_path)


@pytest.mark.unit
def test_cli_no_shortcuts_flag_reaches_the_installer(monkeypatch):
    """Test that --no-shortcuts turns the Windows shortcuts off."""
    monkeypatch.setattr(sys, "argv", ["installer", "--no-gui", "--no-shortcuts"])
    with patch.object(inst_mod, "BFS2Installer") as mock_cls:
        mock_cls.return_value.run_all.return_value = True
        with pytest.raises(SystemExit):
            inst_mod.cli_main()
    assert mock_cls.call_args.kwargs["shortcuts"] is False


@pytest.mark.unit
def test_install_windows_icon_failure_is_non_fatal(tmp_path):
    """Test that an icon that cannot be copied only costs the icon."""
    installer = _make_installer()
    installer.log = MagicMock()
    with patch.object(inst_mod.shutil, "copy2", side_effect=OSError("disk full")):
        installer._install_windows_icon(tmp_path)
    assert "could not copy the BFS2 icon" in installer.log.call_args.args[0]


# ---------------------------------------------------------------------------
# Settings > Apps entry and uninstaller
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_publisher_matches_the_version_resource_company():
    """Test that Settings > Apps and the exe's properties name the same publisher."""
    import install.build_installer as bi

    assert inst_mod.PUBLISHER == bi.COMPANY_NAME


@pytest.mark.unit
def test_uninstall_registry_values_describe_the_app():
    """Test the values Settings > Apps reads, with REG_DWORDs as ints."""
    values = inst_mod._uninstall_registry_values(
        bfs_dir=Path(r"C:\BFS2\BFS"),
        uninstaller=Path(r"C:\BFS2\BFS\uninstall-bfs2.ps1"),
        icon=Path(r"C:\BFS2\BFS\bfs2.ico"),
        size_kb=5_000_000_000,
        version="2.34.0",
        url="https://github.com/AllenCell/biofile-segmentation",
        install_date="20260925",
    )
    assert values["DisplayName"] == "BFS2"
    assert values["Publisher"] == inst_mod.PUBLISHER
    assert values["DisplayVersion"] == "2.34.0"
    assert values["DisplayIcon"] == r"C:\BFS2\BFS\bfs2.ico"
    assert values["UninstallString"].endswith(r'-File "C:\BFS2\BFS\uninstall-bfs2.ps1"')
    assert values["QuietUninstallString"] == values["UninstallString"] + " -Quiet"
    assert "-WindowStyle Hidden" in values["UninstallString"]
    assert values["NoModify"] == 1 and values["NoRepair"] == 1
    assert values["EstimatedSize"] == 0xFFFFFFFF  # clamped to a REG_DWORD


@pytest.mark.unit
def test_uninstall_registry_values_omit_unknown_version_and_icon():
    """Test that a dev build or a missing icon leaves those values out rather than blank."""
    values = inst_mod._uninstall_registry_values(
        bfs_dir=Path("b"), uninstaller=Path("u"), icon=None, size_kb=1, version="", url="", install_date="x"
    )
    assert "DisplayVersion" not in values and "DisplayIcon" not in values


@pytest.mark.unit
def test_write_uninstall_key_uses_hkcu_and_the_right_value_types(monkeypatch):
    """Test that ints are written as REG_DWORD and strings as REG_SZ, under HKCU."""
    winreg = types.ModuleType("winreg")
    winreg.HKEY_CURRENT_USER = "HKCU"
    winreg.KEY_SET_VALUE = 2
    winreg.REG_SZ = 1
    winreg.REG_DWORD = 4
    key = MagicMock()
    winreg.CreateKeyEx = MagicMock(return_value=key)
    winreg.SetValueEx = MagicMock()
    monkeypatch.setitem(sys.modules, "winreg", winreg)

    inst_mod._write_uninstall_key({"DisplayName": "BFS2", "NoModify": 1})

    assert winreg.CreateKeyEx.call_args.args[:2] == ("HKCU", inst_mod.UNINSTALL_KEY)
    handle = key.__enter__.return_value
    winreg.SetValueEx.assert_any_call(handle, "DisplayName", 0, 1, "BFS2")
    winreg.SetValueEx.assert_any_call(handle, "NoModify", 0, 4, 1)


@pytest.mark.unit
def test_uninstall_script_removes_only_what_the_installer_created():
    """Test the uninstaller's safety properties, in order."""
    script = inst_mod._uninstall_script(Path(r"C:\Users\O'Neil\BFS2\BFS"), Path(r"C:\Users\O'Neil\BFS2"))
    assert r"$BfsDir = 'C:\Users\O''Neil\BFS2\BFS'" in script
    assert r"$Key = 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\BFS2'" in script
    # Asks first, unless -Quiet (QuietUninstallString).
    assert "if ($answer -ne 'Yes') { exit 1 }" in script
    # Shortcuts are removed only when they point into this install.
    assert "if (Test-InBfsDir $shell.CreateShortcut($link.FullName).TargetPath)" in script
    # rd with the long-path prefix, and the parent folder only if it is now empty.
    assert r"'\\?\' + $BfsDir" in script
    assert "-not (Get-ChildItem -LiteralPath $InstallDir -Force)" in script
    # The registry entry goes last, after the check that the files are gone.
    assert script.index("if (Test-Path -LiteralPath $BfsDir)") < script.index("Remove-Item -LiteralPath $Key")


@pytest.mark.unit
def test_dir_size_kb_sums_files(tmp_path):
    """Test the EstimatedSize measurement."""
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "f.bin").write_bytes(b"x" * 4096)
    (tmp_path / "g.bin").write_bytes(b"x" * 2048)
    assert inst_mod._dir_size_kb(tmp_path) == 6


@pytest.mark.unit
class TestRegisterWindowsApp:
    """_step_register_windows_app writes the uninstaller and the key, never failing the install."""

    def _installer(self, tmp_path):
        installer = _make_installer()
        installer.install_dir = tmp_path
        installer.log = MagicMock()
        (tmp_path / "BFS").mkdir()
        return installer

    def test_writes_a_bom_uninstaller_and_registers_it(self, tmp_path):
        installer = self._installer(tmp_path)
        with patch.object(inst_mod, "_write_uninstall_key") as mock_write:
            installer._step_register_windows_app()
        uninstaller = tmp_path / "BFS" / inst_mod.UNINSTALLER_NAME
        # A BOM, so Windows PowerShell 5.1 reads a non-ASCII install path as UTF-8.
        assert uninstaller.read_bytes().startswith(b"\xef\xbb\xbf")
        values = mock_write.call_args.args[0]
        assert str(uninstaller) in values["UninstallString"]
        assert "Registered: Settings > Apps" in installer.log.call_args.args[0]

    def test_registry_failure_is_logged_not_raised(self, tmp_path):
        installer = self._installer(tmp_path)
        with patch.object(inst_mod, "_write_uninstall_key", side_effect=OSError("access denied")):
            installer._step_register_windows_app()
        assert "could not register BFS2" in installer.log.call_args.args[0]


@pytest.mark.unit
@pytest.mark.parametrize("is_windows", [True, False])
def test_run_all_registers_the_app_only_on_windows(monkeypatch, is_windows):
    """Test that the Settings > Apps step runs on Windows, after the launchers."""
    installer = _make_installer()
    installer.models_path = None
    installer.install_cp3 = False
    lines: list[str] = []
    installer.log = lines.append
    monkeypatch.setattr(inst_mod, "IS_WINDOWS", is_windows)
    for name in (
        "_redirect_uv_dirs_into_install_path",
        "_step_install_uv",
        "_step_clone_repo",
        "_step_create_main_env",
        "_step_install_bfs2",
        "_step_create_launchers",
        "_step_register_windows_app",
        "_step_verify",
        "_print_summary",
    ):
        setattr(installer, name, MagicMock())

    assert installer.run_all() is True

    steps = [line.strip() for line in lines if line.strip().startswith("[")]
    registered = any("Registering BFS2 in Settings > Apps" in s for s in steps)
    assert registered is is_windows
    if is_windows:
        assert [s.split("] ")[1] for s in steps][-3:] == [
            "Creating launch scripts...",
            "Registering BFS2 in Settings > Apps...",
            "Verifying installation...",
        ]
