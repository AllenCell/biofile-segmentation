"""Tests for bfs2/utils/path_utils.py."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from bfs2.utils.path_utils import (
    ensure_path_exists,
    find_files,
    get_common_path_prefix,
    get_path_extension,
    get_path_extensions,
    get_path_name,
    get_path_parent,
    get_path_stem,
    is_absolute_path,
    is_unc_path,
    is_url_path,
    is_windows_path,
    is_zarr_staging_path,
    join_paths,
    normalize_path,
    path_relative_to,
    path_to_str,
    safe_glob,
    safe_iglob,
    safe_is_dir,
    safe_is_file,
    safe_mkdir,
    safe_path_exists,
    sanitize_filename,
    scene_stem,
    str_to_path,
    to_native_path,
    to_posix_path,
    win_safe_path,
)

# ============================================================================
# Path Detection
# ============================================================================


class TestIsUncPath:
    @pytest.mark.unit
    def test_is_unc_path_backslash_prefix_returns_true(self):
        assert is_unc_path(r"\\server\share\file.txt") is True

    @pytest.mark.unit
    def test_is_unc_path_forward_slash_prefix_returns_true(self):
        assert is_unc_path("//server/share/file.txt") is True

    @pytest.mark.unit
    def test_is_unc_path_regular_path_returns_false(self):
        assert is_unc_path("/home/user/file.txt") is False

    @pytest.mark.unit
    def test_is_unc_path_windows_drive_returns_false(self):
        assert is_unc_path("C:\\Users\\file.txt") is False

    @pytest.mark.unit
    def test_is_unc_path_accepts_path_object(self):
        assert is_unc_path(Path("//server/share")) is True


class TestIsZarrStagingPath:
    @pytest.mark.unit
    def test_is_zarr_staging_path_staging_directory_returns_true(self):
        assert is_zarr_staging_path("out/.Position_S9.zarr.incomplete-deadbeef") is True

    @pytest.mark.unit
    def test_is_zarr_staging_path_store_nested_in_staging_returns_true(self):
        # The dot prefix hides the staging directory but not the store inside it
        # from a `**/*.zarr` glob — this is the case the scanners have to catch.
        assert is_zarr_staging_path(Path(".Position_S9.zarr.incomplete-deadbeef/Position_S9.zarr")) is True

    @pytest.mark.unit
    def test_is_zarr_staging_path_published_store_returns_false(self):
        assert is_zarr_staging_path("out/Position_S0.zarr") is False

    @pytest.mark.unit
    def test_is_zarr_staging_path_hidden_but_not_staging_returns_false(self):
        assert is_zarr_staging_path("out/.hidden/Position_S0.zarr") is False

    @pytest.mark.unit
    def test_is_zarr_staging_path_published_name_containing_the_token_returns_false(self):
        # Substring matching would hide a real output whose own name happens to
        # carry the token; only the whole staging directory name may match.
        assert is_zarr_staging_path("out/my.zarr.incomplete-run.zarr") is False
        assert is_zarr_staging_path("out/.my.zarr.incomplete-notahex.zarr") is False


class TestIsWindowsPath:
    @pytest.mark.unit
    def test_is_windows_path_drive_letter_backslash_returns_true(self):
        assert is_windows_path("C:\\Users\\file.txt") is True

    @pytest.mark.unit
    def test_is_windows_path_drive_letter_forward_slash_returns_true(self):
        assert is_windows_path("D:/Documents/file.txt") is True

    @pytest.mark.unit
    def test_is_windows_path_unc_returns_true(self):
        assert is_windows_path(r"\\server\share") is True

    @pytest.mark.unit
    def test_is_windows_path_unix_path_returns_false(self):
        assert is_windows_path("/home/user/file.txt") is False

    @pytest.mark.unit
    def test_is_windows_path_relative_returns_false(self):
        assert is_windows_path("relative/path") is False

    @pytest.mark.unit
    def test_is_windows_path_short_string_returns_false(self):
        assert is_windows_path("a") is False

    @pytest.mark.unit
    def test_is_windows_path_colon_no_alpha_returns_false(self):
        assert is_windows_path("1:foo") is False


class TestIsUrlPath:
    @pytest.mark.unit
    def test_is_url_path_http_returns_true(self):
        assert is_url_path("http://example.com/file.txt") is True

    @pytest.mark.unit
    def test_is_url_path_https_returns_true(self):
        assert is_url_path("https://example.com/file.txt") is True

    @pytest.mark.unit
    def test_is_url_path_s3_returns_true(self):
        assert is_url_path("s3://bucket/key") is True

    @pytest.mark.unit
    def test_is_url_path_gs_returns_true(self):
        assert is_url_path("gs://bucket/object") is True

    @pytest.mark.unit
    def test_is_url_path_regular_path_returns_false(self):
        assert is_url_path("/home/user/file.txt") is False

    @pytest.mark.unit
    def test_is_url_path_windows_path_returns_false(self):
        # C:\ should NOT match as URL - the regex requires ://
        assert is_url_path("C:\\Users") is False


class TestIsAbsolutePath:
    @pytest.mark.unit
    def test_is_absolute_path_unix_returns_true(self):
        assert is_absolute_path("/home/user") is True

    @pytest.mark.unit
    def test_is_absolute_path_windows_drive_returns_true(self):
        assert is_absolute_path("C:\\Users") is True

    @pytest.mark.unit
    def test_is_absolute_path_unc_returns_true(self):
        assert is_absolute_path(r"\\server\share") is True

    @pytest.mark.unit
    def test_is_absolute_path_url_returns_true(self):
        assert is_absolute_path("http://example.com") is True

    @pytest.mark.unit
    def test_is_absolute_path_relative_returns_false(self):
        assert is_absolute_path("relative/path") is False

    @pytest.mark.unit
    def test_is_absolute_path_empty_returns_false(self):
        assert is_absolute_path("") is False


# ============================================================================
# Path Normalization
# ============================================================================


class TestNormalizePath:
    @pytest.mark.unit
    def test_normalize_path_empty_returns_empty(self):
        assert normalize_path("") == ""

    @pytest.mark.unit
    def test_normalize_path_url_unchanged(self):
        url = "http://example.com/path/to/file"
        assert normalize_path(url) == url

    @pytest.mark.unit
    def test_normalize_path_windows_to_posix(self):
        result = normalize_path("C:\\Users\\file.txt", to_posix=True)
        assert result == "C:/Users/file.txt"

    @pytest.mark.unit
    def test_normalize_path_unc_to_posix(self):
        result = normalize_path(r"\\server\share\file", to_posix=True)
        assert result.startswith("//")
        assert "\\" not in result

    @pytest.mark.unit
    def test_normalize_path_accepts_path_object(self):
        result = normalize_path(Path("/home/user/file.txt"))
        assert isinstance(result, str)


class TestToPosixPath:
    @pytest.mark.unit
    def test_to_posix_path_backslashes_converted(self):
        assert to_posix_path("C:\\Users\\file.txt") == "C:/Users/file.txt"

    @pytest.mark.unit
    def test_to_posix_path_unix_unchanged(self):
        result = to_posix_path("/home/user/file.txt")
        assert result == "/home/user/file.txt" or (os.name == "nt" and "\\" in result)


class TestToNativePath:
    @pytest.mark.unit
    def test_to_native_path_empty_returns_empty(self):
        assert to_native_path("") == ""

    @pytest.mark.unit
    def test_to_native_path_url_unchanged(self):
        url = "https://example.com/path"
        assert to_native_path(url) == url

    @pytest.mark.unit
    def test_to_native_path_converts_backslashes_on_linux(self):
        result = to_native_path("some\\path\\file.txt")
        # On Linux forward slashes, on Windows backslashes
        assert result == str(Path("some/path/file.txt"))


# ============================================================================
# Safe Path Operations
# ============================================================================


class TestSafePathExists:
    @pytest.mark.unit
    def test_safe_path_exists_empty_returns_false(self):
        assert safe_path_exists("") is False

    @pytest.mark.unit
    def test_safe_path_exists_url_returns_false(self):
        assert safe_path_exists("http://example.com") is False

    @pytest.mark.unit
    def test_safe_path_exists_existing_dir_returns_true(self, tmp_path):
        assert safe_path_exists(str(tmp_path)) is True

    @pytest.mark.unit
    def test_safe_path_exists_existing_file_returns_true(self, tmp_path):
        f = tmp_path / "test.txt"
        f.write_text("hello")
        assert safe_path_exists(str(f)) is True

    @pytest.mark.unit
    def test_safe_path_exists_nonexistent_returns_false(self, tmp_path):
        assert safe_path_exists(str(tmp_path / "nope.txt")) is False

    @pytest.mark.unit
    def test_safe_path_exists_long_windows_path_uses_extended_prefix(self, monkeypatch):
        r"""Regression: post-write validation must succeed for Windows paths over MAX_PATH.

        ``tifffile.imwrite`` writes via ``win_safe_path`` (which adds the ``\\?\`` prefix
        for paths >250 chars). The validation step must perform existence checks against
        the same prefixed form, otherwise os/pathlib silently report "missing" for files
        that were just written successfully.
        """
        import bfs2.utils.path_utils as path_utils

        # Simulate Windows.
        monkeypatch.setattr(path_utils.os, "name", "nt")
        # Bypass platform-dependent abspath (avoids POSIX vs NT divergence in the test).
        monkeypatch.setattr(path_utils.os.path, "abspath", lambda p: p)

        long_path = "C:\\very\\long\\" + "x" * 300 + "\\file.tif"
        received: list[str] = []

        def fake_exists(p: str) -> bool:
            received.append(p)
            # Mimic Windows: only the extended-length form resolves past MAX_PATH.
            return p.startswith("\\\\?\\")

        monkeypatch.setattr(path_utils.os.path, "exists", fake_exists)
        assert safe_path_exists(long_path) is True
        assert received, "os.path.exists was never called"
        assert received[-1].startswith("\\\\?\\"), (
            f"safe_path_exists must route long Windows paths through win_safe_path; got {received[-1]!r}"
        )

    @pytest.mark.unit
    def test_safe_path_exists_long_unc_path_uses_extended_unc_prefix(self, monkeypatch):
        r"""Long UNC paths must be wrapped with ``\\?\UNC\`` for Win32 file APIs."""
        import bfs2.utils.path_utils as path_utils

        monkeypatch.setattr(path_utils.os, "name", "nt")
        monkeypatch.setattr(path_utils.os.path, "abspath", lambda p: p)

        long_unc = "\\\\server\\share\\" + "y" * 300 + "\\file.tif"
        received: list[str] = []

        def fake_exists(p: str) -> bool:
            received.append(p)
            return p.startswith("\\\\?\\UNC\\")

        monkeypatch.setattr(path_utils.os.path, "exists", fake_exists)
        assert safe_path_exists(long_unc) is True
        assert received[-1].startswith("\\\\?\\UNC\\"), (
            f"safe_path_exists must use the UNC extended-length form; got {received[-1]!r}"
        )


class TestSafeIsDir:
    @pytest.mark.unit
    def test_safe_is_dir_empty_returns_false(self):
        assert safe_is_dir("") is False

    @pytest.mark.unit
    def test_safe_is_dir_url_returns_false(self):
        assert safe_is_dir("http://example.com") is False

    @pytest.mark.unit
    def test_safe_is_dir_existing_dir_returns_true(self, tmp_path):
        assert safe_is_dir(str(tmp_path)) is True

    @pytest.mark.unit
    def test_safe_is_dir_file_returns_false(self, tmp_path):
        f = tmp_path / "test.txt"
        f.write_text("hello")
        assert safe_is_dir(str(f)) is False


class TestSafeIsFile:
    @pytest.mark.unit
    def test_safe_is_file_empty_returns_false(self):
        assert safe_is_file("") is False

    @pytest.mark.unit
    def test_safe_is_file_url_returns_false(self):
        assert safe_is_file("s3://bucket/key") is False

    @pytest.mark.unit
    def test_safe_is_file_existing_file_returns_true(self, tmp_path):
        f = tmp_path / "test.txt"
        f.write_text("hello")
        assert safe_is_file(str(f)) is True

    @pytest.mark.unit
    def test_safe_is_file_dir_returns_false(self, tmp_path):
        assert safe_is_file(str(tmp_path)) is False


class TestSafeMkdir:
    @pytest.mark.unit
    def test_safe_mkdir_empty_returns_false(self):
        assert safe_mkdir("") is False

    @pytest.mark.unit
    def test_safe_mkdir_creates_directory(self, tmp_path):
        new_dir = tmp_path / "new_dir"
        assert safe_mkdir(str(new_dir)) is True
        assert new_dir.is_dir()

    @pytest.mark.unit
    def test_safe_mkdir_creates_nested_directories(self, tmp_path):
        nested = tmp_path / "a" / "b" / "c"
        assert safe_mkdir(str(nested)) is True
        assert nested.is_dir()

    @pytest.mark.unit
    def test_safe_mkdir_existing_dir_returns_true(self, tmp_path):
        assert safe_mkdir(str(tmp_path)) is True


# ============================================================================
# Glob Operations
# ============================================================================


class TestSafeGlob:
    @pytest.mark.unit
    def test_safe_glob_finds_files(self, tmp_path):
        (tmp_path / "a.txt").write_text("a")
        (tmp_path / "b.txt").write_text("b")
        (tmp_path / "c.py").write_text("c")
        results = safe_glob("*.txt", root_dir=tmp_path)
        assert len(results) == 2
        names = [Path(r).name for r in results]
        assert "a.txt" in names
        assert "b.txt" in names

    @pytest.mark.unit
    def test_safe_glob_recursive(self, tmp_path):
        sub = tmp_path / "sub"
        sub.mkdir()
        (tmp_path / "top.txt").write_text("top")
        (sub / "nested.txt").write_text("nested")
        results = safe_glob("**/*.txt", root_dir=tmp_path, recursive=True)
        names = [Path(r).name for r in results]
        assert "top.txt" in names
        assert "nested.txt" in names

    @pytest.mark.unit
    def test_safe_glob_no_match_returns_empty(self, tmp_path):
        results = safe_glob("*.xyz", root_dir=tmp_path)
        assert results == []

    @pytest.mark.unit
    def test_safe_glob_no_root_dir(self, tmp_path):
        # Without root_dir, uses pattern directly
        results = safe_glob(str(tmp_path / "*.nonexistent"))
        assert results == []


class TestSafeIglob:
    @pytest.mark.unit
    def test_safe_iglob_returns_iterator(self, tmp_path):
        (tmp_path / "a.txt").write_text("a")
        (tmp_path / "b.txt").write_text("b")
        results = list(safe_iglob("*.txt", root_dir=tmp_path))
        assert len(results) == 2

    @pytest.mark.unit
    def test_safe_iglob_no_match_returns_empty(self, tmp_path):
        results = list(safe_iglob("*.xyz", root_dir=tmp_path))
        assert results == []


# ============================================================================
# Path Component Extraction
# ============================================================================


class TestGetPathStem:
    @pytest.mark.unit
    def test_get_path_stem_simple_file(self):
        assert get_path_stem("/home/user/file.txt") == "file"

    @pytest.mark.unit
    def test_get_path_stem_compound_extension(self):
        assert get_path_stem("C:\\Users\\file.tar.gz") == "file.tar"

    @pytest.mark.unit
    def test_get_path_stem_no_extension(self):
        assert get_path_stem("/home/user/README") == "README"

    @pytest.mark.unit
    def test_get_path_stem_url(self):
        assert get_path_stem("http://example.com/path/file.txt") == "file"

    @pytest.mark.unit
    def test_get_path_stem_empty_returns_empty(self):
        assert get_path_stem("") == ""


class TestSceneStem:
    """scene_stem is the single namer shared by producer + consumers."""

    @pytest.mark.unit
    def test_local_ome_zarr_keeps_infix(self):
        # Local OME inputs keep '.ome' (folder is fused.ome_S0).
        assert scene_stem("/proj/preprocessed/fused.ome.zarr") == "fused.ome"

    @pytest.mark.unit
    def test_local_ome_tif_keeps_infix(self):
        assert scene_stem("/data/sample.ome.tif") == "sample.ome"

    @pytest.mark.unit
    def test_local_czi_unchanged(self):
        assert scene_stem("/data/sample.czi") == "sample"

    @pytest.mark.unit
    def test_local_czi_long_name(self):
        p = "/long/dir/3500007355_20250509_20X_Timelapse.czi"
        assert scene_stem(p) == "3500007355_20250509_20X_Timelapse"

    @pytest.mark.unit
    def test_url_ome_zarr_strips_infix(self):
        # URL inputs strip '.ome' to match extract_scenes_to_tiff's URL branch.
        url = "https://allencell.s3.amazonaws.com/aics/3500006256_19_raw_converted.ome.zarr"
        assert scene_stem(url) == "3500006256_19_raw_converted"

    @pytest.mark.unit
    def test_url_mid_name_ome_not_mangled(self):
        # Regression guard (URL twin of test_mid_name_ome_not_mangled): only a
        # TRAILING '.ome' is stripped, so a mid-name '.ome' token survives —
        # keeping the URL branch symmetric with the local Path.stem branch.
        assert scene_stem("https://host/bucket/my.ome.experiment.zarr") == "my.ome.experiment"

    @pytest.mark.unit
    def test_windows_unc_path_on_posix(self):
        # A Windows UNC path loaded on POSIX: backslashes normalized first.
        assert scene_stem("\\\\allen\\programs\\data\\movie.czi") == "movie"

    @pytest.mark.unit
    def test_mid_name_ome_not_mangled(self):
        # Regression guard: the old global .replace(".ome","") would mangle a
        # mid-name '.ome' token. Local Path.stem removes only the final suffix.
        assert scene_stem("/data/my.ome.experiment.tif") == "my.ome.experiment"


class TestGetPathName:
    @pytest.mark.unit
    def test_get_path_name_simple(self):
        assert get_path_name("/home/user/file.txt") == "file.txt"

    @pytest.mark.unit
    def test_get_path_name_windows(self):
        assert get_path_name("C:\\Users\\docs\\report.pdf") == "report.pdf"

    @pytest.mark.unit
    def test_get_path_name_url(self):
        assert get_path_name("http://example.com/data/file.csv") == "file.csv"

    @pytest.mark.unit
    def test_get_path_name_trailing_slash(self):
        assert get_path_name("/home/user/dir/") == "dir"

    @pytest.mark.unit
    def test_get_path_name_empty_returns_empty(self):
        assert get_path_name("") == ""


class TestGetPathParent:
    @pytest.mark.unit
    def test_get_path_parent_unix(self):
        result = get_path_parent("/home/user/file.txt")
        assert result.replace("\\", "/") == "/home/user"

    @pytest.mark.unit
    def test_get_path_parent_windows(self):
        result = get_path_parent("C:\\Users\\docs\\file.txt")
        assert result.replace("\\", "/") == "C:/Users/docs"

    @pytest.mark.unit
    def test_get_path_parent_url(self):
        result = get_path_parent("http://example.com/path/file.txt")
        assert result == "http://example.com/path"

    @pytest.mark.unit
    def test_get_path_parent_empty_returns_empty(self):
        assert get_path_parent("") == ""

    @pytest.mark.unit
    def test_get_path_parent_no_parent_returns_empty(self):
        assert get_path_parent("file.txt") == ""


class TestGetPathExtension:
    @pytest.mark.unit
    def test_get_path_extension_simple(self):
        assert get_path_extension("/home/user/file.txt") == ".txt"

    @pytest.mark.unit
    def test_get_path_extension_compound_returns_last(self):
        assert get_path_extension("file.tar.gz") == ".gz"

    @pytest.mark.unit
    def test_get_path_extension_no_extension_returns_empty(self):
        assert get_path_extension("README") == ""

    @pytest.mark.unit
    def test_get_path_extension_empty_returns_empty(self):
        assert get_path_extension("") == ""


class TestGetPathExtensions:
    @pytest.mark.unit
    def test_get_path_extensions_compound(self):
        assert get_path_extensions("file.tar.gz") == ".tar.gz"

    @pytest.mark.unit
    def test_get_path_extensions_ome_tiff(self):
        assert get_path_extensions("image.ome.tiff") == ".ome.tiff"

    @pytest.mark.unit
    def test_get_path_extensions_single(self):
        assert get_path_extensions("file.txt") == ".txt"

    @pytest.mark.unit
    def test_get_path_extensions_none_returns_empty(self):
        assert get_path_extensions("README") == ""

    @pytest.mark.unit
    def test_get_path_extensions_full_path(self):
        assert get_path_extensions("/home/user/file.ome.tiff") == ".ome.tiff"


# ============================================================================
# Path Construction
# ============================================================================


class TestJoinPaths:
    @pytest.mark.unit
    def test_join_paths_unix(self):
        result = join_paths("/home/user", "docs", "file.txt")
        assert result == str(Path("/home/user/docs/file.txt"))

    @pytest.mark.unit
    def test_join_paths_empty_returns_empty(self):
        assert join_paths() == ""

    @pytest.mark.unit
    def test_join_paths_filters_empty_parts(self):
        result = join_paths("/home", "", "file.txt")
        assert "file.txt" in result

    @pytest.mark.unit
    def test_join_paths_url(self):
        result = join_paths("http://example.com", "path", "file.txt")
        assert result == "http://example.com/path/file.txt"

    @pytest.mark.unit
    def test_join_paths_url_strips_trailing_slash(self):
        result = join_paths("http://example.com/", "file.txt")
        assert result == "http://example.com/file.txt"

    @pytest.mark.unit
    def test_join_paths_windows_on_linux(self):
        result = join_paths("C:\\Users", "docs", "file.txt")
        # On Linux, should normalize to forward slashes
        assert "file.txt" in result
        assert "docs" in result


class TestPathRelativeTo:
    @pytest.mark.unit
    def test_path_relative_to_simple(self):
        # Use tmp_path-style paths that work on both platforms
        if os.name == "nt":
            result = path_relative_to("C:\\Users\\me\\docs\\file.txt", "C:\\Users\\me")
        else:
            result = path_relative_to("/home/user/docs/file.txt", "/home/user")
        assert result.replace("\\", "/") == "docs/file.txt"

    @pytest.mark.unit
    def test_path_relative_to_same_path_returns_dot(self):
        result = path_relative_to("/home/user", "/home/user")
        assert result == "."

    @pytest.mark.unit
    def test_path_relative_to_unrelated_returns_original(self):
        result = path_relative_to("/other/path", "/home/user")
        assert result == "/other/path"

    @pytest.mark.unit
    def test_path_relative_to_trailing_slash_on_base(self):
        if os.name == "nt":
            result = path_relative_to("C:\\Users\\me\\file.txt", "C:\\Users\\me\\")
        else:
            result = path_relative_to("/home/user/file.txt", "/home/user/")
        assert result.replace("\\", "/") == "file.txt"


# ============================================================================
# Path Conversion Utilities
# ============================================================================


class TestPathToStr:
    @pytest.mark.unit
    def test_path_to_str_none_returns_empty(self):
        assert path_to_str(None) == ""

    @pytest.mark.unit
    def test_path_to_str_string_unchanged(self):
        assert path_to_str("/home/user") == "/home/user"

    @pytest.mark.unit
    def test_path_to_str_path_object(self):
        result = path_to_str(Path("/home/user"))
        assert result.replace("\\", "/") == "/home/user"


class TestStrToPath:
    @pytest.mark.unit
    def test_str_to_path_none_returns_none(self):
        assert str_to_path(None) is None

    @pytest.mark.unit
    def test_str_to_path_empty_returns_none(self):
        assert str_to_path("") is None

    @pytest.mark.unit
    def test_str_to_path_valid_returns_path(self):
        result = str_to_path("/home/user/file.txt")
        assert isinstance(result, Path)
        assert str(result).replace("\\", "/") == "/home/user/file.txt"


class TestSanitizeFilename:
    @pytest.mark.unit
    def test_sanitize_filename_removes_invalid_chars(self):
        result = sanitize_filename('file<>:"/\\|?*.txt')
        assert "<" not in result
        assert ">" not in result
        assert ":" not in result
        assert '"' not in result
        assert "\\" not in result
        assert "|" not in result
        assert "?" not in result
        assert "*" not in result

    @pytest.mark.unit
    def test_sanitize_filename_replaces_with_underscore(self):
        result = sanitize_filename("file:name.txt")
        assert result == "file_name.txt"

    @pytest.mark.unit
    def test_sanitize_filename_strips_dots_and_spaces(self):
        result = sanitize_filename("  .filename. ")
        assert result == "filename"

    @pytest.mark.unit
    def test_sanitize_filename_empty_becomes_underscore(self):
        result = sanitize_filename("...")
        assert result == "_"

    @pytest.mark.unit
    def test_sanitize_filename_removes_control_chars(self):
        result = sanitize_filename("file\x00name\x1f.txt")
        assert "\x00" not in result
        assert "\x1f" not in result

    @pytest.mark.unit
    def test_sanitize_filename_valid_name_unchanged(self):
        assert sanitize_filename("valid_file-name.txt") == "valid_file-name.txt"


# ============================================================================
# Convenience Functions
# ============================================================================


class TestEnsurePathExists:
    @pytest.mark.unit
    def test_ensure_path_exists_creates_directory(self, tmp_path):
        new_dir = tmp_path / "new" / "nested"
        result = ensure_path_exists(new_dir)
        assert result == new_dir
        assert new_dir.is_dir()

    @pytest.mark.unit
    def test_ensure_path_exists_existing_dir_succeeds(self, tmp_path):
        result = ensure_path_exists(tmp_path)
        assert result == tmp_path

    @pytest.mark.unit
    def test_ensure_path_exists_returns_path_object(self, tmp_path):
        result = ensure_path_exists(str(tmp_path / "dir"))
        assert isinstance(result, Path)


class TestFindFiles:
    @pytest.mark.unit
    def test_find_files_matches_pattern(self, tmp_path):
        (tmp_path / "a.txt").write_text("a")
        (tmp_path / "b.txt").write_text("b")
        (tmp_path / "c.py").write_text("c")
        results = find_files(tmp_path, "*.txt")
        names = [r.name for r in results]
        assert len(names) == 2
        assert "a.txt" in names
        assert "b.txt" in names

    @pytest.mark.unit
    def test_find_files_recursive(self, tmp_path):
        sub = tmp_path / "sub"
        sub.mkdir()
        (tmp_path / "top.txt").write_text("top")
        (sub / "nested.txt").write_text("nested")
        results = find_files(tmp_path, "*.txt", recursive=True)
        names = [r.name for r in results]
        assert "top.txt" in names
        assert "nested.txt" in names

    @pytest.mark.unit
    def test_find_files_excludes_directories(self, tmp_path):
        (tmp_path / "not_a_file.txt").mkdir()
        (tmp_path / "real_file.txt").write_text("data")
        results = find_files(tmp_path, "*.txt")
        names = [r.name for r in results]
        assert "real_file.txt" in names
        assert "not_a_file.txt" not in names

    @pytest.mark.unit
    def test_find_files_no_match_returns_empty(self, tmp_path):
        assert find_files(tmp_path, "*.xyz") == []

    @pytest.mark.unit
    def test_find_files_returns_path_objects(self, tmp_path):
        (tmp_path / "file.txt").write_text("data")
        results = find_files(tmp_path, "*.txt")
        assert all(isinstance(r, Path) for r in results)


class TestGetCommonPathPrefix:
    @pytest.mark.unit
    def test_get_common_path_prefix_empty_returns_empty(self):
        assert get_common_path_prefix([]) == ""

    @pytest.mark.unit
    def test_get_common_path_prefix_single_returns_parent(self):
        result = get_common_path_prefix(["/home/user/file.txt"])
        assert result.replace("\\", "/") == "/home/user"

    @pytest.mark.unit
    def test_get_common_path_prefix_shared_base(self, tmp_path):
        a = tmp_path / "a.txt"
        b = tmp_path / "b.txt"
        a.touch()
        b.touch()
        result = get_common_path_prefix([str(a), str(b)])
        assert result == str(tmp_path)

    @pytest.mark.unit
    def test_get_common_path_prefix_nested(self, tmp_path):
        docs = tmp_path / "docs"
        sub = docs / "sub"
        sub.mkdir(parents=True)
        paths = [
            str(docs / "a.txt"),
            str(sub / "b.txt"),
            str(docs / "c.txt"),
        ]
        result = get_common_path_prefix(paths)
        assert result == str(docs)

    @pytest.mark.unit
    def test_get_common_path_prefix_no_common(self):
        paths = ["/home/user/file.txt", "/var/log/syslog"]
        result = get_common_path_prefix(paths)
        # Common prefix is "" (root is empty string after split)
        assert result is not None


# ============================================================================
# Windows extended-length path helper
# ============================================================================


class TestWinSafePath:
    @pytest.mark.unit
    def test_win_safe_path_short_path_unchanged(self):
        short = "C:\\Users\\foo\\bar.tif"
        assert win_safe_path(short) == short
        assert win_safe_path(Path(short)) == short

    @pytest.mark.unit
    def test_win_safe_path_long_path_unchanged_on_posix(self, monkeypatch):
        monkeypatch.setattr(os, "name", "posix")
        long_path = "/" + "a" * 270 + "/f.tif"
        assert win_safe_path(long_path) == long_path

    @pytest.mark.unit
    def test_win_safe_path_long_path_prefixed_on_windows(self, monkeypatch):
        monkeypatch.setattr(os, "name", "nt")
        long_path = "C:\\" + "a" * 270 + "\\f.tif"
        result = win_safe_path(long_path)
        assert result.startswith("\\\\?\\")
        assert result.endswith("\\f.tif")
        assert len(result) > 250

    @pytest.mark.unit
    def test_win_safe_path_already_prefixed_is_idempotent(self, monkeypatch):
        monkeypatch.setattr(os, "name", "nt")
        prefixed = "\\\\?\\C:\\" + "a" * 270 + "\\f.tif"
        assert win_safe_path(prefixed) == prefixed

    @pytest.mark.unit
    def test_win_safe_path_unc_long_path_uses_unc_prefix(self, monkeypatch):
        monkeypatch.setattr(os, "name", "nt")
        # Mock abspath to identity so the UNC input is preserved verbatim;
        # POSIX abspath would otherwise prepend cwd and lose the leading \\.
        monkeypatch.setattr(os.path, "abspath", lambda x: str(x))
        unc = "\\\\server\\share\\" + "a" * 270 + "\\f.tif"
        result = win_safe_path(unc)
        # UNC form: \\?\UNC\server\share\... (NOT \\?\\\server\share\...)
        assert result.startswith("\\\\?\\UNC\\")
        assert "server\\share" in result
        assert "\\\\?\\\\" not in result  # guard against the broken \\?\\\ form
        assert len(result) > 250

    @pytest.mark.unit
    def test_win_safe_path_relative_path_expanded_past_limit(self, monkeypatch):
        # Short input that abspath expands past the 250-char threshold should
        # still get the prefix — the check runs on the absolute form.
        monkeypatch.setattr(os, "name", "nt")
        deep_cwd = "C:\\very\\deep\\base\\" + "a" * 250
        monkeypatch.setattr(os.path, "abspath", lambda x, _base=deep_cwd: _base + "\\" + str(x))
        result = win_safe_path("short.tif")
        assert result.startswith("\\\\?\\")
        assert result.endswith("\\short.tif")
        assert len(result) > 250

    @pytest.mark.unit
    def test_win_safe_path_short_absolute_path_on_windows_unchanged(self, monkeypatch):
        # Absolute Windows path under the threshold should pass through.
        monkeypatch.setattr(os, "name", "nt")
        monkeypatch.setattr(os.path, "abspath", lambda x: str(x))
        short_abs = "C:\\Users\\foo\\bar.tif"
        assert win_safe_path(short_abs) == short_abs
