"""Tests for the Windows retry shim on zarr's local-store writer.

The shim only installs on Windows, so these tests force ``os.name`` and
synthesise WinError-5 ``PermissionError``s in order to exercise the retry logic
on every platform CI runs.
"""

import pytest

zarr_local = pytest.importorskip("zarr.storage._local")

from bfs2.utils import zarr_retry  # noqa: E402


@pytest.fixture(autouse=True)
def _restore_zarr_put():
    """Start each test from the UNWRAPPED writer, and restore whatever was there.

    On Windows the shim is already installed by the time these tests run --
    importing bfs2.postprocessing.omezarr_converter calls install() at module
    import -- so zarr_local._put is the wrapper, not the original. Resetting
    only the _INSTALLED flag would leave the wrapper in place and install()
    would correctly decline to double-wrap, failing the tests on Windows while
    passing on Linux where the import is a no-op.
    """
    entry = zarr_local._put
    pristine = getattr(entry, "_bfs2_original", entry)
    zarr_local._put = pristine
    zarr_retry._INSTALLED = False
    yield
    zarr_local._put = entry
    zarr_retry._INSTALLED = getattr(entry, "_bfs2_retry", False)


def _win_permission_error() -> PermissionError:
    """A PermissionError shaped like the Windows MoveFileEx ACCESS_DENIED case."""
    exc = PermissionError(13, "Access is denied")
    exc.winerror = 5
    return exc


@pytest.mark.unit
def test_install_is_a_noop_off_windows(monkeypatch):
    """Test that the shim declines to patch anything on non-Windows platforms."""
    monkeypatch.setattr("os.name", "posix")
    before = zarr_local._put
    assert zarr_retry.install_zarr_windows_retry() is False
    assert zarr_local._put is before


@pytest.mark.unit
def test_install_patches_on_windows(monkeypatch):
    """Test that the writer is wrapped when os.name reports Windows."""
    monkeypatch.setattr("os.name", "nt")
    before = zarr_local._put
    assert zarr_retry.install_zarr_windows_retry() is True
    assert zarr_local._put is not before
    assert getattr(zarr_local._put, "_bfs2_retry", False) is True


@pytest.mark.unit
def test_install_is_idempotent(monkeypatch):
    """Test that a second install does not wrap the already-wrapped writer."""
    monkeypatch.setattr("os.name", "nt")
    assert zarr_retry.install_zarr_windows_retry() is True
    wrapped = zarr_local._put
    assert zarr_retry.install_zarr_windows_retry() is False
    assert zarr_local._put is wrapped


@pytest.mark.unit
def test_install_declines_to_double_wrap_a_foreign_patch(monkeypatch):
    """Test that an already-marked writer is left alone even on a fresh install."""
    monkeypatch.setattr("os.name", "nt")

    def already_wrapped(path, value, exclusive=False):
        return 0

    already_wrapped._bfs2_retry = True
    monkeypatch.setattr(zarr_local, "_put", already_wrapped)
    assert zarr_retry.install_zarr_windows_retry() is False
    assert zarr_local._put is already_wrapped


@pytest.mark.unit
def test_retries_winerror_5_then_succeeds(monkeypatch):
    """Test that a destination locked for a few attempts is retried, not surfaced."""
    monkeypatch.setattr("os.name", "nt")
    calls = {"n": 0}

    def flaky(path, value, exclusive=False):
        calls["n"] += 1
        if calls["n"] < 3:
            raise _win_permission_error()
        return 42

    monkeypatch.setattr(zarr_local, "_put", flaky)
    zarr_retry.install_zarr_windows_retry(attempts=10, delay=0)
    assert zarr_local._put("p", b"v") == 42
    assert calls["n"] == 3


@pytest.mark.unit
def test_gives_up_after_the_attempt_budget(monkeypatch):
    """Test that a permanently locked destination raises rather than hanging."""
    monkeypatch.setattr("os.name", "nt")
    calls = {"n": 0}

    def always_locked(path, value, exclusive=False):
        calls["n"] += 1
        raise _win_permission_error()

    monkeypatch.setattr(zarr_local, "_put", always_locked)
    zarr_retry.install_zarr_windows_retry(attempts=4, delay=0)
    with pytest.raises(PermissionError):
        zarr_local._put("p", b"v")
    assert calls["n"] == 4


@pytest.mark.unit
def test_other_permission_errors_are_not_retried(monkeypatch):
    """Test that a real ACL denial surfaces immediately instead of burning the budget."""
    monkeypatch.setattr("os.name", "nt")
    calls = {"n": 0}

    def acl_denied(path, value, exclusive=False):
        calls["n"] += 1
        exc = PermissionError(13, "Permission denied")
        exc.winerror = 1920  # ERROR_CANT_ACCESS_FILE, not the rename race
        raise exc

    monkeypatch.setattr(zarr_local, "_put", acl_denied)
    zarr_retry.install_zarr_windows_retry(attempts=10, delay=0)
    with pytest.raises(PermissionError):
        zarr_local._put("p", b"v")
    assert calls["n"] == 1, "a non-WinError-5 PermissionError must not be retried"


@pytest.mark.unit
def test_exclusive_flag_is_forwarded(monkeypatch):
    """Test that set_if_not_exists' exclusive=True reaches the wrapped writer."""
    monkeypatch.setattr("os.name", "nt")
    seen = {}

    def capture(path, value, exclusive=False):
        seen["exclusive"] = exclusive
        return 0

    monkeypatch.setattr(zarr_local, "_put", capture)
    zarr_retry.install_zarr_windows_retry(attempts=2, delay=0)
    zarr_local._put("p", b"v", exclusive=True)
    assert seen["exclusive"] is True


@pytest.mark.unit
def test_forwards_zarr_31_start_keyword(monkeypatch):
    """Test that zarr 3.1's ``start=`` partial write reaches the writer intact.

    zarr 3.1.x is ``_put(path, value, start=None, exclusive=False)`` and drives
    ``LocalStore.set_partial_values`` through it; 3.2+ dropped ``start``. A
    wrapper that restated the 3.2 signature would raise TypeError here.
    """
    monkeypatch.setattr("os.name", "nt")
    seen = {}

    def zarr31_put(path, value, start=None, exclusive=False):
        seen.update(path=path, value=value, start=start, exclusive=exclusive)
        return 7

    monkeypatch.setattr(zarr_local, "_put", zarr31_put)
    zarr_retry.install_zarr_windows_retry(attempts=2, delay=0)
    assert zarr_local._put("p", b"v", start=5) == 7
    assert seen == {"path": "p", "value": b"v", "start": 5, "exclusive": False}


@pytest.mark.unit
def test_positional_start_is_not_rebound_to_exclusive(monkeypatch):
    """Test that a positional third argument stays ``start`` and never becomes ``exclusive``.

    Binding a positional ``start`` to ``exclusive`` would flip an ordinary
    partial write into an exclusive one, which fails with FileExistsError on an
    existing target rather than replacing it.
    """
    monkeypatch.setattr("os.name", "nt")
    seen = {}

    def zarr31_put(path, value, start=None, exclusive=False):
        seen.update(start=start, exclusive=exclusive)
        return 0

    monkeypatch.setattr(zarr_local, "_put", zarr31_put)
    zarr_retry.install_zarr_windows_retry(attempts=2, delay=0)
    zarr_local._put("p", b"v", 5)
    assert seen["start"] == 5
    assert seen["exclusive"] is False, "positional start must not bind to exclusive"


@pytest.mark.unit
def test_retry_preserves_all_arguments_across_attempts(monkeypatch):
    """Test that a retried call re-sends the same arguments, not a normalised subset."""
    monkeypatch.setattr("os.name", "nt")
    calls = []

    def flaky(path, value, start=None, exclusive=False):
        calls.append((path, value, start, exclusive))
        if len(calls) < 3:
            raise _win_permission_error()
        return 1

    monkeypatch.setattr(zarr_local, "_put", flaky)
    zarr_retry.install_zarr_windows_retry(attempts=5, delay=0)
    assert zarr_local._put("p", b"v", start=9, exclusive=True) == 1
    assert calls == [("p", b"v", 9, True)] * 3
