"""
Subprocess entry point for the interactive Data Viewer.

Run as ``python -m bfs2.ui.dashboard.launch --project-root ... --mask-dirs ...``.
Builds the DuckDB store + Dash app, serves it on a free localhost port in a
daemon thread, and opens it in a native pywebview window on the main thread. A
second daemon thread posts heartbeats (advertising the port) and applies
``dashboard_command.json`` instructions (set sources / reload) pushed by the
Streamlit launcher so a single window survives for the whole session.

The argument/command-handling helpers are pure and unit-tested; the server and
window glue is runtime-only (no GUI backend in CI).
"""

from __future__ import annotations

import argparse
import os
import socket
import sys
import threading
import time
from collections.abc import Mapping
from pathlib import Path

from bfs2.analytics.track_data import TrackDataStore, discover_sources
from bfs2.visualization import ipc

from .app import DashboardConfig, build_dash_app, debug_env_enabled, dv_verbose, set_dv_verbose

__all__ = [
    "build_config",
    "debug_sentinel_path",
    "find_free_port",
    "main",
    "parse_args",
    "resolve_debug",
    "resolve_log_dir",
]


class _StoreProxy:
    """Forwards attribute access to a swappable inner store.

    Lets the Dash callbacks hold one stable object while the backing store is
    rebuilt in place when the data on disk changes (reload) or sources change.
    """

    # RLock guards _store so a reload swap can't close the backing store while a
    # Dash callback thread is mid-query against it.
    _store: TrackDataStore

    def __init__(self, store: TrackDataStore) -> None:
        self._lock = threading.RLock()
        self._store = store

    def swap(self, store: TrackDataStore) -> None:
        with self._lock:
            old, self._store = self._store, store
        try:
            old.close()
        except Exception:  # pragma: no cover - best-effort cleanup
            pass

    def __getattr__(self, name):
        # __getattr__ only fires for names not found normally, so the real
        # _lock/_store instance attributes never recurse through here. Use
        # object.__getattribute__ defensively to avoid recursion if unset.
        store = object.__getattribute__(self, "_store")
        attr = getattr(store, name)
        if not callable(attr):
            return attr

        def _wrapped(*args, **kwargs):
            with object.__getattribute__(self, "_lock"):
                return getattr(object.__getattribute__(self, "_store"), name)(*args, **kwargs)

        return _wrapped


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the launcher CLI arguments."""
    parser = argparse.ArgumentParser(description="BFS Data Viewer dashboard")
    parser.add_argument("--project-root", required=True)
    parser.add_argument("--image-dirs", nargs="*", default=[])
    parser.add_argument("--mask-dirs", nargs="*", default=[])
    parser.add_argument("--source-type", default="tif", choices=["tif", "zarr"])
    parser.add_argument("--session-id", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--annotation-mode", action="store_true")
    parser.add_argument("--annotation-classes", default="")
    parser.add_argument("--annotation-save-name", default="annotations")
    parser.add_argument("--annotation-add-timestamp", default="1")
    parser.add_argument("--annotation-file", default="")
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable Dash dev-tools AND verbose Data Viewer callback logging (also enabled by setting BFS_DV_DEBUG=1).",
    )
    return parser.parse_args(argv)


def build_config(args: argparse.Namespace) -> DashboardConfig:
    """Build a :class:`DashboardConfig` from parsed args (pure)."""
    return DashboardConfig(
        project_root=args.project_root,
        session_id=args.session_id,
        source_type=args.source_type,
        image_dirs=list(args.image_dirs),
        mask_dirs=list(args.mask_dirs),
        annotation_mode=bool(args.annotation_mode),
        annotation_classes=args.annotation_classes,
        annotation_save_name=args.annotation_save_name,
        annotation_add_timestamp=args.annotation_add_timestamp not in ("0", "false", "False"),
        annotation_file=args.annotation_file,
    )


def resolve_debug(args: argparse.Namespace, env: dict[str, str] | None = None) -> bool:
    """Resolve the effective debug flag from ``--debug`` OR ``BFS_DV_DEBUG`` (pure)."""
    # A new name: the parameter is dict[str, str] | None and os.environ is
    # os._Environ[str], so reassigning the parameter widens it.
    effective_env: Mapping[str, str] = os.environ if env is None else env
    return bool(getattr(args, "debug", False)) or debug_env_enabled(effective_env.get("BFS_DV_DEBUG"))


def resolve_log_dir(cfg: DashboardConfig) -> Path:
    """Return the ``logs/`` directory the Data Viewer subprocess should write to (pure)."""
    return Path(cfg.project_root) / "logs"


def find_free_port(host: str = "127.0.0.1") -> int:
    """Bind to port 0 to obtain a free TCP port, then release it."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return int(s.getsockname()[1])


def debug_sentinel_path(project_root: str) -> Path:
    """Path of the verbose-toggle sentinel file under the project root (pure)."""
    return Path(project_root) / ".dv_debug"


def _command_loop(
    cfg: DashboardConfig, proxy: _StoreProxy, port: int, stop: threading.Event
) -> None:  # pragma: no cover - runtime glue
    """Post heartbeats and apply dashboard commands until ``stop`` is set.

    Also edge-triggers the verbose-logging toggle off the ``.dv_debug`` sentinel
    file: creating ``<project_root>/.dv_debug`` turns verbose ON, deleting it
    turns it OFF. This is the platform-independent toggle (works regardless of
    whether the spawned console's stdin is a TTY); the optional stdin reader in
    main() is a TTY-only convenience layered on top.
    """
    last_seq = 0
    last_sentinel = debug_sentinel_path(cfg.project_root).exists()
    while not stop.is_set():
        try:
            # Edge-triggered verbose toggle via the .dv_debug sentinel file.
            now_sentinel = debug_sentinel_path(cfg.project_root).exists()
            if now_sentinel != last_sentinel:
                last_sentinel = now_sentinel
                set_dv_verbose(now_sentinel)
            ipc.write_heartbeat(cfg.project_root, cfg.session_id, "dashboard", port=port)
            cmd = ipc.read_command(cfg.project_root, cfg.session_id, "dashboard")
            if ipc.should_apply(cmd, last_seq):
                last_seq = int(cmd.get("seq", 0))
                root = cmd.get("project_root") or cfg.project_root
                try:
                    proxy.swap(TrackDataStore(discover_sources(root)))
                    cfg.project_root = root
                    cfg.source_type = cmd.get("source_type", cfg.source_type)
                    cfg.image_dirs = cmd.get("image_dirs", cfg.image_dirs)
                    cfg.mask_dirs = cmd.get("mask_dirs", cfg.mask_dirs)
                    # Annotation mode is fixed at napari FIRST launch; updating
                    # cfg here only affects a subsequent (re)launch, not an
                    # already-open napari window (a running process can't grow
                    # magicgui widgets over IPC).
                    cfg.annotation_mode = cmd.get("annotation_mode", cfg.annotation_mode)
                    cfg.annotation_classes = cmd.get("annotation_classes", cfg.annotation_classes)
                    cfg.annotation_save_name = cmd.get("annotation_save_name", cfg.annotation_save_name)
                    cfg.annotation_add_timestamp = cmd.get("annotation_add_timestamp", cfg.annotation_add_timestamp)
                    cfg.annotation_file = cmd.get("annotation_file", cfg.annotation_file)
                except Exception as exc:
                    print(f"[BFS Data Viewer] reload failed: {exc}")
        except Exception as exc:
            print(f"[BFS Data Viewer] command loop error: {exc}")
        stop.wait(0.25)


def _stdin_toggle_loop(stop: threading.Event) -> None:  # pragma: no cover - runtime glue
    """When stdin is a TTY, type 'd'+Enter in the console to toggle verbose logging.

    A blocking readline daemon (works on a Windows CREATE_NEW_CONSOLE console and
    an interactive POSIX terminal). The universal toggle is the .dv_debug sentinel
    file polled in _command_loop; this is the convenience layer for an interactive
    console. No-op (returns immediately) when stdin is not interactive.
    """
    if not bool(getattr(sys.stdin, "isatty", lambda: False)()):
        return
    print("[DV] type 'd'+Enter in this console to toggle verbose logging.", flush=True)
    while not stop.is_set():
        try:
            line = sys.stdin.readline()
        except Exception:
            return
        if line == "":  # EOF (console closed) — stop reading.
            return
        if line.strip().lower() in ("d", "debug"):
            set_dv_verbose(not dv_verbose())


def main(argv: list[str] | None = None) -> int:  # pragma: no cover - runtime glue
    """Build the store + app, serve it, and open the pywebview window."""
    args = parse_args(argv)
    cfg = build_config(args)

    debug = resolve_debug(args)
    # Configure logging for THIS subprocess (it does not inherit the Streamlit
    # parent's config). Writes its own JSONL under the project's logs/ dir so the
    # gated DEBUG diagnostics are retrievable; DEBUG level when verbose, else INFO.
    try:
        from bfs2.utils.logging_setup import configure_logging

        configure_logging(log_dir=resolve_log_dir(cfg), level="DEBUG" if debug else "INFO")
    except Exception as exc:  # noqa: BLE001 - logging setup must never block launch
        print(f"[BFS Data Viewer] logging setup failed (continuing): {exc}")
    set_dv_verbose(debug)

    try:
        store = TrackDataStore(discover_sources(cfg.project_root))
        proxy = _StoreProxy(store)
        app = build_dash_app(proxy, cfg)
    except ImportError as exc:
        print(
            "[BFS Data Viewer] Missing optional dependencies for the Data Viewer "
            f"({exc}).\n"
            "Install the full analytics extra into THIS environment (recommended — "
            "resolves every dep from pyproject):\n"
            '    uv pip install -e ".[analytics]"\n'
            "  or install them explicitly:\n"
            "    uv pip install duckdb pyarrow plotly dash dash-mantine-components "
            "dash-iconify dash-ag-grid dash-dynamic-grid-layout pywebview kaleido"
        )
        return 1

    port = args.port or find_free_port(args.host)
    stop = threading.Event()

    def _serve() -> None:
        # Silence the Flask dev-server per-request access log. The heartbeat +
        # napari-poll intervals POST to /_dash-update-component every few seconds, so
        # the default werkzeug logger floods the console with "POST ... 200 -" lines.
        # Only those access lines are suppressed (level ERROR); real errors still log.
        import logging

        logging.getLogger("werkzeug").setLevel(logging.ERROR)
        # debug enables Dash dev-tools (hot error overlay, props check); the
        # reloader stays OFF (it re-execs the process and breaks the daemon-thread
        # + pywebview model).
        app.run(host=args.host, port=port, debug=debug, use_reloader=False)

    server_thread = threading.Thread(target=_serve, daemon=True)
    server_thread.start()

    cmd_thread = threading.Thread(target=_command_loop, args=(cfg, proxy, port, stop), daemon=True)
    cmd_thread.start()

    # TTY convenience toggle (the .dv_debug sentinel file works without a TTY).
    stdin_thread = threading.Thread(target=_stdin_toggle_loop, args=(stop,), daemon=True)
    stdin_thread.start()

    url = f"http://{args.host}:{port}"
    try:
        import webview

        webview.create_window("BFS Data Viewer", url, width=1280, height=860)
        webview.start()
    except Exception as exc:
        print(f"[BFS Data Viewer] pywebview unavailable ({exc}); serving headless at {url}")
        try:
            while server_thread.is_alive():
                time.sleep(1.0)
        except KeyboardInterrupt:
            pass
    finally:
        stop.set()
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
