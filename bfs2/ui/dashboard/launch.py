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
import socket
import threading
import time

from bfs2.analytics.track_data import TrackDataStore, discover_sources
from bfs2.visualization import ipc

from .app import DashboardConfig, build_dash_app

__all__ = ["build_config", "find_free_port", "main", "parse_args"]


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
    return parser.parse_args(argv)


def build_config(args: argparse.Namespace) -> DashboardConfig:
    """Build a :class:`DashboardConfig` from parsed args (pure)."""
    return DashboardConfig(
        project_root=args.project_root,
        session_id=args.session_id,
        source_type=args.source_type,
        image_dirs=list(args.image_dirs),
        mask_dirs=list(args.mask_dirs),
    )


def find_free_port(host: str = "127.0.0.1") -> int:
    """Bind to port 0 to obtain a free TCP port, then release it."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return int(s.getsockname()[1])


def _command_loop(
    cfg: DashboardConfig, proxy: _StoreProxy, port: int, stop: threading.Event
) -> None:  # pragma: no cover - runtime glue
    """Post heartbeats and apply dashboard commands until ``stop`` is set."""
    last_seq = 0
    while not stop.is_set():
        try:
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
                except Exception as exc:
                    print(f"[BFS Data Viewer] reload failed: {exc}")
        except Exception as exc:
            print(f"[BFS Data Viewer] command loop error: {exc}")
        stop.wait(0.25)


def main(argv: list[str] | None = None) -> int:  # pragma: no cover - runtime glue
    """Build the store + app, serve it, and open the pywebview window."""
    args = parse_args(argv)
    cfg = build_config(args)

    store = TrackDataStore(discover_sources(cfg.project_root))
    proxy = _StoreProxy(store)
    app = build_dash_app(proxy, cfg)

    port = args.port or find_free_port(args.host)
    stop = threading.Event()

    server_thread = threading.Thread(
        target=lambda: app.run(host=args.host, port=port, debug=False, use_reloader=False),
        daemon=True,
    )
    server_thread.start()

    cmd_thread = threading.Thread(target=_command_loop, args=(cfg, proxy, port, stop), daemon=True)
    cmd_thread.start()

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
