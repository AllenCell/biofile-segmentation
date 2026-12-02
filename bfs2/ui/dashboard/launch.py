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
from collections.abc import Mapping, MutableMapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from bfs2.analytics.track_data import TrackDataStore, discover_sources
from bfs2.analytics.workspace import ViewerWorkspace, comparison_workspace, project_entries, workspaces_home
from bfs2.visualization import ipc

from .app import build_dash_app
from .context import DashboardConfig, debug_env_enabled, dv_verbose, set_dv_verbose
from .modes import AUTO_MODE, VIEW_MODES

__all__ = [
    "apply_dashboard_command",
    "build_config",
    "build_store",
    "debug_sentinel_path",
    "default_chain",
    "enable_webview_downloads",
    "find_free_port",
    "main",
    "parse_args",
    "resolve_debug",
    "resolve_log_dir",
    "resolve_workspace",
    "same_root_selection",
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
        # Bumped by every swap, so the page can tell the store changed under it
        # (projects_rail refreshes the Projects options and dv-store-rev on it).
        self.generation = 0

    def swap(self, store: TrackDataStore) -> None:
        with self._lock:
            old, self._store = self._store, store
            self.generation += 1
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
    """Parse the launcher CLI arguments.

    Exactly one of ``--project-root`` (one project), ``--project-roots`` (several
    projects compared in one viewer) or ``--workspace`` (a saved set) names the data.
    """
    parser = argparse.ArgumentParser(description="BFS Data Viewer dashboard")
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--project-root", help="The project to open.")
    target.add_argument(
        "--project-roots",
        nargs="+",
        help="Several projects to compare in one viewer (one table with a dataset_id column).",
    )
    target.add_argument(
        "--workspace",
        help=f"A saved workspace: its name under {workspaces_home()} or the path of its workspace.json.",
    )
    parser.add_argument(
        "--chain",
        default="",
        help=(
            "Preprocessing chain whose features tables a comparison reads (e.g. BROffsetCorrected_Crop); "
            "default: a chain every project has, non-denoised first."
        ),
    )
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
    parser.add_argument(
        "--mode",
        default=AUTO_MODE,
        choices=[AUTO_MODE, *VIEW_MODES],
        help=(
            "View mode to open in, overriding the project's saved choice; 'auto' (default) detects it "
            "from the data. A mode the data cannot show (tracking without tracking results) is ignored."
        ),
    )
    return parser.parse_args(argv)


def default_chain(roots: Sequence[str | Path]) -> str | None:
    """The chain a comparison of ``roots`` reads by default: one every project has, non-denoised first (D13)."""
    from .batch_qc_panel import common_chains, preferred_chain

    shared, _per_root = common_chains(roots)
    return preferred_chain(shared)


def resolve_workspace(args: argparse.Namespace) -> ViewerWorkspace | None:
    """The workspace a launch compares, or ``None`` for one project.

    ``--workspace`` loads a saved one; ``--project-roots`` with two or more distinct
    roots makes an unsaved one (:func:`~bfs2.analytics.workspace.comparison_workspace`).
    ``--chain`` overrides the workspace's chain; without either, a chain every
    project has is picked (:func:`default_chain`) unless a project names its own.
    """
    name = getattr(args, "workspace", None)
    if name:
        workspace = ViewerWorkspace.load(name)
    else:
        roots = list(dict.fromkeys(str(r) for r in (getattr(args, "project_roots", None) or [])))
        if len(roots) < 2:
            return None
        workspace = comparison_workspace(roots)
    chain = getattr(args, "chain", "") or workspace.chain
    if not chain and not any(p.chain for p in workspace.projects):
        chain = default_chain([p.root for p in workspace.projects])
    return replace(workspace, chain=chain or None)


def build_config(args: argparse.Namespace, workspace: ViewerWorkspace | None = None) -> DashboardConfig:
    """Build a :class:`DashboardConfig` from parsed args and the :func:`resolve_workspace` result (pure).

    A comparison (two or more projects) keeps its presets, logs and IPC in the
    workspace's own folder, so the viewer never writes into a compared project;
    a single project (``--project-root``, one ``--project-roots`` entry, or a
    one-project workspace) behaves exactly as before.
    """
    project_roots: list[str] = []
    if workspace is not None and len(workspace.projects) >= 2:
        project_root = workspace.home().as_posix()
        project_roots = [p.root.as_posix() for p in workspace.projects]
    elif workspace is not None and workspace.projects:
        project_root = workspace.projects[0].root.as_posix()
    else:
        project_root = args.project_root or (args.project_roots or [""])[0]
    return DashboardConfig(
        project_root=project_root,
        project_roots=project_roots,
        workspace=workspace.name if workspace is not None and getattr(args, "workspace", None) else "",
        chain=(workspace.chain or "") if workspace is not None and project_roots else "",
        session_id=args.session_id,
        source_type=args.source_type,
        image_dirs=list(args.image_dirs),
        mask_dirs=list(args.mask_dirs),
        annotation_mode=bool(args.annotation_mode),
        annotation_classes=args.annotation_classes,
        annotation_save_name=args.annotation_save_name,
        annotation_add_timestamp=args.annotation_add_timestamp not in ("0", "false", "False"),
        annotation_file=args.annotation_file,
        mode="" if getattr(args, "mode", AUTO_MODE) == AUTO_MODE else args.mode,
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


def build_store(cfg: DashboardConfig, workspace: ViewerWorkspace | None = None) -> TrackDataStore:
    """The store the viewer reads: one project's, or a multi-project store over the comparison.

    A comparison reads each project's features table on ``cfg.chain`` (CSV tables
    through parquet copies under the per-user ``multi_store.viewer_cache_root()``),
    so building it writes nothing into any project.
    """
    projects = list(workspace.projects) if workspace is not None else []
    if len(projects) < 2 and cfg.project_roots:
        projects = project_entries(cfg.project_roots, chain=cfg.chain or None)
    if len(projects) < 2:
        return TrackDataStore(discover_sources(cfg.project_root))
    from bfs2.analytics.multi_store import MultiProjectDataStore, viewer_features_resolver

    return MultiProjectDataStore(
        projects,
        chain=(workspace.chain if workspace is not None else None) or cfg.chain or None,
        allow_mixed_chains=bool(workspace is not None and workspace.allow_mixed_chains),
        features_resolver=viewer_features_resolver(),
    )


def same_root_selection(current_root: str | Path, root: str | Path, store: Any) -> dict[str, Any]:
    """The classifier runs a reload of ``root`` keeps: the store's own, when it reads ``root`` already.

    The rail's Classifier and Compare pickers keep the runs the user picked, so a
    same-project "Update Data Viewer" re-discovers with them (as
    :func:`~bfs2.analytics.track_data.discover_sources_signature` does), instead of
    the newest run with nothing compared behind the pickers' backs. Another
    project starts from its own defaults (``{}``).
    """
    sources = getattr(store, "sources", None)
    if sources is None or not current_root or Path(current_root) != Path(root):
        return {}
    return {
        "predictions_name": sources.predictions_name,
        "extra_predictions_names": [s.name for s in sources.extra_predictions],
    }


def apply_dashboard_command(cfg: DashboardConfig, proxy: _StoreProxy, cmd: Mapping[str, Any]) -> None:
    """Apply one ``dashboard_command.json``: swap the store in place and update ``cfg``.

    A command naming two or more ``project_roots`` (or a ``workspace``) swaps to a
    comparison of them; one sent to a comparison window without them reloads the
    same comparison. Either way ``cfg.project_root``, the folder the launcher
    writes its commands to, stays put. Any other command swaps to the one project
    it names, keeping the classifier runs when it is the same project
    (:func:`same_root_selection`). Raises (leaving the store and ``cfg`` as they were) when
    the new store cannot be built, or when ``project_roots`` names one project.
    """
    roots = [str(r) for r in cmd.get("project_roots") or []]
    named = cmd.get("workspace") or None
    if named or roots or cfg.project_roots:
        reload_same = not named and not roots
        args = argparse.Namespace(
            workspace=named,
            project_roots=list(cfg.project_roots) if reload_same else roots,
            chain=cmd.get("chain") or (cfg.chain if reload_same else ""),
        )
        workspace = resolve_workspace(args)
        if workspace is None or len(workspace.projects) < 2:
            raise ValueError(
                f"A comparison needs at least two projects; the command named {roots or named!r}. "
                "Send one project_root to open a single project."
            )
        proxy.swap(build_store(cfg, workspace))
        cfg.project_roots = [p.root.as_posix() for p in workspace.projects]
        cfg.workspace = workspace.name if named else ""
        cfg.chain = workspace.chain or ""
    else:
        root = cmd.get("project_root") or cfg.project_root
        proxy.swap(TrackDataStore(discover_sources(root, **same_root_selection(cfg.project_root, root, proxy))))
        cfg.project_root = root
        cfg.project_roots, cfg.workspace, cfg.chain = [], "", ""
    cfg.source_type = cmd.get("source_type", cfg.source_type)
    cfg.image_dirs = cmd.get("image_dirs", cfg.image_dirs)
    cfg.mask_dirs = cmd.get("mask_dirs", cfg.mask_dirs)
    # Annotation mode is fixed at napari FIRST launch; updating cfg here only
    # affects a subsequent (re)launch, not an already-open napari window (a
    # running process can't grow magicgui widgets over IPC).
    cfg.annotation_mode = cmd.get("annotation_mode", cfg.annotation_mode)
    cfg.annotation_classes = cmd.get("annotation_classes", cfg.annotation_classes)
    cfg.annotation_save_name = cmd.get("annotation_save_name", cfg.annotation_save_name)
    cfg.annotation_add_timestamp = cmd.get("annotation_add_timestamp", cfg.annotation_add_timestamp)
    cfg.annotation_file = cmd.get("annotation_file", cfg.annotation_file)


def applied_command_seq(cfg: DashboardConfig) -> int:
    """The ``seq`` of the command already in the window's IPC folder, which a new window must not replay.

    A comparison folder outlives its window, so the last "Update comparison" command
    a closed window applied is still there when the same projects are opened again:
    replaying it would swap the new window to an older set of projects.
    """
    cmd = ipc.read_command(cfg.project_root, cfg.session_id, "dashboard") if cfg.session_id else None
    return int((cmd or {}).get("seq", 0) or 0)


def find_free_port(host: str = "127.0.0.1") -> int:
    """Bind to port 0 to obtain a free TCP port, then release it."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return int(s.getsockname()[1])


def debug_sentinel_path(project_root: str) -> Path:
    """Path of the verbose-toggle sentinel file under the project root (pure)."""
    return Path(project_root) / ".dv_debug"


def enable_webview_downloads(webview: Any) -> bool:
    """Let the pywebview window save downloads; return False if this pywebview cannot.

    pywebview cancels every download unless ``settings["ALLOW_DOWNLOADS"]`` is
    True (default False; WebView2 sets ``args.Cancel = True`` in
    ``on_download_starting``), which silently swallowed every export in the
    window. With it on, each download opens a Save dialog. Call it before
    ``create_window``. pywebview 6's ``settings`` refuses new keys, so a
    pywebview without the mapping or the key is reported rather than written.
    """
    settings = getattr(webview, "settings", None)
    if not isinstance(settings, MutableMapping) or "ALLOW_DOWNLOADS" not in settings:
        return False
    settings["ALLOW_DOWNLOADS"] = True
    return True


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
    last_seq = applied_command_seq(cfg)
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
                try:
                    apply_dashboard_command(cfg, proxy, cmd)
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
    workspace = resolve_workspace(args)
    cfg = build_config(args, workspace)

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
        store = build_store(cfg, workspace)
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

        if not enable_webview_downloads(webview):
            print(
                "[BFS Data Viewer] this pywebview has no settings['ALLOW_DOWNLOADS'], so the window "
                "cannot save downloads; chart exports are still written to "
                "<project>/visualizations/exports/. Upgrade with: pip install --upgrade pywebview"
            )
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
