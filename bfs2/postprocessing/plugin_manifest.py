"""Plugin output manifest writer and autodiscovery.

Plugins write their artifacts into canonical type-based subfolders
under ``<project_root>/plugin_output/<plugin_slug>/`` (see
:class:`bfs2.plugins.PluginOutputLayout`). This module:

1. Writes a per-plugin ``manifest.json`` capturing the plugin identity,
   parameters, summary, and the inventory of produced artifacts
   (:func:`write_plugin_manifest`).
2. Walks ``plugin_output/*/`` and classifies subfolders by kind so the
   project-level postprocessing pass can route raster subfolders to
   OME-Zarr conversion and list non-raster subfolders in the project
   manifest (:func:`discover_plugin_outputs`).
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from bfs2.plugins.output_layout import ARTIFACT_KINDS, ArtifactKind, PluginOutputLayout

if TYPE_CHECKING:
    from bfs2.plugins.base import BFS2Plugin, PluginResult

logger = logging.getLogger(__name__)

MANIFEST_FILENAME = "manifest.json"


def _iter_files(path: Path) -> list[Path]:
    if not path.is_dir():
        return []
    return sorted(p for p in path.rglob("*") if p.is_file())


def _artifact_entry(plugin_root: Path, file_path: Path, description: str = "") -> dict[str, Any] | None:
    """Build one manifest entry for ``file_path`` relative to ``plugin_root``.

    Returns ``None`` when ``file_path`` lives outside ``plugin_root`` — an
    artifact declared with an absolute path outside the plugin tree, or a
    relative path like ``"../outside/metrics.csv"`` that lexically reaches
    beyond ``plugin_root``, should never be silently rewritten against the
    wrong root. The old implementation either aborted the whole manifest
    write via ``Path.relative_to``'s ``ValueError`` on absolute escapes, or
    accepted the escape lexically (relative paths went through without
    resolution and the produced manifest path pointed outside the plugin
    tree). Both sides are now resolved before the containment check.
    """
    try:
        size_bytes = file_path.stat().st_size
    except OSError:
        size_bytes = 0
    try:
        rel = file_path.resolve().relative_to(plugin_root.resolve())
    except ValueError:
        logger.warning(
            "Skipping artifact outside plugin_root %s: %s",
            plugin_root,
            file_path,
        )
        return None
    return {
        "path": rel.as_posix(),
        "size_bytes": size_bytes,
        "description": description,
    }


def _inventory_from_filesystem(plugin_root: Path) -> dict[str, list[dict[str, Any]]]:
    """Scan ``plugin_root`` and bucketize every file by its top-level subdir name."""
    buckets: dict[str, list[dict[str, Any]]] = {kind: [] for kind in ARTIFACT_KINDS}
    if not plugin_root.is_dir():
        return buckets
    for kind in ARTIFACT_KINDS:
        subdir = plugin_root / kind
        for f in _iter_files(subdir):
            entry = _artifact_entry(plugin_root, f)
            if entry is not None:
                buckets[kind].append(entry)
    return buckets


def _inventory_from_result(
    plugin_root: Path,
    result: PluginResult,
) -> dict[str, list[dict[str, Any]]]:
    buckets: dict[str, list[dict[str, Any]]] = {kind: [] for kind in ARTIFACT_KINDS}
    for artifact in result.artifacts:
        kind = artifact.kind
        if kind not in buckets:
            logger.warning("Ignoring artifact with unknown kind %r: %s", kind, artifact.path)
            continue
        path = Path(artifact.path)
        if not path.is_absolute():
            path = plugin_root / path
        if not path.exists():
            logger.warning("Declared artifact missing on disk: %s", path)
            continue
        if path.is_dir():
            for file_path in _iter_files(path):
                entry = _artifact_entry(plugin_root, file_path, artifact.description)
                if entry is not None:
                    buckets[kind].append(entry)
        else:
            entry = _artifact_entry(plugin_root, path, artifact.description)
            if entry is not None:
                buckets[kind].append(entry)
    return buckets


def write_plugin_manifest(
    layout: PluginOutputLayout,
    plugin: BFS2Plugin,
    result: PluginResult,
    params: dict[str, Any],
) -> Path:
    """Write ``<layout.root>/manifest.json`` with the plugin's artifact inventory.

    If ``result.artifacts`` is populated, the manifest is built from it
    (authoritative). Otherwise the plugin root is scanned on disk as a
    fallback so unmigrated plugins still produce a manifest.
    """
    plugin_root = layout.root
    plugin_root.mkdir(parents=True, exist_ok=True)

    if result.artifacts:
        artifacts = _inventory_from_result(plugin_root, result)
    else:
        artifacts = _inventory_from_filesystem(plugin_root)

    # Manifest ``plugin_id`` is the on-disk directory slug
    # (``plugin_output/<slug>/``) so that the identifier written into the
    # file matches what :func:`discover_plugin_outputs` keys by — it reads
    # ``plugin_dir.name`` straight off disk. When a plugin sets
    # ``output_slug`` to preserve a legacy path, the class-level
    # :attr:`BFS2Plugin.plugin_id` can differ from the disk slug; the
    # semantic class identifier is still captured under ``semantic_plugin_id``
    # so the manifest stays traceable.
    manifest = {
        "plugin_id": plugin_root.name,
        "semantic_plugin_id": plugin.plugin_id,
        "plugin_name": plugin.name,
        "version": plugin.version,
        "written_at": datetime.now().isoformat(),
        "success": result.success,
        "error_message": result.error_message,
        "params": _jsonable(params),
        "summary": _jsonable(result.summary),
        "artifacts": artifacts,
    }

    out_path = plugin_root / MANIFEST_FILENAME
    out_path.write_text(json.dumps(manifest, indent=2, sort_keys=False))
    logger.info("Wrote plugin manifest: %s", out_path)
    return out_path


def _jsonable(obj: Any) -> Any:
    """Best-effort conversion of arbitrary Python objects to JSON-safe values.

    Recursive: a dataclass whose fields include nested ``Path`` / ``set`` /
    other dataclass values comes back from :func:`asdict` with those nested
    values still non-JSON-safe, which later trips ``json.dumps`` and aborts
    manifest writing. Pass the ``asdict`` output back through ``_jsonable``
    so every nested value is normalised.
    """
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_jsonable(v) for v in obj]
    try:
        return _jsonable(asdict(obj))  # type: ignore[arg-type]
    except TypeError:
        return str(obj)


def discover_plugin_outputs(project_root: Path) -> list[dict[str, Any]]:
    """Walk ``<project_root>/plugin_output/*/`` and classify subfolders.

    Returns a list of entries, one per non-empty ``<plugin>/<kind>/``
    directory:

    .. code-block:: python

        {
            "plugin_id": "spheroid_thickness",
            "kind": "labels",            # one of ARTIFACT_KINDS
            "path": Path(".../plugin_output/spheroid_thickness/labels"),
            "files": [Path(...), ...],
            "file_count": 3,
        }

    Callers (postprocessing UI, manifest generator) decide how to route
    each entry based on ``kind``: ``images``/``labels`` → OME-Zarr
    conversion targets; others → file-level manifest entries.
    """
    project_root = Path(project_root)
    plugin_output_root = project_root / "plugin_output"
    entries: list[dict[str, Any]] = []

    if not plugin_output_root.is_dir():
        return entries

    for plugin_dir in sorted(plugin_output_root.iterdir()):
        if not plugin_dir.is_dir() or plugin_dir.name.startswith("."):
            continue
        plugin_id = plugin_dir.name
        for kind in ARTIFACT_KINDS:
            sub = plugin_dir / kind
            files = _iter_files(sub)
            if not files:
                continue
            entries.append(
                {
                    "plugin_id": plugin_id,
                    "kind": kind,
                    "path": sub,
                    "files": files,
                    "file_count": len(files),
                }
            )

    return entries


def filter_raster_entries(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return only the raster entries (images + labels) from discovery output."""
    raster: set[ArtifactKind] = {"images", "labels"}
    return [e for e in entries if e["kind"] in raster]


def filter_nonraster_entries(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return non-raster entries (tables, plots, arrays, metadata)."""
    raster: set[ArtifactKind] = {"images", "labels"}
    return [e for e in entries if e["kind"] not in raster]
