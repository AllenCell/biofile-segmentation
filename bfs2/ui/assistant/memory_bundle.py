"""Move the assistant's memory to another workstation: one zip out, a merge in.

What the assistant learns that is not tied to one project lives in :func:`bfs2.recipes.memory_root`
(``BFS_MEMORY_DIR``): the notes that apply to all projects, the recipes, the run logs their
validation counts come from, the known-bad settings and ``config.json``. A project's own notes
travel with the project folder (``.bfs_assistant/notes.jsonl``) and are not part of the bundle.

Import merges and never silently overwrites: a note already present (same text) is skipped, a
recipe or run file that differs from the local one is reported, and a recipe is replaced only by a
newer state of the same recipe (same source run). Everything it did is returned in a report.
"""

from __future__ import annotations

import io
import json
import re
import socket
import uuid
import zipfile
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import IO, Any

from bfs2.recipes import MemoryStore, memory_root
from bfs2.utils.path_utils import atomic_replace

from .notes import Note, merge_notes, read_notes

BUNDLE_FORMAT = "bfs2-assistant-memory"
#: Raised when the layout changes; an import refuses a bundle newer than it understands.
BUNDLE_VERSION = 1
MANIFEST = "bfs_memory_manifest.json"
NOTES_FILE = "assistant_notes.jsonl"
#: Largest single file accepted from a bundle (a run's file list is the biggest, a few MB at most).
MAX_MEMBER_BYTES = 64 * 1024 * 1024

_RECIPE = re.compile(r"^recipes/(?P<id>[a-z0-9_-]+)\.(?P<ext>json|csv)$")
_RUN = re.compile(r"^runs/\d{4}-\d{2}-\d{2}/\d{8}-\d{6}-[A-Za-z0-9-]+(\.files)?\.(json|csv)$")


@dataclass
class ImportReport:
    """What an import did, by kind: each list holds a short description per item."""

    added: list[str] = field(default_factory=list)
    updated: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    conflicts: list[str] = field(default_factory=list)
    ignored: list[str] = field(default_factory=list)

    def summary(self) -> str:
        parts = [
            f"{len(self.added)} added",
            f"{len(self.updated)} updated",
            f"{len(self.skipped)} already here",
            f"{len(self.conflicts)} kept as they were here (differ from the bundle)",
        ]
        if self.ignored:
            parts.append(f"{len(self.ignored)} unknown file(s) ignored")
        return "Imported memory: " + ", ".join(parts) + "."


def export_memory(dest: Path | str | IO[bytes], root: Path | str | None = None) -> dict[str, int]:
    """Write the memory store at ``root`` (default :func:`memory_root`) into one zip at ``dest``.

    Returns the count of each kind of item written.
    """
    root = Path(root) if root else memory_root()
    counts = {"notes": 0, "recipes": 0, "runs": 0, "known_bad": 0, "config": 0}
    with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        notes = read_notes(root / NOTES_FILE, "all_projects")
        if notes:
            bundle.writestr(
                NOTES_FILE,
                "".join(
                    json.dumps({"note_id": n.note_id, "text": n.text, "created": n.created, "by": n.by}) + "\n"
                    for n in notes
                ),
            )
            counts["notes"] = len(notes)
        for path in sorted(root.rglob("*")) if root.is_dir() else []:
            name = path.relative_to(root).as_posix()
            if not path.is_file():
                continue
            if _RECIPE.match(name):
                counts["recipes"] += name.endswith(".json")
            elif _RUN.match(name):
                counts["runs"] += name.endswith(".json")
            elif name == "known_bad.jsonl":
                counts["known_bad"] = sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
            elif name == "config.json":
                counts["config"] = 1
            else:
                continue  # notes are written folded above; index.md is regenerated on import
            bundle.write(path, name)
        manifest = {
            "format": BUNDLE_FORMAT,
            "version": BUNDLE_VERSION,
            "exported_at": datetime.now().isoformat(timespec="seconds"),
            "exported_from": socket.gethostname(),
            "memory_root": str(root),
            "counts": counts,
        }
        bundle.writestr(MANIFEST, json.dumps(manifest, indent=1) + "\n")
    return counts


def import_memory(src: Path | str | IO[bytes], root: Path | str | None = None) -> ImportReport:
    """Merge a bundle from :func:`export_memory` into the memory store at ``root`` (default :func:`memory_root`)."""
    root = Path(root) if root else memory_root()
    report = ImportReport()
    try:
        bundle = zipfile.ZipFile(src)
    except zipfile.BadZipFile as exc:
        raise ValueError("This is not a BFS2 memory export: it is not a zip file.") from exc
    with bundle:
        _check_manifest(bundle)
        members = {info.filename: info for info in bundle.infolist() if not info.is_dir()}
        recipes: dict[str, dict[str, bytes]] = {}
        for name, info in sorted(members.items()):
            if name == MANIFEST:
                continue
            if info.file_size > MAX_MEMBER_BYTES:
                report.ignored.append(f"{name} (larger than {MAX_MEMBER_BYTES // 2**20} MB)")
                continue
            if match := _RECIPE.match(name):
                recipes.setdefault(match["id"], {})[match["ext"]] = bundle.read(info)
            elif _RUN.match(name):
                _import_file(root / name, bundle.read(info), name, report)
            elif name == NOTES_FILE:
                _import_notes(root, bundle.read(info), report)
            elif name == "known_bad.jsonl":
                _import_known_bad(root, bundle.read(info), report)
            elif name == "config.json":
                _import_file(root / name, bundle.read(info), name, report)
            else:
                report.ignored.append(name)
        for recipe_id, files in sorted(recipes.items()):
            _import_recipe(root, recipe_id, files, report)
    if recipes:
        MemoryStore(root).write_index()
    return report


def _check_manifest(bundle: zipfile.ZipFile) -> None:
    try:
        manifest = json.loads(bundle.read(MANIFEST))
    except (KeyError, ValueError) as exc:
        raise ValueError(
            f"This is not a BFS2 memory export (no readable {MANIFEST}). Make one with 'Export memory' in the "
            "Claude window or `bfs memory export`."
        ) from exc
    if not isinstance(manifest, dict):
        manifest = {}
    if manifest.get("format") != BUNDLE_FORMAT:
        raise ValueError(f"This is not a BFS2 memory export (format {manifest.get('format')!r}).")
    version = manifest.get("version")
    if not isinstance(version, int) or version > BUNDLE_VERSION:
        raise ValueError(
            f"This memory export has format version {version}; this BFS2 reads up to {BUNDLE_VERSION}. "
            "Update BFS2 on this workstation, then import it again."
        )


def _import_file(path: Path, data: bytes, name: str, report: ImportReport) -> None:
    """A file that is never edited after it is written (run logs) or is the user's own (config.json)."""
    if path.exists():
        (report.skipped if _same(path.read_bytes(), data) else report.conflicts).append(name)
        return
    _write_bytes(path, data)
    report.added.append(name)


def _import_notes(root: Path, data: bytes, report: ImportReport) -> None:
    incoming = []
    for line in data.decode("utf-8").splitlines():
        try:
            row = json.loads(line)
            incoming.append(
                Note(str(row["note_id"]), str(row["text"]), "all_projects", str(row["created"]), str(row.get("by", "")))
            )
        except (ValueError, KeyError, TypeError):
            continue
    added, skipped = merge_notes(root / NOTES_FILE, "all_projects", incoming)
    report.added += [f"note {n.note_id}: {n.text[:60]}" for n in added]
    report.skipped += [f"note {n.note_id}: {n.text[:60]}" for n in skipped]


def _import_known_bad(root: Path, data: bytes, report: ImportReport) -> None:
    path = root / "known_bad.jsonl"
    have = set()
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                have.add(json.dumps(json.loads(line), sort_keys=True))
            except ValueError:
                continue
    new = []
    for line in data.decode("utf-8").splitlines():
        try:
            key = json.dumps(json.loads(line), sort_keys=True)
        except ValueError:
            continue
        if key in have:
            report.skipped.append("known-bad entry")
        else:
            have.add(key)
            new.append(line.strip() + "\n")
    if new:
        root.mkdir(parents=True, exist_ok=True)
        existing = path.read_text(encoding="utf-8") if path.exists() else ""
        prefix = "\n" if existing and not existing.endswith("\n") else ""
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(prefix + "".join(new))
        report.added += ["known-bad entry"] * len(new)


def _updated_at(recipe: dict[str, Any]) -> str:
    """When a recipe last changed state: created, then validated, then retired."""
    return max(str(recipe.get(k) or "") for k in ("created_at", "approved_at", "retired_at"))


def _import_recipe(root: Path, recipe_id: str, files: dict[str, bytes], report: ImportReport) -> None:
    if set(files) != {"json", "csv"}:
        report.ignored.append(f"recipe {recipe_id} (needs both its .json and .csv)")
        return
    try:
        incoming = json.loads(files["json"])
    except ValueError:
        incoming = None
    if not isinstance(incoming, dict):
        report.ignored.append(f"recipe {recipe_id} (unreadable .json)")
        return
    folder = root / "recipes"
    local_json = folder / f"{recipe_id}.json"
    if not local_json.exists():
        _write_recipe(folder, recipe_id, files["json"], files["csv"])
        report.added.append(f"recipe {recipe_id}")
        return
    local = json.loads(local_json.read_text(encoding="utf-8"))
    local_csv = (folder / f"{recipe_id}.csv").read_bytes() if (folder / f"{recipe_id}.csv").exists() else b""
    if local == incoming and _same(local_csv, files["csv"]):
        report.skipped.append(f"recipe {recipe_id}")
        return
    if local.get("source_run") != incoming.get("source_run") or not _same(local_csv, files["csv"]):
        # Another recipe that happens to have the same id: keep both, once. A later merge of the same bundle
        # finds the copy made last time (same source run and settings) instead of adding another.
        copy = _renamed_copy(folder, recipe_id, incoming, files["csv"])
        if copy is not None:
            copied = json.loads(copy.read_text(encoding="utf-8"))
            if {**copied, "recipe_id": recipe_id} == incoming:
                report.skipped.append(f"recipe {recipe_id} (already here as {copy.stem})")
                return
            if _updated_at(incoming) <= _updated_at(copied):
                report.conflicts.append(f"recipe {recipe_id} (its copy {copy.stem} here is newer)")
                return
            new_id = copy.stem
        else:
            n = 2
            while (folder / f"{recipe_id}_{n}.json").exists():
                n += 1
            new_id = f"{recipe_id}_{n}"
        renamed = json.dumps({**incoming, "recipe_id": new_id}, indent=1, default=str) + "\n"
        _write_recipe(folder, new_id, renamed.encode("utf-8"), files["csv"])
        if copy is not None:
            report.updated.append(f"recipe {recipe_id} as {new_id}: {copied.get('status')} -> {incoming.get('status')}")
        else:
            report.added.append(f"recipe {recipe_id} as {new_id} (a different recipe already has its id here)")
        return
    if _updated_at(incoming) > _updated_at(local):
        _write_recipe(folder, recipe_id, files["json"], files["csv"])
        report.updated.append(f"recipe {recipe_id}: {local.get('status')} -> {incoming.get('status')}")
    else:
        report.conflicts.append(f"recipe {recipe_id} (this workstation's copy is newer: {local.get('status')})")


def _renamed_copy(folder: Path, recipe_id: str, incoming: dict[str, Any], csv: bytes) -> Path | None:
    """The ``<id>_<n>`` copy an earlier merge made of this recipe: same source run, same settings."""
    for path in sorted(folder.glob(f"{recipe_id}_*.json")):
        if not re.fullmatch(rf"{re.escape(recipe_id)}_\d+", path.stem) or not path.with_suffix(".csv").exists():
            continue
        try:
            copied = json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            continue
        same_run = isinstance(copied, dict) and copied.get("source_run") == incoming.get("source_run")
        if same_run and _same(path.with_suffix(".csv").read_bytes(), csv):
            return path
    return None


def _write_recipe(folder: Path, recipe_id: str, recipe: bytes, csv: bytes) -> None:
    _write_bytes(folder / f"{recipe_id}.csv", csv)
    _write_bytes(folder / f"{recipe_id}.json", recipe)


def _same(a: bytes, b: bytes) -> bool:
    """Equal content, whichever line endings the workstation that wrote each copy used."""
    return a.replace(b"\r\n", b"\n") == b.replace(b"\r\n", b"\n")


def _write_bytes(path: Path, data: bytes) -> None:
    """Write a copy exactly as exported, replacing atomically (the store may be on a share)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        tmp.write_bytes(data)
        atomic_replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def export_bytes(root: Path | str | None = None) -> bytes:
    """The bundle as bytes, for a download button."""
    buffer = io.BytesIO()
    export_memory(buffer, root)
    return buffer.getvalue()


__all__ = [
    "BUNDLE_FORMAT",
    "BUNDLE_VERSION",
    "MANIFEST",
    "ImportReport",
    "export_bytes",
    "export_memory",
    "import_memory",
]
