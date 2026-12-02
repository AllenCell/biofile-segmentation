"""Data Viewer workspaces: a named set of projects opened together.

A workspace is what lets the viewer, the CLI and the assistant compare several
projects (for example the same plate imaged at four laser powers) as one table.
It records, per project, the root, a ``dataset_id`` (the value of the store's
``dataset_id`` column), a display name, the preprocessing chain to read and the
napari routing; for the set, the chain policy and the batch-metadata overrides
the user typed.

The file lives at ``~/.bfs2/data_viewer/workspaces/<name>/workspace.json`` and
NEVER inside a project folder: a workspace spans projects that may be read-only
(network shares) or owned by someone else, and nothing the viewer does to one
project's comparison may change another project's files. The workspace's own
directory (:meth:`ViewerWorkspace.home`) is also where its exports and corrected
tables go (roadmap decision D12).

Batch overrides use the harvester's override contract
(``dataset_id, scene_id, column, value``, see ``bfs2.io.batch_metadata``):
a blank ``scene_id`` applies to every scene of the dataset and a ``None`` value
clears the harvested one. :meth:`ViewerWorkspace.overrides_frame` returns them in
that shape.
"""

from __future__ import annotations

import json
import logging
import os
import re
import tempfile
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)

__all__ = [
    "SCENE_SEPARATOR",
    "WORKSPACE_FILENAME",
    "WORKSPACE_VERSION",
    "BatchOverride",
    "ProjectEntry",
    "ViewerWorkspace",
    "comparison_name",
    "comparison_workspace",
    "default_display_names",
    "list_workspaces",
    "project_entries",
    "unique_dataset_ids",
    "workspaces_home",
]

WORKSPACE_FILENAME = "workspace.json"
WORKSPACE_VERSION = 1

#: Separator of a composite ``<dataset_id>::<scene_key>`` scene value, so a
#: ``dataset_id`` must never contain it.
SCENE_SEPARATOR = "::"

_SOURCE_TYPES = ("tif", "zarr")
# A workspace name becomes a folder name: keep it portable on Windows and POSIX.
_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 ._()+-]{0,99}$")
_PREFIX_BREAK = re.compile(r"[_\- ]")
_OVERRIDE_COLUMNS = ("dataset_id", "scene_id", "column", "value")


def workspaces_home() -> Path:
    """``~/.bfs2/data_viewer/workspaces``, the parent of every workspace directory."""
    return Path.home() / ".bfs2" / "data_viewer" / "workspaces"


def _validate_dataset_id(dataset_id: str) -> None:
    if not dataset_id or dataset_id != dataset_id.strip():
        raise ValueError(
            f"dataset_id {dataset_id!r} must be non-empty with no leading or trailing whitespace; "
            "it labels the project in the dataset_id column and the Projects selector."
        )
    if SCENE_SEPARATOR in dataset_id:
        raise ValueError(
            f"dataset_id {dataset_id!r} contains {SCENE_SEPARATOR!r}, which separates the dataset from the scene "
            f"in a composite scene value ('<dataset_id>{SCENE_SEPARATOR}S0'). Rename the dataset."
        )


def _validate_name(name: str) -> None:
    if not _NAME_RE.match(name) or name.endswith((".", " ")):
        raise ValueError(
            f"Workspace name {name!r} is not a usable folder name. Use 1-100 letters, digits, spaces and "
            "._()+- characters, starting with a letter or digit and not ending in a dot or space."
        )


@dataclass(frozen=True)
class ProjectEntry:
    """One project of a workspace.

    ``dataset_id`` is the value the store writes into its ``dataset_id`` column
    and must be unique within a workspace. ``display_name`` is what the viewer
    shows (``""`` shows ``dataset_id``). ``chain`` picks the features table
    ``features/<chain>_features*.csv|parquet``; ``None`` takes the table the
    single-project viewer would (``discover_sources``). ``predictions_name``
    selects the classifier run like the single-project picker. ``source_type``,
    ``image_dirs`` and ``mask_dirs`` route a napari click to this project's images.
    """

    root: Path
    dataset_id: str
    display_name: str = ""
    chain: str | None = None
    predictions_name: str | None = None
    source_type: str = "tif"
    image_dirs: tuple[str, ...] = ()
    mask_dirs: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "root", Path(self.root))
        object.__setattr__(self, "image_dirs", tuple(self.image_dirs))
        object.__setattr__(self, "mask_dirs", tuple(self.mask_dirs))
        _validate_dataset_id(self.dataset_id)
        if self.source_type not in _SOURCE_TYPES:
            raise ValueError(f"source_type {self.source_type!r} is not one of {list(_SOURCE_TYPES)}.")

    @property
    def label(self) -> str:
        """The name shown in the viewer: ``display_name``, else ``dataset_id``."""
        return self.display_name or self.dataset_id

    def to_dict(self) -> dict[str, Any]:
        # Absolute, so a saved workspace opens the same folders from any working directory. Not
        # resolve(): on Windows that turns a mapped drive into its UNC path, which then no longer
        # matches the drive-letter path the viewer lists for the same project.
        return {
            "root": Path(os.path.abspath(self.root)).as_posix(),
            "dataset_id": self.dataset_id,
            "display_name": self.display_name,
            "chain": self.chain,
            "predictions_name": self.predictions_name,
            "source_type": self.source_type,
            "image_dirs": list(self.image_dirs),
            "mask_dirs": list(self.mask_dirs),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ProjectEntry:
        return cls(
            root=Path(data["root"]),
            dataset_id=str(data["dataset_id"]),
            display_name=str(data.get("display_name") or ""),
            chain=data.get("chain") or None,
            predictions_name=data.get("predictions_name") or None,
            source_type=str(data.get("source_type") or "tif"),
            image_dirs=tuple(data.get("image_dirs") or ()),
            mask_dirs=tuple(data.get("mask_dirs") or ()),
        )


@dataclass(frozen=True)
class BatchOverride:
    """One user edit to a harvested ``Metadata_*`` value.

    ``scene_id=None`` applies to every scene of ``dataset_id``; ``value=None``
    clears the harvested value. ``column`` must be a ``Metadata_*`` column and
    not a ``Metadata__source_*`` provenance column.
    """

    dataset_id: str
    column: str
    value: str | None
    scene_id: str | None = None

    def __post_init__(self) -> None:
        # Blank is "every scene" on every path (from_dict, with_override), so both build the same key.
        if self.scene_id is not None and not str(self.scene_id).strip():
            object.__setattr__(self, "scene_id", None)
        if not self.column.startswith("Metadata_") or self.column.startswith("Metadata__"):
            raise ValueError(
                f"Override column {self.column!r} is not a Metadata_* column; only Metadata_* values "
                "(not Metadata__source_* provenance) can be overridden."
            )

    def to_dict(self) -> dict[str, Any]:
        return {"dataset_id": self.dataset_id, "scene_id": self.scene_id, "column": self.column, "value": self.value}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BatchOverride:
        return cls(
            dataset_id=str(data["dataset_id"]),
            column=str(data["column"]),
            value=None if data.get("value") is None else str(data["value"]),
            scene_id=data.get("scene_id") or None,
        )


@dataclass
class ViewerWorkspace:
    """A named, saved set of projects for the Data Viewer.

    ``chain`` is the workspace-wide preprocessing chain (a project's own
    ``ProjectEntry.chain`` wins). ``allow_mixed_chains`` lets projects measured
    on different chains be aligned anyway (decision D13 refuses by default).
    ``batch_columns`` names the ``Metadata_*`` columns that define a batch; empty
    means the batch-QC default. ``batch_mode`` is the batch-QC drawer's batch
    definition (``auto``, ``project`` or ``columns``); ``None``, as in a file saved
    before it was recorded, lets the drawer infer it from ``batch_columns``.
    """

    name: str
    projects: list[ProjectEntry]
    chain: str | None = None
    allow_mixed_chains: bool = False
    batch_columns: list[str] = field(default_factory=list)
    batch_overrides: list[BatchOverride] = field(default_factory=list)
    batch_mode: str | None = None

    def __post_init__(self) -> None:
        _validate_name(self.name)
        ids = [p.dataset_id for p in self.projects]
        dupes = sorted({i for i in ids if ids.count(i) > 1})
        if dupes:
            raise ValueError(f"Workspace {self.name!r} repeats dataset_id(s) {dupes}; each project needs its own.")
        known = set(ids)
        unknown = sorted({o.dataset_id for o in self.batch_overrides} - known)
        if unknown:
            raise ValueError(f"Batch overrides name dataset_id(s) {unknown} that are not in workspace {self.name!r}.")

    # -------------------------------------------------------------- location
    def home(self, root: str | Path | None = None) -> Path:
        """This workspace's directory: ``root`` itself when given, else ``workspaces_home()/<name>``.

        ``root`` here is the workspace's own folder (Batch QC passes ``<workspaces root>/<name>``),
        unlike :meth:`load` and :func:`list_workspaces`, whose ``root`` is the folder holding workspaces.
        """
        return Path(root) if root is not None else workspaces_home() / self.name

    def path(self, root: str | Path | None = None) -> Path:
        """Path of ``workspace.json`` (see :meth:`home`)."""
        return self.home(root) / WORKSPACE_FILENAME

    # ------------------------------------------------------------ projects
    def project(self, dataset_id: str) -> ProjectEntry:
        """The entry for ``dataset_id`` (napari routing looks a click's project up here)."""
        for entry in self.projects:
            if entry.dataset_id == dataset_id:
                return entry
        raise KeyError(
            f"No project with dataset_id {dataset_id!r}; workspace has {[p.dataset_id for p in self.projects]}."
        )

    def with_override(
        self, dataset_id: str, column: str, value: str | None, *, scene_id: str | None = None
    ) -> ViewerWorkspace:
        """A copy with ``column`` overridden for ``dataset_id`` (one scene, or all when ``scene_id`` is None).

        An existing override for the same ``(dataset_id, scene_id, column)`` is replaced.
        """
        new = BatchOverride(dataset_id=dataset_id, column=column, value=value, scene_id=scene_id)
        kept = [
            o
            for o in self.batch_overrides
            if (o.dataset_id, o.scene_id, o.column) != (new.dataset_id, new.scene_id, new.column)
        ]
        return replace(self, batch_overrides=[*kept, new])

    def overrides_frame(self) -> pd.DataFrame:
        """The overrides as ``dataset_id, scene_id, column, value`` (``string`` dtype, ``<NA>`` for None)."""
        rows = [o.to_dict() for o in self.batch_overrides]
        frame = pd.DataFrame(rows, columns=list(_OVERRIDE_COLUMNS))
        return frame.astype("string")

    # ----------------------------------------------------------- persistence
    def to_dict(self) -> dict[str, Any]:
        return {
            "version": WORKSPACE_VERSION,
            "name": self.name,
            "chain": self.chain,
            "allow_mixed_chains": self.allow_mixed_chains,
            "batch_columns": list(self.batch_columns),
            "batch_mode": self.batch_mode,
            "projects": [p.to_dict() for p in self.projects],
            "batch_overrides": [o.to_dict() for o in self.batch_overrides],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ViewerWorkspace:
        version = data.get("version")
        if version != WORKSPACE_VERSION:
            raise ValueError(
                f"Workspace file version {version!r} is not supported (this BFS reads version {WORKSPACE_VERSION}). "
                "Re-create the workspace from its project folders."
            )
        return cls(
            name=str(data["name"]),
            projects=[ProjectEntry.from_dict(p) for p in data.get("projects", [])],
            chain=data.get("chain") or None,
            allow_mixed_chains=bool(data.get("allow_mixed_chains", False)),
            batch_columns=[str(c) for c in data.get("batch_columns", [])],
            batch_overrides=[BatchOverride.from_dict(o) for o in data.get("batch_overrides", [])],
            batch_mode=data.get("batch_mode") or None,
        )

    def save(self, root: str | Path | None = None) -> Path:
        """Write ``workspace.json`` atomically and return its path.

        Refuses a location inside any of the workspace's project folders: a
        comparison must never write into the projects it compares.
        """
        target = self.path(root)
        resolved = target.resolve()
        for entry in self.projects:
            if resolved.is_relative_to(entry.root.resolve()):
                raise ValueError(
                    f"Refusing to save workspace {self.name!r} to {target}: it is inside project "
                    f"{entry.root}. Workspaces live under {workspaces_home()} so they never change a project."
                )
        target.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n"
        fd, tmp = tempfile.mkstemp(prefix=".workspace-", suffix=".json.tmp", dir=target.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(text)
            os.replace(tmp, target)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise
        logger.info("Saved Data Viewer workspace %r (%d projects) to %s", self.name, len(self.projects), target)
        return target

    @classmethod
    def load(cls, name_or_path: str | Path, *, root: str | Path | None = None) -> ViewerWorkspace:
        """Load a workspace by name (under ``root`` or :func:`workspaces_home`) or by a ``workspace.json`` path."""
        candidate = Path(name_or_path)
        stored = (Path(root) if root is not None else workspaces_home()) / str(name_or_path) / WORKSPACE_FILENAME
        # A JSON file that exists is what the caller named; otherwise a saved workspace's name
        # wins over a same-named folder (or extensionless file) in the working directory.
        if candidate.suffix == ".json" and candidate.is_file():
            path = candidate
        elif _NAME_RE.match(str(name_or_path)) and stored.is_file():
            path = stored
        elif candidate.suffix == ".json" or candidate.is_file():
            path = candidate
        elif candidate.is_dir():
            path = candidate / WORKSPACE_FILENAME
        else:
            path = stored
        if not path.is_file():
            raise FileNotFoundError(
                f"No workspace file at {path}. Existing workspaces: {list_workspaces(root)}; "
                "create one with ViewerWorkspace(...).save()."
            )
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))


def list_workspaces(root: str | Path | None = None) -> list[str]:
    """Names of the saved workspaces under ``root`` (default :func:`workspaces_home`), sorted."""
    base = Path(root) if root is not None else workspaces_home()
    if not base.is_dir():
        return []
    return sorted(d.name for d in base.iterdir() if (d / WORKSPACE_FILENAME).is_file())


def unique_dataset_ids(roots: Sequence[str | Path]) -> list[str]:
    """One dataset_id per root: the folder name, suffixed ``_2``, ``_3``... when two folders share a name."""
    used: set[str] = set()
    out: list[str] = []
    for root in roots:
        base = Path(root).name.replace(SCENE_SEPARATOR, "_").strip() or "project"
        candidate, n = base, 1
        while candidate in used:
            n += 1
            candidate = f"{base}_{n}"
        used.add(candidate)
        out.append(candidate)
    return out


def default_display_names(dataset_ids: Sequence[str]) -> list[str]:
    """Short names: the ids with their shared leading part removed at a ``_``/``-``/space boundary.

    ``Project_3.13_single tp_3.15%_488`` and ``Project_3.13_single tp_25%_488`` show as
    ``3.15%_488`` and ``25%_488``. A single id, or ids whose shared part would leave
    an empty name, are returned unchanged.
    """
    if len(dataset_ids) < 2:
        return list(dataset_ids)
    prefix = os.path.commonprefix(list(dataset_ids))
    cut = max((m.end() for m in _PREFIX_BREAK.finditer(prefix)), default=0)
    short = [d[cut:] for d in dataset_ids]
    if cut == 0 or any(not s for s in short) or len(set(short)) < len(short):
        return list(dataset_ids)
    return short


def comparison_name(roots: Iterable[str | Path]) -> str:
    """The folder name of an unsaved comparison of ``roots``: ``compare-<hash>``, the same for the same set.

    The hash is over the resolved roots in any order, so reopening the same
    projects finds the same folder (its presets and view settings) again.
    """
    import hashlib

    keys = sorted({Path(r).resolve().as_posix() for r in roots})
    return "compare-" + hashlib.sha1("\n".join(keys).encode("utf-8")).hexdigest()[:10]


def comparison_workspace(roots: Sequence[str | Path], *, chain: str | None = None) -> ViewerWorkspace:
    """An unsaved workspace over ``roots`` (:func:`project_entries`), named by :func:`comparison_name`."""
    return ViewerWorkspace(name=comparison_name(roots), projects=project_entries(roots, chain=chain), chain=chain)


def project_entries(roots: Iterable[str | Path], *, chain: str | None = None) -> list[ProjectEntry]:
    """Default entries for ``roots``: unique folder-name ids, shortened display names, an optional shared chain."""
    paths = [Path(r) for r in roots]
    ids = unique_dataset_ids(paths)
    names = default_display_names(ids)
    return [
        ProjectEntry(root=p, dataset_id=i, display_name=n if n != i else "", chain=chain)
        for p, i, n in zip(paths, ids, names, strict=True)
    ]
