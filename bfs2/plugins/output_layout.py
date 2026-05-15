"""Plugin output layout helper.

Defines the canonical type-based subfolder structure under
``<project_root>/plugin_output/<plugin_slug>/`` so that postprocessing
can autodiscover artifacts and route them correctly (raster → OME-Zarr,
tables/plots/metadata → combined project manifest).

Subfolders (created lazily via ``ensure()``):

* ``images/``   – grayscale/intensity rasters (TIFF) → OME-Zarr image
* ``labels/``   – integer label maps / masks (TIFF) → OME-Zarr labels
* ``tables/``   – CSV / Parquet
* ``plots/``    – PNG / SVG / HTML (may be nested, e.g. ``per_label/<base>/``)
* ``arrays/``   – NPY / NPZ raw arrays
* ``metadata/`` – JSON (per-file processing metadata)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

ArtifactKind = Literal["images", "labels", "tables", "plots", "arrays", "metadata"]

ARTIFACT_KINDS: tuple[ArtifactKind, ...] = (
    "images",
    "labels",
    "tables",
    "plots",
    "arrays",
    "metadata",
)


@dataclass(frozen=True)
class PluginOutputLayout:
    """Canonical output directory layout for a single plugin.

    Construct via :meth:`for_plugin` (recommended) or directly from a
    ``root`` Path. Subfolder properties return paths without creating
    them; call :meth:`ensure` to materialize the dirs a plugin actually
    uses.
    """

    root: Path

    @property
    def images(self) -> Path:
        return self.root / "images"

    @property
    def labels(self) -> Path:
        return self.root / "labels"

    @property
    def tables(self) -> Path:
        return self.root / "tables"

    @property
    def plots(self) -> Path:
        return self.root / "plots"

    @property
    def arrays(self) -> Path:
        return self.root / "arrays"

    @property
    def metadata(self) -> Path:
        return self.root / "metadata"

    def path_for(self, kind: ArtifactKind) -> Path:
        return self.root / kind

    def ensure(self, *kinds: ArtifactKind) -> None:
        """Create the plugin root and any requested subfolders."""
        self.root.mkdir(parents=True, exist_ok=True)
        for kind in kinds:
            if kind not in ARTIFACT_KINDS:
                raise ValueError(f"Unknown artifact kind: {kind!r}. Valid kinds: {ARTIFACT_KINDS}")
            (self.root / kind).mkdir(parents=True, exist_ok=True)

    def kind_scene_dir(self, artifact: ArtifactKind, kind: str, scene: str) -> Path:
        """Return ``<root>/<artifact>/<kind>/<scene>/`` and create it.

        Mirrors the ``preprocessed/<kind>/<scene>/`` layout so plugin outputs
        package cleanly to OME-Zarr. Use this for every per-scene write
        instead of writing directly under ``self.<artifact>`` so all
        timepoints for one scene live side by side in one folder.
        """
        if artifact not in ARTIFACT_KINDS:
            raise ValueError(f"Unknown artifact kind: {artifact!r}. Valid kinds: {ARTIFACT_KINDS}")
        path = self.root / artifact / kind / scene
        path.mkdir(parents=True, exist_ok=True)
        return path

    @classmethod
    def for_plugin(cls, project_root: Path, plugin_id: str) -> PluginOutputLayout:
        """Build a layout rooted at ``<project_root>/plugin_output/<plugin_id>/``."""
        return cls(Path(project_root) / "plugin_output" / plugin_id)
