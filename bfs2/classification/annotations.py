"""
Annotation management for mitotic stage classification.

Provides customizable annotation templates and persistence for
napari-based cell annotation workflows.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


# Default mitotic stage classes
# Note: Shortcuts use letter keys that DON'T conflict with napari's defaults
# Reserved by napari: 1-7 (tools), A (select all), B (back/preserve), D (direct),
#                     E (ellipse), F (fill/front), I (insert), L (line/picker),
#                     M (new label), O (orient), P (paint/polygon), R (rectangle),
#                     S (select), T (path), V (visibility), X (swap/remove),
#                     Y (2D/3D), Z (pan/zoom)
# Safe keys: C, G, H, J, K, N, Q, U, W
# Keys chosen: q=interphase, w=prophase, g=prometaphase, h=metaphase,
#              j=anaphase, k=telophase, c=cytokinesis, n=apoptosis, u=artifact
DEFAULT_MITOTIC_STAGES = [
    {"name": "interphase", "shortcut": "q", "color": "#808080", "description": "Normal non-dividing cell"},
    {
        "name": "prophase",
        "shortcut": "w",
        "color": "#FFD700",
        "description": "Chromatin condensing, nuclear envelope intact",
    },
    {
        "name": "prometaphase",
        "shortcut": "g",
        "color": "#FFA500",
        "description": "Nuclear envelope breakdown, chromosomes attaching",
    },
    {"name": "metaphase", "shortcut": "h", "color": "#FF4500", "description": "Chromosomes aligned at metaphase plate"},
    {"name": "anaphase", "shortcut": "j", "color": "#FF0000", "description": "Sister chromatids separating"},
    {"name": "telophase", "shortcut": "k", "color": "#DC143C", "description": "Nuclear envelope reforming"},
    {"name": "cytokinesis", "shortcut": "c", "color": "#8B0000", "description": "Cell division completing"},
    {"name": "apoptosis", "shortcut": "n", "color": "#4B0082", "description": "Cell death"},
    {"name": "artifact", "shortcut": "u", "color": "#000000", "description": "Segmentation error or debris"},
]


@dataclass
class AnnotationClass:
    """A single annotation class definition."""

    name: str
    shortcut: str = ""
    color: str = "#808080"
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "shortcut": self.shortcut,
            "color": self.color,
            "description": self.description,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> AnnotationClass:
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


@dataclass
class AnnotationTemplate:
    """
    Template defining annotation classes and configuration.

    Customizable template for different annotation workflows
    (mitotic stages, cell types, quality labels, etc.)
    """

    name: str = "mitotic_stages"
    description: str = "Mitotic cell stage classification"
    classes: list[AnnotationClass] = field(default_factory=list)
    allow_multiple: bool = False  # Allow multiple labels per object
    require_confidence: bool = False  # Require confidence score
    version: str = "1.0"

    def __post_init__(self):
        if not self.classes:
            self.classes = [AnnotationClass(**c) for c in DEFAULT_MITOTIC_STAGES]

    @property
    def class_names(self) -> list[str]:
        return [c.name for c in self.classes]

    @property
    def shortcuts(self) -> dict[str, str]:
        return {c.shortcut: c.name for c in self.classes if c.shortcut}

    @property
    def colors(self) -> dict[str, str]:
        return {c.name: c.color for c in self.classes}

    def get_class(self, name: str) -> AnnotationClass | None:
        for c in self.classes:
            if c.name == name:
                return c
        return None

    def add_class(self, name: str, shortcut: str = "", color: str = "#808080", description: str = "") -> None:
        """Add a new annotation class."""
        if name in self.class_names:
            raise ValueError(f"Class '{name}' already exists")
        self.classes.append(
            AnnotationClass(
                name=name,
                shortcut=shortcut,
                color=color,
                description=description,
            )
        )

    def remove_class(self, name: str) -> None:
        """Remove an annotation class."""
        self.classes = [c for c in self.classes if c.name != name]

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "classes": [c.to_dict() for c in self.classes],
            "allow_multiple": self.allow_multiple,
            "require_confidence": self.require_confidence,
            "version": self.version,
        }

    def save(self, path: str | Path) -> None:
        """Save template to JSON file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)
        logger.info(f"Saved annotation template to {path}")

    @classmethod
    def load(cls, path: str | Path) -> AnnotationTemplate:
        """Load template from JSON file."""
        path = Path(path)
        with open(path) as f:
            d = json.load(f)

        classes = [AnnotationClass.from_dict(c) for c in d.get("classes", [])]

        return cls(
            name=d.get("name", "custom"),
            description=d.get("description", ""),
            classes=classes,
            allow_multiple=d.get("allow_multiple", False),
            require_confidence=d.get("require_confidence", False),
            version=d.get("version", "1.0"),
        )

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> AnnotationTemplate:
        """Create template from dictionary."""
        classes = [AnnotationClass.from_dict(c) for c in d.get("classes", [])]
        return cls(
            name=d.get("name", "custom"),
            description=d.get("description", ""),
            classes=classes,
            allow_multiple=d.get("allow_multiple", False),
            require_confidence=d.get("require_confidence", False),
            version=d.get("version", "1.0"),
        )


@dataclass
class Annotation:
    """A single annotation instance."""

    object_id: int
    timepoint: int
    label: str
    scene_id: str = ""  # Scene identifier
    # Project/plate of origin. Empty for a single-project set, which is every
    # annotation file written before pooling existed.
    dataset_id: str = ""
    track_id: int | None = None  # Track ID from tracking (linked to object_id via LUT)
    timestamp: str = ""
    confidence: float | None = None
    notes: str = ""
    annotator: str = ""

    def __post_init__(self):
        if not self.timestamp:
            self.timestamp = datetime.now().isoformat()

    def to_dict(self) -> dict[str, Any]:
        return {
            "object_id": self.object_id,
            "timepoint": self.timepoint,
            "label": self.label,
            "scene_id": self.scene_id,
            "dataset_id": self.dataset_id,
            "track_id": self.track_id,
            "timestamp": self.timestamp,
            "confidence": self.confidence,
            "notes": self.notes,
            "annotator": self.annotator,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Annotation:
        """Create Annotation from dictionary, filtering to valid fields only."""
        # Handle backwards compatibility: 'position' -> 'scene_id', 'track_id' -> 'object_id'
        data = dict(d)
        if "position" in data and "scene_id" not in data:
            data["scene_id"] = data.pop("position")
        # Backwards compatibility: support old 'track_id' key
        if "track_id" in data and "object_id" not in data:
            data["object_id"] = data.pop("track_id")
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


class AnnotationManager:
    """
    Manages annotations for a dataset.

    Handles annotation storage, retrieval, and export for
    training classification models.

    Parameters
    ----------
    template : AnnotationTemplate
        Template defining available annotation classes
    save_path : Path, optional
        Path for auto-saving annotations

    Examples
    --------
    >>> manager = AnnotationManager()
    >>> manager.add_annotation(object_id=1, timepoint=0, label="metaphase")
    >>> manager.get_annotation(object_id=1, timepoint=0)
    'metaphase'
    >>> manager.save("annotations.json")
    """

    def __init__(
        self,
        template: AnnotationTemplate | None = None,
        save_path: str | Path | None = None,
    ):
        self.template = template or AnnotationTemplate()
        self.save_path = Path(save_path) if save_path else None
        # Annotations are keyed by (scene_id, object_id, timepoint) so that
        # the same (object_id, timepoint) pair across different scenes does
        # not collide. scene_id is normalized to str ("" for legacy data).
        self._annotations: dict[tuple[str, str, int, int], Annotation] = {}
        self._history: list[dict[str, Any]] = []

    @staticmethod
    def _make_key(scene_id: Any, object_id: int, timepoint: int, dataset_id: Any = "") -> tuple[str, str, int, int]:
        """Normalize a key tuple ``(dataset_id, scene_id, object_id, timepoint)``.

        ``dataset_id`` identifies the project/plate a row came from. It leads
        the tuple but trails the signature so the existing three-argument
        calls keep working unchanged, and it defaults to "" so every
        annotation file written before this column existed keys exactly as it
        did before.

        Pooling two projects is only safe if scene ids happen to be unique
        across them. They usually are — the barcode and date are embedded in
        the name — but that is a property of one naming convention, not
        something the code enforced, and the failure is silent: feature rows
        from one plate quietly acquire another plate's labels. An explicit
        column is a guarantee rather than an accident.

        Only ``None`` collapses to "". Falsey-but-not-None values like
        ``0`` or ``False`` would silently collide with the empty / legacy
        bucket under the previous ``str(scene_id or "")`` form, which
        caused cross-scene key collisions in datasets with integer scene
        IDs (CodeRabbit feedback on PR #161).
        """
        normalized_scene = "" if scene_id is None else str(scene_id)
        normalized_dataset = "" if dataset_id is None else str(dataset_id)
        return (normalized_dataset, normalized_scene, int(object_id), int(timepoint))

    @property
    def class_names(self) -> list[str]:
        return self.template.class_names

    @property
    def shortcuts(self) -> dict[str, str]:
        return self.template.shortcuts

    @property
    def colors(self) -> dict[str, str]:
        return self.template.colors

    def add_annotation(
        self,
        object_id: int = None,
        timepoint: int = None,
        label: str = None,
        scene_id: str = "",
        confidence: float | None = None,
        notes: str = "",
        annotator: str = "",
        track_id: int | None = None,
        dataset_id: str = "",
    ) -> None:
        """
        Add or update an annotation.

        Parameters
        ----------
        object_id : int
            Object ID (label value from segmentation mask)
        timepoint : int
            Time point index
        label : str
            Annotation label (must be in template)
        scene_id : str, optional
            Scene identifier (e.g., "Pos0", "plate1_A1_P0")
        confidence : float, optional
            Confidence score (0-1)
        notes : str, optional
            Additional notes
        annotator : str, optional
            Annotator name/ID
        track_id : int, optional
            Track ID from tracking (linked to object_id via LUT)
            If object_id is None and track_id is provided, track_id is used as object_id
            for backwards compatibility
        dataset_id : str, optional
            Project/plate this annotation came from. Empty for a
            single-project set; required to pool several, and to run the
            leave-one-plate-out check that says whether pooling is safe.
        """
        # Handle backwards compatibility: if only track_id provided, use it as object_id
        if object_id is None and track_id is not None:
            object_id = track_id
            track_id = None  # Clear track_id since it was used as object_id alias

        if label not in self.class_names:
            raise ValueError(f"Invalid label '{label}'. Valid labels: {self.class_names}")

        key = self._make_key(scene_id, object_id, timepoint, dataset_id)
        annotation = Annotation(
            object_id=object_id,
            timepoint=timepoint,
            label=label,
            scene_id=scene_id,
            dataset_id=dataset_id,
            track_id=track_id,
            confidence=confidence,
            notes=notes,
            annotator=annotator,
        )

        # Track history
        if key in self._annotations:
            self._history.append(
                {
                    "action": "update",
                    "old": self._annotations[key].to_dict(),
                    "new": annotation.to_dict(),
                }
            )
        else:
            self._history.append(
                {
                    "action": "add",
                    "annotation": annotation.to_dict(),
                }
            )

        self._annotations[key] = annotation

        # Auto-save if path set
        if self.save_path:
            self.save(self.save_path)

    def _resolve_key(
        self,
        object_id: int,
        timepoint: int,
        scene_id: str | None,
        dataset_id: str | None = None,
    ) -> tuple[str, str, int, int] | None:
        """Resolve a lookup key.

        Keys are ``(dataset_id, scene_id, object_id, timepoint)``. Given both a
        scene and a dataset the key is exact. Given a scene alone, an exact
        match on the empty dataset is tried first and then any dataset is
        accepted -- without that fallback a *pooled* annotation, stored under
        its plate's dataset_id, is invisible to every caller that does not
        happen to know it, and remove_annotation silently removes nothing.
        Given neither, the first entry matching (object_id, timepoint) wins,
        which is the single-scene behaviour callers have always had.
        """
        oid = int(object_id)
        tp = int(timepoint)
        if scene_id is not None and dataset_id is not None:
            return self._make_key(scene_id, oid, tp, dataset_id)
        if scene_id is not None:
            exact = self._make_key(scene_id, oid, tp)
            if exact in self._annotations:
                return exact
            for key in self._annotations:
                if key[1] == str(scene_id) and key[2] == oid and key[3] == tp:
                    return key
            return exact
        for key in self._annotations:
            # key is (dataset_id, scene_id, object_id, timepoint)
            if key[2] == oid and key[3] == tp:
                return key
        return None

    def remove_annotation(
        self,
        object_id: int = None,
        timepoint: int = None,
        track_id: int = None,
        scene_id: str | None = None,
        dataset_id: str | None = None,
    ) -> bool:
        """Remove an annotation. Returns whether one was actually removed.

        When ``scene_id`` is provided, only the annotation belonging to that
        scene is removed. Without it, the first matching (object_id, timepoint)
        across any scene is removed for backwards compatibility.

        The return value matters: a caller removing bad training examples has
        no other way to tell "removed" from "never found", and silently
        removing nothing looks exactly like success.
        """
        # Backwards compatibility
        if object_id is None and track_id is not None:
            object_id = track_id
        key = self._resolve_key(object_id, timepoint, scene_id, dataset_id)
        if key is not None and key in self._annotations:
            self._history.append(
                {
                    "action": "remove",
                    "annotation": self._annotations[key].to_dict(),
                }
            )
            del self._annotations[key]

            if self.save_path:
                self.save(self.save_path)
            return True
        return False

    def get_annotation(
        self,
        object_id: int = None,
        timepoint: int = None,
        track_id: int = None,
        scene_id: str | None = None,
    ) -> str | None:
        """Get annotation label for a specific object."""
        # Backwards compatibility
        if object_id is None and track_id is not None:
            object_id = track_id
        key = self._resolve_key(object_id, timepoint, scene_id)
        if key is not None and key in self._annotations:
            return self._annotations[key].label
        return None

    def get_annotation_full(
        self,
        object_id: int = None,
        timepoint: int = None,
        track_id: int = None,
        scene_id: str | None = None,
    ) -> Annotation | None:
        """Get full annotation object."""
        # Backwards compatibility
        if object_id is None and track_id is not None:
            object_id = track_id
        key = self._resolve_key(object_id, timepoint, scene_id)
        if key is None:
            return None
        return self._annotations.get(key)

    def get_annotations_for_object(self, object_id: int) -> dict[int, str]:
        """Get all annotations for an object across timepoints.

        Note: if the same object_id exists in multiple scenes, later scenes
        overwrite earlier ones in the returned dict. Pass scene_id-aware
        lookups via ``get_annotation(..., scene_id=...)`` for unambiguous
        retrieval.
        """
        # Keys are (dataset_id, scene_id, object_id, timepoint).
        return {tp: ann.label for (_did, _sid, oid, tp), ann in self._annotations.items() if oid == object_id}

    def get_annotations_for_track(self, track_id: int) -> dict[int, str]:
        """Deprecated: Use get_annotations_for_object instead."""
        return self.get_annotations_for_object(track_id)

    def get_annotations_for_timepoint(self, timepoint: int) -> dict[int, str]:
        """Get all annotations for a timepoint, keyed by object_id.

        Collapses across scenes AND datasets: the same object_id in two scenes,
        or in two pooled plates, yields one entry and the last one wins. That is
        why nothing in BFS2 calls this — use
        :meth:`get_annotations_for_scene_timepoint`, which filters by scene, and
        pass a scene explicitly when pooling.
        """
        # Keys are (dataset_id, scene_id, object_id, timepoint).
        return {oid: ann.label for (_did, _sid, oid, tp), ann in self._annotations.items() if tp == timepoint}

    def get_annotations_for_scene_timepoint(self, scene_id: str | None, timepoint: int) -> dict[int, str]:
        """Get {object_id: label} for a given scene and timepoint.

        Unlike get_annotations_for_timepoint, this filters by scene_id so the
        same object_id in different scenes does not collide. When scene_id is
        empty or None, falls back to all scenes (single-scene behavior).
        """
        # Keys are (dataset_id, scene_id, object_id, timepoint).
        if scene_id is None or scene_id == "":
            return {oid: ann.label for (_did, _sid, oid, tp), ann in self._annotations.items() if tp == timepoint}
        scene_key = str(scene_id)
        return {
            oid: ann.label
            for (_did, sid, oid, tp), ann in self._annotations.items()
            if tp == timepoint and str(sid) == scene_key
        }

    def backfill_track_ids(self, lut: dict[tuple[str, int, int], int]) -> int:
        """Auto-fill missing track_id from a (scene_id, timepoint, object_id) LUT.

        Populates the Track ID for existing/loaded annotations whose ``track_id``
        is currently ``None`` when the LUT has a matching record. Annotations that
        already have a track_id are left untouched. Returns the number filled.
        """
        n = 0
        for ann in self._annotations.values():
            if ann.track_id is None:
                tid = lut.get((ann.scene_id, ann.timepoint, ann.object_id))
                if tid is not None:
                    ann.track_id = tid
                    n += 1
        return n

    def get_all_annotations(self) -> list[dict[str, Any]]:
        """Get all annotations as list of dicts."""
        return [ann.to_dict() for ann in self._annotations.values()]

    def __len__(self) -> int:
        return len(self._annotations)

    def to_dataframe(self):
        """
        Convert annotations to pandas DataFrame.

        Returns
        -------
        df : DataFrame
            Annotations with columns: track_id, timepoint, label, ...
        """
        import pandas as pd

        return pd.DataFrame(self.get_all_annotations())

    def merge_with_features(self, features_df, label_column: str = "annotation"):
        """
        Merge annotations with features DataFrame.

        The join key is (scene_id, timepoint, object_id) when both the
        annotation and the features DataFrame carry a ``scene_id`` column;
        otherwise it falls back to (timepoint, object_id). Including scene_id
        prevents cross-scene collisions where different scenes contain cells
        with identical (object_id, timepoint) pairs — e.g. object 5 at t=1 in
        Pos0 is a different cell than object 5 at t=1 in Pos1.

        Parameters
        ----------
        features_df : DataFrame
            Features DataFrame with object_id and timepoint columns (and
            optionally scene_id).
        label_column : str
            Column name for annotation labels

        Returns
        -------
        df : DataFrame
            Features with annotation column added
        """

        df = features_df.copy()
        df[label_column] = None

        # Determine which column to use for object ID (support both object_id and track_id)
        id_col = "object_id" if "object_id" in df.columns else "track_id"

        features_has_scene = "scene_id" in df.columns
        # Normalize to string for reliable comparison across int/str scene IDs
        # (e.g. "Pos0" vs 0). fillna("") handles CSV-loaded NaNs that would
        # otherwise compare unequal to ""/None ann_scene values. A missing
        # scene_id on either side is coerced to "" and compared as "" — the
        # previous behavior skipped scene filtering whenever *either* side
        # was empty, which meant an annotation saved with scene_id="" would
        # label every feature row with the same (object_id, timepoint)
        # across every scene — the exact cross-scene leak this module is
        # supposed to prevent. Always filter on scene_id when the features
        # DataFrame has the column.
        features_scene_series = df["scene_id"].fillna("").astype(str) if features_has_scene else None

        # dataset_id extends the same logic one level out. Two projects can
        # hold the same (scene_id, object_id, timepoint) — that is the whole
        # reason the column exists — so a pooled feature table joined without
        # it would label one plate's cells from another plate's annotations.
        # Only filter on it when BOTH sides carry it, so a single-project
        # table (every dataset_id "") joins exactly as it did before.
        features_has_dataset = "dataset_id" in df.columns
        features_dataset_series = df["dataset_id"].fillna("").astype(str) if features_has_dataset else None
        annotations_have_dataset = any(str(getattr(ann, "dataset_id", "") or "") for ann in self._annotations.values())

        for ann in self._annotations.values():
            object_id = ann.object_id
            timepoint = ann.timepoint
            mask = (df[id_col] == object_id) & (df["timepoint"] == timepoint)
            # Only None collapses to ""; preserve falsey values like 0/False
            # so they don't cross-collide with the legacy/empty-scene bucket.
            ann_scene_raw = getattr(ann, "scene_id", None)
            ann_scene = "" if ann_scene_raw is None else str(ann_scene_raw)
            if features_has_scene and features_scene_series is not None:
                mask &= features_scene_series == ann_scene
            if annotations_have_dataset and features_has_dataset and features_dataset_series is not None:
                ann_dataset_raw = getattr(ann, "dataset_id", None)
                ann_dataset = "" if ann_dataset_raw is None else str(ann_dataset_raw)
                mask &= features_dataset_series == ann_dataset
            df.loc[mask, label_column] = ann.label

        return df

    def get_class_distribution(self) -> dict[str, int]:
        """Get count of annotations per class."""
        from collections import Counter

        labels = [ann.label for ann in self._annotations.values()]
        return dict(Counter(labels))

    def save(self, path: str | Path) -> None:
        """
        Save annotations to JSON file.

        Parameters
        ----------
        path : str or Path
            Output file path
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        data = {
            "template": self.template.to_dict(),
            "annotations": self.get_all_annotations(),
            "metadata": {
                "saved_at": datetime.now().isoformat(),
                "n_annotations": len(self._annotations),
            },
        }

        with open(path, "w") as f:
            json.dump(data, f, indent=2)

        logger.info(f"Saved {len(self._annotations)} annotations to {path}")

    @classmethod
    def load(cls, path: str | Path) -> AnnotationManager:
        """
        Load annotations from JSON file.

        Parameters
        ----------
        path : str or Path
            Input file path

        Returns
        -------
        manager : AnnotationManager
            Loaded annotation manager
        """
        path = Path(path)
        with open(path) as f:
            data = json.load(f)

        template = AnnotationTemplate.from_dict(data.get("template", {}))
        manager = cls(template=template, save_path=path)

        for ann_dict in data.get("annotations", []):
            ann = Annotation.from_dict(ann_dict)
            manager._annotations[
                cls._make_key(ann.scene_id, ann.object_id, ann.timepoint, getattr(ann, "dataset_id", ""))
            ] = ann

        logger.info(f"Loaded {len(manager._annotations)} annotations from {path}")

        return manager

    def export_for_training(
        self,
        features_df,
        output_path: str | Path | None = None,
    ):
        """
        Export annotated features for training.

        Parameters
        ----------
        features_df : DataFrame
            Features DataFrame
        output_path : Path, optional
            Output CSV path

        Returns
        -------
        df : DataFrame
            Annotated features ready for training
        """
        df = self.merge_with_features(features_df)

        # Filter to annotated only
        annotated = df[df["annotation"].notna()]

        if output_path:
            annotated.to_csv(output_path, index=False)
            logger.info(f"Exported {len(annotated)} annotated samples to {output_path}")

        return annotated


def create_custom_template(
    name: str,
    classes: list[dict[str, str]],
    description: str = "",
) -> AnnotationTemplate:
    """
    Create a custom annotation template.

    Parameters
    ----------
    name : str
        Template name
    classes : list of dict
        List of class definitions with keys: name, shortcut, color, description
    description : str
        Template description

    Returns
    -------
    template : AnnotationTemplate
        Custom template

    Examples
    --------
    >>> template = create_custom_template(
    ...     name="cell_health",
    ...     classes=[
    ...         {"name": "healthy", "shortcut": "1", "color": "#00FF00"},
    ...         {"name": "stressed", "shortcut": "2", "color": "#FFFF00"},
    ...         {"name": "dead", "shortcut": "3", "color": "#FF0000"},
    ...     ]
    ... )
    """
    return AnnotationTemplate(
        name=name,
        description=description,
        classes=[AnnotationClass.from_dict(c) for c in classes],
    )
