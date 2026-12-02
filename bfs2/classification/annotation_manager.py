"""
Annotation manager for storing and loading cell/nucleus class annotations.

This module provides functionality to:
- Store annotations made in Napari's labels layer
- Save/load annotations to/from JSON and CSV formats
- Merge annotations from multiple sessions
- Export annotations for classifier training

Annotations are stored as mappings of (object_id, timepoint) -> class_label.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class CellAnnotation:
    """Single cell/nucleus annotation.

    Attributes
    ----------
    object_id : int
        Object ID of the annotated cell (label value from segmentation mask)
    timepoint : int
        Timepoint of annotation (or -1 for object-level annotation)
    class_label : str
        Class name assigned to this cell
    class_id : int
        Numeric class ID
    label_id : Optional[int]
        Original segmentation label ID (if available)
    centroid : Optional[tuple[float, float, float]]
        (z, y, x) centroid at annotation time
    scene_id : str
        Scene identifier (e.g., "Pos0", "plate1_A1_P0")
    confidence : float
        Confidence score (1.0 for manual annotations)
    source : str
        Source of annotation ("manual", "predicted", "imported")
    timestamp : str
        ISO format timestamp of when annotation was created
    """

    object_id: int
    timepoint: int
    class_label: str
    class_id: int
    label_id: int | None = None
    centroid: tuple[float, float, float] | None = None
    scene_id: str = ""
    # Project/plate of origin. Empty for a single-project set, which is every
    # annotation file written before pooling existed.
    dataset_id: str = ""
    confidence: float = 1.0
    source: str = "manual"
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "object_id": self.object_id,
            "timepoint": self.timepoint,
            "class_label": self.class_label,
            "class_id": self.class_id,
            "label_id": self.label_id,
            "centroid": list(self.centroid) if self.centroid else None,
            "scene_id": self.scene_id,
            "dataset_id": self.dataset_id,
            "confidence": self.confidence,
            "source": self.source,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CellAnnotation:
        """Create from dictionary.

        Handles both 'class_label' and 'label' keys for backwards compatibility
        with annotations saved by the annotations.py AnnotationManager.
        Also handles 'track_id' -> 'object_id' for backwards compatibility.
        """
        centroid = data.get("centroid")
        if centroid is not None:
            centroid = tuple(centroid)

        # Support both 'class_label' (new format) and 'label' (annotations.py format)
        class_label = data.get("class_label")
        if class_label is None:
            class_label = data.get("label")
        if class_label is None:
            raise KeyError(
                f"Annotation data must contain 'class_label' or 'label' key. Available keys: {list(data.keys())}"
            )

        # class_id may not exist in annotations.py format, default to 0
        class_id = data.get("class_id", 0)

        # Support both 'object_id' (new) and 'track_id' (old) for backwards
        # compatibility. Explicit None checks, not `or`: object_id 0 is falsy,
        # so `a or b` skipped straight past a real id and raised "must contain
        # object_id" for an annotation that had one. Same trap `_make_key`
        # documents for scene_id.
        object_id = data.get("object_id")
        if object_id is None:
            object_id = data.get("track_id")
        if object_id is None:
            raise KeyError("Annotation data must contain 'object_id' or 'track_id'")

        return cls(
            object_id=object_id,
            timepoint=data["timepoint"],
            class_label=class_label,
            class_id=class_id,
            label_id=data.get("label_id"),
            centroid=centroid,
            # Support both 'scene_id' (new) and 'position' (old annotations.py format)
            scene_id=data.get("scene_id") if data.get("scene_id") is not None else data.get("position", ""),
            dataset_id=data.get("dataset_id", "") or "",
            confidence=data.get("confidence", 1.0),
            source=data.get("source", "manual"),
            timestamp=data.get("timestamp", datetime.now().isoformat()),
        )


class CellAnnotationManager:
    """
    Manager for cell/nucleus classification annotations.

    Handles storage, loading, and manipulation of class annotations made
    in Napari's visualization interface.

    Attributes
    ----------
    annotations : dict[tuple[int, int], CellAnnotation]
        Mapping of (object_id, timepoint) -> CellAnnotation
    class_names : list[str]
        Ordered list of class names (index = class_id)
    metadata : dict[str, Any]
        Metadata about the annotation set

    Examples
    --------
    >>> manager = CellAnnotationManager()
    >>> manager.add_class("healthy")
    >>> manager.add_class("apoptotic")
    >>> manager.annotate(object_id=1, timepoint=5, class_label="healthy")
    >>> manager.save("annotations.json")
    """

    def __init__(self, class_names: list[str] | None = None, class_colors: dict[str, str] | None = None):
        """
        Initialize annotation manager.

        Parameters
        ----------
        class_names : list[str], optional
            Initial list of class names. First class (index 0) is typically
            "unlabeled" or "unknown".
        class_colors : dict[str, str], optional
            Mapping of class name to hex color (e.g., {"interphase": "#808080"})
        """
        # Keyed by (scene_id, object_id, timepoint) so identical
        # (object_id, timepoint) pairs across different scenes do not collide.
        self.annotations: dict[tuple[str, str, int, int], CellAnnotation] = {}
        self.class_names: list[str] = class_names if class_names else ["unlabeled"]
        self.class_colors: dict[str, str] = class_colors if class_colors else {}
        self.metadata: dict[str, Any] = {
            "created": datetime.now().isoformat(),
            "modified": datetime.now().isoformat(),
            "version": "1.0",
        }

    def add_class(self, class_name: str) -> int:
        """
        Add a new class to the annotation schema.

        Parameters
        ----------
        class_name : str
            Name of the new class

        Returns
        -------
        int
            Class ID (index in class_names list)
        """
        if class_name in self.class_names:
            return self.class_names.index(class_name)

        self.class_names.append(class_name)
        self._update_modified()
        logger.info(f"Added class '{class_name}' with ID {len(self.class_names) - 1}")
        return len(self.class_names) - 1

    def remove_class(self, class_name: str) -> bool:
        """
        Remove a class from the schema.

        Annotations with this class are not removed but will have invalid class_id.

        Parameters
        ----------
        class_name : str
            Name of class to remove

        Returns
        -------
        bool
            True if class was removed, False if not found
        """
        if class_name not in self.class_names or class_name == "unlabeled":
            return False

        self.class_names.remove(class_name)
        self._update_modified()
        logger.info(f"Removed class '{class_name}'")
        return True

    def get_class_id(self, class_label: str) -> int:
        """Get class ID for a class name, adding if not exists."""
        if class_label not in self.class_names:
            return self.add_class(class_label)
        return self.class_names.index(class_label)

    def annotate(
        self,
        object_id: int = None,
        timepoint: int = None,
        class_label: str = None,
        label_id: int | None = None,
        centroid: tuple[float, float, float] | None = None,
        scene_id: str = "",
        confidence: float = 1.0,
        source: str = "manual",
        dataset_id: str = "",
        # Backwards compatibility alias
        track_id: int = None,
    ) -> CellAnnotation:
        """
        Add or update an annotation.

        Parameters
        ----------
        object_id : int
            Object ID of the cell (label value from segmentation mask)
        timepoint : int
            Timepoint of annotation (-1 for object-level)
        class_label : str
            Class name to assign
        label_id : int, optional
            Original segmentation label ID
        centroid : tuple, optional
            (z, y, x) centroid coordinates
        scene_id : str, optional
            Scene identifier (e.g., "Pos0")
        confidence : float, optional
            Confidence score (default 1.0 for manual)
        source : str, optional
            Annotation source ("manual", "predicted", "imported")
        dataset_id : str, optional
            Project/plate this annotation came from. Empty for a
            single-project set; required to pool several, and to run the
            leave-one-plate-out check that says whether pooling is safe.
        track_id : int, optional
            Deprecated alias for object_id (backwards compatibility)

        Returns
        -------
        CellAnnotation
            The created or updated annotation
        """
        # Backwards compatibility
        if object_id is None and track_id is not None:
            object_id = track_id

        class_id = self.get_class_id(class_label)

        annotation = CellAnnotation(
            object_id=object_id,
            timepoint=timepoint,
            class_label=class_label,
            class_id=class_id,
            label_id=label_id,
            centroid=centroid,
            scene_id=scene_id,
            dataset_id=dataset_id,
            confidence=confidence,
            source=source,
        )

        key = self._make_key(scene_id, object_id, timepoint, dataset_id)
        self.annotations[key] = annotation
        self._update_modified()

        logger.debug(f"Annotated object {object_id} at t={timepoint} scene={scene_id!r} as '{class_label}'")
        return annotation

    @staticmethod
    def _make_key(scene_id: Any, object_id: int, timepoint: int, dataset_id: Any = "") -> tuple[str, str, int, int]:
        """Normalize a ``(dataset_id, scene_id, object_id, timepoint)`` key.

        ``dataset_id`` leads the tuple but trails the signature, so existing
        three-argument calls keep working and files written before this column
        existed key exactly as they did before (dataset_id "").

        Pooling projects is only safe if scene ids happen to be unique across
        them; without this element, feature rows from one plate silently
        acquire another plate's labels.

        Only ``None`` collapses to "". Falsey-but-not-None values (e.g.
        ``0`` or ``False``) preserve their string form so they don't
        cross-collide with the empty / legacy bucket — datasets with
        integer scene IDs would otherwise lose ``scene_id=0`` rows
        (CodeRabbit feedback on PR #161).
        """
        normalized_scene = "" if scene_id is None else str(scene_id)
        normalized_dataset = "" if dataset_id is None else str(dataset_id)
        return (normalized_dataset, normalized_scene, int(object_id), int(timepoint))

    def _resolve_key(
        self,
        object_id: int,
        timepoint: int,
        scene_id: str | None,
    ) -> tuple[str, str, int, int] | None:
        """Resolve a key.

        If ``scene_id`` is provided, build the exact key. Otherwise search for
        the first matching (object_id, timepoint) entry regardless of scene —
        this preserves the behavior that legacy callers rely on when they
        don't know the scene.
        """
        if scene_id is not None:
            return self._make_key(scene_id, object_id, timepoint)
        oid = int(object_id)
        tp = int(timepoint)
        for key in self.annotations:
            # key is (dataset_id, scene_id, object_id, timepoint)
            if key[2] == oid and key[3] == tp:
                return key
        return None

    def annotate_object(
        self,
        object_id: int,
        class_label: str,
        source: str = "manual",
    ) -> CellAnnotation:
        """
        Annotate an entire object (all timepoints).

        Uses timepoint=-1 to indicate object-level annotation.

        Parameters
        ----------
        object_id : int
            Object ID to annotate
        class_label : str
            Class name to assign
        source : str, optional
            Annotation source

        Returns
        -------
        CellAnnotation
            The object-level annotation
        """
        return self.annotate(
            object_id=object_id,
            timepoint=-1,
            class_label=class_label,
            source=source,
        )

    def annotate_track(self, track_id: int, class_label: str, source: str = "manual") -> CellAnnotation:
        """Deprecated: Use annotate_object instead."""
        return self.annotate_object(track_id, class_label, source)

    def remove_annotation(
        self,
        object_id: int = None,
        timepoint: int = None,
        track_id: int = None,
        scene_id: str | None = None,
    ) -> bool:
        """
        Remove an annotation.

        Parameters
        ----------
        object_id : int
            Object ID
        timepoint : int
            Timepoint
        track_id : int, optional
            Deprecated alias for object_id
        scene_id : str, optional
            Scene identifier; when provided, only the annotation from that
            scene is removed. Without it, the first matching entry across any
            scene is removed (legacy behavior).

        Returns
        -------
        bool
            True if annotation was removed, False if not found
        """
        # Backwards compatibility
        if object_id is None and track_id is not None:
            object_id = track_id
        key = self._resolve_key(object_id, timepoint, scene_id)
        if key is not None and key in self.annotations:
            del self.annotations[key]
            self._update_modified()
            return True
        return False

    def get_annotation(
        self,
        object_id: int = None,
        timepoint: int = None,
        track_id: int = None,
        scene_id: str | None = None,
    ) -> CellAnnotation | None:
        """
        Get annotation for a specific cell at a specific timepoint.

        Falls back to object-level annotation if no timepoint-specific one exists.

        Parameters
        ----------
        object_id : int
            Object ID
        timepoint : int
            Timepoint
        track_id : int, optional
            Deprecated alias for object_id
        scene_id : str, optional
            Scene identifier; when provided, only annotations from that scene
            are considered.

        Returns
        -------
        CellAnnotation or None
            The annotation if found
        """
        # Backwards compatibility
        if object_id is None and track_id is not None:
            object_id = track_id
        # First try exact match (scene-aware when scene_id provided)
        key = self._resolve_key(object_id, timepoint, scene_id)
        if key is not None and key in self.annotations:
            return self.annotations[key]

        # Fall back to object-level annotation (timepoint=-1) in the same scene
        obj_key = self._resolve_key(object_id, -1, scene_id)
        if obj_key is None:
            return None
        return self.annotations.get(obj_key)

    def get_class_label(
        self,
        object_id: int = None,
        timepoint: int = None,
        track_id: int = None,
        scene_id: str | None = None,
    ) -> str | None:
        """Get class label for a cell, or None if not annotated."""
        # Backwards compatibility
        if object_id is None and track_id is not None:
            object_id = track_id
        annotation = self.get_annotation(object_id, timepoint, scene_id=scene_id)
        return annotation.class_label if annotation else None

    def get_annotations_by_class(self, class_label: str) -> list[CellAnnotation]:
        """Get all annotations for a specific class."""
        return [a for a in self.annotations.values() if a.class_label == class_label]

    def get_annotated_object_ids(self) -> set[int]:
        """Get set of all annotated object IDs."""
        # key is (dataset_id, scene_id, object_id, timepoint)
        return {key[2] for key in self.annotations}

    def get_annotated_track_ids(self) -> set[int]:
        """Deprecated: Use get_annotated_object_ids instead."""
        return self.get_annotated_object_ids()

    def get_class_counts(self) -> dict[str, int]:
        """Get count of annotations per class."""
        counts = dict.fromkeys(self.class_names, 0)
        for annotation in self.annotations.values():
            if annotation.class_label in counts:
                counts[annotation.class_label] += 1
        return counts

    def to_dataframe(self) -> pd.DataFrame:
        """
        Convert annotations to DataFrame for training.

        Returns
        -------
        pd.DataFrame
            DataFrame with columns: object_id, timepoint, class_label, class_id,
            label_id, scene_id, dataset_id, centroid_z, centroid_y, centroid_x,
            confidence, source
        """
        if not self.annotations:
            return pd.DataFrame(
                columns=[
                    "object_id",
                    "timepoint",
                    "class_label",
                    "class_id",
                    "label_id",
                    "scene_id",
                    "dataset_id",
                    "centroid_z",
                    "centroid_y",
                    "centroid_x",
                    "confidence",
                    "source",
                ]
            )

        rows = []
        for annotation in self.annotations.values():
            row = {
                "object_id": annotation.object_id,
                "timepoint": annotation.timepoint,
                "class_label": annotation.class_label,
                "class_id": annotation.class_id,
                "label_id": annotation.label_id,
                "scene_id": annotation.scene_id,
                # Carried through so a pooled export keeps its provenance; a
                # round-trip that dropped it would silently un-pool the set.
                "dataset_id": annotation.dataset_id,
                "confidence": annotation.confidence,
                "source": annotation.source,
            }
            if annotation.centroid:
                row["centroid_z"] = annotation.centroid[0]
                row["centroid_y"] = annotation.centroid[1]
                row["centroid_x"] = annotation.centroid[2]
            else:
                row["centroid_z"] = np.nan
                row["centroid_y"] = np.nan
                row["centroid_x"] = np.nan
            rows.append(row)

        return pd.DataFrame(rows)

    def from_dataframe(
        self,
        df: pd.DataFrame,
        object_id_col: str = None,
        timepoint_col: str = "timepoint",
        class_label_col: str = "class_label",
        label_id_col: str | None = "label_id",
        scene_id_col: str | None = "scene_id",
        source: str = "imported",
        # Backwards compatibility
        track_id_col: str = None,
    ) -> int:
        """
        Import annotations from DataFrame.

        Parameters
        ----------
        df : pd.DataFrame
            DataFrame with annotation data
        object_id_col : str
            Column name for object ID
        timepoint_col : str
            Column name for timepoint
        class_label_col : str
            Column name for class label
        label_id_col : str, optional
            Column name for label ID
        scene_id_col : str, optional
            Column name for scene_id. Defaults to "scene_id" — required
            so a CSV/DataFrame round-trip preserves the full
            ``(scene_id, object_id, timepoint)`` key. Without it two
            rows that differ only by scene would collapse into one
            annotation under the shared (object_id, timepoint) key and
            silently drop data. Pass ``None`` explicitly to skip the
            column lookup (legacy single-scene datasets).
        source : str
            Source identifier for imported annotations
        track_id_col : str, optional
            Deprecated alias for object_id_col

        Returns
        -------
        int
            Number of annotations imported
        """
        # Determine object_id column - support both object_id and track_id
        if object_id_col is None and track_id_col is not None:
            object_id_col = track_id_col
        elif object_id_col is None:
            # Auto-detect from DataFrame columns
            if "object_id" in df.columns:
                object_id_col = "object_id"
            elif "track_id" in df.columns:
                object_id_col = "track_id"
            else:
                raise ValueError("DataFrame must have 'object_id' or 'track_id' column")

        # Auto-detect the class column the way object_id already is. Four
        # tools in this repo write this column under four names — the
        # annotator's own CSV export uses `label`, the contact sheet uses
        # `annotation_class`, the classifier uses `predicted_class` — so
        # demanding `class_label` made "Train Classifier" die on a bare
        # pandas KeyError against a CSV this codebase had just written.
        if class_label_col not in df.columns:
            from bfs2.classification.annotation_csv import CLASS_COLUMNS, detect_column

            detected = detect_column(df.columns, CLASS_COLUMNS)
            if detected is None:
                raise ValueError(
                    f"No class column found. Looked for {list(CLASS_COLUMNS)}; "
                    f"the table has {list(df.columns)}. Is this an annotations or predictions file?"
                )
            logger.info(f"Using {detected!r} as the class column (no {class_label_col!r} column present)")
            class_label_col = detected

        # Same for the timepoint: a single-timepoint export may omit it
        # entirely, and raising a KeyError over a column that has one obvious
        # default is worse than assuming it.
        if timepoint_col not in df.columns:
            detected_t = next((c for c in ("timepoint", "t", "frame", "time") if c in df.columns), None)
            if detected_t is None:
                logger.warning(f"No timepoint column in {list(df.columns)}; assuming timepoint 1 for every row")
            else:
                logger.info(f"Using {detected_t!r} as the timepoint column")
            timepoint_col = detected_t

        # scene_id is read inline per-row below — `scene_id_col and
        # scene_id_col in df.columns` is the guard so legacy single-scene
        # CSVs without a scene_id column still work (scene_id defaults to
        # "" in annotate).

        from bfs2.classification.annotation_csv import UNCERTAIN_LABEL

        # Column by column rather than iterrows(): each column is read in the
        # dtype iterrows() gives a row's values (the frame's common dtype), so
        # str()/int() see exactly the scalars they saw before.
        row_dtype = df.iloc[:0].values.dtype
        n_rows = len(df)

        def column(name: str | None) -> list:
            if name is None or name not in df.columns:
                return [None] * n_rows
            return list(df[name].to_numpy(dtype=row_dtype))

        has_label_ids = bool(label_id_col and label_id_col in df.columns)
        has_scenes = bool(scene_id_col and scene_id_col in df.columns)
        has_datasets = "dataset_id" in df.columns

        count = 0
        skipped = 0
        for raw_label, raw_object, raw_timepoint, raw_label_id, raw_scene, raw_dataset in zip(
            column(class_label_col),
            column(object_id_col),
            column(timepoint_col),
            column(label_id_col if has_label_ids else None),
            column(scene_id_col if has_scenes else None),
            column("dataset_id" if has_datasets else None),
            strict=True,
        ):
            # Two ways a row becomes a fake class, both newly reachable now
            # that this reads predictions CSVs too:
            #   * `str(nan)` is the string "nan", so a blank cell would enter
            #     the template as a class named "nan" and then into training;
            #   * the classifier writes "uncertain" for rows below its
            #     confidence threshold — a placeholder, not a label.
            # annotation_csv.py already drops both on the Append-from-CSV
            # path; this is the same rule on the training path.
            class_label = "" if pd.isna(raw_label) else str(raw_label).strip()
            if not class_label or class_label.lower() == UNCERTAIN_LABEL:
                skipped += 1
                continue
            if pd.isna(raw_object) or (timepoint_col and pd.isna(raw_timepoint)):
                skipped += 1
                continue

            object_id = int(raw_object)
            timepoint = int(raw_timepoint) if timepoint_col else 1

            label_id = None
            if has_label_ids:
                label_id = int(raw_label_id) if pd.notna(raw_label_id) else None

            scene_id = ""
            if has_scenes and pd.notna(raw_scene):
                scene_id = str(raw_scene)

            # Provenance, when the table carries it. Rows pooled from several
            # projects need it in the key or two plates sharing a scene id
            # silently collapse into one annotation.
            dataset_id = ""
            if has_datasets and pd.notna(raw_dataset):
                dataset_id = str(raw_dataset)

            self.annotate(
                object_id=object_id,
                timepoint=timepoint,
                class_label=class_label,
                label_id=label_id,
                scene_id=scene_id,
                dataset_id=dataset_id,
                source=source,
            )
            count += 1

        if skipped:
            # Loud, because a silent partial import is the failure mode this
            # guard exists to prevent: 12 of 400 rows landing looks like
            # success from the outside.
            logger.warning(
                f"Skipped {skipped} of {len(df)} rows with a blank or 'uncertain' class label "
                "(or a missing object_id/timepoint); they are not annotations."
            )
        logger.info(f"Imported {count} annotations from DataFrame")
        return count

    def save(self, path: str | Path) -> None:
        """
        Save annotations to JSON file.

        Parameters
        ----------
        path : str or Path
            Output file path (should end in .json)
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        data = {
            "version": self.metadata.get("version", "1.0"),
            "created": self.metadata.get("created"),
            "modified": self.metadata.get("modified"),
            "class_names": self.class_names,
            "class_colors": self.class_colors,
            "annotations": [a.to_dict() for a in self.annotations.values()],
            "metadata": self.metadata,
        }

        with open(path, "w") as f:
            json.dump(data, f, indent=2)

        logger.info(f"Saved {len(self.annotations)} annotations to {path}")

    def save_csv(self, path: str | Path) -> None:
        """
        Save annotations to CSV file.

        Parameters
        ----------
        path : str or Path
            Output file path (should end in .csv)
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        df = self.to_dataframe()
        df.to_csv(path, index=False)

        logger.info(f"Saved {len(df)} annotations to {path}")

    @classmethod
    def load(cls, path: str | Path) -> CellAnnotationManager:
        """
        Load annotations from JSON file.

        Handles both annotation_manager.py format (class_names at top level)
        and annotations.py format (class names in template.classes).

        Parameters
        ----------
        path : str or Path
            Input file path

        Returns
        -------
        CellAnnotationManager
            Loaded annotation manager
        """
        path = Path(path)

        with open(path) as f:
            data = json.load(f)

        # Extract class names - handle both formats
        class_names = data.get("class_names")
        class_colors = data.get("class_colors", {})

        if class_names is None:
            # Try annotations.py format: class names are in template.classes
            template = data.get("template", {})
            template_classes = template.get("classes", [])
            if template_classes:
                class_names = [c.get("name") for c in template_classes if c.get("name")]
                # Also extract colors from template
                for c in template_classes:
                    if c.get("name") and c.get("color"):
                        class_colors[c["name"]] = c["color"]

        if not class_names:
            class_names = ["unlabeled"]

        manager = cls(
            class_names=class_names,
            class_colors=class_colors,
        )
        manager.metadata = data.get("metadata", {})

        for ann_data in data.get("annotations", []):
            annotation = CellAnnotation.from_dict(ann_data)
            # Ensure class_label is in class_names, add if not
            if annotation.class_label not in manager.class_names:
                manager.add_class(annotation.class_label)
            # Update class_id to match our schema
            annotation.class_id = manager.get_class_id(annotation.class_label)
            # dataset_id belongs in the key here too. Without it a saved
            # pooled set collapses on load: two plates sharing a
            # (scene, object, timepoint) come back as one annotation,
            # which is the exact corruption the column exists to stop.
            key = cls._make_key(annotation.scene_id, annotation.object_id, annotation.timepoint, annotation.dataset_id)
            manager.annotations[key] = annotation

        logger.info(f"Loaded {len(manager.annotations)} annotations from {path}")
        return manager

    @classmethod
    def load_csv(
        cls,
        path: str | Path,
        object_id_col: str = None,
        timepoint_col: str = "timepoint",
        class_label_col: str = "class_label",
        scene_id_col: str | None = "scene_id",
        # Backwards compatibility
        track_id_col: str = None,
    ) -> CellAnnotationManager:
        """
        Load annotations from CSV file.

        Parameters
        ----------
        path : str or Path
            Input file path
        object_id_col : str
            Column name for object ID (auto-detected if None)
        timepoint_col : str
            Column name for timepoint
        class_label_col : str
            Column name for class label
        scene_id_col : str, optional
            Column name for scene_id (defaults to "scene_id"). Threaded
            through to from_dataframe so a CSV round-trip preserves the
            full (scene_id, object_id, timepoint) key.
        track_id_col : str, optional
            Deprecated alias for object_id_col

        Returns
        -------
        CellAnnotationManager
            Loaded annotation manager
        """
        df = pd.read_csv(path)

        manager = cls()
        manager.from_dataframe(
            df,
            object_id_col=object_id_col,
            track_id_col=track_id_col,
            timepoint_col=timepoint_col,
            class_label_col=class_label_col,
            scene_id_col=scene_id_col,
        )

        return manager

    def merge(self, other: CellAnnotationManager, overwrite: bool = False) -> int:
        """
        Merge annotations from another manager.

        Parameters
        ----------
        other : CellAnnotationManager
            Manager to merge from
        overwrite : bool
            If True, overwrite existing annotations

        Returns
        -------
        int
            Number of annotations added or updated
        """
        count = 0

        # Merge class names
        for class_name in other.class_names:
            if class_name not in self.class_names:
                self.add_class(class_name)

        # Merge annotations
        for key, annotation in other.annotations.items():
            if key not in self.annotations or overwrite:
                # Update class_id to match our schema
                annotation.class_id = self.get_class_id(annotation.class_label)
                self.annotations[key] = annotation
                count += 1

        self._update_modified()
        logger.info(f"Merged {count} annotations")
        return count

    def clear(self) -> None:
        """Clear all annotations (keeps class names)."""
        self.annotations.clear()
        self._update_modified()

    def _update_modified(self) -> None:
        """Update modification timestamp."""
        self.metadata["modified"] = datetime.now().isoformat()

    def __len__(self) -> int:
        """Return number of annotations."""
        return len(self.annotations)

    def __repr__(self) -> str:
        """String representation."""
        return (
            f"CellAnnotationManager({len(self.annotations)} annotations, "
            f"{len(self.class_names)} classes: {self.class_names})"
        )
