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
    {"name": "prophase", "shortcut": "w", "color": "#FFD700", "description": "Chromatin condensing, nuclear envelope intact"},
    {"name": "prometaphase", "shortcut": "g", "color": "#FFA500", "description": "Nuclear envelope breakdown, chromosomes attaching"},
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
            self.classes = [
                AnnotationClass(**c) for c in DEFAULT_MITOTIC_STAGES
            ]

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

    def add_class(
        self,
        name: str,
        shortcut: str = "",
        color: str = "#808080",
        description: str = ""
    ) -> None:
        """Add a new annotation class."""
        if name in self.class_names:
            raise ValueError(f"Class '{name}' already exists")
        self.classes.append(AnnotationClass(
            name=name,
            shortcut=shortcut,
            color=color,
            description=description,
        ))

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
        with open(path, 'w') as f:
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
        self._annotations: dict[tuple[int, int], Annotation] = {}
        self._history: list[dict[str, Any]] = []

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
        """
        # Handle backwards compatibility: if only track_id provided, use it as object_id
        if object_id is None and track_id is not None:
            object_id = track_id
            track_id = None  # Clear track_id since it was used as object_id alias

        if label not in self.class_names:
            raise ValueError(
                f"Invalid label '{label}'. "
                f"Valid labels: {self.class_names}"
            )

        key = (object_id, timepoint)
        annotation = Annotation(
            object_id=object_id,
            timepoint=timepoint,
            label=label,
            scene_id=scene_id,
            track_id=track_id,
            confidence=confidence,
            notes=notes,
            annotator=annotator,
        )

        # Track history
        if key in self._annotations:
            self._history.append({
                "action": "update",
                "old": self._annotations[key].to_dict(),
                "new": annotation.to_dict(),
            })
        else:
            self._history.append({
                "action": "add",
                "annotation": annotation.to_dict(),
            })

        self._annotations[key] = annotation

        # Auto-save if path set
        if self.save_path:
            self.save(self.save_path)

    def remove_annotation(self, object_id: int = None, timepoint: int = None, track_id: int = None) -> None:
        """Remove an annotation."""
        # Backwards compatibility
        if object_id is None and track_id is not None:
            object_id = track_id
        key = (object_id, timepoint)
        if key in self._annotations:
            self._history.append({
                "action": "remove",
                "annotation": self._annotations[key].to_dict(),
            })
            del self._annotations[key]

            if self.save_path:
                self.save(self.save_path)

    def get_annotation(
        self,
        object_id: int = None,
        timepoint: int = None,
        track_id: int = None,
    ) -> str | None:
        """Get annotation label for a specific object."""
        # Backwards compatibility
        if object_id is None and track_id is not None:
            object_id = track_id
        key = (object_id, timepoint)
        if key in self._annotations:
            return self._annotations[key].label
        return None

    def get_annotation_full(
        self,
        object_id: int = None,
        timepoint: int = None,
        track_id: int = None,
    ) -> Annotation | None:
        """Get full annotation object."""
        # Backwards compatibility
        if object_id is None and track_id is not None:
            object_id = track_id
        key = (object_id, timepoint)
        return self._annotations.get(key)

    def get_annotations_for_object(self, object_id: int) -> dict[int, str]:
        """Get all annotations for an object across timepoints."""
        return {
            tp: ann.label
            for (oid, tp), ann in self._annotations.items()
            if oid == object_id
        }

    def get_annotations_for_track(self, track_id: int) -> dict[int, str]:
        """Deprecated: Use get_annotations_for_object instead."""
        return self.get_annotations_for_object(track_id)

    def get_annotations_for_timepoint(self, timepoint: int) -> dict[int, str]:
        """Get all annotations for a timepoint."""
        return {
            oid: ann.label
            for (oid, tp), ann in self._annotations.items()
            if tp == timepoint
        }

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

        Parameters
        ----------
        features_df : DataFrame
            Features DataFrame with object_id and timepoint columns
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
        id_col = 'object_id' if 'object_id' in df.columns else 'track_id'

        for (object_id, timepoint), ann in self._annotations.items():
            mask = (df[id_col] == object_id) & (df['timepoint'] == timepoint)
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
            }
        }

        with open(path, 'w') as f:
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
            manager._annotations[(ann.object_id, ann.timepoint)] = ann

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
        annotated = df[df['annotation'].notna()]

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
