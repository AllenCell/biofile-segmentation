"""
Napari widgets for cell annotation and classification.

This module provides MagicGUI widgets for:
- Annotating cells in Napari's labels layer
- Training classifiers from annotations
- Applying classifiers to predict phenotypes
- Visualizing classification results

Designed for integration with BFS Napari visualization.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

try:
    from magicgui import magicgui
    from magicgui.widgets import (
        Container,
        Label,
    )

    MAGICGUI_AVAILABLE = True
except ImportError:
    MAGICGUI_AVAILABLE = False

from .annotation_manager import AnnotationManager
from .annotations import (
    AnnotationTemplate,
)
from .classifier_trainer import AVAILABLE_CLASSIFIERS, ClassifierTrainer
from .feature_loader import FeatureLoader
from .report_generator import ReportGenerator

logger = logging.getLogger(__name__)


class ClassificationState:
    """
    Global state for classification widgets.

    Attributes
    ----------
    viewer : napari.Viewer or None
        Active Napari viewer
    annotation_manager : AnnotationManager
        Current annotations
    feature_loader : FeatureLoader or None
        Loaded features
    trainer : ClassifierTrainer or None
        Trained classifier
    current_class : str
        Currently selected class for annotation
    template : AnnotationTemplate
        Current annotation template
    project_path : Path or None
        Project directory for saving training data
    """

    def __init__(self, template: AnnotationTemplate | None = None):
        """Initialize classification state."""
        self.viewer = None
        self.annotation_manager = AnnotationManager()
        self.feature_loader: FeatureLoader | None = None
        self.trainer: ClassifierTrainer | None = None
        self.current_class = "unlabeled"
        self.current_object_id: int | None = None
        self.current_timepoint: int | None = None
        self.current_scene_id: str = ""  # Current scene identifier
        self.features_path: Path | None = None
        self.model_path: Path | None = None
        self.project_path: Path | None = None
        # Initialize template with default mitotic stages
        self.template = template or AnnotationTemplate()
        # Sync annotation manager classes with template
        for cls in self.template.class_names:
            if cls not in self.annotation_manager.class_names:
                self.annotation_manager.add_class(cls)


def create_annotation_widget(state: ClassificationState):
    """
    Create annotation widget for labeling cells.

    Parameters
    ----------
    state : ClassificationState
        Classification state manager

    Returns
    -------
    widget
        MagicGUI widget for annotation
    """
    if not MAGICGUI_AVAILABLE:
        raise ImportError("magicgui is required for annotation widgets")

    # Use template classes (DEFAULT_MITOTIC_STAGES)
    template_classes = state.template.class_names
    for cls in template_classes:
        if cls not in state.annotation_manager.class_names:
            state.annotation_manager.add_class(cls)

    # Get template choices for dropdown
    available_templates = ["Mitotic Stages (Default)", "Simple (4 classes)", "Custom"]

    @magicgui(
        template_choice={
            "widget_type": "ComboBox",
            "choices": available_templates,
            "label": "Template",
        },
        call_button="Apply Template",
        layout="horizontal",
    )
    def template_selector(template_choice: str = "Mitotic Stages (Default)"):
        """Select annotation template."""
        if template_choice == "Mitotic Stages (Default)":
            state.template = AnnotationTemplate()  # Uses DEFAULT_MITOTIC_STAGES
        elif template_choice == "Simple (4 classes)":
            from .annotations import create_custom_template

            state.template = create_custom_template(
                name="simple",
                description="Simple cell classification",
                classes=[
                    {"name": "healthy", "shortcut": "1", "color": "#00FF00", "description": "Healthy cell"},
                    {"name": "apoptotic", "shortcut": "2", "color": "#FF0000", "description": "Dying cell"},
                    {"name": "mitotic", "shortcut": "3", "color": "#0000FF", "description": "Dividing cell"},
                    {"name": "other", "shortcut": "4", "color": "#808080", "description": "Other/uncertain"},
                ],
            )
        # Sync annotation manager with new template
        for cls in state.template.class_names:
            if cls not in state.annotation_manager.class_names:
                state.annotation_manager.add_class(cls)
        # Update class selector
        if hasattr(state, "class_selector"):
            state.class_selector.choices = state.template.class_names
            state.class_selector.value = state.template.class_names[0]
        print(f"[INFO] Applied template: {template_choice}")
        print(f"[INFO] Classes: {state.template.class_names}")

    @magicgui(
        add_class_name={"widget_type": "LineEdit", "label": "New Class Name"},
        call_button="Add Class",
        layout="horizontal",
    )
    def add_class_widget(add_class_name: str = ""):
        """Add a new class to annotation schema."""
        if add_class_name and add_class_name.strip():
            class_name = add_class_name.strip()
            class_id = state.annotation_manager.add_class(class_name)
            print(f"[INFO] Added class '{class_name}' with ID {class_id}")

            # Update class selector choices
            if hasattr(state, "class_selector"):
                state.class_selector.choices = state.annotation_manager.class_names[1:]  # Skip "unlabeled"
                state.class_selector.value = class_name

    @magicgui(
        selected_class={
            "widget_type": "ComboBox",
            "choices": template_classes,
            "label": "Class",
        },
        auto_call=True,
        layout="horizontal",
    )
    def class_selector(selected_class: str = template_classes[0] if template_classes else "interphase"):
        """Select current class for annotation."""
        state.current_class = selected_class
        print(f"[INFO] Selected class: {selected_class}")

    # Store reference for updating
    state.class_selector = class_selector

    @magicgui(
        scene_id={
            "widget_type": "LineEdit",
            "label": "Scene ID",
        },
        auto_call=True,
        layout="horizontal",
    )
    def scene_id_selector(scene_id: str = ""):
        """Set current scene ID for annotations."""
        state.current_scene_id = scene_id
        if scene_id:
            print(f"[INFO] Scene ID set to: {scene_id}")

    # Store reference for updating
    state.scene_id_selector = scene_id_selector

    @magicgui(
        object_id={"widget_type": "SpinBox", "min": 0, "max": 100000, "label": "Object ID"},
        timepoint={"widget_type": "SpinBox", "min": -1, "max": 10000, "label": "Timepoint (-1=all)"},
        call_button="Annotate",
        layout="horizontal",
    )
    def annotate_widget(object_id: int = 0, timepoint: int = -1):
        """Annotate a cell with current class."""
        if state.current_class == "unlabeled":
            print("[WARN] Select a class first")
            return

        state.annotation_manager.annotate(
            object_id=object_id,
            timepoint=timepoint,
            class_label=state.current_class,
            scene_id=state.current_scene_id,
            source="manual",
        )

        print(
            f"[INFO] Annotated object {object_id} at t={timepoint} (scene={state.current_scene_id}) as '{state.current_class}'"
        )

        # Update counts display
        if hasattr(state, "counts_display"):
            _update_counts_display(state)

    @magicgui(
        call_button="Annotate Selected Object",
        layout="horizontal",
    )
    def annotate_selected_widget():
        """Annotate currently selected object from Napari."""
        if state.viewer is None:
            print("[WARN] No viewer connected")
            return

        if state.current_class == "unlabeled":
            print("[WARN] Select a class first")
            return

        # Try to get selected object from tracks layer (for tracked data)
        tracks_layer = None
        for layer in state.viewer.layers:
            if layer.name.endswith("tracks"):
                tracks_layer = layer
                break

        if tracks_layer is None:
            print("[WARN] No tracks layer found")
            return

        # Get current selection (if any)
        # This depends on napari tracks layer implementation
        try:
            if hasattr(tracks_layer, "selected_data") and len(tracks_layer.selected_data) > 0:
                # Get object ID from selected point
                selected_idx = list(tracks_layer.selected_data)[0]
                object_id = int(tracks_layer.data[selected_idx, 0])

                # Get current timepoint from viewer
                timepoint = int(state.viewer.dims.current_step[0]) + 1  # Convert to 1-based

                state.annotation_manager.annotate(
                    object_id=object_id,
                    timepoint=timepoint,
                    class_label=state.current_class,
                    scene_id=state.current_scene_id,
                    source="manual",
                )

                print(
                    f"[INFO] Annotated object {object_id} at t={timepoint} (scene={state.current_scene_id}) as '{state.current_class}'"
                )
                _update_counts_display(state)
            else:
                print("[WARN] No object selected. Click on an object first.")
        except Exception as e:
            print(f"[ERROR] Failed to annotate: {e}")

    @magicgui(
        call_button="Show Annotation Counts",
        layout="horizontal",
    )
    def show_counts_widget():
        """Display current annotation counts."""
        _update_counts_display(state)

    def _update_counts_display(state):
        """Update the annotation counts display."""
        counts = state.annotation_manager.get_class_counts()
        total = sum(counts.values())

        print("\n" + "=" * 40)
        print("ANNOTATION COUNTS")
        print("-" * 40)
        for class_name, count in counts.items():
            if class_name != "unlabeled":
                pct = count / total * 100 if total > 0 else 0
                print(f"  {class_name}: {count} ({pct:.1f}%)")
        print(f"  TOTAL: {total}")
        print("=" * 40 + "\n")

    @magicgui(
        path={"widget_type": "FileEdit", "mode": "w", "label": "Save Path"},
        call_button="Save Annotations",
        layout="horizontal",
    )
    def save_annotations_widget(path: Path = Path("annotations.json")):
        """Save annotations to file."""
        try:
            if str(path).endswith(".csv"):
                state.annotation_manager.save_csv(path)
            else:
                state.annotation_manager.save(path)
            print(f"[INFO] Saved {len(state.annotation_manager)} annotations to {path}")
        except Exception as e:
            print(f"[ERROR] Failed to save annotations: {e}")

    @magicgui(
        path={"widget_type": "FileEdit", "mode": "r", "label": "Load Path"},
        call_button="Load Annotations",
        layout="horizontal",
    )
    def load_annotations_widget(path: Path = Path("annotations.json")):
        """Load annotations from file."""
        try:
            if str(path).endswith(".csv"):
                state.annotation_manager = AnnotationManager.load_csv(path)
            else:
                state.annotation_manager = AnnotationManager.load(path)

            # Update class selector
            if hasattr(state, "class_selector"):
                classes = [c for c in state.annotation_manager.class_names if c != "unlabeled"]
                if classes:
                    state.class_selector.choices = classes
                    state.class_selector.value = classes[0]

            print(f"[INFO] Loaded {len(state.annotation_manager)} annotations")
            _update_counts_display(state)
        except Exception as e:
            print(f"[ERROR] Failed to load annotations: {e}")

    @magicgui(
        path={"widget_type": "FileEdit", "mode": "d", "label": "Project Folder"},
        call_button="Set Project",
        layout="horizontal",
    )
    def set_project_widget(path: Path = Path(".")):
        """Set project folder for saving training data."""
        state.project_path = path
        print(f"[INFO] Project folder set to: {path}")
        # Auto-detect features file
        features_path = path / "FEATURES" / "features.csv"
        if features_path.exists():
            print(f"[INFO] Found features file: {features_path}")
            state.features_path = features_path

    @magicgui(
        call_button="Save Training Data to Project",
        layout="horizontal",
    )
    def save_training_data_widget():
        """
        Save annotated training data to project folder.

        Creates a CSV file with annotations merged with features,
        ready for classifier training.
        """
        if len(state.annotation_manager) == 0:
            print("[WARN] No annotations to save. Annotate some cells first.")
            return

        if state.project_path is None:
            print("[WARN] Set project folder first using 'Set Project' button")
            return

        try:
            # Ensure CLASSIFICATION directory exists
            classification_dir = state.project_path / "CLASSIFICATION"
            classification_dir.mkdir(parents=True, exist_ok=True)

            # Save annotations JSON
            annotations_path = classification_dir / "annotations.json"
            state.annotation_manager.save(annotations_path)
            print(f"[INFO] Saved annotations to: {annotations_path}")

            # Save annotations CSV
            annotations_csv_path = classification_dir / "annotations.csv"
            state.annotation_manager.save_csv(annotations_csv_path)
            print(f"[INFO] Saved annotations CSV to: {annotations_csv_path}")

            # If features are loaded, create merged training data
            if state.feature_loader is not None:
                # Get training data
                X, y, sample_ids = state.feature_loader.get_training_data(
                    state.annotation_manager,
                    exclude_unlabeled=True,
                )

                if len(X) > 0:
                    import pandas as pd

                    # Create training data DataFrame
                    training_df = pd.DataFrame(X, columns=state.feature_loader.feature_columns)
                    training_df["class_label"] = y
                    training_df["sample_id"] = sample_ids

                    # Save merged training data
                    training_path = classification_dir / "training_data.csv"
                    training_df.to_csv(training_path, index=False)
                    print(f"[INFO] Saved {len(training_df)} annotated samples to: {training_path}")

                    # Also save class mapping
                    class_names = [c for c in state.annotation_manager.class_names if c != "unlabeled"]
                    class_mapping = dict(enumerate(class_names))
                    class_mapping_path = classification_dir / "class_mapping.json"
                    import json

                    with open(class_mapping_path, "w") as f:
                        json.dump(class_mapping, f, indent=2)
                    print(f"[INFO] Saved class mapping to: {class_mapping_path}")
                else:
                    print("[WARN] No matching samples found between features and annotations")
            else:
                print("[INFO] Features not loaded - annotations saved without merging")
                print("[INFO] Load features to create merged training_data.csv")

            # Display summary
            _update_counts_display(state)
            print(f"\n[SUCCESS] Training data saved to: {classification_dir}")

        except Exception as e:
            print(f"[ERROR] Failed to save training data: {e}")
            import traceback

            traceback.print_exc()

    # Create container widget
    container = Container(
        widgets=[
            Label(value="=== Cell Annotation ==="),
            template_selector,
            class_selector,
            scene_id_selector,
            add_class_widget,
            annotate_widget,
            annotate_selected_widget,
            show_counts_widget,
            Label(value="--- Save/Load ---"),
            set_project_widget,
            save_annotations_widget,
            load_annotations_widget,
            save_training_data_widget,
        ],
        layout="vertical",
    )

    return container


def create_training_widget(state: ClassificationState):
    """
    Create widget for training classifiers.

    Parameters
    ----------
    state : ClassificationState
        Classification state manager

    Returns
    -------
    widget
        MagicGUI widget for training
    """
    if not MAGICGUI_AVAILABLE:
        raise ImportError("magicgui is required for training widgets")

    model_choices = list(AVAILABLE_CLASSIFIERS.keys())

    @magicgui(
        features_path={"widget_type": "FileEdit", "mode": "r", "label": "Features CSV"},
        call_button="Load Features",
        layout="horizontal",
    )
    def load_features_widget(features_path: Path = Path("features.csv")):
        """Load feature data from CSV."""
        try:
            state.feature_loader = FeatureLoader.from_csv(features_path)
            state.features_path = features_path

            print(
                f"[INFO] Loaded {len(state.feature_loader)} samples with "
                f"{len(state.feature_loader.feature_columns)} features"
            )
            print(f"[INFO] Feature columns: {state.feature_loader.feature_columns[:5]}...")
        except Exception as e:
            print(f"[ERROR] Failed to load features: {e}")

    @magicgui(
        model_type={
            "widget_type": "ComboBox",
            "choices": model_choices,
            "label": "Model Type",
        },
        cv_folds={"widget_type": "SpinBox", "min": 2, "max": 20, "label": "CV Folds"},
        normalize={
            "widget_type": "ComboBox",
            "choices": ["none", "standard", "robust", "minmax"],
            "label": "Normalization",
        },
        call_button="Train Classifier",
        layout="vertical",
    )
    def train_widget(
        model_type: str = "random_forest",
        cv_folds: int = 5,
        normalize: str = "standard",
    ):
        """Train classifier on annotated data."""
        if state.feature_loader is None:
            print("[WARN] Load features first")
            return

        if len(state.annotation_manager) == 0:
            print("[WARN] No annotations available. Annotate some cells first.")
            return

        try:
            # Apply normalization if requested
            if normalize != "none":
                print(f"[INFO] Normalizing features with {normalize} scaler")
                state.feature_loader.normalize(method=normalize)

            # Get training data
            X, y, _sample_ids = state.feature_loader.get_training_data(
                state.annotation_manager,
                exclude_unlabeled=True,
            )

            if len(X) == 0:
                print("[WARN] No matching samples found between features and annotations")
                return

            # Get class names (excluding unlabeled)
            class_names = [c for c in state.annotation_manager.class_names if c != "unlabeled"]

            # Train classifier
            print(f"[INFO] Training {model_type} classifier on {len(X)} samples...")
            state.trainer = ClassifierTrainer(model_type=model_type)
            result = state.trainer.fit(
                X,
                y,
                class_names=class_names,
                feature_names=state.feature_loader.feature_columns,
                cv_folds=cv_folds,
            )

            # Print results
            print("\n" + "=" * 50)
            print("TRAINING RESULTS")
            print("-" * 50)
            print(f"Accuracy: {result.accuracy:.3f}")
            print(f"Balanced Accuracy: {result.balanced_accuracy:.3f}")
            if result.cv_scores is not None:
                print(f"CV Accuracy: {result.cv_scores.mean():.3f} (+/- {result.cv_scores.std() * 2:.3f})")
            print("\nPer-class F1 scores:")
            for i, name in enumerate(class_names):
                print(f"  {name}: {result.f1[i]:.3f}")
            print("=" * 50 + "\n")

        except Exception as e:
            print(f"[ERROR] Training failed: {e}")
            import traceback

            traceback.print_exc()

    @magicgui(
        path={"widget_type": "FileEdit", "mode": "w", "label": "Save Path"},
        call_button="Save Model",
        layout="horizontal",
    )
    def save_model_widget(path: Path = Path("classifier.pkl")):
        """Save trained model."""
        if state.trainer is None or state.trainer.model is None:
            print("[WARN] No trained model to save")
            return

        try:
            state.trainer.save(path)
            state.model_path = path
            print(f"[INFO] Saved model to {path}")
        except Exception as e:
            print(f"[ERROR] Failed to save model: {e}")

    @magicgui(
        path={"widget_type": "FileEdit", "mode": "r", "label": "Load Path"},
        call_button="Load Model",
        layout="horizontal",
    )
    def load_model_widget(path: Path = Path("classifier.pkl")):
        """Load trained model."""
        try:
            state.trainer = ClassifierTrainer.load(path)
            state.model_path = path
            print(f"[INFO] Loaded {state.trainer.model_type} model from {path}")
            print(f"[INFO] Classes: {state.trainer.class_names}")
        except Exception as e:
            print(f"[ERROR] Failed to load model: {e}")

    @magicgui(
        output_dir={"widget_type": "FileEdit", "mode": "d", "label": "Output Directory"},
        call_button="Generate Report",
        layout="horizontal",
    )
    def generate_report_widget(output_dir: Path = Path("reports")):
        """Generate classification report."""
        if state.trainer is None or state.trainer.training_result is None:
            print("[WARN] Train a classifier first")
            return

        try:
            generator = ReportGenerator()
            report = generator.generate(state.trainer.training_result)
            saved_files = report.save(output_dir, prefix="classification_report")
            print(f"[INFO] Saved report files: {[str(f) for f in saved_files]}")
        except Exception as e:
            print(f"[ERROR] Failed to generate report: {e}")

    # Create container
    container = Container(
        widgets=[
            Label(value="=== Classifier Training ==="),
            load_features_widget,
            train_widget,
            save_model_widget,
            load_model_widget,
            generate_report_widget,
        ],
        layout="vertical",
    )

    return container


def create_prediction_widget(state: ClassificationState):
    """
    Create widget for applying classifier predictions.

    Parameters
    ----------
    state : ClassificationState
        Classification state manager

    Returns
    -------
    widget
        MagicGUI widget for predictions
    """
    if not MAGICGUI_AVAILABLE:
        raise ImportError("magicgui is required for prediction widgets")

    @magicgui(
        min_confidence={
            "widget_type": "FloatSlider",
            "min": 0.0,
            "max": 1.0,
            "step": 0.05,
            "label": "Min Confidence",
        },
        call_button="Predict All Cells",
        layout="horizontal",
    )
    def predict_widget(min_confidence: float = 0.5):
        """Apply classifier to all cells."""
        if state.trainer is None or state.trainer.model is None:
            print("[WARN] Load or train a model first")
            return

        if state.feature_loader is None:
            print("[WARN] Load features first")
            return

        try:
            from .batch_classifier import BatchClassifier

            batch = BatchClassifier(state.trainer, state.feature_loader)
            predictions = batch.predict(
                state.feature_loader,
                min_confidence=min_confidence,
            )

            # Display summary
            print("\n" + "=" * 50)
            print("PREDICTION SUMMARY")
            print("-" * 50)
            print(f"Total cells: {len(predictions)}")
            print(f"Mean confidence: {predictions['confidence'].mean():.3f}")
            print("\nClass distribution:")
            for cls, count in predictions["predicted_class"].value_counts().items():
                pct = count / len(predictions) * 100
                print(f"  {cls}: {count} ({pct:.1f}%)")
            print("=" * 50 + "\n")

            # Store predictions
            state.predictions = predictions

        except Exception as e:
            print(f"[ERROR] Prediction failed: {e}")
            import traceback

            traceback.print_exc()

    @magicgui(
        path={"widget_type": "FileEdit", "mode": "w", "label": "Output Path"},
        call_button="Save Predictions",
        layout="horizontal",
    )
    def save_predictions_widget(path: Path = Path("predictions.csv")):
        """Save predictions to CSV."""
        if not hasattr(state, "predictions") or state.predictions is None:
            print("[WARN] Run predictions first")
            return

        try:
            state.predictions.to_csv(path, index=False)
            print(f"[INFO] Saved {len(state.predictions)} predictions to {path}")
        except Exception as e:
            print(f"[ERROR] Failed to save predictions: {e}")

    @magicgui(
        call_button="Visualize Predictions",
        layout="horizontal",
    )
    def visualize_predictions_widget():
        """Visualize predictions in Napari."""
        if state.viewer is None:
            print("[WARN] No viewer connected")
            return

        if not hasattr(state, "predictions") or state.predictions is None:
            print("[WARN] Run predictions first")
            return

        try:
            _visualize_predictions(state)
        except Exception as e:
            print(f"[ERROR] Visualization failed: {e}")
            import traceback

            traceback.print_exc()

    def _visualize_predictions(state):
        """Add prediction visualization to Napari."""
        predictions = state.predictions

        # Create color map from template colors (hex to RGBA)
        def hex_to_rgba(hex_color: str, alpha: float = 1.0) -> list:
            """Convert hex color to RGBA list."""
            hex_color = hex_color.lstrip("#")
            r = int(hex_color[0:2], 16) / 255.0
            g = int(hex_color[2:4], 16) / 255.0
            b = int(hex_color[4:6], 16) / 255.0
            return [r, g, b, alpha]

        # Build colors from template
        colors = {}
        if state.template:
            for cls in state.template.classes:
                colors[cls.name] = hex_to_rgba(cls.color)

        # Fallback colors for common classes
        fallback_colors = {
            "healthy": [0.2, 0.8, 0.2, 1.0],  # Green
            "apoptotic": [0.8, 0.2, 0.2, 1.0],  # Red
            "mitotic": [0.2, 0.2, 0.8, 1.0],  # Blue
            "other": [0.8, 0.8, 0.2, 1.0],  # Yellow
            "uncertain": [0.5, 0.5, 0.5, 0.5],  # Gray
            "interphase": [0.5, 0.5, 0.5, 1.0],  # Gray
            "prophase": [1.0, 0.84, 0.0, 1.0],  # Gold
            "prometaphase": [1.0, 0.65, 0.0, 1.0],  # Orange
            "metaphase": [1.0, 0.27, 0.0, 1.0],  # OrangeRed
            "anaphase": [1.0, 0.0, 0.0, 1.0],  # Red
            "telophase": [0.86, 0.08, 0.24, 1.0],  # Crimson
            "cytokinesis": [0.55, 0.0, 0.0, 1.0],  # DarkRed
            "apoptosis": [0.29, 0.0, 0.51, 1.0],  # Indigo
            "artifact": [0.0, 0.0, 0.0, 1.0],  # Black
        }
        for cls, color in fallback_colors.items():
            if cls not in colors:
                colors[cls] = color

        # Default color for unknown classes
        default_color = [0.7, 0.7, 0.7, 1.0]

        # Build points data for visualization
        points = []
        point_colors = []

        for _, row in predictions.iterrows():
            if "centroid_z" in predictions.columns:
                z = row.get("centroid_z", 0)
                y = row.get("centroid_y", 0)
                x = row.get("centroid_x", 0)
                t = row.get("timepoint", 0)
                points.append([t, z, y, x])

                cls = row["predicted_class"]
                point_colors.append(colors.get(cls, default_color))

        if points:
            points = np.array(points)
            point_colors = np.array(point_colors)

            # Add points layer
            state.viewer.add_points(
                points,
                name="Predictions",
                size=10,
                face_color=point_colors,
                edge_color="white",
                edge_width=0.5,
            )
            print(f"[INFO] Added {len(points)} prediction points to viewer")
        else:
            print("[WARN] No centroid data available for visualization")

    # Create container
    container = Container(
        widgets=[
            Label(value="=== Apply Predictions ==="),
            predict_widget,
            save_predictions_widget,
            visualize_predictions_widget,
        ],
        layout="vertical",
    )

    return container


def create_classification_dock_widget(
    viewer,
    project_path: Path | None = None,
    template: AnnotationTemplate | None = None,
):
    """
    Create complete classification dock widget for Napari.

    Parameters
    ----------
    viewer : napari.Viewer
        Napari viewer instance
    project_path : Path, optional
        Project directory for saving training data
    template : AnnotationTemplate, optional
        Annotation template (defaults to DEFAULT_MITOTIC_STAGES)

    Returns
    -------
    container
        Container widget with all classification functionality
    """
    if not MAGICGUI_AVAILABLE:
        raise ImportError("magicgui is required for classification widgets")

    # Create shared state with template
    state = ClassificationState(template=template)
    state.viewer = viewer
    state.project_path = project_path

    # Create sub-widgets
    annotation_widget = create_annotation_widget(state)
    training_widget = create_training_widget(state)
    prediction_widget = create_prediction_widget(state)

    # Create tabbed container or stacked layout
    container = Container(
        widgets=[
            annotation_widget,
            training_widget,
            prediction_widget,
        ],
        layout="vertical",
    )

    return container


def add_classification_to_napari(
    viewer,
    project_path: Path | None = None,
    template: AnnotationTemplate | None = None,
):
    """
    Add classification dock widget to Napari viewer.

    Parameters
    ----------
    viewer : napari.Viewer
        Napari viewer instance
    project_path : Path, optional
        Project directory for saving training data
    template : AnnotationTemplate, optional
        Annotation template (defaults to DEFAULT_MITOTIC_STAGES)

    Returns
    -------
    dock_widget
        Added dock widget
    """
    widget = create_classification_dock_widget(
        viewer,
        project_path=project_path,
        template=template,
    )
    dock_widget = viewer.window.add_dock_widget(
        widget,
        area="right",
        name="Cell Classification",
    )
    try:
        from qtpy.QtWidgets import QDockWidget

        dock_widget.setFeatures(
            QDockWidget.DockWidgetFloatable | QDockWidget.DockWidgetMovable | QDockWidget.DockWidgetClosable
        )
    except Exception:
        pass
    print("[INFO] Added classification dock widget")
    if project_path:
        print(f"[INFO] Project folder: {project_path}")
    return dock_widget
