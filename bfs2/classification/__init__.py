"""
BFS 2.0 Classification Module

Comprehensive classification system for cell phenotype prediction.

Two classification approaches:
1. GPU-accelerated (cuML): Real-time classification with GPU support
2. scikit-learn based: Offline analysis with multiple model types

GPU Classification (cuML)
-------------------------
LabelClassifier : GPU-accelerated RandomForest classifier
AnnotationManager : Template-based annotation management
ClassifierDiagnostics : Real-time visualization

scikit-learn Classification (CPU)
---------------------------------
ClassifierTrainer : Train multiple model types (RF, SVM, GB, etc.)
CellAnnotationManager : Per-cell annotation storage
FeatureLoader : Load features from CSV files
ReportGenerator : Generate HTML diagnostic reports
BatchClassifier : Apply models to full datasets

Example (GPU)
-------------
>>> from bfs2.classification import LabelClassifier, train_classifier
>>> classifier = LabelClassifier()
>>> classifier.fit(X_train, y_train)
>>> predictions = classifier.predict(X_test)

Example (scikit-learn)
----------------------
>>> from bfs2.classification import ClassifierTrainer, FeatureLoader
>>> loader = FeatureLoader.from_csv("features.csv")
>>> trainer = ClassifierTrainer(model_type="random_forest")
>>> trainer.fit(X, y)
>>> report = ReportGenerator().generate(trainer.training_result)
"""

# GPU-accelerated classification (cuML with sklearn fallback)
# scikit-learn based classification (offline analysis)
from .annotation_manager import AnnotationManager as CellAnnotationManager
from .annotations import (
    DEFAULT_MITOTIC_STAGES,
    AnnotationClass,
    AnnotationManager,
    AnnotationTemplate,
    create_custom_template,
)
from .batch_classifier import BatchClassifier
from .classifier import (
    ClassifierConfig,
    LabelClassifier,
    check_cuml_available,
    predict_labels,
    train_classifier,
)
from .classifier_trainer import AVAILABLE_CLASSIFIERS, ClassifierTrainer
from .diagnostics import (
    ClassifierDiagnostics,
    plot_class_distribution,
    plot_confusion_matrix,
    plot_feature_importance,
)
from .feature_loader import FeatureLoader
from .report_generator import ClassificationReport, ReportGenerator

__all__ = [
    # GPU-accelerated (cuML)
    "LabelClassifier",
    "ClassifierConfig",
    "train_classifier",
    "predict_labels",
    "check_cuml_available",
    # Annotation templates
    "AnnotationManager",
    "AnnotationTemplate",
    "AnnotationClass",
    "create_custom_template",
    "DEFAULT_MITOTIC_STAGES",
    # GPU diagnostics
    "ClassifierDiagnostics",
    "plot_confusion_matrix",
    "plot_feature_importance",
    "plot_class_distribution",
    # scikit-learn based
    "CellAnnotationManager",
    "FeatureLoader",
    "ClassifierTrainer",
    "AVAILABLE_CLASSIFIERS",
    "ClassificationReport",
    "ReportGenerator",
    "BatchClassifier",
]
