"""
BFS 2.0 Classification Module

Comprehensive classification system for cell phenotype prediction.

Three classification approaches:
1. GPU-accelerated (cuML): Real-time classification with GPU support (Linux only)
2. GPU-accelerated (sklearn 1.8+ Array API): Ridge classifier with CuPy (Windows/Linux)
3. scikit-learn based: Offline analysis with multiple model types (CPU)

GPU Classification (cuML) - Linux only
--------------------------------------
LabelClassifier : GPU-accelerated RandomForest classifier
AnnotationManager : Template-based annotation management
ClassifierDiagnostics : Real-time visualization

GPU Classification (sklearn 1.8+) - Windows/Linux
-------------------------------------------------
GPURidgeClassifierCV : Ridge classifier with GPU acceleration via CuPy
  - Requires: scikit-learn >= 1.8.0 and CuPy
  - Available as "ridge_gpu" in AVAILABLE_CLASSIFIERS

scikit-learn Classification (CPU)
---------------------------------
ClassifierTrainer : Train multiple model types (RF, SVM, GB, etc.)
CellAnnotationManager : Per-cell annotation storage
FeatureLoader : Load features from CSV files
ReportGenerator : Generate HTML diagnostic reports
BatchClassifier : Apply models to full datasets

Example (GPU - cuML)
--------------------
>>> from bfs2.classification import LabelClassifier, train_classifier
>>> classifier = LabelClassifier()
>>> classifier.fit(X_train, y_train)
>>> predictions = classifier.predict(X_test)

Example (GPU - sklearn 1.8+ with CuPy)
--------------------------------------
>>> from bfs2.classification import ClassifierTrainer
>>> trainer = ClassifierTrainer(model_type="ridge_gpu")
>>> trainer.fit(X, y)  # Automatically uses GPU via CuPy

Example (scikit-learn CPU)
--------------------------
>>> from bfs2.classification import ClassifierTrainer, FeatureLoader
>>> loader = FeatureLoader.from_csv("features.csv")
>>> trainer = ClassifierTrainer(model_type="random_forest")
>>> trainer.fit(X, y)
>>> report = ReportGenerator().generate(trainer.training_result)
"""

# Core imports that don't require sklearn
from .annotation_manager import CellAnnotation, CellAnnotationManager
from .annotations import (
    DEFAULT_MITOTIC_STAGES,
    AnnotationClass,
    AnnotationManager,
    AnnotationTemplate,
    create_custom_template,
)
from .classifier import (
    ClassifierConfig,
    LabelClassifier,
    check_cuml_available,
    check_sklearn_available,
    predict_labels,
    train_classifier,
)

# Imports that require sklearn (may fail gracefully)
try:
    from .batch_classifier import BatchClassifier
    from .classifier_trainer import (
        AVAILABLE_CLASSIFIERS,
        ClassifierTrainer,
        GPURidgeClassifierCV,
        check_gpu_ridge_available,
        validate_class_distribution,
    )
    from .classifier_trainer import (
        check_sklearn_available as check_sklearn_trainer_available,
    )
    from .diagnostics import (
        ClassifierDiagnostics,
        plot_class_distribution,
        plot_confusion_matrix,
        plot_feature_importance,
    )
    from .feature_loader import FeatureLoader
    from .report_generator import (
        ClassificationReport,
        ReportGenerator,
    )
except ImportError:
    # sklearn not available - set these to None or empty
    AVAILABLE_CLASSIFIERS = {}
    ClassifierTrainer = None
    GPURidgeClassifierCV = None

    def check_gpu_ridge_available() -> bool:
        return False

    validate_class_distribution = None
    FeatureLoader = None
    BatchClassifier = None
    ClassifierDiagnostics = None
    plot_class_distribution = None
    plot_confusion_matrix = None
    plot_feature_importance = None
    ClassificationReport = None
    ReportGenerator = None

__all__ = [
    # GPU-accelerated (cuML)
    "LabelClassifier",
    "ClassifierConfig",
    "train_classifier",
    "predict_labels",
    "check_cuml_available",
    "check_sklearn_available",
    # GPU-accelerated (sklearn 1.8+ Array API)
    "GPURidgeClassifierCV",
    "check_gpu_ridge_available",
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
    "CellAnnotation",
    "CellAnnotationManager",
    "FeatureLoader",
    "ClassifierTrainer",
    "AVAILABLE_CLASSIFIERS",
    "ClassificationReport",
    "ReportGenerator",
    "BatchClassifier",
    "validate_class_distribution",
]
