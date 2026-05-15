#!/usr/bin/env python3
"""
Command-line interface for cell phenotype classification.

This script provides CLI access to BFS supervised classification:
- Train classifiers from annotations and features
- Apply classifiers to predict phenotypes
- Generate diagnostic reports

Usage Examples
--------------
# Train a classifier
python classify_cells.py train \\
    --features features.csv \\
    --annotations annotations.json \\
    --model-type random_forest \\
    --output model.pkl

# Predict phenotypes
python classify_cells.py predict \\
    --model model.pkl \\
    --features features.csv \\
    --output predictions.csv

# Generate report
python classify_cells.py report \\
    --model model.pkl \\
    --features features.csv \\
    --annotations annotations.json \\
    --output-dir reports/

# Compare classifiers
python classify_cells.py compare \\
    --features features.csv \\
    --annotations annotations.json \\
    --models random_forest gradient_boosting svm \\
    --output-dir comparison/
"""

import argparse
import logging
import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from bfs2.classification import (
    AVAILABLE_CLASSIFIERS,
    BatchClassifier,
    CellAnnotationManager,
    ClassifierTrainer,
    FeatureLoader,
    ReportGenerator,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def train_command(args):
    """Train a classifier."""
    logger.info(f"Training {args.model_type} classifier")

    # Load features
    logger.info(f"Loading features from {args.features}")
    loader = FeatureLoader.from_csv(args.features)

    # Apply preprocessing
    if args.impute:
        logger.info(f"Imputing missing values with {args.impute}")
        loader.impute_missing(strategy=args.impute)

    if args.normalize:
        logger.info(f"Normalizing features with {args.normalize}")
        loader.normalize(method=args.normalize)

    # Load annotations
    logger.info(f"Loading annotations from {args.annotations}")
    if str(args.annotations).endswith(".csv"):
        manager = CellAnnotationManager.load_csv(args.annotations)
    else:
        manager = CellAnnotationManager.load(args.annotations)

    logger.info(f"Loaded {len(manager)} annotations with classes: {manager.class_names}")

    # Get training data
    X, y, _sample_ids = loader.get_training_data(
        manager,
        track_id_col=args.track_id_col,
        timepoint_col=args.timepoint_col,
    )

    if len(X) == 0:
        logger.error("No matching samples found between features and annotations")
        return 1

    class_names = [c for c in manager.class_names if c != "unlabeled"]
    logger.info(f"Training on {len(X)} samples with {len(class_names)} classes")

    # Train classifier
    trainer = ClassifierTrainer(
        model_type=args.model_type,
        random_state=args.random_state,
    )

    # Hyperparameter tuning if requested
    if args.tune:
        logger.info("Running hyperparameter tuning...")
        best_params = trainer.tune_hyperparameters(
            X,
            y,
            cv_folds=args.cv_folds,
        )
        logger.info(f"Best parameters: {best_params}")

    # Train final model
    result = trainer.fit(
        X,
        y,
        class_names=class_names,
        feature_names=loader.feature_columns,
        cv_folds=args.cv_folds,
    )

    # Print results
    print("\n" + "=" * 60)
    print("TRAINING RESULTS")
    print("=" * 60)
    print(f"Model: {args.model_type}")
    print(f"Accuracy: {result.accuracy:.4f}")
    print(f"Balanced Accuracy: {result.balanced_accuracy:.4f}")
    if result.cv_scores is not None:
        print(f"CV Accuracy: {result.cv_scores.mean():.4f} (+/- {result.cv_scores.std() * 2:.4f})")

    print("\nPer-class metrics:")
    print(f"{'Class':<20} {'Precision':<12} {'Recall':<12} {'F1':<12}")
    print("-" * 56)
    for i, name in enumerate(class_names):
        print(f"{name:<20} {result.precision[i]:<12.4f} {result.recall[i]:<12.4f} {result.f1[i]:<12.4f}")
    print("=" * 60 + "\n")

    # Save model
    trainer.save(args.output)
    logger.info(f"Saved model to {args.output}")

    # Save metadata
    if args.save_metadata:
        metadata_path = Path(args.output).with_suffix(".json")
        trainer.save_metadata(metadata_path)
        logger.info(f"Saved metadata to {metadata_path}")

    return 0


def predict_command(args):
    """Apply classifier to predict phenotypes."""
    logger.info(f"Loading model from {args.model}")
    trainer = ClassifierTrainer.load(args.model)

    logger.info(f"Loading features from {args.features}")
    loader = FeatureLoader.from_csv(args.features)

    # Create batch classifier
    batch = BatchClassifier(trainer, loader)

    # Generate predictions
    predictions = batch.predict(
        loader,
        id_col=args.track_id_col,  # CLI uses track_id_col but API expects id_col
        timepoint_col=args.timepoint_col,
        min_confidence=args.min_confidence,
    )

    # Print summary
    print("\n" + "=" * 60)
    print("PREDICTION SUMMARY")
    print("=" * 60)
    print(f"Total cells: {len(predictions)}")
    print(f"Mean confidence: {predictions['confidence'].mean():.4f}")
    print("\nClass distribution:")
    for cls, count in predictions["predicted_class"].value_counts().items():
        pct = count / len(predictions) * 100
        print(f"  {cls}: {count} ({pct:.1f}%)")
    print("=" * 60 + "\n")

    # Save predictions
    predictions.to_csv(args.output, index=False)
    logger.info(f"Saved {len(predictions)} predictions to {args.output}")

    # Update tracking data if requested
    if args.update_tracking:
        tracking_path = Path(args.update_tracking)
        batch.update_tracking_data(
            tracking_path,
            loader,
            output_path=tracking_path.parent / f"{tracking_path.stem}_classified.json",
        )

    return 0


def report_command(args):
    """Generate classification report."""
    logger.info(f"Loading model from {args.model}")
    trainer = ClassifierTrainer.load(args.model)

    if trainer.training_result is None:
        logger.warning("Model has no training result, generating minimal report")

    # Load test data if provided
    test_X, test_y = None, None
    if args.features and args.annotations:
        logger.info("Loading test data for evaluation")
        loader = FeatureLoader.from_csv(args.features)

        if str(args.annotations).endswith(".csv"):
            manager = CellAnnotationManager.load_csv(args.annotations)
        else:
            manager = CellAnnotationManager.load(args.annotations)

        test_X, test_y, _ = loader.get_training_data(manager)

    # Generate report
    generator = ReportGenerator()
    report = generator.generate(
        trainer.training_result,
        test_X=test_X,
        test_y=test_y,
        model=trainer.model,
        include_html=True,
        top_n_features=args.top_features,
    )

    # Save report
    output_dir = Path(args.output_dir)
    saved_files = report.save(
        output_dir,
        prefix=args.prefix,
        save_html=True,
        save_figures=True,
        save_json=True,
    )

    logger.info(f"Saved report files to {output_dir}")
    for f in saved_files:
        print(f"  - {f}")

    return 0


def compare_command(args):
    """Compare multiple classifier types."""
    logger.info("Comparing classifiers")

    # Load data
    logger.info(f"Loading features from {args.features}")
    loader = FeatureLoader.from_csv(args.features)

    if args.normalize:
        loader.normalize(method=args.normalize)

    logger.info(f"Loading annotations from {args.annotations}")
    if str(args.annotations).endswith(".csv"):
        manager = CellAnnotationManager.load_csv(args.annotations)
    else:
        manager = CellAnnotationManager.load(args.annotations)

    X, y, _ = loader.get_training_data(manager)
    class_names = [c for c in manager.class_names if c != "unlabeled"]

    if len(X) == 0:
        logger.error("No matching samples found")
        return 1

    # Train and evaluate each model
    results = []
    successful_models = []
    for model_type in args.models:
        logger.info(f"Training {model_type}...")

        try:
            trainer = ClassifierTrainer(
                model_type=model_type,
                random_state=args.random_state,
            )
            result = trainer.fit(
                X,
                y,
                class_names=class_names,
                feature_names=loader.feature_columns,
                cv_folds=args.cv_folds,
            )
            results.append(result)
            successful_models.append(model_type)
        except Exception as e:
            logger.error(f"Failed to train {model_type}: {e}")

    # Check if any models trained successfully
    if not results:
        logger.error("No models trained successfully; skipping comparison report")
        return 1

    # Generate comparison report
    generator = ReportGenerator()
    comparison_html = generator.generate_comparison_report(results, successful_models)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    comparison_path = output_dir / "classifier_comparison.html"
    with open(comparison_path, "w") as f:
        f.write(comparison_html)
    logger.info(f"Saved comparison report to {comparison_path}")

    # Print summary table
    print("\n" + "=" * 80)
    print("CLASSIFIER COMPARISON")
    print("=" * 80)
    print(f"{'Model':<20} {'Accuracy':<12} {'Balanced':<12} {'CV Accuracy':<20} {'Time (s)':<10}")
    print("-" * 80)
    for model_type, result in zip(successful_models, results):
        cv_str = (
            f"{result.cv_scores.mean():.4f} (+/-{result.cv_scores.std():.4f})"
            if result.cv_scores is not None
            else "N/A"
        )
        print(
            f"{model_type:<20} {result.accuracy:<12.4f} {result.balanced_accuracy:<12.4f} "
            f"{cv_str:<20} {result.training_time:<10.2f}"
        )
    print("=" * 80 + "\n")

    return 0


def list_classifiers_command(args):
    """List available classifiers."""
    print("\nAvailable Classifiers:")
    print("=" * 60)
    for name, config in AVAILABLE_CLASSIFIERS.items():
        print(f"\n{name}")
        print(f"  {config['description']}")
    print()
    return 0


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="BFS Cell Phenotype Classification",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    subparsers = parser.add_subparsers(dest="command", help="Command to run")

    # Train command
    train_parser = subparsers.add_parser("train", help="Train a classifier")
    train_parser.add_argument("--features", "-f", type=Path, required=True, help="Features CSV file")
    train_parser.add_argument("--annotations", "-a", type=Path, required=True, help="Annotations file (JSON or CSV)")
    train_parser.add_argument("--output", "-o", type=Path, required=True, help="Output model file (.pkl)")
    train_parser.add_argument(
        "--model-type",
        "-m",
        default="random_forest",
        choices=list(AVAILABLE_CLASSIFIERS.keys()),
        help="Classifier type",
    )
    train_parser.add_argument("--cv-folds", type=int, default=5, help="Cross-validation folds")
    train_parser.add_argument("--normalize", choices=["standard", "robust", "minmax"], help="Normalization method")
    train_parser.add_argument("--impute", choices=["mean", "median"], help="Imputation strategy")
    train_parser.add_argument("--tune", action="store_true", help="Run hyperparameter tuning")
    train_parser.add_argument("--track-id-col", default="track_id", help="Track ID column name")
    train_parser.add_argument("--timepoint-col", default="timepoint", help="Timepoint column name")
    train_parser.add_argument("--random-state", type=int, default=42, help="Random seed")
    train_parser.add_argument("--save-metadata", action="store_true", help="Save training metadata to JSON")
    train_parser.set_defaults(func=train_command)

    # Predict command
    predict_parser = subparsers.add_parser("predict", help="Apply classifier to predict phenotypes")
    predict_parser.add_argument("--model", "-m", type=Path, required=True, help="Trained model file (.pkl)")
    predict_parser.add_argument("--features", "-f", type=Path, required=True, help="Features CSV file")
    predict_parser.add_argument("--output", "-o", type=Path, required=True, help="Output predictions CSV")
    predict_parser.add_argument("--min-confidence", type=float, default=0.0, help="Minimum confidence threshold")
    predict_parser.add_argument("--track-id-col", default="track_id", help="Track ID column name")
    predict_parser.add_argument("--timepoint-col", default="timepoint", help="Timepoint column name")
    predict_parser.add_argument("--update-tracking", type=Path, help="Update tracking JSON with predictions")
    predict_parser.set_defaults(func=predict_command)

    # Report command
    report_parser = subparsers.add_parser("report", help="Generate classification report")
    report_parser.add_argument("--model", "-m", type=Path, required=True, help="Trained model file (.pkl)")
    report_parser.add_argument("--output-dir", "-o", type=Path, required=True, help="Output directory")
    report_parser.add_argument("--features", "-f", type=Path, help="Features CSV for test evaluation")
    report_parser.add_argument("--annotations", "-a", type=Path, help="Annotations for test evaluation")
    report_parser.add_argument("--prefix", default="classification_report", help="Output filename prefix")
    report_parser.add_argument("--top-features", type=int, default=20, help="Number of top features to show")
    report_parser.set_defaults(func=report_command)

    # Compare command
    compare_parser = subparsers.add_parser("compare", help="Compare multiple classifier types")
    compare_parser.add_argument("--features", "-f", type=Path, required=True, help="Features CSV file")
    compare_parser.add_argument("--annotations", "-a", type=Path, required=True, help="Annotations file")
    compare_parser.add_argument("--output-dir", "-o", type=Path, required=True, help="Output directory")
    compare_parser.add_argument(
        "--models",
        "-m",
        nargs="+",
        default=["random_forest", "gradient_boosting", "svm", "logistic_regression"],
        choices=list(AVAILABLE_CLASSIFIERS.keys()),
        help="Classifier types to compare",
    )
    compare_parser.add_argument("--cv-folds", type=int, default=5, help="Cross-validation folds")
    compare_parser.add_argument("--normalize", choices=["standard", "robust", "minmax"], help="Normalization method")
    compare_parser.add_argument("--random-state", type=int, default=42, help="Random seed")
    compare_parser.set_defaults(func=compare_command)

    # List classifiers command
    list_parser = subparsers.add_parser("list", help="List available classifiers")
    list_parser.set_defaults(func=list_classifiers_command)

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        return 1

    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
