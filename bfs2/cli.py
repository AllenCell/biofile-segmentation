"""
BFS2 Command Line Interface.

This module provides a comprehensive CLI for running BFS2 pipelines
in headless mode, suitable for batch processing and automation.

Usage:
    bfs segment --input-path data/image.nd2 --channel DAPI
    bfs track --masks-dir project/masks/DAPI
    bfs features --masks-dir project/masks --raw-dir project/raw --channels DAPI,GFP
    bfs pipeline --input-path data/image.nd2 --stages segment,track,features

For help:
    bfs --help
    bfs segment --help
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import TYPE_CHECKING, cast

import fire

if TYPE_CHECKING:
    from typing import Literal

from .api import (
    run_classification,
    run_features,
    run_pipeline,
    run_preprocessing,
    run_segmentation,
    run_tracking,
)
from .types import (
    ClassificationRequest,
    FeatureRequest,
    PipelineRequest,
    PreprocessRequest,
    SegmentationRequest,
    TrackingRequest,
)


def _print_result(result, verbose: bool = False):
    """Print result summary to console."""
    if result.success:
        print(f"\n{'=' * 60}")
        print(f"SUCCESS: {result.__class__.__name__.replace('Result', '')}")
        print(f"{'=' * 60}")
        print(f"Run ID: {result.run_id}")
        print(f"Duration: {result.duration_seconds:.2f}s")

        if result.manifest_path:
            print(f"Manifest: {result.manifest_path}")

        # Print stage-specific info
        if hasattr(result, "masks_dir") and result.masks_dir:
            print(f"Masks: {result.masks_dir}")
        if hasattr(result, "num_objects"):
            print(f"Objects: {result.num_objects}")
        if hasattr(result, "num_tracks"):
            print(f"Tracks: {result.num_tracks}")
        if hasattr(result, "features_path") and result.features_path:
            print(f"Features: {result.features_path}")

        if verbose and hasattr(result, "summary_metrics") and result.summary_metrics:
            print("\nMetrics:")
            for key, value in result.summary_metrics.items():
                print(f"  {key}: {value}")
    else:
        print(f"\n{'=' * 60}")
        print(f"FAILED: {result.__class__.__name__.replace('Result', '')}")
        print(f"{'=' * 60}")
        print(f"Error: {result.error_message}")
        sys.exit(1)


def _progress_callback(stage: str, current: int, total: int, message: str = ""):
    """Simple progress callback for CLI."""
    if total > 0:
        pct = current / total * 100
        bar_width = 40
        filled = int(bar_width * current / total)
        bar = "=" * filled + "-" * (bar_width - filled)
        print(f"\r[{bar}] {pct:5.1f}% {stage}: {message[:30]:<30}", end="", flush=True)
        if current >= total:
            print()  # Newline when done


def _parse_gpu_devices(gpu_devices: str, fallback: int = 0) -> list[int]:
    """Parse comma-separated GPU IDs with fallback."""
    out: list[int] = []
    seen: set[int] = set()
    for part in str(gpu_devices).split(","):
        part = part.strip()
        if not part:
            continue
        try:
            gpu_id = int(part)
        except ValueError:
            continue
        if gpu_id < 0 or gpu_id in seen:
            continue
        seen.add(gpu_id)
        out.append(gpu_id)
    return out or [int(fallback)]


class BFS2CLI:
    """
    BFS2 Analysis Pipeline CLI.

    Run 3D cell segmentation, tracking, and feature extraction from the command line.
    """

    def preprocess(
        self,
        input_path: str,
        output_dir: str = "project",
        channels: str = "",
        denoise: bool = True,
        black_reference: bool = True,
        z_attenuation: bool = True,
        gpu_device: int = 0,
        gpu_devices: str = "",
        gpu_slots_per_device: int = 1,
        gpu_auto_tune: bool = True,
        verbose: bool = False,
    ) -> int:
        """
        Run preprocessing on input file.

        Args:
            input_path: Path to input file (ND2, CZI, TIFF)
            output_dir: Output directory (default: project)
            channels: Comma-separated list of channels to process
            denoise: Enable Cellpose 3 denoising
            black_reference: Enable black reference subtraction
            z_attenuation: Enable z-attenuation correction
            verbose: Show detailed output

        Returns:
            Exit code (0 = success, 1 = failure)
        """
        request = PreprocessRequest(
            input_path=Path(input_path),
            output_dir=Path(output_dir),
            channels=channels.split(",") if channels else [],
            denoise=denoise,
            black_reference=black_reference,
            z_attenuation=z_attenuation,
            gpu_device=gpu_device,
            gpu_devices=_parse_gpu_devices(gpu_devices, fallback=gpu_device),
            gpu_slots_per_device=gpu_slots_per_device,
            gpu_auto_tune=gpu_auto_tune,
        )

        print(f"Preprocessing: {input_path}")
        result = run_preprocessing(request, progress_callback=_progress_callback)
        _print_result(result, verbose)

        return 0 if result.success else 1

    def segment(
        self,
        input_path: str,
        channel: str,
        output_dir: str = "project",
        model: str = "cyto3",
        diameter: float | None = None,
        flow_threshold: float = 0.4,
        cellprob_threshold: float = 0.0,
        min_size: int = 100,
        gpu: bool = True,
        gpu_device: int = 0,
        gpu_devices: str = "",
        gpu_slots_per_device: int = 1,
        gpu_auto_tune: bool = True,
        use_3d: bool = True,
        verbose: bool = False,
    ) -> int:
        """
        Run segmentation on input file.

        Args:
            input_path: Path to input file or preprocessed directory
            channel: Channel name for segmentation
            output_dir: Output directory (default: project)
            model: Cellpose model type (cyto3, nuclei, etc.)
            diameter: Expected nucleus diameter (None = auto)
            flow_threshold: Flow error threshold (0-1)
            cellprob_threshold: Cell probability threshold (-6 to 6)
            min_size: Minimum object size in voxels
            gpu: Use GPU acceleration
            use_3d: Use 3D segmentation (vs 2D stitched)
            verbose: Show detailed output

        Returns:
            Exit code (0 = success, 1 = failure)
        """
        # Validate required inputs
        if not input_path:
            print("Error: input_path is required")
            sys.exit(1)
        if not channel:
            print("Error: channel is required")
            sys.exit(1)

        request = SegmentationRequest(
            input_path=Path(input_path),
            channel=channel,
            output_dir=Path(output_dir),
            model_type=model,
            diameter=diameter,
            flow_threshold=flow_threshold,
            cellprob_threshold=cellprob_threshold,
            min_size=min_size,
            use_gpu=gpu,
            gpu_device=gpu_device,
            gpu_devices=_parse_gpu_devices(gpu_devices, fallback=gpu_device),
            gpu_slots_per_device=gpu_slots_per_device,
            gpu_auto_tune=gpu_auto_tune,
            seg_method="3d_flows" if use_3d else "2d_stitched",
        )

        print(f"Segmenting: {input_path} [{channel}]")
        result = run_segmentation(request, progress_callback=_progress_callback)
        _print_result(result, verbose)

        return 0 if result.success else 1

    def track(
        self,
        masks_dir: str,
        output_dir: str = "project",
        channel: str = "",
        search_radius: float = 50.0,
        gap_frames: int = 2,
        min_track_length: int = 3,
        gpu: bool = True,
        gpu_device: int = 0,
        gpu_devices: str = "",
        gpu_slots_per_device: int = 1,
        gpu_auto_tune: bool = True,
        verbose: bool = False,
    ) -> int:
        """
        Run tracking on segmentation masks.

        Args:
            masks_dir: Directory containing segmentation masks
            output_dir: Output directory (default: project)
            channel: Channel name (for filtering)
            search_radius: Maximum search radius for linking (pixels)
            gap_frames: Maximum gap for gap closing
            min_track_length: Minimum track length to keep
            gpu: Use GPU acceleration
            verbose: Show detailed output

        Returns:
            Exit code (0 = success, 1 = failure)
        """
        # Validate required inputs
        if not masks_dir:
            print("Error: masks_dir is required")
            sys.exit(1)

        request = TrackingRequest(
            masks_dir=Path(masks_dir),
            output_dir=Path(output_dir),
            channel=channel or "",
            search_radius=search_radius,
            gap_frames=gap_frames,
            min_track_length=min_track_length,
            use_gpu=gpu,
            gpu_device=gpu_device,
            gpu_devices=_parse_gpu_devices(gpu_devices, fallback=gpu_device),
            gpu_slots_per_device=gpu_slots_per_device,
            gpu_auto_tune=gpu_auto_tune,
        )

        print(f"Tracking: {masks_dir}")
        result = run_tracking(request, progress_callback=_progress_callback)
        _print_result(result, verbose)

        return 0 if result.success else 1

    def features(
        self,
        masks_dir: str,
        raw_dir: str,
        channels: str,
        output_dir: str = "project",
        measurements: str = "intensity,shape,texture",
        gpu: bool = True,
        output_format: str = "parquet",
        verbose: bool = False,
    ) -> int:
        """
        Extract features from masks and raw images.

        Args:
            masks_dir: Directory containing segmentation masks
            raw_dir: Directory containing raw images
            channels: Comma-separated list of channel names
            output_dir: Output directory (default: project)
            measurements: Comma-separated list of measurements
            gpu: Use GPU acceleration
            output_format: Output format (parquet or csv)
            verbose: Show detailed output

        Returns:
            Exit code (0 = success, 1 = failure)
        """
        request = FeatureRequest(
            masks_dir=Path(masks_dir),
            raw_dir=Path(raw_dir),
            channels=channels.split(",") if channels else [],
            output_dir=Path(output_dir),
            measurements=measurements.split(",") if measurements else [],
            use_gpu=gpu,
            output_format=cast("Literal['parquet', 'csv', 'hdf5']", output_format),
        )

        print(f"Extracting features: {masks_dir}")
        result = run_features(request, progress_callback=_progress_callback)
        _print_result(result, verbose)

        return 0 if result.success else 1

    def classify(
        self,
        features_path: str,
        output_dir: str = "project",
        model_path: str | None = None,
        annotations_path: str | None = None,
        classifier_type: str = "random_forest",
        gpu: bool = True,
        verbose: bool = False,
    ) -> int:
        """
        Classify cells based on features.

        Args:
            features_path: Path to features file (Parquet or CSV)
            output_dir: Output directory (default: project)
            model_path: Path to trained model (None = train new)
            annotations_path: Path to annotations (for training)
            classifier_type: Type of classifier
            gpu: Use GPU acceleration
            verbose: Show detailed output

        Returns:
            Exit code (0 = success, 1 = failure)
        """
        request = ClassificationRequest(
            features_path=Path(features_path),
            output_dir=Path(output_dir),
            model_path=Path(model_path) if model_path else None,
            annotations_path=Path(annotations_path) if annotations_path else None,
            classifier_type=cast(
                "Literal['random_forest', 'gradient_boost', 'svm', 'ridge', 'logistic']",
                classifier_type,
            ),
            use_gpu=gpu,
        )

        print(f"Classifying: {features_path}")
        result = run_classification(request, progress_callback=_progress_callback)
        _print_result(result, verbose)

        return 0 if result.success else 1

    def pipeline(
        self,
        input_path: str,
        output_dir: str = "project",
        stages: str = "preprocess,segment,track,features",
        channel: str = "",
        channels: str = "",
        model: str = "cyto3",
        gpu: bool = True,
        verbose: bool = False,
    ) -> int:
        """
        Run full analysis pipeline.

        Args:
            input_path: Path to input file
            output_dir: Output directory (default: project)
            stages: Comma-separated list of stages to run
            channel: Channel for segmentation
            channels: Channels for feature extraction (comma-separated)
            model: Cellpose model type
            gpu: Use GPU acceleration
            verbose: Show detailed output

        Returns:
            Exit code (0 = success, 1 = failure)
        """
        stage_list = [s.strip() for s in stages.split(",")]
        channel_list = [c.strip() for c in channels.split(",")] if channels else []

        # Build stage requests
        preprocess_req = (
            PreprocessRequest(
                input_path=Path(input_path),
                output_dir=Path(output_dir),
            )
            if "preprocess" in stage_list
            else None
        )

        segment_req = (
            SegmentationRequest(
                input_path=Path(input_path),
                channel=channel,
                output_dir=Path(output_dir),
                model_type=model,
                use_gpu=gpu,
            )
            if "segment" in stage_list
            else None
        )

        track_req = (
            TrackingRequest(
                masks_dir=Path(output_dir) / "masks" / channel,
                output_dir=Path(output_dir),
                use_gpu=gpu,
            )
            if "track" in stage_list
            else None
        )

        feature_req = (
            FeatureRequest(
                masks_dir=Path(output_dir) / "masks",
                raw_dir=Path(output_dir) / "raw",
                channels=channel_list or [channel],
                output_dir=Path(output_dir),
                use_gpu=gpu,
            )
            if "features" in stage_list
            else None
        )

        request = PipelineRequest(
            input_path=Path(input_path),
            output_dir=Path(output_dir),
            stages=stage_list,
            preprocess=preprocess_req,
            segmentation=segment_req,
            tracking=track_req,
            features=feature_req,
        )

        print(f"Running pipeline: {input_path}")
        print(f"Stages: {', '.join(stage_list)}")

        result = run_pipeline(request, progress_callback=_progress_callback)
        _print_result(result, verbose)

        return 0 if result.success else 1

    def info(self) -> None:
        """Show BFS2 version and system information."""
        from . import __version__
        from .io.manifest import get_environment_info, get_gpu_info

        env_info = get_environment_info()
        gpu_info = get_gpu_info()

        print(f"\nBFS2 v{__version__}")
        print(f"{'=' * 40}")
        print(f"Python: {env_info['python_version'].split()[0]}")
        print(f"Platform: {env_info['platform']}")
        print(f"Hostname: {env_info['hostname']}")
        print()
        print("GPU:")
        if gpu_info["available"]:
            print("  Available: Yes")
            print(f"  Name: {gpu_info['name']}")
            print(f"  Memory: {gpu_info['memory_gb']:.1f} GB")
            if gpu_info["cuda_version"]:
                print(f"  CUDA: {gpu_info['cuda_version']}")
        else:
            print("  Available: No (CuPy not installed)")

    def version(self) -> None:
        """Show BFS2 version."""
        from . import __version__

        print(f"bfs2 {__version__}")

    def service(
        self,
        host: str = "0.0.0.0",
        port: int = 8000,
        reload: bool = False,
        workers: int = 1,
    ) -> None:
        """
        Start the BFS2 REST API server.

        Args:
            host: Host address to bind to
            port: Port number to listen on
            reload: Enable auto-reload for development
            workers: Number of worker processes
        """
        try:
            import uvicorn  # type: ignore[import-untyped]
        except ImportError:
            print("Error: uvicorn not installed.")
            print("Install with: pip install bfs2[fastapi]")
            sys.exit(1)

        print(f"Starting BFS2 API server on http://{host}:{port}")
        print("Press Ctrl+C to stop")

        uvicorn.run(
            "bfs2.service.app:app",
            host=host,
            port=port,
            reload=reload,
            workers=workers if not reload else 1,
        )

    def batch(
        self,
        params_csv: str,
        dataset_csv: str,
        stages: str = "preprocess,segment,track,features",
        output_dir: str = "project",
        gpu: bool = True,
        verbose: bool = False,
    ) -> int:
        """
        Run batch processing from CSV files.

        This is the main entry point for headless batch processing.
        It reads parameters from a processing_parameter.csv file and
        processes multiple files listed in a dataset CSV.

        Args:
            params_csv: Path to processing_parameter.csv
            dataset_csv: Path to CSV with dataset paths (scene_path column)
            stages: Comma-separated list of stages to run
            output_dir: Base output directory
            gpu: Use GPU acceleration
            verbose: Show detailed output

        Examples:
            bfs batch params.csv dataset.csv --stages preprocess,segment
            bfs batch processing_parameter.csv dataset_paths.csv --output-dir /data/output

        Returns:
            Exit code (0 = success, 1 = failure)
        """
        import pandas as pd

        params_path = Path(params_csv)
        dataset_path = Path(dataset_csv)

        if not params_path.exists():
            print(f"Error: Parameters file not found: {params_csv}")
            return 1

        if not dataset_path.exists():
            print(f"Error: Dataset file not found: {dataset_csv}")
            return 1

        # Load parameters
        print(f"Loading parameters from: {params_csv}")
        params_df = pd.read_csv(params_path)

        # Convert to dict (first two columns are key, value)
        params = {}
        for _, row in params_df.iterrows():
            if len(row) >= 2:
                key = str(row.iloc[0]).strip()
                value = str(row.iloc[1]).strip() if pd.notna(row.iloc[1]) else ""
                params[key] = value

        # Load dataset
        print(f"Loading dataset from: {dataset_csv}")
        dataset_df = pd.read_csv(dataset_path)

        # Find the scene_path or path column
        path_column = None
        for col in ["scene_path", "path", "file_path", "input_path"]:
            if col in dataset_df.columns:
                path_column = col
                break

        if path_column is None:
            print("Error: No path column found. Expected one of: scene_path, path, file_path, input_path")
            print(f"Found columns: {list(dataset_df.columns)}")
            return 1

        stage_list = [s.strip() for s in stages.split(",")]
        total_files = len(dataset_df)

        print("\nBatch Processing Configuration:")
        print(f"  Parameters: {len(params)} settings")
        print(f"  Files: {total_files}")
        print(f"  Stages: {', '.join(stage_list)}")
        print(f"  Output: {output_dir}")
        print(f"  GPU: {gpu}")
        print()

        # Process each file
        success_count = 0
        fail_count = 0

        for file_idx, (_idx, row) in enumerate(dataset_df.iterrows(), 1):
            file_path = str(row[path_column])
            print(f"\n[{file_idx}/{total_files}] Processing: {file_path}")

            # Get per-file parameters from dataset row
            file_params = params.copy()

            # Override with row-specific values if present
            for col in ["tp_start", "tp_end", "scene", "channels"]:
                if col in row.index and bool(pd.notna(row[col])):
                    file_params[col] = str(row[col])

            # Build output path for this file
            file_stem = Path(file_path).stem
            file_output_dir = Path(output_dir) / file_stem

            try:
                result = self._run_batch_pipeline(
                    input_path=file_path,  # already str from above
                    output_dir=str(file_output_dir),
                    stages=stage_list,
                    params=file_params,
                    gpu=gpu,
                    verbose=verbose,
                )
                if result:
                    success_count += 1
                else:
                    fail_count += 1
            except Exception as e:
                print(f"  Error: {e}")
                fail_count += 1

        print(f"\n{'=' * 60}")
        print(f"Batch Complete: {success_count}/{total_files} succeeded, {fail_count} failed")
        print(f"{'=' * 60}")

        return 0 if fail_count == 0 else 1

    def _run_batch_pipeline(
        self,
        input_path: str,
        output_dir: str,
        stages: list[str],
        params: dict,
        gpu: bool,
        verbose: bool,
    ) -> bool:
        """Run pipeline for a single file in batch mode."""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        # Get parameters with defaults
        def get_param(key: str, default: str) -> str:
            return params.get(key, default)

        def get_param_bool(key: str, default: bool) -> bool:
            val = params.get(key, str(default)).lower()
            return val in ("true", "1", "yes")

        def get_param_float(key: str, default: float) -> float:
            try:
                return float(params.get(key, default))
            except Exception:
                return default

        def get_param_int(key: str, default: int) -> int:
            try:
                return int(float(params.get(key, default)))
            except Exception:
                return default

        # Run preprocessing if in stages
        if "preprocess" in stages:
            print("  Running preprocessing...")
            request = PreprocessRequest(
                input_path=Path(input_path),
                output_dir=output_path,
                denoise=get_param_bool("denoise", True),
                black_reference=get_param_bool("black_reference", True),
                black_reference_mode=cast(
                    "Literal['offset', 'image']",
                    get_param("black_reference_mode", "offset"),
                ),
                black_reference_offset=get_param_int("black_reference_offset", 100),
                z_attenuation=get_param_bool("z_attenuation", True),
                z_attenuation_method=cast(
                    "Literal['exponential', 'linear', 'polynomial', 'exp', 'ma', 'none']",
                    get_param("z_attenuation_method", "exponential"),
                ),
                crop_enabled=get_param_bool("crop_enabled", False),
                crop_percentage=get_param_int("crop_percentage", 100),
                save_raw=get_param_bool("save_raw", False),
            )

            # Handle timepoint range
            tp_start = params.get("tp_start")
            tp_end = params.get("tp_end")
            if tp_start and tp_end:
                request.timepoints = list(range(int(tp_start), int(tp_end) + 1))

            result = run_preprocessing(request, progress_callback=_progress_callback if verbose else None)
            if not result.success:
                print(f"  Preprocessing failed: {result.error_message}")
                return False
            print("  Preprocessing complete")

        # Run segmentation if in stages
        if "segment" in stages:
            print("  Running segmentation...")
            channel = get_param("nuclei_channel_name", get_param("channel", "C0"))

            request = SegmentationRequest(
                input_path=output_path / "preprocessed" if "preprocess" in stages else Path(input_path),
                channel=channel,
                output_dir=output_path,
                model_type=get_param("seg_model_nuc", "cyto3"),
                diameter=get_param_float("seg_diameter", 0.0) if params.get("seg_diameter") else None,
                flow_threshold=get_param_float("seg_flow_threshold", 0.4),
                cellprob_threshold=get_param_float("seg_cellprob_threshold", 0.0),
                min_size=get_param_int("seg_min_size", 1000),
                use_gpu=gpu,
                use_3d=get_param("seg_method", "2d_stitched") == "3d_flows",
            )

            result = run_segmentation(request, progress_callback=_progress_callback if verbose else None)
            if not result.success:
                print(f"  Segmentation failed: {result.error_message}")
                return False
            print(f"  Segmentation complete: {result.num_objects} objects")

        # Run tracking if in stages
        if "track" in stages:
            print("  Running tracking...")
            masks_dir = output_path / "masks"

            request = TrackingRequest(
                masks_dir=masks_dir,
                output_dir=output_path,
                search_radius=get_param_float("track_search_radius", 50.0),
                gap_frames=get_param_int("track_gap_frames", 2),
                min_track_length=get_param_int("track_min_length", 3),
                use_gpu=gpu,
            )

            result = run_tracking(request, progress_callback=_progress_callback if verbose else None)
            if not result.success:
                print(f"  Tracking failed: {result.error_message}")
                return False
            print(f"  Tracking complete: {result.num_tracks} tracks")

        # Run features if in stages
        if "features" in stages:
            print("  Running feature extraction...")
            masks_dir = output_path / "masks"
            raw_dir = output_path / "preprocessed"

            # Get channels
            channels_str = get_param("feature_channels", "")
            channels = [c.strip() for c in channels_str.split(",") if c.strip()] if channels_str else None

            request = FeatureRequest(
                masks_dir=masks_dir,
                raw_dir=raw_dir,
                channels=channels or [],
                output_dir=output_path,
                use_gpu=gpu,
            )

            result = run_features(request, progress_callback=_progress_callback if verbose else None)
            if not result.success:
                print(f"  Feature extraction failed: {result.error_message}")
                return False
            print(f"  Features complete: {result.num_objects} objects, {result.num_features} features")

        return True

    def query(
        self,
        project_dir: str,
        sql: str | None = None,
        run_id: str | None = None,
        output: str = "table",
        limit: int = 100,
    ) -> None:
        """
        Query feature data using SQL.

        Args:
            project_dir: Project directory containing catalog
            sql: SQL query to execute
            run_id: Run ID to query (alternative to sql)
            output: Output format (table, csv, json)
            limit: Maximum rows to return

        Examples:
            bfs query project/ --sql "SELECT * FROM run_001 WHERE area > 100"
            bfs query project/ --run-id run_001 --limit 50
        """
        try:
            from .analytics import FeatureCatalog, FeatureQuery
        except ImportError:
            print("Error: DuckDB not installed.")
            print("Install with: pip install duckdb")
            sys.exit(1)

        catalog = FeatureCatalog(project_dir)
        query = FeatureQuery(catalog)

        if sql:
            result = query.execute(sql)
            df = result.to_dataframe()
        elif run_id:
            result = query.filter_features(run_id, limit=limit)
            df = result.to_dataframe()
        else:
            # Show catalog summary
            summary = catalog.get_summary()
            print(f"\nCatalog: {project_dir}")
            print(f"Runs: {summary['num_runs']}")
            print(f"Total rows: {summary['total_rows']}")
            print(f"Total size: {summary['total_bytes_human']}")
            print("\nRuns:")
            for run in summary.get("runs", []):
                print(f"  - {run['run_id']}: {run['total_rows']} rows")
            return

        if output == "csv":
            print(df.to_csv(index=False))
        elif output == "json":
            print(df.to_json(orient="records", indent=2))
        else:
            # Table format
            print(df.to_string(max_rows=limit))
            print(f"\n({len(df)} rows)")


def main():
    """CLI entrypoint."""
    try:
        fire.Fire(BFS2CLI)
    except KeyboardInterrupt:
        print("\nInterrupted by user")
        sys.exit(130)
    except Exception as e:
        print(f"\nError: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
