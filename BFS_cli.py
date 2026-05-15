#!/usr/bin/env python
"""BFS 2.0 Command-Line Interface for Headless Pipeline Execution.

This script provides a headless CLI for running the BFS 2.0 pipeline without the Streamlit GUI.
It accepts a processing parameters CSV and a CSV of file paths to process.

Usage:
    python BFS_cli.py <params_csv> <paths_csv> [--log-file <path>]
    python BFS.py <params_csv> <paths_csv> [--log-file <path>]

Example:
    python BFS_cli.py configs/processing_parameters.csv data/dataset_paths.csv
    python BFS_cli.py configs/processing_parameters.csv data/dataset_paths.csv --log-file pipeline.log
"""

import argparse
import sys
import logging
from pathlib import Path
from datetime import datetime
from typing import Dict, Any
import pandas as pd

# Import from BFS.py
from BFS import load_params_csv, run_pipeline_headless


def setup_logging(log_file: Path = None, verbose: bool = True) -> logging.Logger:
    """Set up logging to both console and file.
    
    Parameters
    ----------
    log_file : Path, optional
        Path to log file. If None, auto-generates timestamped log file.
    verbose : bool, optional
        Enable verbose console output, by default True
    
    Returns
    -------
    logging.Logger
        Configured logger instance
    """
    # Create logger
    logger = logging.getLogger('BFS_CLI')
    logger.setLevel(logging.DEBUG if verbose else logging.INFO)
    
    # Remove existing handlers
    logger.handlers.clear()
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_formatter = logging.Formatter('%(message)s')
    console_handler.setFormatter(console_formatter)
    logger.addHandler(console_handler)
    
    # File handler
    if log_file is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_file = Path(f"bfs_pipeline_{timestamp}.log")
    
    log_file = Path(log_file)
    log_file.parent.mkdir(parents=True, exist_ok=True)
    
    file_handler = logging.FileHandler(log_file, mode='w')
    file_handler.setLevel(logging.DEBUG)
    file_formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(file_formatter)
    logger.addHandler(file_handler)
    
    logger.info(f"Logging to: {log_file.absolute()}")
    return logger


def validate_inputs(params_csv: Path, paths_csv: Path) -> tuple[bool, list[str]]:
    """Validate input files exist and are readable.
    
    Parameters
    ----------
    params_csv : Path
        Path to processing parameters CSV
    paths_csv : Path
        Path to dataset paths CSV
    
    Returns
    -------
    tuple[bool, list[str]]
        (is_valid, error_messages)
    """
    errors = []
    
    # Check params CSV
    if not params_csv.exists():
        errors.append(f"Parameters CSV not found: {params_csv}")
    elif not params_csv.is_file():
        errors.append(f"Parameters CSV is not a file: {params_csv}")
    else:
        try:
            pd.read_csv(params_csv)
        except Exception as e:
            errors.append(f"Cannot read parameters CSV: {e}")
    
    # Check paths CSV
    if not paths_csv.exists():
        errors.append(f"Paths CSV not found: {paths_csv}")
    elif not paths_csv.is_file():
        errors.append(f"Paths CSV is not a file: {paths_csv}")
    else:
        try:
            df = pd.read_csv(paths_csv)
            required_cols = ['path', 'selected']
            missing_cols = [col for col in required_cols if col not in df.columns]
            if missing_cols:
                errors.append(f"Paths CSV missing required columns: {missing_cols}")
        except Exception as e:
            errors.append(f"Cannot read paths CSV: {e}")
    
    return len(errors) == 0, errors


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="BFS 2.0 Headless Pipeline Execution",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python BFS_cli.py configs/processing_parameters.csv data/dataset_paths.csv
  python BFS_cli.py params.csv paths.csv --log-file my_pipeline.log
  python BFS.py params.csv paths.csv

For more information, visit: https://github.com/your-repo/bfs2
        """
    )
    
    parser.add_argument(
        "params_csv",
        type=str,
        help="Path to processing_parameters.csv file containing all pipeline settings"
    )
    
    parser.add_argument(
        "paths_csv",
        type=str,
        help="Path to CSV file containing dataset paths (columns: path, selected, scenes, etc.)"
    )
    
    parser.add_argument(
        "--log-file",
        type=str,
        default=None,
        help="Path to log file (default: auto-generated timestamp-based name)"
    )
    
    parser.add_argument(
        "--verbose",
        action="store_true",
        default=True,
        help="Enable verbose console output (default: True)"
    )
    
    parser.add_argument(
        "--quiet",
        action="store_true",
        default=False,
        help="Suppress console output (logs to file only)"
    )
    
    args = parser.parse_args()
    
    # Convert paths
    params_csv = Path(args.params_csv)
    paths_csv = Path(args.paths_csv)
    log_file = Path(args.log_file) if args.log_file else None
    
    # Setup logging
    verbose = args.verbose and not args.quiet
    logger = setup_logging(log_file, verbose)
    
    logger.info("=" * 70)
    logger.info("BFS 2.0 - Headless Pipeline Execution")
    logger.info("=" * 70)
    logger.info(f"Parameters CSV: {params_csv.absolute()}")
    logger.info(f"Paths CSV: {paths_csv.absolute()}")
    logger.info("")
    
    # Validate inputs
    logger.info("Validating inputs...")
    is_valid, errors = validate_inputs(params_csv, paths_csv)
    
    if not is_valid:
        logger.error("Input validation failed:")
        for error in errors:
            logger.error(f"  - {error}")
        sys.exit(1)
    
    logger.info("✓ Input validation passed")
    logger.info("")
    
    # Load parameters
    logger.info("Loading processing parameters...")
    try:
        params = load_params_csv(params_csv)
        logger.info(f"✓ Loaded {len(params)} parameters")
        logger.debug(f"Parameters: {list(params.keys())[:10]}...")
    except Exception as e:
        logger.error(f"Failed to load parameters: {e}")
        sys.exit(1)
    
    # Load dataset paths
    logger.info("Loading dataset paths...")
    try:
        dataset_paths = pd.read_csv(paths_csv)
        total_files = len(dataset_paths)
        selected_files = len(dataset_paths[dataset_paths['selected'] == True])
        logger.info(f"✓ Loaded {total_files} files ({selected_files} selected)")
    except Exception as e:
        logger.error(f"Failed to load dataset paths: {e}")
        sys.exit(1)
    
    # Get project root from params
    project_root = Path(params.get('project_root', Path.cwd() / 'project'))
    logger.info(f"Project root: {project_root.absolute()}")
    project_root.mkdir(parents=True, exist_ok=True)
    logger.info("")
    
    # Check which stages are enabled
    logger.info("Pipeline stages:")
    stages = {
        'Preprocess': params.get('pipeline_run_preprocess', 'True').lower() == 'true',
        'Segment': params.get('pipeline_run_segment', 'True').lower() == 'true',
        'Track': params.get('pipeline_run_track', 'True').lower() == 'true',
        'Features': params.get('pipeline_run_features', 'True').lower() == 'true',
        'Visualize': params.get('pipeline_run_visualize', 'False').lower() == 'true',
    }
    
    for stage_name, enabled in stages.items():
        status = "✓ Enabled" if enabled else "✗ Disabled"
        logger.info(f"  {stage_name}: {status}")
    
    enabled_count = sum(stages.values())
    if enabled_count == 0:
        logger.error("No pipeline stages enabled. Exiting.")
        sys.exit(1)
    
    logger.info("")
    logger.info("=" * 70)
    logger.info("Starting Pipeline Execution")
    logger.info("=" * 70)
    logger.info("")
    
    # Progress callback
    def progress_callback(stage, total_stages, message):
        logger.info(f"[Stage {stage + 1}/{total_stages}] {message}")
    
    # Output callback
    def output_callback(message):
        logger.info(message)
    
    # Run pipeline
    start_time = datetime.now()
    
    try:
        result = run_pipeline_headless(
            params=params,
            project_root=project_root,
            dataset_paths=dataset_paths,
            raw_path=None,  # Using CSV mode
            progress_callback=progress_callback,
            output_callback=output_callback,
            log_file=log_file
        )
        
        end_time = datetime.now()
        duration = end_time - start_time
        
        logger.info("")
        logger.info("=" * 70)
        logger.info("Pipeline Execution Complete")
        logger.info("=" * 70)
        logger.info(f"Duration: {duration}")
        logger.info("")
        
        if result['success']:
            logger.info("✓ Pipeline completed successfully!")
            logger.info("")
            logger.info("Output Summary:")
            for stage_name, output_path in result['outputs'].items():
                if output_path:
                    logger.info(f"  {stage_name}: {output_path}")
            
            # Batch processing summary
            if result.get('batch_logger'):
                logger.info("")
                logger.info("Batch Processing Summary:")
                logger.info(result['batch_logger'].get_summary())
            
            sys.exit(0)
        else:
            logger.error("✗ Pipeline failed!")
            logger.error("")
            logger.error("Errors:")
            for error in result['errors']:
                logger.error(f"  - {error}")
            
            sys.exit(1)
    
    except KeyboardInterrupt:
        logger.warning("")
        logger.warning("Pipeline interrupted by user (Ctrl+C)")
        sys.exit(130)
    
    except Exception as e:
        logger.exception(f"Unexpected error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()

