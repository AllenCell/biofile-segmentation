"""
Utility modules for BFS2.

This package provides:
- Structured logging with structlog (optional)
- Performance tracking and timing
- Context propagation for request-scoped metadata
- Legacy batch processing logger (deprecated)
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

# Lazy imports for efficiency
_LAZY_IMPORTS = {
    # Logging and context
    "configure_logging": (".logging_setup", "configure_logging"),
    "get_logger": (".logging_setup", "get_logger"),
    "bind_context": (".logging_setup", "bind_context"),
    "clear_context": (".logging_setup", "clear_context"),
    "HAS_STRUCTLOG": (".logging_setup", "HAS_STRUCTLOG"),
    # Context management
    "set_context": (".context", "set_context"),
    "get_context": (".context", "get_context"),
    "context_scope": (".context", "context_scope"),
    "ExecutionContext": (".context", "ExecutionContext"),
    # Performance tracking
    "PerformanceTracker": (".performance_tracker", "PerformanceTracker"),
    "PerformanceEvent": (".performance_tracker", "PerformanceEvent"),
    "get_tracker": (".performance_tracker", "get_tracker"),
    # Timer
    "performance_timer": (".timer", "performance_timer"),
    "timed": (".timer", "timed"),
    "TimingResult": (".timer", "TimingResult"),
    # Array backend (GPU/CPU)
    "HAS_CUPY": (".xp", "HAS_CUPY"),
    "get_array_module": (".xp", "get_array_module"),
    "asnumpy": (".xp", "asnumpy"),
    "ascupy": (".xp", "ascupy"),
    "to_backend": (".xp", "to_backend"),
    "get_backend": (".xp", "get_backend"),
    "sync_gpu": (".xp", "sync_gpu"),
    "get_gpu_memory_info": (".xp", "get_gpu_memory_info"),
    "free_gpu_memory": (".xp", "free_gpu_memory"),
    "ArrayBackend": (".xp", "ArrayBackend"),
    "batch_to_gpu": (".xp", "batch_to_gpu"),
    "batch_to_cpu": (".xp", "batch_to_cpu"),
    # Memory management
    "get_available_memory": (".memory", "get_available_memory"),
    "get_process_memory": (".memory", "get_process_memory"),
    "estimate_batch_size": (".memory", "estimate_batch_size"),
    "estimate_array_memory": (".memory", "estimate_array_memory"),
    "clear_memory": (".memory", "clear_memory"),
    "memory_guard": (".memory", "memory_guard"),
    "MemoryTracker": (".memory", "MemoryTracker"),
    # Legacy (deprecated)
    "BatchProcessingLogger": (".batch_logger", "BatchProcessingLogger"),
    # Run logging
    "RunLogger": (".run_logger", "RunLogger"),
    "RunLog": (".run_logger", "RunLog"),
    "StepRunInfo": (".run_logger", "StepRunInfo"),
    "FileRunInfo": (".run_logger", "FileRunInfo"),
    "get_run_logger": (".run_logger", "get_run_logger"),
    # Cross-platform path utilities
    "normalize_path": (".path_utils", "normalize_path"),
    "to_posix_path": (".path_utils", "to_posix_path"),
    "to_native_path": (".path_utils", "to_native_path"),
    "safe_path_exists": (".path_utils", "safe_path_exists"),
    "win_safe_path": (".path_utils", "win_safe_path"),
    "safe_is_dir": (".path_utils", "safe_is_dir"),
    "safe_is_file": (".path_utils", "safe_is_file"),
    "safe_mkdir": (".path_utils", "safe_mkdir"),
    "safe_glob": (".path_utils", "safe_glob"),
    "is_windows_path": (".path_utils", "is_windows_path"),
    "is_unc_path": (".path_utils", "is_unc_path"),
    "is_url_path": (".path_utils", "is_url_path"),
    "join_paths": (".path_utils", "join_paths"),
    "get_path_stem": (".path_utils", "get_path_stem"),
    "scene_stem": (".path_utils", "scene_stem"),
    "get_path_name": (".path_utils", "get_path_name"),
    "get_path_parent": (".path_utils", "get_path_parent"),
    "sanitize_filename": (".path_utils", "sanitize_filename"),
    # Folder naming conventions
    "get_preproc_folder_name": (".folder_naming", "get_preproc_folder_name"),
    "get_preproc_folder_from_params": (".folder_naming", "get_preproc_folder_from_params"),
    "get_seg_folder_name": (".folder_naming", "get_seg_folder_name"),
    "get_seg_folder_from_params": (".folder_naming", "get_seg_folder_from_params"),
    "get_track_folder_name": (".folder_naming", "get_track_folder_name"),
    "get_track_folder_from_params": (".folder_naming", "get_track_folder_from_params"),
    "get_display_name": (".folder_naming", "get_display_name"),
    "scan_preproc_directories": (".folder_naming", "scan_preproc_directories"),
    "scan_seg_directories": (".folder_naming", "scan_seg_directories"),
    "parse_folder_name": (".folder_naming", "parse_folder_name"),
    # Stop flag for graceful interruption
    "request_stop": (".stop_flag", "request_stop"),
    "clear_stop": (".stop_flag", "clear_stop"),
    "is_stop_requested": (".stop_flag", "is_stop_requested"),
    "check_stop_and_raise": (".stop_flag", "check_stop_and_raise"),
    "StopProcessing": (".stop_flag", "StopProcessing"),
    "StopChecker": (".stop_flag", "StopChecker"),
}

if TYPE_CHECKING:
    from .batch_logger import BatchProcessingLogger
    from .context import (
        ExecutionContext,
        context_scope,
        get_context,
        set_context,
    )
    from .logging_setup import (
        HAS_STRUCTLOG,
        bind_context,
        clear_context,
        configure_logging,
        get_logger,
    )
    from .memory import (
        MemoryTracker,
        clear_memory,
        estimate_array_memory,
        estimate_batch_size,
        get_available_memory,
        get_process_memory,
        memory_guard,
    )
    from .performance_tracker import (
        PerformanceEvent,
        PerformanceTracker,
        get_tracker,
    )
    from .timer import (
        TimingResult,
        performance_timer,
        timed,
    )
    from .xp import (
        HAS_CUPY,
        ArrayBackend,
        ascupy,
        asnumpy,
        batch_to_cpu,
        batch_to_gpu,
        free_gpu_memory,
        get_array_module,
        get_backend,
        get_gpu_memory_info,
        sync_gpu,
        to_backend,
    )


def __getattr__(name: str):
    if name in _LAZY_IMPORTS:
        module_path, attr_name = _LAZY_IMPORTS[name]
        module = importlib.import_module(module_path, __package__)
        return getattr(module, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return list(_LAZY_IMPORTS.keys())


__all__ = list(_LAZY_IMPORTS.keys())
