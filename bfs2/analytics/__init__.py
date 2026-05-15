"""
Analytics Package for BFS2.

This package provides DuckDB-based analytics for feature tables:
- FeatureCatalog: Track and manage feature datasets
- FeatureQuery: SQL-based analysis of features
- Aggregation and summary statistics

Usage:
    from bfs2.analytics import FeatureCatalog, FeatureQuery

    catalog = FeatureCatalog("project/")
    catalog.register_run("run_001", "features/run_001")

    query = FeatureQuery(catalog)
    stats = query.aggregate_by_track()
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

_LAZY_IMPORTS = {
    # Catalog
    "FeatureCatalog": (".catalog", "FeatureCatalog"),
    "DatasetInfo": (".catalog", "DatasetInfo"),
    "HAS_DUCKDB": (".catalog", "HAS_DUCKDB"),
    "resolve_catalog_dir": (".catalog", "resolve_catalog_dir"),
    # Query
    "FeatureQuery": (".query", "FeatureQuery"),
    "QueryResult": (".query", "QueryResult"),
    "TrainingSetExportResult": (".query", "TrainingSetExportResult"),
}

if TYPE_CHECKING:
    from .catalog import HAS_DUCKDB, DatasetInfo, FeatureCatalog, resolve_catalog_dir
    from .query import FeatureQuery, QueryResult, TrainingSetExportResult


def __getattr__(name: str):
    if name in _LAZY_IMPORTS:
        module_path, attr_name = _LAZY_IMPORTS[name]
        module = importlib.import_module(module_path, __package__)
        return getattr(module, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return list(_LAZY_IMPORTS.keys())


__all__ = list(_LAZY_IMPORTS.keys())
