"""Grid-search parameter tuning for the BFS2 pipeline.

Sweeps any processing-parameter(s) across any stage, runs the stage headless
per combination, scores each by a quality metric read from the stage outputs,
and reports the ranking (optionally writing the winning values back into a
params CSV). The shared ``processing_parameters.csv`` contract is reused, so a
tuned CSV runs identically via the GUI, ``bfs batch``, and Beaker.
"""

from __future__ import annotations

from .analyze import Finding, analyze_params, discover_required_params
from .grid import GridSpecError, expand_grid, parse_grid_spec
from .metrics import MetricError, score_output

__all__ = [
    "Finding",
    "GridSpecError",
    "MetricError",
    "analyze_params",
    "discover_required_params",
    "expand_grid",
    "parse_grid_spec",
    "score_output",
]
