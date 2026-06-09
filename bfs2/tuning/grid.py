"""Parse a grid-search spec into parameter combinations.

Spec grammar (a single string, Fire-friendly):

    "param_a=v1,v2; param_b=v3,v4,v5"

→ a list of dicts, one per point in the cartesian product, each mapping the
parameter name to a (string) value::

    [{"param_a": "v1", "param_b": "v3"}, {"param_a": "v1", "param_b": "v4"}, ...]

Values stay strings because ``processing_parameters.csv`` is string-valued and
the stage code coerces per parameter. Any parameter name is allowed, but it is
validated against the known parameter keys so a typo fails fast instead of
silently tuning nothing.
"""

from __future__ import annotations

import itertools
from collections.abc import Iterable


class GridSpecError(ValueError):
    """Raised when a grid spec is malformed or references unknown parameters."""


def _known_param_names() -> set[str]:
    """Parameter names BFS2 recognizes (from the canonical defaults)."""
    from bfs2.config._default_params import DEFAULT_PARAMS

    return {row["Parameter"] for row in DEFAULT_PARAMS}


def parse_grid_spec(spec: str, *, valid_params: Iterable[str] | None = None) -> dict[str, list[str]]:
    """Parse ``"a=1,2; b=3"`` into ``{"a": ["1", "2"], "b": ["3"]}``.

    Args:
        spec: The grid spec string. Segments are separated by ``;`` and each is
            ``name=val[,val...]``. Whitespace around tokens is ignored.
        valid_params: Allowed parameter names. Defaults to BFS2's known params;
            pass an explicit set (e.g. the keys of a loaded params CSV) to widen
            or narrow validation.

    Raises:
        GridSpecError: on empty/malformed segments, empty value lists, duplicate
            parameters, or unknown parameter names.
    """
    if not spec or not spec.strip():
        raise GridSpecError("Empty grid spec. Expected e.g. 'seg_nuclei_min_size=50,100; ...'.")

    allowed = set(valid_params) if valid_params is not None else _known_param_names()
    grid: dict[str, list[str]] = {}

    for segment in spec.split(";"):
        segment = segment.strip()
        if not segment:
            continue
        if "=" not in segment:
            raise GridSpecError(f"Malformed grid segment {segment!r}: expected 'name=val[,val...]'.")
        name, raw_values = segment.split("=", 1)
        name = name.strip()
        if not name:
            raise GridSpecError(f"Missing parameter name in segment {segment!r}.")
        if name in grid:
            raise GridSpecError(f"Parameter {name!r} appears more than once in the grid spec.")
        if allowed and name not in allowed:
            raise GridSpecError(
                f"Unknown parameter {name!r}. It is not a recognized processing parameter. "
                "Check the spelling against processing_parameters.csv."
            )
        values = [v.strip() for v in raw_values.split(",") if v.strip()]
        if not values:
            raise GridSpecError(f"Parameter {name!r} has no values in segment {segment!r}.")
        grid[name] = values

    if not grid:
        raise GridSpecError(f"Grid spec {spec!r} parsed to zero parameters.")
    return grid


def expand_grid(grid: dict[str, list[str]]) -> list[dict[str, str]]:
    """Cartesian product of a parsed grid → one override dict per combination.

    Order is deterministic (insertion order of params, value order within each).
    """
    if not grid:
        return []
    names = list(grid.keys())
    return [dict(zip(names, combo, strict=True)) for combo in itertools.product(*(grid[n] for n in names))]
