"""Run-scoped context for a stage action invoked from another page.

The Pipeline page deliberately runs the same ``run_*_action`` functions the
per-step buttons run, so the two paths cannot drift. But those functions were
written assuming their own page is on screen and that the user pressed their own
button, and two things follow from that assumption being false:

* ``st.session_state`` holds a widget mirror for every param, refreshed only
  while that widget renders. On a page that never rendered it is a stale
  snapshot -- and the collectors write what they read straight back to the params
  dict and the CSV. :func:`widgets_offscreen` makes them read the saved params.

* Each page owns a "skip work whose output already exists" checkbox, and the
  Pipeline page's "Force Rerun All" has no way to reach it. :func:`force_rerun`
  turns those flags off for the duration of one run via
  :func:`apply_force_rerun`, without touching what is saved.

Both are ``ContextVar``s rather than session_state keys: Streamlit runs each
session's script in its own thread, so neither can leak between concurrent
sessions, and both unset on the way out even if a stage raises.

Deliberately free of Streamlit and pandas imports so the policy can be tested
(and reasoned about) without a session.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

logger = logging.getLogger(__name__)

_WIDGETS_OFFSCREEN: ContextVar[bool] = ContextVar("bfs2_widgets_offscreen", default=False)
_FORCE_RERUN: ContextVar[bool] = ContextVar("bfs2_force_rerun", default=False)

#: Every per-stage "skip if the output is already there" flag, which together are
#: what "Force Rerun All / Ignore existing outputs" has to override. Their read
#: sites default to True for the preprocessing four, so a forced run must write
#: the key rather than delete it. ``post_overwrite`` is NOT here: overwriting a
#: published OME-Zarr or package is destructive in a way that recomputing a mask
#: is not, and the postprocess page's own toggle stays the only way to ask for it.
SKIP_IF_EXISTS_KEYS: tuple[str, ...] = (
    "raw_skip_if_exists",
    "blackref_skip_if_exists",
    "zatt_skip_if_exists",
    "denoise_skip_if_exists",
    "seg_skip_if_exists",
    "feat_skip_if_exists",
    "track_skip_existing",
)

_TRUTHY = frozenset({"true", "1", "yes", "on", "t", "y"})


def widgets_are_offscreen() -> bool:
    """True when the saved params dict, not st.session_state, is authoritative."""
    return _WIDGETS_OFFSCREEN.get()


@contextmanager
def widgets_offscreen() -> Iterator[None]:
    """Run a stage action whose page's widgets are not on screen.

    Wrap every cross-page invocation of a ``run_*_action`` in this. Inside, the
    collectors and ``get_widget_param`` read the saved params dict instead of the
    widget mirrors, so the stage runs on exactly the values the owning page last
    saved -- which is what makes a pipeline run match the per-step buttons
    instead of resurrecting whatever session_state happened to keep.
    """
    token = _WIDGETS_OFFSCREEN.set(True)
    try:
        yield
    finally:
        _WIDGETS_OFFSCREEN.reset(token)


def force_rerun_active() -> bool:
    """True when this run must recompute outputs that already exist."""
    return _FORCE_RERUN.get()


@contextmanager
def force_rerun(active: bool = True) -> Iterator[None]:
    """Run stages with every skip-if-exists flag overridden off.

    ``active`` is the checkbox value, so the call site reads
    ``with force_rerun(force_rerun_requested):`` and does not branch. The
    override lives only in this context: nothing is written to the params dict or
    the CSV, so the per-page skip checkboxes still say what the user set them to
    once the run is over.
    """
    token = _FORCE_RERUN.set(bool(active))
    try:
        yield
    finally:
        _FORCE_RERUN.reset(token)


def apply_force_rerun(params: dict[str, str], *, active: bool | None = None) -> dict[str, str]:
    """Return the params a stage should run with, honouring force-rerun.

    A copy with every :data:`SKIP_IF_EXISTS_KEYS` entry off while force-rerun is
    active; the very same dict, untouched, otherwise -- the actions mutate and
    pass on what they get, so an ordinary run must not silently gain a copy.

    Every stage action must route its params through this after loading them. The
    actions re-read the session params rather than using the dict the pipeline
    hands them, so a flag injected into that dict never arrives -- which is
    exactly how ``pipeline_force_rerun`` managed to do nothing at all.

    Overriding here, rather than at each request's ``skip_existing`` field, is
    what also reaches the orchestrators -- they read the same keys straight off
    the params dict that travels with the request.

    ``active`` overrides the ambient flag, for the one caller that already knows
    the answer and would otherwise enter a context once per file.
    """
    if not (force_rerun_active() if active is None else active):
        return params
    forced = dict(params)
    overridden = [key for key in SKIP_IF_EXISTS_KEYS if str(forced.get(key, "")).strip().lower() in _TRUTHY]
    for key in SKIP_IF_EXISTS_KEYS:
        forced[key] = "false"
    # DEBUG, not INFO: this runs per stage and per file, and run_full_pipeline
    # already announces the forced run once.
    logger.debug(
        "Force rerun: skip-if-exists overridden off%s (saved settings untouched).",
        f"; was on for {', '.join(overridden)}" if overridden else "",
    )
    return forced
