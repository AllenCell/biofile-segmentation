"""Canonical pipeline stage names and defaults.

A leaf module (no ``bfs2`` imports) so the CLI, the Beaker spec generator and the
tuning analyzer can all share one definition without pulling in ``bfs2.cli``.

These used to be restated at five call sites with four different values, so whether
``postprocess`` ran depended on which layer supplied the default, and a stage typo was
matched against a hand-maintained list that had drifted.
"""

from __future__ import annotations

#: Every stage ``bfs batch`` knows, in the order it documents and runs them.
PIPELINE_STAGES: tuple[str, ...] = (
    "preprocess",
    "segment",
    "features",
    "classify",
    "profiling",
    "track",
    "plugins",
    "postprocess",
)

#: Stages that operate on the whole project rather than one file, so each runs ONCE per
#: invocation — matching the GUI, whose per-page actions already handle the full scope
#: of work in a single call (see ``bfs2/ui/streamlit_app/pages/pipeline.py``).
PROJECT_SCOPED_STAGES: frozenset[str] = frozenset(
    {"features", "classify", "profiling", "track", "plugins", "postprocess"}
)

#: Checkpoint key for the project-scoped stages (they have no per-file identity).
PROJECT_CHECKPOINT_STEM = "__project__"

#: Default ``--stages`` for the raw CLI surfaces (``bfs batch``, ``bfs run``).
#: ``plugins`` and ``postprocess`` are deliberately opt-in here — a bare CLI run must
#: not write OME-Zarr the caller didn't ask for.
DEFAULT_BATCH_STAGES = "preprocess,segment,features,classify,track"

#: Default ``--stages`` for the plate workflow (the Windows .bat wrappers and
#: ``bfs2/tools/process_and_train.py``) and for ``bfs validate``. Runs the full pipeline
#: through packaging; ``classify`` stays out because it needs a trained classifier.
#:
#: ``plugins`` IS included: the plate workflow already writes OME-Zarr via
#: ``postprocess``, so the "don't write what the caller didn't ask for" rationale
#: behind excluding it from ``DEFAULT_BATCH_STAGES`` does not apply here, and leaving
#: it out meant a plugin configured in the GUI never ran from the wrappers. With no
#: ``plugin_selected`` the stage is a no-op that writes no checkpoint.
#:
#: Deliberately NOT the same string as ``DEFAULT_BATCH_STAGES``: the two surfaces have
#: different contracts. Named here so the difference is a decision rather than four
#: literals drifting apart, which is how ``postprocess`` came to run or not depending on
#: which layer supplied the default.
DEFAULT_WORKFLOW_STAGES = "preprocess,segment,features,track,plugins,postprocess"
