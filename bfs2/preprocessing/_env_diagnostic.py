"""Tiny torch-free helper for the label-free env diagnostic.

Lives in its own module so the diagnostic stays unit-testable on CI runners
that don't install torch. label_free_prediction.py imports torch at module
load, so anything defined there is uncovered on torch-less CI.
"""

from __future__ import annotations

import logging
import sys


def log_label_free_env(logger: logging.Logger) -> str:
    """Log and return the Label-free env line describing the active env.

    Surfaces python interpreter, conda/venv prefix, and omegaconf install path
    (or a NOT IMPORTABLE marker). When Streamlit is launched from the wrong
    conda env (e.g. cp3_3.13 instead of bfs2_3.13), omegaconf is missing —
    that's the smoking gun this diagnostic exposes in the run log.
    """
    try:
        import omegaconf as _omegaconf_probe

        omegaconf_loc = getattr(_omegaconf_probe, "__file__", "<unknown>")
    except ImportError as exc:
        omegaconf_loc = f"NOT IMPORTABLE ({exc})"

    message = f"Label-free env: python={sys.executable} | prefix={sys.prefix} | omegaconf={omegaconf_loc}"
    logger.info(message)
    return message
