"""Unit tests for the label-free env-diagnostic helper.

The diagnostic lives in bfs2/preprocessing/_env_diagnostic.py (separate
from label_free_prediction.py) specifically so it stays unit-testable on
CI runners that don't install torch.
"""

from __future__ import annotations

import logging
import sys

import pytest

from bfs2.preprocessing._env_diagnostic import log_label_free_env


@pytest.mark.unit
def test_log_label_free_env_records_executable_prefix_and_omegaconf_location(caplog):
    """The diagnostic line carries sys.executable, sys.prefix, and the
    location of the installed omegaconf package (if importable)."""
    test_logger = logging.getLogger("test_label_free_env.success")

    with caplog.at_level(logging.INFO, logger=test_logger.name):
        message = log_label_free_env(test_logger)

    assert message.startswith("Label-free env:")
    assert f"python={sys.executable}" in message
    assert f"prefix={sys.prefix}" in message
    assert "omegaconf=" in message

    env_logs = [r for r in caplog.records if r.message == message]
    assert len(env_logs) == 1, "expected exactly one Label-free env: log line"


@pytest.mark.unit
def test_log_label_free_env_marks_missing_omegaconf(monkeypatch):
    """When omegaconf can't be imported (wrong conda env), the diagnostic
    must say so explicitly — that is the signal future-me looks for."""
    real_import = __import__

    def fake_import(name, *args, **kwargs):
        if name == "omegaconf":
            raise ImportError("No module named 'omegaconf'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr("builtins.__import__", fake_import)
    test_logger = logging.getLogger("test_label_free_env.missing")

    message = log_label_free_env(test_logger)

    assert "NOT IMPORTABLE" in message
    assert "No module named 'omegaconf'" in message


@pytest.mark.unit
def test_log_label_free_env_returns_logged_message():
    """The helper returns the same string it logs — useful for tests and for
    callers that want to surface the diagnostic in their own UI."""
    test_logger = logging.getLogger("test_label_free_env.return")
    message = log_label_free_env(test_logger)
    assert isinstance(message, str)
    assert message.startswith("Label-free env: ")
