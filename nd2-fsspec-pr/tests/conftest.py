"""Pytest configuration and shared fixtures for nd2 fsspec tests."""

from __future__ import annotations

import os
from pathlib import Path

import pytest


def pytest_configure(config: pytest.Config) -> None:
    """Configure custom pytest markers."""
    config.addinivalue_line(
        "markers", "integration: marks tests requiring real ND2 files"
    )
    config.addinivalue_line(
        "markers", "slow: marks tests as slow (> 5 seconds)"
    )


@pytest.fixture(scope="session")
def test_data_dir() -> Path:
    """Return the test data directory."""
    data_dir = Path(__file__).parent / "data"
    data_dir.mkdir(exist_ok=True)
    return data_dir


@pytest.fixture(scope="session")
def sample_nd2_url() -> str:
    """Return URL to a sample ND2 file for remote testing.

    Set ND2_TEST_URL environment variable to use a custom URL.
    """
    url = os.environ.get("ND2_TEST_URL")
    if url:
        return url
    pytest.skip("Set ND2_TEST_URL environment variable for remote tests")
    return ""  # Never reached


@pytest.fixture(scope="session")
def sample_s3_path() -> str:
    """Return S3 path to a sample ND2 file.

    Set ND2_TEST_S3 environment variable to use.
    Requires s3fs to be installed and AWS credentials configured.
    """
    s3_path = os.environ.get("ND2_TEST_S3")
    if s3_path:
        return s3_path
    pytest.skip("Set ND2_TEST_S3 environment variable for S3 tests")
    return ""  # Never reached
