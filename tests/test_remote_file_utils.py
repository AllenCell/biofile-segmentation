"""Tests for bfs2.io.remote_file_utils S3 credential handling."""

from __future__ import annotations

import pytest

from bfs2.io.remote_file_utils import _s3_storage_options

_AWS_ENV_VARS = (
    "AWS_ACCESS_KEY_ID",
    "AWS_PROFILE",
    "AWS_ROLE_ARN",
    "AWS_WEB_IDENTITY_TOKEN_FILE",
)


@pytest.fixture
def _no_aws_creds(monkeypatch, tmp_path):
    """Remove every AWS credential signal so the chain looks empty."""
    for var in _AWS_ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    # Point HOME at an empty dir so ~/.aws/credentials does not exist.
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr("os.path.expanduser", lambda p: p.replace("~", str(tmp_path)))


@pytest.mark.unit
def test_s3_storage_options_anonymous_when_no_credentials(_no_aws_creds):
    """With no creds anywhere, fall back to anonymous for public buckets."""
    assert _s3_storage_options() == {"anon": True}


@pytest.mark.unit
def test_s3_storage_options_uses_chain_when_access_key_set(_no_aws_creds, monkeypatch):
    """An access key in the env disables anon so botocore can sign."""
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIAEXAMPLE")
    assert _s3_storage_options() == {}


@pytest.mark.unit
def test_s3_storage_options_uses_chain_when_profile_set(_no_aws_creds, monkeypatch):
    """A named profile also counts as credentials present."""
    monkeypatch.setenv("AWS_PROFILE", "handoff")
    assert _s3_storage_options() == {}


@pytest.mark.unit
def test_s3_storage_options_uses_chain_when_credentials_file_exists(_no_aws_creds, tmp_path):
    """A populated ~/.aws/credentials counts as credentials present."""
    aws_dir = tmp_path / ".aws"
    aws_dir.mkdir()
    (aws_dir / "credentials").write_text("[default]\naws_access_key_id = x\n")
    assert _s3_storage_options() == {}
