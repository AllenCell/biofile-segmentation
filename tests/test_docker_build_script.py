"""scripts/docker_build.sh and the Dockerfile must bake the models bundle into every image."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]

pytestmark = [
    pytest.mark.unit,
    pytest.mark.skipif(sys.platform == "win32" or shutil.which("bash") is None, reason="bash script"),
]


def _run_build(tmp_path: Path, *args: str, env_extra: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    """Run docker_build.sh in a scratch context with a stub `docker` that records its argv."""
    ctx = tmp_path / "ctx"
    ctx.mkdir(exist_ok=True)
    shutil.copy(REPO / "pyproject.toml", ctx / "pyproject.toml")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    stub = bin_dir / "docker"
    stub.write_text('#!/bin/sh\necho "$@" >> "$DOCKER_ARGS_LOG"\n', encoding="utf-8")
    stub.chmod(0o755)
    env = {
        **os.environ,
        "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        "DOCKER_ARGS_LOG": str(tmp_path / "argv"),
    }
    env.pop("BFS2_MODELS_BAKE_DIR", None)
    env.update(env_extra or {})
    return subprocess.run(
        ["bash", str(REPO / "scripts" / "docker_build.sh"), *args],
        cwd=ctx,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def _models_tree(root: Path) -> Path:
    for rel in ("segmentation_models/nuclei/cpsam_ft", "labelfree/ZSD_20x_air/nuclei/model.ckpt"):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(b"weights")
    return root


def test_build_without_a_models_dir_refuses_to_build(tmp_path):
    result = _run_build(tmp_path)

    assert result.returncode != 0
    assert "--models-dir" in result.stderr
    assert not (tmp_path / "argv").exists()


def test_models_dir_without_labelfree_refuses_to_build(tmp_path):
    models = tmp_path / "models"
    (models / "segmentation_models").mkdir(parents=True)
    (models / "segmentation_models" / "w").write_bytes(b"x")

    result = _run_build(tmp_path, "--models-dir", str(models))

    assert result.returncode != 0
    assert "labelfree" in result.stderr


def test_build_stages_the_bundle_and_passes_it_as_models_src(tmp_path):
    models = _models_tree(tmp_path / "models")

    result = _run_build(tmp_path, "--models-dir", str(models))

    assert result.returncode == 0, result.stderr
    staged = tmp_path / "ctx" / ".models-bake"
    assert (staged / "segmentation_models" / "nuclei" / "cpsam_ft").read_bytes() == b"weights"
    assert (staged / "labelfree" / "ZSD_20x_air" / "nuclei" / "model.ckpt").is_file()
    build_argv = (tmp_path / "argv").read_text(encoding="utf-8").splitlines()[0]
    assert build_argv.startswith("build ")
    assert "--build-arg MODELS_SRC=.models-bake" in build_argv


@pytest.mark.parametrize("models_dir", [".models-bake", "."], ids=["is-staging", "holds-staging"])
def test_models_dir_overlapping_the_staging_folder_is_refused_and_left_intact(tmp_path, models_dir):
    ctx = tmp_path / "ctx"
    staged = _models_tree(ctx / ".models-bake")
    _models_tree(ctx)

    result = _run_build(tmp_path, "--models-dir", models_dir)

    assert result.returncode != 0
    assert "overlaps the staging folder" in result.stderr
    assert (staged / "segmentation_models" / "nuclei" / "cpsam_ft").read_bytes() == b"weights"
    assert not (tmp_path / "argv").exists()


def test_models_dir_can_come_from_the_environment(tmp_path):
    models = _models_tree(tmp_path / "models")

    result = _run_build(tmp_path, env_extra={"BFS2_MODELS_BAKE_DIR": str(models)})

    assert result.returncode == 0, result.stderr
    assert (tmp_path / "ctx" / ".models-bake" / "labelfree" / "ZSD_20x_air" / "nuclei" / "model.ckpt").is_file()
    assert "--build-arg MODELS_SRC=.models-bake" in (tmp_path / "argv").read_text(encoding="utf-8")


@pytest.mark.unit
def test_dockerfile_fails_a_build_whose_bundle_lacks_the_finetuned_or_labelfree_models():
    text = (REPO / "Dockerfile").read_text(encoding="utf-8")

    assert "ARG ALLOW_EMPTY_MODELS=0" in text
    guard = text[text.index("COPY ${MODELS_SRC} /app/models/") :][:900]
    assert "for d in segmentation_models labelfree" in guard
    assert 'if [ -n "$missing" ] && [ "$ALLOW_EMPTY_MODELS" != "1" ]' in guard
    assert "exit 1" in guard


def _dockerfile_test_dir_cleanup() -> str:
    """The ``find ... -name "tests" ... -exec rm -rf {} +`` command from the Dockerfile's venv cleanup."""
    import re

    text = (REPO / "Dockerfile").read_text(encoding="utf-8")
    match = re.search(r'find "\$VENV/lib" -type d \\\( -name "tests".*?-exec rm -rf \{\} \+', text, re.DOTALL)
    assert match, "venv test-dir cleanup not found in Dockerfile"
    return match.group(0).replace("\\\n", " ")


def test_dockerfile_cleanup_keeps_mahotas_tests_but_strips_other_test_dirs(tmp_path: Path) -> None:
    """mahotas imports ``.tests`` at import time, so stripping it disables cp_measure (and CellProfiler features)."""
    lib = tmp_path / "lib" / "python3.13" / "site-packages"
    for keep in ("mahotas/tests", "xarray/testing"):
        (lib / keep).mkdir(parents=True)
        (lib / keep / "__init__.py").write_text("")
    for strip in ("numpy/tests", "scipy/test"):
        (lib / strip).mkdir(parents=True)
        (lib / strip / "__init__.py").write_text("")

    subprocess.run(
        ["bash", "-c", _dockerfile_test_dir_cleanup()],
        env={**os.environ, "VENV": str(tmp_path)},
        check=True,
    )

    assert (lib / "mahotas" / "tests" / "__init__.py").exists()
    assert (lib / "xarray" / "testing" / "__init__.py").exists()
    assert not (lib / "numpy" / "tests").exists()
    assert not (lib / "scipy" / "test").exists()
