"""Tests for scripts/sync_deps.py — dependency synchronization script."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

# Add scripts/ to path so we can import sync_deps
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import sync_deps

# ---------------------------------------------------------------------------
# parse_dep
# ---------------------------------------------------------------------------


class TestParseDep:
    @pytest.mark.unit
    def test_simple_package(self):
        assert sync_deps.parse_dep("numpy") == ("numpy", "")

    @pytest.mark.unit
    def test_package_with_version(self):
        assert sync_deps.parse_dep("numpy>=2.4") == ("numpy", ">=2.4")

    @pytest.mark.unit
    def test_package_with_extras(self):
        assert sync_deps.parse_dep("bfs2[gpu,dev]>=1.0") == ("bfs2[gpu,dev]", ">=1.0")

    @pytest.mark.unit
    def test_package_with_env_marker(self):
        pkg, ver = sync_deps.parse_dep('cupy-cuda13x>=14.0 ; python_version >= "3.9"')
        assert pkg == "cupy-cuda13x"
        assert ">=" in ver

    @pytest.mark.unit
    def test_complex_version_spec(self):
        assert sync_deps.parse_dep("cellpose>=3.1,<4.0") == ("cellpose", ">=3.1,<4.0")


# ---------------------------------------------------------------------------
# deps_dict
# ---------------------------------------------------------------------------


class TestDepsDict:
    @pytest.mark.unit
    def test_basic_list(self):
        deps = ["numpy>=2.4", "pandas>=2.2", "scipy>=1.17"]
        result = sync_deps.deps_dict(deps)
        assert result == {"numpy": ">=2.4", "pandas": ">=2.2", "scipy": ">=1.17"}

    @pytest.mark.unit
    def test_strips_env_markers(self):
        deps = ['cupy-cuda13x>=14.0 ; python_version >= "3.9"']
        result = sync_deps.deps_dict(deps)
        assert result["cupy-cuda13x"] == ">=14.0"

    @pytest.mark.unit
    def test_empty_list(self):
        assert sync_deps.deps_dict([]) == {}


# ---------------------------------------------------------------------------
# would_change / write_if_changed
# ---------------------------------------------------------------------------


class TestFileOps:
    @pytest.mark.unit
    def test_would_change_new_file(self, tmp_path):
        path = tmp_path / "new.txt"
        assert sync_deps.would_change(path, "content") is True

    @pytest.mark.unit
    def test_would_change_same_content(self, tmp_path):
        path = tmp_path / "existing.txt"
        path.write_text("content")
        assert sync_deps.would_change(path, "content") is False

    @pytest.mark.unit
    def test_would_change_different_content(self, tmp_path):
        path = tmp_path / "existing.txt"
        path.write_text("old content")
        assert sync_deps.would_change(path, "new content") is True

    @pytest.mark.unit
    def test_write_if_changed_creates_file(self, tmp_path):
        path = tmp_path / "sub" / "new.txt"
        result = sync_deps.write_if_changed(path, "hello")
        assert result is True
        assert path.read_text() == "hello"

    @pytest.mark.unit
    def test_write_if_changed_no_change(self, tmp_path):
        path = tmp_path / "existing.txt"
        path.write_text("content")
        result = sync_deps.write_if_changed(path, "content")
        assert result is False

    @pytest.mark.unit
    def test_write_if_changed_updates(self, tmp_path):
        path = tmp_path / "existing.txt"
        path.write_text("old")
        result = sync_deps.write_if_changed(path, "new")
        assert result is True
        assert path.read_text() == "new"

    @pytest.mark.unit
    def test_would_change_detects_crlf_drift(self, tmp_path):
        # A file written with CRLF must be reported as changed against LF content
        # (read_text would normalize newlines and hide the drift).
        path = tmp_path / "crlf.txt"
        path.write_bytes(b"a\r\nb\r\n")
        assert sync_deps.would_change(path, "a\nb\n") is True

    @pytest.mark.unit
    def test_write_if_changed_writes_lf_bytes(self, tmp_path):
        # Generated files must keep LF endings even when content carries CRLF.
        path = tmp_path / "out.txt"
        sync_deps.write_if_changed(path, "x\r\ny\r\n")
        assert path.read_bytes() == b"x\ny\n"
        # Re-writing the LF-equivalent content is a no-op.
        assert sync_deps.write_if_changed(path, "x\ny\n") is False


# ---------------------------------------------------------------------------
# Generator output validation
# ---------------------------------------------------------------------------

SAMPLE_CORE = {
    "numpy": ">=2.4",
    "pandas": ">=2.2",
    "scipy": ">=1.17",
    "scikit-image": ">=0.26",
    "scikit-learn": ">=1.8",
    "cellpose": ">=4.1.0",
    "nellie": ">=1.0.3",
    "bioio": ">=3.2",
    "bioio-nd2": ">=1.6",
    "pylibczirw": ">=6.1",
    "bioio-ome-zarr": ">=3.2",
    "bioio-ome-tiff": ">=1.4",
    "bioio-tifffile": ">=1.3",
    "bioio-dv": ">=1.2",
    "tifffile": ">=2026.2",
    "ome-zarr": ">=0.13",
    "ome-types": ">=0.6",
    "zarr": ">=3.1",
    "opencv-python-headless": ">=5",
    "imagecodecs": ">=2026.1",
    "napari[pyside6]": ">=0.7.0",
    "pyside6": ">=6.10,!=6.11.0,!=6.11.1",
    "dask": ">=2026.1",
    "xarray": ">=2026.2",
    "streamlit": ">=1.62",
    "magicgui": ">=0.10",
    "vispy": ">=0.16",
    "napari-ome-zarr": ">=0.6",
    "zstandard": ">=0.23",
    "tqdm": ">=4.67",
    "psutil": ">=7.2",
    "fire": ">=0.7",
    "pyyaml": ">=6.0",
    "joblib": ">=1.5",
    "networkx": ">=3.6",
    "natsort": ">=8.4",
    "cp_measure": ">=0.1.13",
}

SAMPLE_OPT = {
    "gpu": [
        "cupy-cuda13x>=14.0",
        "torch==2.12.0",
        "torchvision==0.27.0",
        "nvidia-nvcomp-cu13>=5.1",
    ],
    "gpu-cu130": [
        "cupy-cuda13x>=14.0",
        "torch==2.11.0",
        "torchvision==0.26.0",
        "nvidia-nvcomp-cu13>=5.1",
    ],
    "features": ["centrosome>=1.3", "mahotas>=1.4"],
    "dev": [
        "pytest>=9.0",
        "pytest-cov>=7.0",
        "pytest-xdist>=3.8",
        "pytest-timeout>=2.4",
        "pytest-benchmark>=5.2",
        "pytest-asyncio>=1.3",
        "httpx>=0.28",
        "ruff>=0.15",
        "mypy>=1.19",
        "pre-commit>=4.5",
    ],
    "docs": [
        "mkdocs>=1.6",
        "mkdocs-material>=9.7",
        "pymdown-extensions>=10.21",
        "mkdocs-with-pdf>=0.9",
    ],
    "analytics": [
        "duckdb>=1.4",
        "pyarrow>=23.0",
        "plotly>=5.0",
        "dash>=2.18",
        "pywebview>=5.3",
        "dash-mantine-components>=1.1",
        "dash-iconify>=0.1.2",
        "dash-ag-grid>=31",
    ],
}


class TestAnalyticsPipLines:
    @pytest.mark.unit
    def test_renders_all_analytics_deps_as_pip_lines(self):
        # The Data Viewer deps must be derived from the [analytics] extra, not
        # hardcoded, so installing via the conda YAML matches the locked reqs.
        out = sync_deps._analytics_pip_lines(SAMPLE_OPT)
        for pkg in (
            "duckdb>=1.4",
            "pyarrow>=23.0",
            "plotly>=5.0",
            "dash>=2.18",
            "pywebview>=5.3",
            "dash-mantine-components>=1.1",
            "dash-iconify>=0.1.2",
            "dash-ag-grid>=31",
        ):
            assert f"          - {pkg}" in out

    @pytest.mark.unit
    def test_empty_when_no_analytics_extra(self):
        assert sync_deps._analytics_pip_lines({}) == ""


class TestCondaCentrosomeWithoutPillowCap:
    """#659: conda's pip section must install centrosome from the uncapped release.

    pip has no override mechanism, so PyPI centrosome's ``pillow<12`` pins a conda
    env to Pillow 11.x. The envs point at the same -pillow12 wheels the installers
    pin; these tests evaluate the generated requirements the way pip would.
    """

    # Real CPython on x86-64 Windows reports AMD64; uv's windows target reports x86_64.
    PINNED = {
        "win_amd64": (
            {"sys_platform": "win32", "platform_machine": "AMD64"},
            {"sys_platform": "win32", "platform_machine": "x86_64"},
        ),
        "linux": ({"sys_platform": "linux", "platform_machine": "x86_64"},),
    }
    UNPINNED = (
        {"sys_platform": "darwin", "platform_machine": "arm64"},
        {"sys_platform": "linux", "platform_machine": "aarch64"},
        {"sys_platform": "win32", "platform_machine": "ARM64"},
    )

    @staticmethod
    def _pip_requirements(output: str):
        import yaml
        from packaging.requirements import Requirement

        env = yaml.safe_load(output)
        pip = next(d["pip"] for d in env["dependencies"] if isinstance(d, dict) and "pip" in d)
        return env, [Requirement(line) for line in pip if not line.startswith("-")]

    @staticmethod
    def _applicable(reqs, name: str, marker_env: dict):
        return [r for r in reqs if r.name == name and (r.marker is None or r.marker.evaluate(marker_env))]

    @pytest.fixture(params=["cpu", "cu132", "cu130"])
    def env_output(self, request):
        if request.param == "cpu":
            return sync_deps.generate_env_bfs2_cpu(SAMPLE_CORE, SAMPLE_OPT)
        return sync_deps.generate_env_bfs2_gpu(SAMPLE_CORE, SAMPLE_OPT, request.param)

    @pytest.mark.unit
    def test_main_envs_pin_centrosome_to_the_uncapped_installer_wheel(self, env_output):
        constants = sync_deps.parse_installer_constants()
        env, reqs = self._pip_requirements(env_output)
        assert f"python={sync_deps.CONDA_MAIN_PYTHON}" in env["dependencies"]
        abi = "cp" + sync_deps.CONDA_MAIN_PYTHON.replace(".", "")
        pins = constants["CENTROSOME_SHA256"][abi]
        linux_tag = next(tag for tag in pins if tag.startswith("manylinux"))
        for key, marker_envs in self.PINNED.items():
            tag = "win_amd64" if key == "win_amd64" else linux_tag
            for marker_env in marker_envs:
                (centrosome,) = self._applicable(reqs, "centrosome", marker_env)
                assert centrosome.url == (
                    f"{constants['CENTROSOME_WHEEL_RELEASE']}/"
                    f"centrosome-{constants['CENTROSOME_VERSION']}-{abi}-{abi}-{tag}.whl#sha256={pins[tag]}"
                )
                assert "-pillow12/" in centrosome.url
                (pillow,) = self._applicable(reqs, "pillow", marker_env)
                assert not pillow.specifier.contains("11.3.0")
                assert pillow.specifier.contains("12.3.0")

    @pytest.mark.unit
    def test_unpinned_platforms_fall_back_to_pypi_centrosome_without_a_pillow_floor(self, env_output):
        # A pillow>=12 floor there would be unsatisfiable against PyPI centrosome's cap.
        _, reqs = self._pip_requirements(env_output)
        for marker_env in self.UNPINNED:
            (centrosome,) = self._applicable(reqs, "centrosome", marker_env)
            assert centrosome.url is None
            assert self._applicable(reqs, "pillow", marker_env) == []

    @pytest.mark.unit
    def test_committed_env_files_carry_the_uncapped_centrosome(self):
        for name in ("environment-bfs2.yml", "environment-bfs2-gpu.yml", "environment-bfs2-gpu-cu130.yml"):
            text = (sync_deps.ENV_DIR / name).read_text(encoding="utf-8")
            _, reqs = self._pip_requirements(text)
            for marker_env in (self.PINNED["win_amd64"][0], self.PINNED["linux"][0]):
                (centrosome,) = self._applicable(reqs, "centrosome", marker_env)
                assert centrosome.url and "-pillow12/" in centrosome.url, name

    @pytest.mark.unit
    def test_refuses_a_python_with_no_pinned_wheel(self):
        with pytest.raises(SystemExit, match="cp312"):
            sync_deps._centrosome_pip_lines({}, python_minor="3.12")

    @pytest.mark.unit
    def test_refuses_a_platform_tag_it_has_no_marker_for(self, monkeypatch):
        constants = sync_deps.parse_installer_constants()
        constants["CENTROSOME_SHA256"] = {"cp313": {"macosx_11_0_arm64": "0" * 64}}
        monkeypatch.setattr(sync_deps, "parse_installer_constants", lambda: constants)
        with pytest.raises(SystemExit, match="macosx_11_0_arm64"):
            sync_deps._centrosome_pip_lines({})

    @pytest.mark.unit
    def test_refuses_a_pyproject_without_a_pillow_floor(self, monkeypatch):
        monkeypatch.setattr(
            sync_deps, "parse_pyproject", lambda: {"tool": {"uv": {"override-dependencies": ["numcodecs>=0.16.4"]}}}
        )
        with pytest.raises(SystemExit, match="pillow floor"):
            sync_deps._centrosome_pip_lines({})


class TestGenerators:
    @pytest.mark.unit
    def test_cpu_env_is_valid_yaml(self):
        import yaml

        output = sync_deps.generate_env_bfs2_cpu(SAMPLE_CORE, SAMPLE_OPT)
        data = yaml.safe_load(output)
        assert data["name"] == "bfs2"
        assert "conda-forge" in data["channels"]
        # Torch is installed via pip from the CPU wheel index, not via the
        # conda `cpuonly` metapackage — see scripts/sync_deps.py for why.
        assert "https://download.pytorch.org/whl/cpu" in output
        assert "torch>=2.11" in output or "torch==" in output
        # The LGPL Qt binding must carry its full constraint, and the napari
        # requirement must keep the pyside6 extra + version (GPL PyQt6 stays out).
        assert "PySide6>=6.10,!=6.11.0,!=6.11.1" in output
        assert "napari[pyside6]>=0.7.0" in output
        assert not re.search(r"^\s*-\s*PyQt6", output, re.M | re.I)
        # CZI must come from LGPL pylibczirw; the GPL-3.0 bioio-czi plugin and
        # the PyQt6-pulling napari extra must never appear in a generated env.
        assert "pylibczirw>=6.1" in output
        assert not re.search(r"^\s*-\s*bioio-czi", output, re.M)
        assert not re.search(r"^\s*-\s*napari\[pyqt", output, re.M | re.I)
        # bioio-bioformats is GPL (bffile + the Bio-Formats jars) and must stay
        # an opt-in extra, never a generated-env dependency. bioio-lif is MIT
        # but pulls GPLv3 readlif, so it is opt-in for the same reason.
        assert not re.search(r"^\s*-\s*bioio-bioformats", output, re.M)
        assert not re.search(r"^\s*-\s*bioio-lif", output, re.M)
        assert not re.search(r"^\s*-\s*readlif", output, re.M)
        # DeltaVision is permissive all the way down (mrc, resource-backed-dask-array
        # are BSD-3), so it ships by default — with its version constraint.
        assert "bioio-dv>=1.2" in output
        # nellie must not be a pip requirement here: it declares napari[all],
        # which pulls GPL-3.0 PyQt6. It is documented as a --no-deps follow-up.
        assert not re.search(r"^\s*-\s*nellie", output, re.M)
        assert "pip install --no-deps" in output

    @pytest.mark.unit
    def test_cpu_env_has_cellpose_version(self):
        output = sync_deps.generate_env_bfs2_cpu(SAMPLE_CORE, SAMPLE_OPT)
        assert "cellpose>=4.1.0" in output

    @pytest.mark.unit
    def test_cpu_env_has_data_viewer_analytics_deps(self):
        # conda-env installs must include the Data Viewer deps from [analytics],
        # not just duckdb/pyarrow (regression: they were previously hardcoded).
        import yaml

        output = sync_deps.generate_env_bfs2_cpu(SAMPLE_CORE, SAMPLE_OPT)
        yaml.safe_load(output)  # still valid YAML after the templated block
        for pkg in ("plotly>=5.0", "dash>=2.18", "pywebview>=5.3", "dash-ag-grid>=31"):
            assert pkg in output

    @pytest.mark.unit
    def test_gpu_env_is_valid_yaml(self):
        import yaml

        output = sync_deps.generate_env_bfs2_gpu(SAMPLE_CORE, SAMPLE_OPT)
        data = yaml.safe_load(output)
        assert data["name"] == "bfs2-gpu"
        # Torch is installed via pip from the cu132 wheel index; the conda
        # channel list no longer needs `nvidia` or `pytorch`.
        assert "https://download.pytorch.org/whl/cu132" in output
        # The LGPL Qt binding must carry its full constraint, and the napari
        # requirement must keep the pyside6 extra + version (GPL PyQt6 stays out).
        assert "PySide6>=6.10,!=6.11.0,!=6.11.1" in output
        assert "napari[pyside6]>=0.7.0" in output
        assert not re.search(r"^\s*-\s*PyQt6", output, re.M | re.I)
        # CZI must come from LGPL pylibczirw; the GPL-3.0 bioio-czi plugin and
        # the PyQt6-pulling napari extra must never appear in a generated env.
        assert "pylibczirw>=6.1" in output
        assert not re.search(r"^\s*-\s*bioio-czi", output, re.M)
        assert not re.search(r"^\s*-\s*napari\[pyqt", output, re.M | re.I)
        # bioio-bioformats is GPL (bffile + the Bio-Formats jars) and must stay
        # an opt-in extra, never a generated-env dependency. bioio-lif is MIT
        # but pulls GPLv3 readlif, so it is opt-in for the same reason.
        assert not re.search(r"^\s*-\s*bioio-bioformats", output, re.M)
        assert not re.search(r"^\s*-\s*bioio-lif", output, re.M)
        assert not re.search(r"^\s*-\s*readlif", output, re.M)
        # DeltaVision is permissive all the way down (mrc, resource-backed-dask-array
        # are BSD-3), so it ships by default — with its version constraint.
        assert "bioio-dv>=1.2" in output
        # nellie must not be a pip requirement here: it declares napari[all],
        # which pulls GPL-3.0 PyQt6. It is documented as a --no-deps follow-up.
        assert not re.search(r"^\s*-\s*nellie", output, re.M)
        assert "pip install --no-deps" in output

    @pytest.mark.unit
    def test_gpu_cu130_env_uses_cu130_index_and_pinned_torch(self):
        import yaml

        output = sync_deps.generate_env_bfs2_gpu(SAMPLE_CORE, SAMPLE_OPT, variant="cu130")
        data = yaml.safe_load(output)
        assert data["name"] == "bfs2-gpu-cu130"
        # Upstream cp313 wheels for torch 2.12+cu130 do not exist; the fallback
        # YAML must use the cu130 wheel index and pin the exact torch / vision
        # versions from SAMPLE_OPT's gpu-cu130 group. A loose >= match would
        # silently re-accept an unsupported torch 2.12+cu130 combination.
        assert "https://download.pytorch.org/whl/cu130" in output
        assert "torch==2.11.0" in output
        assert "torchvision==0.26.0" in output

    @pytest.mark.unit
    def test_gpu_env_has_nvcomp(self):
        output = sync_deps.generate_env_bfs2_gpu(SAMPLE_CORE, SAMPLE_OPT)
        assert "nvidia-nvcomp-cu13>=5.1" in output

    @pytest.mark.unit
    def test_gpu_env_has_cupy(self):
        output = sync_deps.generate_env_bfs2_gpu(SAMPLE_CORE, SAMPLE_OPT)
        assert "cupy-cuda13x>=14.0" in output

    @pytest.mark.unit
    def test_gpu_env_has_feature_deps(self):
        output = sync_deps.generate_env_bfs2_gpu(SAMPLE_CORE, SAMPLE_OPT)
        assert "centrosome>=1.3" in output
        assert "mahotas>=1.4" in output

    @pytest.mark.unit
    def test_gpu_env_has_data_viewer_analytics_deps(self):
        import yaml

        output = sync_deps.generate_env_bfs2_gpu(SAMPLE_CORE, SAMPLE_OPT)
        yaml.safe_load(output)  # still valid YAML after the templated block
        for pkg in ("plotly>=5.0", "dash>=2.18", "pywebview>=5.3", "dash-ag-grid>=31"):
            assert pkg in output

    @pytest.mark.unit
    def test_cp3_env_is_valid_yaml(self):
        import yaml

        output = sync_deps.generate_env_cp3(SAMPLE_CORE, SAMPLE_OPT)
        data = yaml.safe_load(output)
        assert data["name"] == "bfs2-cp3"

    @pytest.mark.unit
    def test_cp3_env_pins_cellpose3(self):
        output = sync_deps.generate_env_cp3(SAMPLE_CORE, SAMPLE_OPT)
        assert "cellpose>=3.1,<4.0" in output

    @pytest.mark.unit
    def test_cp3_env_pins_python312_and_caps_numpy(self):
        # Cellpose 3 caps numpy<2.1, which has no cp313 wheel, so the CP3 env
        # must stay on Python 3.12 with a numpy<2.1 floor to avoid a from-source
        # numpy build on Windows.
        output = sync_deps.generate_env_cp3(SAMPLE_CORE, SAMPLE_OPT)
        assert "- python=3.12" in output
        assert "python=3.13" not in output
        assert "numpy>=2.0,<2.1" in output

    @pytest.mark.unit
    def test_requirements_dev_has_pytest(self):
        output = sync_deps.generate_requirements_dev(SAMPLE_OPT)
        assert "pytest>=9.0" in output
        assert "ruff>=0.15" in output
        assert "mypy>=1.19" in output

    @pytest.mark.unit
    def test_requirements_docs_has_mkdocs(self):
        output = sync_deps.generate_requirements_docs(SAMPLE_OPT)
        assert "mkdocs>=1.6" in output
        assert "mkdocs-material>=9.7" in output

    @pytest.mark.unit
    def test_requirements_gpu_has_nvcomp(self):
        output = sync_deps.generate_requirements_gpu(SAMPLE_OPT)
        assert "nvidia-nvcomp-cu13>=5.1" in output
        assert "cupy-cuda13x>=14.0" in output

    @pytest.mark.unit
    def test_all_generators_produce_auto_generated_header(self):
        for fn in [
            lambda: sync_deps.generate_env_bfs2_cpu(SAMPLE_CORE, SAMPLE_OPT),
            lambda: sync_deps.generate_env_bfs2_gpu(SAMPLE_CORE, SAMPLE_OPT),
            lambda: sync_deps.generate_env_cp3(SAMPLE_CORE, SAMPLE_OPT),
            lambda: sync_deps.generate_requirements_dev(SAMPLE_OPT),
            lambda: sync_deps.generate_requirements_docs(SAMPLE_OPT),
            lambda: sync_deps.generate_requirements_gpu(SAMPLE_OPT),
        ]:
            output = fn()
            assert "AUTO-GENERATED" in output


# ---------------------------------------------------------------------------
# main() integration test
# ---------------------------------------------------------------------------


class TestMainCheckMode:
    @pytest.mark.unit
    def test_check_mode_does_not_write(self, tmp_path, monkeypatch):
        """--check mode should detect drift but not write files."""
        # Create a minimal pyproject.toml
        pyproject = tmp_path / "pyproject.toml"
        pyproject.write_text(
            """
[project]
name = "test"
version = "0.1.0"
dependencies = ["numpy>=2.4"]

[project.optional-dependencies]
gpu = ["torch>=2.11"]
dev = ["pytest>=9.0"]
docs = ["mkdocs>=1.6"]

[tool.uv]
override-dependencies = ["pillow>=12.3.0"]
"""
        )

        env_dir = tmp_path / "install" / "environments"
        req_dir = tmp_path / "install" / "requirements"
        env_dir.mkdir(parents=True)
        req_dir.mkdir(parents=True)

        # Patch module-level constants
        monkeypatch.setattr(sync_deps, "REPO", tmp_path)
        monkeypatch.setattr(sync_deps, "PYPROJECT", pyproject)
        monkeypatch.setattr(sync_deps, "ENV_DIR", env_dir)
        monkeypatch.setattr(sync_deps, "REQ_DIR", req_dir)
        # Redirect the generated fork-pin fragment under tmp_path too; main()
        # reports paths relative to REPO. INSTALLER_PY stays real — it is only
        # read, and it is the source of truth the fragment is rendered from.
        monkeypatch.setattr(sync_deps, "FORK_PINS_SH", tmp_path / "install" / "fork_wheel_pins.sh")
        # requirements-ci.txt is an INPUT as well as an output: the generator
        # preserves its curated package list and rewrites only the versions from
        # the lockfile, so the fake repo has to contain both. Seeded out of date
        # on purpose, so this run has drift to report.
        ci = req_dir / "requirements-ci.txt"
        ci.write_text("# curated\nnumpy==1.0.0\n", encoding="utf-8")
        ci_before = ci.read_text(encoding="utf-8")
        locked_dir = req_dir / "locked"
        locked_dir.mkdir()
        (locked_dir / sync_deps.DEFAULT_LOCK_FILENAME).write_text("numpy==2.5.2\n", encoding="utf-8")
        monkeypatch.setattr(sync_deps, "LOCKED_DIR", locked_dir)
        # --skip-locks avoids spinning up uv pip compile in the unit test;
        # see TestLockfileGeneration below for direct coverage of that path.
        monkeypatch.setattr(sys, "argv", ["sync_deps.py", "--check", "--skip-locks"])

        with pytest.raises(SystemExit) as exc_info:
            sync_deps.main()
        assert exc_info.value.code == 1

        # Verify no files were written — including the redirected fork-pin
        # fragment, which is the whole point of the FORK_PINS_SH monkeypatch.
        assert not list(env_dir.glob("*.yml"))
        # Only the seeded input survives, and --check must not have rewritten it
        # even though its numpy pin is out of sync with the lockfile.
        assert [f.name for f in req_dir.glob("*.txt")] == ["requirements-ci.txt"]
        assert ci.read_text(encoding="utf-8") == ci_before
        assert not sync_deps.FORK_PINS_SH.exists()


# ---------------------------------------------------------------------------
# Lockfile generation (uv pip compile)
# ---------------------------------------------------------------------------


class TestLockfileGeneration:
    @pytest.mark.unit
    def test_compile_lock_invokes_uv_with_expected_flags(self):
        """compile_lock must pass python-version, python-platform, all extras,
        the cu132 PyTorch index, and run with cwd=REPO so the auto-generated
        header in the lockfile uses a repo-relative pyproject path instead of
        a developer-specific absolute one."""
        mock_result = MagicMock(returncode=0, stdout="# locked\nfoo==1.0\n", stderr="")
        with patch.object(subprocess, "run", return_value=mock_result) as mock_run:
            out = sync_deps.compile_lock("3.13", "x86_64-manylinux_2_34")
        assert out == "# locked\nfoo==1.0\n"
        cmd = mock_run.call_args.args[0]
        assert cmd[:4] == ["uv", "pip", "compile", "pyproject.toml"]
        assert "--python-version" in cmd and cmd[cmd.index("--python-version") + 1] == "3.13"
        assert "--python-platform" in cmd
        assert cmd[cmd.index("--python-platform") + 1] == "x86_64-manylinux_2_34"
        assert sync_deps.PYTORCH_CU132_INDEX in cmd
        assert "--emit-index-url" in cmd
        # Every default LOCK_EXTRAS entry must be on the command line.
        for extra in sync_deps.LOCK_EXTRAS:
            assert extra in cmd
        assert mock_run.call_args.kwargs["cwd"] == sync_deps.REPO
        # Timeout caps a stalled uv resolve so CI doesn't hang for 6h on
        # a network glitch — see scripts/sync_deps.py for rationale.
        assert mock_run.call_args.kwargs["timeout"] == 300

    @pytest.mark.unit
    def test_compile_lock_targets_the_gil_build_and_never_writes_color(self):
        """A free-threaded 3.14 on the machine made uv resolve the py314 locks for cp314t, which
        pyside6 does not publish, so the whole sync failed; FORCE_COLOR wrote ANSI codes into the
        lockfile. Both are pinned on the command line, not left to the environment."""
        mock_result = MagicMock(returncode=0, stdout="foo==1.0\n", stderr="")
        with patch.object(subprocess, "run", return_value=mock_result) as mock_run:
            sync_deps.compile_lock("3.14", "x86_64-manylinux_2_34")
        cmd = mock_run.call_args.args[0]
        assert cmd[cmd.index("--python") + 1] == "3.14+gil"
        assert cmd[cmd.index("--color") + 1] == "never"

    @pytest.mark.unit
    def test_compile_lock_raises_on_nonzero_exit(self):
        """A non-zero uv exit should raise with stderr so CI logs are actionable
        (the script blocks the whole sync, so we can't swallow this silently)."""
        mock_result = MagicMock(returncode=1, stdout="", stderr="resolution conflict")
        with patch.object(subprocess, "run", return_value=mock_result):
            with pytest.raises(RuntimeError, match="resolution conflict"):
                sync_deps.compile_lock("3.13", "x86_64-manylinux_2_34")

    @pytest.mark.unit
    def test_compile_lock_accepts_custom_extras(self):
        """Passing extras=[...] must override LOCK_EXTRAS — needed to keep
        tests fast (full LOCK_EXTRAS resolves are slow) and to leave room for
        callers that want a different lockfile flavor later."""
        mock_result = MagicMock(returncode=0, stdout="", stderr="")
        with patch.object(subprocess, "run", return_value=mock_result) as mock_run:
            sync_deps.compile_lock("3.13", "x86_64-manylinux_2_34", extras=["gpu"])
        cmd = mock_run.call_args.args[0]
        # Only "gpu" should be in the extras flags; verify no other LOCK_EXTRAS leaked.
        extras_passed = [cmd[i + 1] for i, v in enumerate(cmd) if v == "--extra"]
        assert extras_passed == ["gpu"]

    @pytest.mark.unit
    def test_generate_locked_files_returns_all_four_targets(self):
        """All four (python_version, platform) combos must be present in the
        output map — missing one would silently let a stale lockfile linger
        without --check ever flagging it."""
        with patch.object(sync_deps, "compile_lock", return_value="# stub\n"):
            result = sync_deps.generate_locked_files()
        expected_paths = {sync_deps.LOCKED_DIR / fn for fn, _, _ in sync_deps.LOCK_TARGETS}
        assert set(result.keys()) == expected_paths
        assert all(content == "# stub\n" for content in result.values())

    @pytest.mark.unit
    def test_generate_requirements_txt_prepends_backcompat_preamble(self):
        """The auto-aliased requirements.txt must announce itself as a copy of
        the default lock — otherwise a contributor will hand-edit it expecting
        the edits to stick across the next sync."""
        lock_body = "# uv compile body\nfoo==1.0\n"
        out = sync_deps.generate_requirements_txt(lock_body)
        assert "AUTO-GENERATED" in out
        assert sync_deps.DEFAULT_LOCK_FILENAME in out
        assert out.endswith(lock_body)

    @pytest.mark.unit
    def test_lock_targets_filenames_match_python_version(self):
        """Filename must match pyXX form for the python version it was
        compiled against — otherwise the auto-alias copy would put e.g. a
        3.14 lock into requirements.txt while everything is labeled 3.13."""
        for filename, py_version, _platform_tag in sync_deps.LOCK_TARGETS:
            expected = "py" + py_version.replace(".", "")
            assert filename.startswith(expected + "-"), (
                f"Lock filename {filename!r} does not match python version {py_version!r}"
            )


# ---------------------------------------------------------------------------
# Fork-wheel pins shared with install.sh
#
# install/bfs2_installer.py is the source of truth for fork/prebuilt wheel
# versions + SHA256s; install.sh used to hand-copy them with nothing enforcing
# agreement, so a rebuilt wheel updated in one file and missed in the other only
# surfaced as a hash-mismatch abort on a user's machine.
# ---------------------------------------------------------------------------


class TestForkWheelPins:
    @pytest.mark.unit
    def test_reads_pins_without_importing(self):
        """bfs2_installer imports tkinter at module scope, so ast is the only option."""
        constants = sync_deps.parse_installer_constants()

        assert constants["PYLIBCZIRW_CP314_VERSION"].endswith("+py314.fork")
        assert set(constants["PYLIBCZIRW_CP314_SHA256"]) >= {"win_amd64", "manylinux_2_39_x86_64"}

    @pytest.mark.unit
    def test_resolves_fstring_and_concatenation(self):
        """The evaluator must handle f-strings and `a + b` concatenation.

        Concatenation is exercised directly rather than through a production
        constant: the only one that used it (WHEEL_RELEASE_REPO, spelled
        "AllenCell" + repo to hide it from the sync's URL rewriters) went away
        when every wheel host moved to the public repo, and a test pinned to a
        constant that can disappear stops testing the evaluator.
        """
        import ast

        node = ast.parse('"AllenCell" + "/biofile-segmentation"', mode="eval").body
        assert sync_deps._eval_installer_node(node, {}) == "AllenCell/biofile-segmentation"

        node = ast.parse('PREFIX + "/suffix"', mode="eval").body
        assert sync_deps._eval_installer_node(node, {"PREFIX": "a/b"}) == "a/b/suffix"

        # JoinedStr/FormattedValue: the branch every *_RELEASE constant goes
        # through. BinOp cases alone leave it uncovered.
        node = ast.parse('f"{PREFIX}/suffix"', mode="eval").body
        assert sync_deps._eval_installer_node(node, {"PREFIX": "a/b"}) == "a/b/suffix"

        constants = sync_deps.parse_installer_constants()
        assert constants["TORCH_TENSORRT_WHEEL_RELEASE"].endswith(
            f"torch-tensorrt-wheels-v{constants['TORCH_TENSORRT_VERSION']}"
        )

    @pytest.mark.unit
    def test_fork_wheel_pins_file_is_in_sync_with_installer_constants(self):
        """The committed fragment must match what the generator produces now.

        Compared as bytes: read_text normalizes newlines, so a CRLF-committed
        fragment would pass while `would_change` (raw bytes vs LF-normalized
        content) reports it out of sync. Generated files must stay LF.
        """
        assert sync_deps.FORK_PINS_SH.read_bytes() == sync_deps.generate_fork_wheel_pins().encode("utf-8")

    @pytest.mark.unit
    def test_emits_every_installer_sha(self):
        """Every pinned hash reaches the shell installer — none silently dropped.

        FORK_SHA_CONSTANTS covers only the flat maps. TORCH_TENSORRT_SHA256 and
        FREETHREADED_WHEELS[*]['sha256'] are nested and are emitted by separate loops, so
        without walking them here a broken loop would leave both this test and the
        byte-for-byte sync test green while the installer lost the hashes.
        """
        constants = sync_deps.parse_installer_constants()
        rendered = sync_deps.generate_fork_wheel_pins()

        for name in sync_deps.FORK_SHA_CONSTANTS:
            for sha in constants[name].values():
                if sha:
                    assert sha in rendered, f"{name} hash missing from generated pins"

        for abi_tag, platform_hashes in constants["TORCH_TENSORRT_SHA256"].items():
            for platform_tag, sha in platform_hashes.items():
                if sha:
                    assert sha in rendered, f"TORCH_TENSORRT_SHA256[{abi_tag}][{platform_tag}] missing"

        for pkg, spec in constants["FREETHREADED_WHEELS"].items():
            for platform_tag, sha in spec["sha256"].items():
                if sha:
                    assert sha in rendered, f"FREETHREADED_WHEELS['{pkg}']['sha256'][{platform_tag}] missing"

    @pytest.mark.unit
    def test_omits_rewritten_bfs_repo_host(self):
        """BFS-repo release URLs must NOT be generated.

        .github/scripts/rewrite_urls_for_*.py rewrite the `github.com/`-prefixed
        forms on every mirror sync; a generated copy would be rewritten back and
        permanently fail `sync_deps.py --check`. Those exact prefixed forms are
        the rewriter's triggers, so they are what must be absent.
        """
        rendered = sync_deps.generate_fork_wheel_pins()

        # Both literals are split so the sync rewriters do not edit this file and
        # turn one assertion into a duplicate of the other on the mirror.
        assert "github.com/" + "AllenCell/biofile-segmentation" not in rendered
        assert "github.com/" + "derekthirstrup/BFS/" not in rendered

    @pytest.mark.unit
    def test_detects_drift_in_a_pin(self, tmp_path, monkeypatch):
        """Changing a hash in the installer changes the generated fragment."""
        original = sync_deps.INSTALLER_PY.read_text(encoding="utf-8")
        real_sha = sync_deps.parse_installer_constants()["PYLIBCZIRW_CP314_SHA256"]["win_amd64"]
        drifted_sha = "0" * 64

        patched = tmp_path / "bfs2_installer.py"
        patched.write_text(original.replace(real_sha, drifted_sha), encoding="utf-8")
        monkeypatch.setattr(sync_deps, "INSTALLER_PY", patched)

        rendered = sync_deps.generate_fork_wheel_pins()
        assert drifted_sha in rendered
        assert real_sha not in rendered

    @pytest.mark.unit
    def test_fails_loudly_when_a_constant_disappears(self, tmp_path, monkeypatch):
        """A renamed/removed pin constant must not silently drop from the fragment."""
        original = sync_deps.INSTALLER_PY.read_text(encoding="utf-8")
        patched = tmp_path / "bfs2_installer.py"
        patched.write_text(
            original.replace("PYLIBCZIRW_CP314_VERSION =", "PYLIBCZIRW_RENAMED_VERSION ="),
            encoding="utf-8",
        )
        monkeypatch.setattr(sync_deps, "INSTALLER_PY", patched)

        with pytest.raises(SystemExit, match="PYLIBCZIRW_CP314_VERSION"):
            sync_deps.generate_fork_wheel_pins()

    @pytest.mark.unit
    def test_fails_loudly_when_a_nested_table_disappears(self, tmp_path, monkeypatch):
        """The nested tables are indexed directly, so they need the same guard."""
        original = sync_deps.INSTALLER_PY.read_text(encoding="utf-8")
        patched = tmp_path / "bfs2_installer.py"
        patched.write_text(
            original.replace("FREETHREADED_WHEELS:", "FREETHREADED_RENAMED:"),
            encoding="utf-8",
        )
        monkeypatch.setattr(sync_deps, "INSTALLER_PY", patched)

        with pytest.raises(SystemExit, match="FREETHREADED_WHEELS"):
            sync_deps.generate_fork_wheel_pins()

    @pytest.mark.unit
    def test_rejects_empty_linux_tag(self, tmp_path, monkeypatch):
        """version/linux_tag are emitted into a "|"-separated record install.sh splits.

        An empty value would yield an empty shell field (wrong wheel URL, no
        error), so presence of the key is not enough — the value must be checked.
        """
        original = sync_deps.INSTALLER_PY.read_text(encoding="utf-8")
        patched = tmp_path / "bfs2_installer.py"
        patched.write_text(
            original.replace(
                '"linux_tag": "manylinux_2_39_x86_64",',
                '"linux_tag": "",',
                1,
            ),
            encoding="utf-8",
        )
        monkeypatch.setattr(sync_deps, "INSTALLER_PY", patched)

        with pytest.raises(SystemExit, match="linux_tag"):
            sync_deps.generate_fork_wheel_pins()

    @pytest.mark.unit
    def test_rejects_version_containing_the_field_separator(self, tmp_path, monkeypatch):
        """An embedded "|" would shift every field in the generated record."""
        original = sync_deps.INSTALLER_PY.read_text(encoding="utf-8")
        patched = tmp_path / "bfs2_installer.py"
        patched.write_text(
            original.replace('"version": "0.25.0",', '"version": "0.25|0",', 1),
            encoding="utf-8",
        )
        monkeypatch.setattr(sync_deps, "INSTALLER_PY", patched)

        with pytest.raises(SystemExit, match="version"):
            sync_deps.generate_fork_wheel_pins()


# ---------------------------------------------------------------------------
# _eval_installer_node — fail-loud contract
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_eval_installer_node_rejects_a_dict_star_star_merge():
    """ast.Dict stores key=None for `**other`. Skipping it silently would render an
    incomplete bfs_fork_sha table that still passes --check, so the missing pin would only
    surface as a hash mismatch on a user's machine."""
    import ast

    node = ast.parse("{'a': '1', **OTHER}", mode="eval").body

    with pytest.raises(ValueError, match="merge in installer constant dict"):
        sync_deps._eval_installer_node(node, {"OTHER": {"b": "2"}})


@pytest.mark.unit
def test_eval_installer_node_still_evaluates_a_plain_dict():
    """The guard must not reject ordinary pin tables."""
    import ast

    node = ast.parse("{'a': '1', 'b': VER}", mode="eval").body

    assert sync_deps._eval_installer_node(node, {"VER": "2"}) == {"a": "1", "b": "2"}


# ---------------------------------------------------------------------------
# CP3 pin drift — the installer's list is verified, not generated
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_eval_installer_node_evaluates_a_list_literal():
    """CP3_PACKAGES is a list, so the evaluator must read one.

    Without list support parse_installer_constants silently skipped the constant and
    check_cp3_packages could not see it — a drift check that never fires.
    """
    import ast

    node = ast.parse("['a>=1', PKG]", mode="eval").body

    assert sync_deps._eval_installer_node(node, {"PKG": "b>=2"}) == ["a>=1", "b>=2"]


@pytest.mark.unit
def test_cp3_packages_match_pyproject_on_the_current_tree():
    """The shipped installer must already agree with pyproject.toml."""
    data = sync_deps.parse_pyproject()
    core = sync_deps.deps_dict(data["project"]["dependencies"])

    assert sync_deps.check_cp3_packages(core) == []


@pytest.mark.unit
def test_cp3_packages_reports_a_drifted_pin():
    """A pin that no longer matches pyproject.toml must be named, with both versions.

    This is the failure the GPL sweep hit: the CP3 dependency list exists in three
    places, only one of which is generated, and the two hand-maintained copies were
    edited separately — one of them wrongly.
    """
    core = sync_deps.deps_dict(sync_deps.parse_pyproject()["project"]["dependencies"])
    assert sync_deps.check_cp3_packages(core) == []  # clean before the change

    core["bioio"] = ">=9.9"  # pyproject moves, installer does not

    problems = sync_deps.check_cp3_packages(core)

    assert len(problems) == 1
    assert "bioio" in problems[0]
    assert ">=9.9" in problems[0] and ">=3.2" in problems[0]  # names both sides


@pytest.mark.unit
def test_cp3_exemptions_cover_the_deliberately_different_pins():
    """cellpose and numpy differ from pyproject ON PURPOSE — this env runs Cellpose 3,
    which caps numpy<2.1. They must be exempt by name so the check stays actionable
    rather than permanently red."""
    assert set(sync_deps.CP3_PIN_EXEMPTIONS) == {"cellpose", "numpy"}
    for reason in sync_deps.CP3_PIN_EXEMPTIONS.values():
        assert reason.strip(), "each exemption needs a documented reason"


@pytest.mark.unit
def test_cp3_packages_still_routes_czi_through_pylibczirw():
    """The CP3 env must not reacquire the GPL-3.0 bioio-czi plugin.

    Removing it from the generated conda env left the installer's own list as the
    other place it could come back.
    """
    packages = sync_deps.parse_installer_constants()["CP3_PACKAGES"]

    assert any(p.startswith("pylibczirw") for p in packages)
    assert not any(p.startswith(("bioio-czi", "aicspylibczi")) for p in packages)


# ---------------------------------------------------------------------------
# generate_requirements_ci
# ---------------------------------------------------------------------------


class TestGenerateRequirementsCI:
    """requirements-ci.txt is what the test jobs install, so its pins are a
    claim about what CI exercises. Forty of sixty-four had drifted from the
    resolved lockfile before this generator existed."""

    @pytest.mark.unit
    def test_rewrites_pins_from_the_lockfile(self, tmp_path, monkeypatch):
        lock = tmp_path / "locked" / sync_deps.DEFAULT_LOCK_FILENAME
        lock.parent.mkdir(parents=True)
        lock.write_text("numpy==2.5.2\n    # via foo\nstreamlit==1.62.0\n", encoding="utf-8")
        ci = tmp_path / "requirements-ci.txt"
        ci.write_text("# Core\nnumpy==2.4.3\nstreamlit==1.55.0\n", encoding="utf-8")
        monkeypatch.setattr(sync_deps, "LOCKED_DIR", lock.parent)
        monkeypatch.setattr(sync_deps, "REQ_DIR", tmp_path)

        out = sync_deps.generate_requirements_ci()

        assert "numpy==2.5.2" in out
        assert "streamlit==1.62.0" in out
        assert "1.55.0" not in out

    @pytest.mark.unit
    def test_preserves_comments_blank_lines_and_order(self, tmp_path, monkeypatch):
        """The curation is the point of the file — only versions are derived."""
        lock = tmp_path / "locked" / sync_deps.DEFAULT_LOCK_FILENAME
        lock.parent.mkdir(parents=True)
        lock.write_text("numpy==2.5.2\n", encoding="utf-8")
        ci = tmp_path / "requirements-ci.txt"
        ci.write_text("# why torch is excluded\n\nnumpy==2.4.3\n\n# trailing note\n", encoding="utf-8")
        monkeypatch.setattr(sync_deps, "LOCKED_DIR", lock.parent)
        monkeypatch.setattr(sync_deps, "REQ_DIR", tmp_path)

        assert sync_deps.generate_requirements_ci() == ("# why torch is excluded\n\nnumpy==2.5.2\n\n# trailing note\n")

    @pytest.mark.unit
    def test_keeps_pins_absent_from_the_lockfile(self, tmp_path, monkeypatch):
        """h5py/numba/llvmlite have no LOCK_EXTRAS path, so there is
        nothing authoritative to copy and their hand-written pin must survive."""
        lock = tmp_path / "locked" / sync_deps.DEFAULT_LOCK_FILENAME
        lock.parent.mkdir(parents=True)
        lock.write_text("numpy==2.5.2\n", encoding="utf-8")
        ci = tmp_path / "requirements-ci.txt"
        ci.write_text("numpy==2.4.3\nnumba==0.67.0\n", encoding="utf-8")
        monkeypatch.setattr(sync_deps, "LOCKED_DIR", lock.parent)
        monkeypatch.setattr(sync_deps, "REQ_DIR", tmp_path)

        assert "numba==0.67.0" in sync_deps.generate_requirements_ci()

    @pytest.mark.unit
    def test_normalizes_names_across_the_two_files(self, tmp_path, monkeypatch):
        """uv writes `cp-measure`; requirements-ci.txt writes `cp_measure`."""
        lock = tmp_path / "locked" / sync_deps.DEFAULT_LOCK_FILENAME
        lock.parent.mkdir(parents=True)
        lock.write_text("cp-measure==0.2.0\n", encoding="utf-8")
        ci = tmp_path / "requirements-ci.txt"
        ci.write_text("cp_measure==0.1.19\n", encoding="utf-8")
        monkeypatch.setattr(sync_deps, "LOCKED_DIR", lock.parent)
        monkeypatch.setattr(sync_deps, "REQ_DIR", tmp_path)

        assert sync_deps.generate_requirements_ci().strip() == "cp_measure==0.2.0"

    @pytest.mark.unit
    def test_refuses_to_rewrite_from_an_empty_lockfile(self, tmp_path, monkeypatch):
        """Silently emitting an unpinned file would be far worse than failing:
        CI would install whatever resolved that day and still report green."""
        lock = tmp_path / "locked" / sync_deps.DEFAULT_LOCK_FILENAME
        lock.parent.mkdir(parents=True)
        lock.write_text("# no pins here\n", encoding="utf-8")
        ci = tmp_path / "requirements-ci.txt"
        ci.write_text("numpy==2.4.3\n", encoding="utf-8")
        monkeypatch.setattr(sync_deps, "LOCKED_DIR", lock.parent)
        monkeypatch.setattr(sync_deps, "REQ_DIR", tmp_path)

        with pytest.raises(SystemExit, match="empty lockfile"):
            sync_deps.generate_requirements_ci()

    @pytest.mark.unit
    def test_uses_the_freshly_generated_lock_not_the_committed_one(self, tmp_path, monkeypatch):
        """A full sync writes new lockfiles in the same pass.

        Reading the committed lock here would emit CI pins one generation behind
        the lockfiles the same run is about to write, and the next
        `--check --skip-locks` would fail on drift the script itself created.
        Every other test in this class runs the --skip-locks path, which cannot
        observe the ordering.
        """
        lock = tmp_path / "locked" / sync_deps.DEFAULT_LOCK_FILENAME
        lock.parent.mkdir(parents=True)
        lock.write_text("numpy==2.4.3\n", encoding="utf-8")  # the OLD committed lock
        ci = tmp_path / "requirements-ci.txt"
        ci.write_text("numpy==2.4.3\n", encoding="utf-8")
        monkeypatch.setattr(sync_deps, "LOCKED_DIR", lock.parent)
        monkeypatch.setattr(sync_deps, "REQ_DIR", tmp_path)

        out = sync_deps.generate_requirements_ci("numpy==2.5.2\n")  # this run's lock

        assert "numpy==2.5.2" in out, "must follow the in-memory lock, not the committed one"
        assert "2.4.3" not in out

    @pytest.mark.unit
    def test_full_sync_leaves_lock_and_ci_pins_matching(self, tmp_path, monkeypatch):
        """End-to-end guard on the same ordering, through main().

        Simulates one `python scripts/sync_deps.py` (no --skip-locks) against a
        lock resolve that returns a bumped numpy, and asserts the two files it
        writes agree. This is the exact scenario sync-deps.yml runs post-merge.
        """
        pyproject = tmp_path / "pyproject.toml"
        pyproject.write_text(
            '[project]\nname = "t"\nversion = "0.1.0"\ndependencies = ["numpy>=2.4"]\n\n'
            '[project.optional-dependencies]\ngpu = ["torch>=2.11"]\n'
            'dev = ["pytest>=9.0"]\ndocs = ["mkdocs>=1.6"]\n'
            '\n[tool.uv]\noverride-dependencies = ["pillow>=12.3.0"]\n',
            encoding="utf-8",
        )
        env_dir = tmp_path / "install" / "environments"
        req_dir = tmp_path / "install" / "requirements"
        locked_dir = req_dir / "locked"
        env_dir.mkdir(parents=True)
        locked_dir.mkdir(parents=True)
        (req_dir / "requirements-ci.txt").write_text("# curated\nnumpy==2.4.3\n", encoding="utf-8")
        (locked_dir / sync_deps.DEFAULT_LOCK_FILENAME).write_text("numpy==2.4.3\n", encoding="utf-8")

        monkeypatch.setattr(sync_deps, "REPO", tmp_path)
        monkeypatch.setattr(sync_deps, "PYPROJECT", pyproject)
        monkeypatch.setattr(sync_deps, "ENV_DIR", env_dir)
        monkeypatch.setattr(sync_deps, "REQ_DIR", req_dir)
        monkeypatch.setattr(sync_deps, "LOCKED_DIR", locked_dir)
        monkeypatch.setattr(sync_deps, "FORK_PINS_SH", tmp_path / "install" / "fork_wheel_pins.sh")
        # The resolve returns a BUMPED numpy, which is what makes the ordering
        # observable: the committed lock still says 2.4.3.
        monkeypatch.setattr(
            sync_deps,
            "generate_locked_files",
            lambda: {locked_dir / sync_deps.DEFAULT_LOCK_FILENAME: "numpy==2.5.2\n"},
        )
        monkeypatch.setattr(sync_deps, "check_cp3_packages", lambda _core: [])
        monkeypatch.setattr(sys, "argv", ["sync_deps.py"])

        sync_deps.main()

        lock_after = (locked_dir / sync_deps.DEFAULT_LOCK_FILENAME).read_text(encoding="utf-8")
        ci_after = (req_dir / "requirements-ci.txt").read_text(encoding="utf-8")
        assert "numpy==2.5.2" in lock_after
        assert "numpy==2.5.2" in ci_after, (
            f"one full sync left requirements-ci.txt behind the lockfile it wrote: {ci_after!r}"
        )

    @pytest.mark.unit
    def test_committed_file_is_in_sync_with_the_committed_lockfile(self):
        """The invariant itself, on the real tree — this is what CI Lint's
        `--check --skip-locks` enforces on every PR."""
        actual = (sync_deps.REQ_DIR / "requirements-ci.txt").read_text(encoding="utf-8")
        assert sync_deps.generate_requirements_ci() == actual


@pytest.mark.unit
def test_lock_pythons_lists_each_lock_target_version_once_in_numeric_order():
    expected = {py for _name, py, _plat in sync_deps.LOCK_TARGETS}

    versions = sync_deps.lock_pythons()

    assert set(versions) == expected
    assert len(versions) == len(expected)
    assert versions == sorted(versions, key=lambda v: tuple(int(x) for x in v.split(".")))


@pytest.mark.unit
def test_print_lock_pythons_prints_one_version_per_line(capsys, monkeypatch):
    """One per line so bash word-splits it and PowerShell passes an argument array."""
    monkeypatch.setattr(sys, "argv", ["sync_deps.py", "--print-lock-pythons"])

    sync_deps.main()

    assert capsys.readouterr().out.split() == sync_deps.lock_pythons()
