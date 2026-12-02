"""Guards for the cp314t wheel builds in install/wheel_builds/ and their workflows.

The builds themselves take hours and need NVIDIA downloads, so CI never runs them;
these tests pin the parts that silently break: versions drifting from the
installer pins, Actions expressions leaking into scripts, oversized run: blocks,
hosted-only steps running on a self-hosted machine, and the wheel assembly.
"""

from __future__ import annotations

import ast
import importlib.util
import os
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]
BUILDS = REPO / "install" / "wheel_builds"
WORKFLOWS = {
    name: REPO / ".github" / "workflows" / name
    for name in (
        "build-tensorrt-wheels.yml",
        "build-torch-tensorrt-wheels.yml",
        "build-freethreaded-wheels.yml",
    )
}
# Jobs this change owns. build-freethreaded-wheels.yml's other jobs are out of scope.
OWNED_JOBS = {
    "build-tensorrt-wheels.yml": ("linux", "windows"),
    "build-torch-tensorrt-wheels.yml": ("build-linux", "build-windows"),
    "build-freethreaded-wheels.yml": ("build-triton-windows",),
}
HOSTED_ONLY_MARKERS = ("Jimver/cuda-toolkit", "choco install", "sudo rm -rf")

pytestmark = pytest.mark.unit


def _workflow(name: str) -> dict:
    # yaml parses the `on:` key as the boolean True.
    return yaml.safe_load(WORKFLOWS[name].read_text(encoding="utf-8"))


def _installer_constants() -> dict[str, object]:
    tree = ast.parse((REPO / "install" / "bfs2_installer.py").read_text(encoding="utf-8"))
    out: dict[str, object] = {}
    for node in tree.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and isinstance(node.value, ast.Constant):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for t in targets:
                if isinstance(t, ast.Name):
                    out[t.id] = node.value.value
    return out


def _dispatch_defaults(name: str) -> dict[str, object]:
    inputs = _workflow(name)[True]["workflow_dispatch"]["inputs"]
    return {k: v.get("default") for k, v in inputs.items()}


def _script_default(script: str, pattern: str) -> str:
    match = re.search(pattern, (BUILDS / script).read_text(encoding="utf-8"))
    assert match, f"{script}: no default matching {pattern}"
    return match.group(1)


def test_workflow_run_blocks_stay_far_below_the_expression_limit():
    for name in WORKFLOWS:
        for job_name, job in _workflow(name)["jobs"].items():
            for step in job.get("steps", []):
                run = step.get("run", "")
                assert len(run) < 15000, f"{name}:{job_name}:{step.get('name')} run: is {len(run)} chars"


def test_scripts_contain_no_actions_expressions():
    """`${{ }}` is only expanded inside a workflow run: block, never in a script file."""
    for path in BUILDS.iterdir():
        if path.suffix in {".sh", ".ps1", ".py"}:
            assert "${{" not in path.read_text(encoding="utf-8"), path.name


def test_powershell_scripts_are_ascii():
    # Windows PowerShell reads a BOM-less script in the ANSI codepage.
    for path in BUILDS.glob("*.ps1"):
        path.read_bytes().decode("ascii")


def test_every_script_a_workflow_calls_exists():
    for path in WORKFLOWS.values():
        text = path.read_text(encoding="utf-8")
        called = set(re.findall(r"install/wheel_builds/([\w.-]+\.(?:sh|ps1))", text))
        called |= set(re.findall(r"run_in_cuda_container\.sh (\w+\.sh)", text))
        for script in called:
            assert (BUILDS / script).is_file(), f"{path.name} calls missing {script}"


def test_only_free_threaded_legs_remain():
    for name in ("build-tensorrt-wheels.yml", "build-torch-tensorrt-wheels.yml"):
        text = WORKFLOWS[name].read_text(encoding="utf-8")
        assert "NevermindNilas" not in text
        assert "continue-on-error" not in text, f"{name}: cp314t is the only leg and must gate publish"
        for job_name, job in _workflow(name)["jobs"].items():
            assert "strategy" not in job, f"{name}:{job_name}: a cp314 (GIL) leg came back"


def test_build_jobs_offer_self_hosted_and_gate_hosted_only_steps():
    for name, jobs in OWNED_JOBS.items():
        wf = _workflow(name)
        assert wf[True]["workflow_dispatch"]["inputs"]["self_hosted"]["default"] is False
        for job_name in jobs:
            job = wf["jobs"][job_name]
            var = "WINDOWS_RUNNER" if "windows" in job_name else "LINUX_RUNNER"
            assert job["runs-on"].startswith(f"${{{{ inputs.self_hosted && vars.{var} || '"), job_name
            for step in job["steps"]:
                body = f"{step.get('uses', '')} {step.get('run', '')}"
                if any(marker in body for marker in HOSTED_ONLY_MARKERS):
                    assert step.get("if") == "${{ !inputs.self_hosted }}", f"{job_name}: {step.get('name')}"


def test_versions_match_the_installer_pins():
    pins = _installer_constants()
    trt = _dispatch_defaults("build-tensorrt-wheels.yml")
    torchtrt = _dispatch_defaults("build-torch-tensorrt-wheels.yml")
    ft = _dispatch_defaults("build-freethreaded-wheels.yml")

    assert trt["trt_version"] == pins["TENSORRT_CP314_VERSION"]
    assert torchtrt["trt_version"] == pins["TENSORRT_CP314_VERSION"]
    assert torchtrt["version"] == pins["TORCH_TENSORRT_VERSION"]
    assert torchtrt["tag"] == f"v{pins['TORCH_TENSORRT_VERSION']}"
    assert ft["triton_version"] == pins["TRITON_WINDOWS_VERSION"]
    base, post = str(pins["TRITON_WINDOWS_VERSION"]).rsplit(".", 1)
    assert ft["triton_windows_ref"] == f"v{base}-windows.{post}"

    for script in ("tensorrt_linux.sh", "torch_tensorrt_linux.sh", "torch_tensorrt_windows.sh"):
        assert _script_default(script, r'TRT_VERSION="\$\{TRT_VERSION:-([^}]+)\}"') == pins["TENSORRT_CP314_VERSION"]
    assert _script_default("tensorrt_windows.ps1", r'\$TrtVersion = "([^"]+)"') == pins["TENSORRT_CP314_VERSION"]
    for script in ("torch_tensorrt_linux.sh", "torch_tensorrt_windows.sh"):
        assert (
            _script_default(script, r'TORCHTRT_VERSION="\$\{TORCHTRT_VERSION:-([^}]+)\}"')
            == pins["TORCH_TENSORRT_VERSION"]
        )
    assert (
        _script_default("torch_tensorrt_linux.sh", r'EXPECTED_LINUX_PLATFORM="\$\{EXPECTED_LINUX_PLATFORM:-([^}]+)\}"')
        == pins["TORCH_TENSORRT_LINUX_PLATFORM_TAG"]
    )
    assert _script_default("triton_windows.ps1", r'\$Version = "([^"]+)"') == pins["TRITON_WINDOWS_VERSION"]


def test_publish_steps_target_the_release_tags_the_installer_downloads():
    trt = WORKFLOWS["build-tensorrt-wheels.yml"].read_text(encoding="utf-8")
    torchtrt = WORKFLOWS["build-torch-tensorrt-wheels.yml"].read_text(encoding="utf-8")
    assert '"tensorrt-wheels-v${TRT_VERSION}"' in trt
    assert '"torch-tensorrt-wheels-v${VERSION}"' in torchtrt
    installer = (REPO / "install" / "bfs2_installer.py").read_text(encoding="utf-8")
    assert "releases/download/tensorrt-wheels-v{TENSORRT_CP314_VERSION}" in installer
    assert "releases/download/torch-tensorrt-wheels-v{TORCH_TENSORRT_VERSION}" in installer


def _load_renderer():
    spec = importlib.util.spec_from_file_location("render_module_bazel", BUILDS / "render_module_bazel.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_render_module_bazel_substitutes_every_placeholder():
    render = _load_renderer().render
    out = render(
        'path = "${CUDA_HOME}"\nurl = "cuda-${TENSORRT_CUDA_VERSION_UPPER_BOUND}"',
        {
            "CUDA_HOME": "C:/cuda",
            "TENSORRT_CUDA_VERSION_UPPER_BOUND": "13.3",
        },
    )
    assert out == 'path = "C:/cuda"\nurl = "cuda-13.3"'


def test_render_module_bazel_rejects_an_unset_or_empty_placeholder():
    render = _load_renderer().render
    with pytest.raises(ValueError, match="CU_UPPERBOUND, TORCH_INSTALL_PATH"):
        render("${TORCH_INSTALL_PATH} ${CU_UPPERBOUND}", {"TORCH_INSTALL_PATH": ""})


def test_render_module_bazel_main_writes_utf8(tmp_path, monkeypatch):
    tmpl = tmp_path / "MODULE.bazel.tmpl"
    tmpl.write_text("# \u2014 ${BUILD_VERSION}\n", encoding="utf-8")
    monkeypatch.setenv("BUILD_VERSION", "2.14.0")
    assert _load_renderer().main([str(tmpl), str(tmp_path / "MODULE.bazel")]) == 0
    assert (tmp_path / "MODULE.bazel").read_text(encoding="utf-8") == "# \u2014 2.14.0\n"


@pytest.mark.skipif(shutil.which("bash") is None or sys.platform == "win32", reason="needs a POSIX bash")
def test_shell_scripts_parse():
    for path in BUILDS.glob("*.sh"):
        result = subprocess.run(["bash", "-n", str(path)], capture_output=True, text=True)
        assert result.returncode == 0, f"{path.name}: {result.stderr}"


@pytest.mark.skipif(shutil.which("bash") is None or sys.platform == "win32", reason="needs a POSIX bash")
def test_make_wheel_sh_packages_every_template_with_bfs_metadata(tmp_path):
    pytest.importorskip("wheel")
    # A stand-in for NVIDIA/TensorRT python/: the real process_wheel_template.py
    # only substitutes ##TOKENS##, which this one mimics.
    trt_py = tmp_path / "python"
    pkg = trt_py / "packaging" / "bindings_wheel"
    (pkg / "tensorrt" / "plugin").mkdir(parents=True)
    (pkg / "tensorrt" / "__init__.py").write_text("MODULE = '##TENSORRT_MODULE##'\n", encoding="utf-8")
    (pkg / "tensorrt" / "plugin" / "__init__.py").write_text("MAJOR = '##TENSORRT_MAJOR##'\n", encoding="utf-8")
    (pkg / "LICENSE.txt").write_text("Apache-2.0\n", encoding="utf-8")
    (trt_py / "scripts").mkdir()
    (trt_py / "scripts" / "process_wheel_template.py").write_text(
        "import argparse, os\n"
        "p = argparse.ArgumentParser()\n"
        "for a in ('src-dir','dst-dir','filepath','trt-module','trt-py-version','cuda-version',\n"
        "          'trt-version','trt-nvinfer-name','trt-onnxparser-name','plugin-disabled'):\n"
        "    p.add_argument('--' + a)\n"
        "a = p.parse_args()\n"
        "s = open(os.path.join(a.src_dir, a.filepath)).read()\n"
        "s = s.replace('##TENSORRT_MODULE##', a.trt_module)"
        ".replace('##TENSORRT_MAJOR##', a.trt_version.split('.')[0])\n"
        "d = os.path.join(a.dst_dir, a.filepath)\n"
        "os.makedirs(os.path.dirname(d), exist_ok=True)\n"
        "open(d, 'w').write(s)\n",
        encoding="utf-8",
    )
    module = tmp_path / "tensorrt.so"
    module.write_bytes(b"\x7fELF")
    out = tmp_path / "dist"
    env = {**os.environ, "TRT_VERSION": "11.1.0.106", "TRT_CUDA": "13.3", "PY_MINOR": "14"}
    tag = "cp314-cp314t-linux_x86_64"
    result = subprocess.run(
        ["bash", str(BUILDS / "make_wheel.sh"), str(module), tag, sys.executable, str(trt_py), str(out)],
        capture_output=True,
        text=True,
        env=env,
    )
    assert result.returncode == 0, result.stderr

    with zipfile.ZipFile(out / f"tensorrt-11.1.0.106-{tag}.whl") as whl:
        names = set(whl.namelist())
        assert {"tensorrt/__init__.py", "tensorrt/plugin/__init__.py", "tensorrt/tensorrt.so"} <= names
        assert whl.read("tensorrt/plugin/__init__.py").decode() == "MAJOR = '11'\n"
        metadata = whl.read("tensorrt-11.1.0.106.dist-info/METADATA").decode()
        wheel_file = whl.read("tensorrt-11.1.0.106.dist-info/WHEEL").decode()
    assert "Requires-Dist: tensorrt-cu13-libs==11.1.0.106" in metadata
    assert "Home-page: https://github.com/AllenCell/biofile-segmentation" in metadata
    assert "Requires-Python: >=3.14,<3.15" in metadata
    assert f"Tag: {tag}" in wheel_file


@pytest.mark.skipif(shutil.which("bash") is None or sys.platform == "win32", reason="needs a POSIX bash")
def test_make_wheel_sh_refuses_an_unfilled_token(tmp_path):
    trt_py = tmp_path / "python"
    pkg = trt_py / "packaging" / "bindings_wheel"
    (pkg / "tensorrt").mkdir(parents=True)
    (pkg / "tensorrt" / "__init__.py").write_text("X = '##UNKNOWN_TOKEN##'\n", encoding="utf-8")
    (trt_py / "scripts").mkdir()
    (trt_py / "scripts" / "process_wheel_template.py").write_text(
        "import argparse, os, shutil\n"
        "p = argparse.ArgumentParser()\n"
        "[p.add_argument('--' + a) for a in ('src-dir','dst-dir','filepath','trt-module','trt-py-version',\n"
        "  'cuda-version','trt-version','trt-nvinfer-name','trt-onnxparser-name','plugin-disabled')]\n"
        "a = p.parse_args()\n"
        "d = os.path.join(a.dst_dir, a.filepath)\n"
        "os.makedirs(os.path.dirname(d), exist_ok=True)\n"
        "shutil.copy(os.path.join(a.src_dir, a.filepath), d)\n",
        encoding="utf-8",
    )
    env = {**os.environ, "TRT_VERSION": "11.1.0.106", "TRT_CUDA": "13.3"}
    result = subprocess.run(
        [
            "bash",
            str(BUILDS / "make_wheel.sh"),
            str(tmp_path / "m.so"),
            "t",
            sys.executable,
            str(trt_py),
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        env=env,
    )
    assert result.returncode != 0
    assert "unfilled ##TOKEN##" in result.stderr
