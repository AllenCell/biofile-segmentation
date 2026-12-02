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
import tomllib
import types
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
    "build-freethreaded-wheels.yml": ("build-triton-windows", "build-pyside6-windows", "build-pyside6-linux"),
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


def test_powershell_scripts_delimit_a_variable_followed_by_a_colon():
    """`"$Name: text"` is parsed as a drive-qualified variable and fails the whole script.

    No CI job parses these scripts, so the error would surface only on a Windows run.
    """
    scopes = ("env", "script", "global", "local", "using", "private", "variable", "function")
    for path in BUILDS.glob("*.ps1"):
        bad = [
            m.group(0)
            for m in re.finditer(r"\$([A-Za-z_]\w*):(?!:)", path.read_text(encoding="utf-8"))
            if m.group(1).lower() not in scopes
        ]
        assert not bad, f"{path.name}: write ${{Name}}: instead of {bad}"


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


def _pyproject_tensorrt_spec() -> str:
    extras = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))["project"]["optional-dependencies"]
    (spec,) = [r for r in extras["tensorrt"] if re.split(r"[<>=!~;\[ ]", r, maxsplit=1)[0].lower() == "tensorrt"]
    return spec


def test_versions_match_the_installer_pins():
    pins = _installer_constants()
    trt = _dispatch_defaults("build-tensorrt-wheels.yml")
    ft = _dispatch_defaults("build-freethreaded-wheels.yml")
    trt_version = str(pins["TENSORRT_CP314_VERSION"])

    # build-torch-tensorrt-wheels.yml is not checked: the installer pins no
    # torch-tensorrt until a release supports torch 2.15 + TensorRT 11.4.
    assert "TORCH_TENSORRT_VERSION" not in pins
    # 3.13/3.14 resolve pyproject's extra; 3.14t gets the BFS wheel, which requires
    # tensorrt-cu13-libs==<its version>. Only an exact pin keeps both on one libnvinfer.
    assert _pyproject_tensorrt_spec() == f"tensorrt=={trt_version}"
    assert trt["trt_version"] == trt_version
    # The binding sources must be the tag of the libs they are compiled against.
    assert trt["trt_src_ref"] == "v" + ".".join(trt_version.split(".")[:2])
    assert ft["triton_version"] == pins["TRITON_WINDOWS_VERSION"]
    base, post = str(pins["TRITON_WINDOWS_VERSION"]).rsplit(".", 1)
    assert ft["triton_windows_ref"] == f"v{base}-windows.{post}"

    for name, linux_var, windows_param in (
        ("trt_version", "TRT_VERSION", "TrtVersion"),
        ("trt_cuda", "TRT_CUDA", "TrtCuda"),
        ("trt_src_ref", "TRT_SRC_REF", "TrtSrcRef"),
        ("pybind11_ref", "PYBIND11_REF", "Pybind11Ref"),
    ):
        assert _script_default("tensorrt_linux.sh", rf'{linux_var}="\$\{{{linux_var}:-([^}}]+)\}}"') == trt[name]
        assert _script_default("tensorrt_windows.ps1", rf'\${windows_param} = "([^"]+)"') == trt[name]
    assert _script_default("triton_windows.ps1", r'\$Version = "([^"]+)"') == pins["TRITON_WINDOWS_VERSION"]


# Install paths that pin the TensorRT stack themselves instead of reading pyproject's
# extra: the installer's fallbacks, the script installers, the Docker image, and the
# generated CP3 environment (scripts/sync_deps.py writes it from the extra).
HARD_CODED_TENSORRT_SPECS = (
    "install/bfs2_installer.py",
    "install/install.sh",
    "install/install.ps1",
    "Dockerfile",
    "install/environments/environment-cp3.yml",
)


@pytest.mark.parametrize("rel", HARD_CODED_TENSORRT_SPECS)
def test_every_hard_coded_tensorrt_spec_is_the_cp314t_wheel_version(rel):
    """A range here lets 3.13/3.14 drift to a later 11.x patch than the cp314t wheel's libs."""
    version = str(_installer_constants()["TENSORRT_CP314_VERSION"])
    text = (REPO / rel).read_text(encoding="utf-8-sig").replace("{TENSORRT_CP314_VERSION}", version)
    specs = re.findall(r"(?<![\w-])tensorrt(?![\w-])\s*([<>=!~][^\"'\s`]*)", text)
    assert specs, f"{rel}: no tensorrt requirement found; update HARD_CODED_TENSORRT_SPECS"
    assert set(specs) == {f"=={version}"}, f"{rel}: {specs}"


def test_publish_steps_target_the_release_tags_the_installer_downloads():
    trt = WORKFLOWS["build-tensorrt-wheels.yml"].read_text(encoding="utf-8")
    torchtrt = WORKFLOWS["build-torch-tensorrt-wheels.yml"].read_text(encoding="utf-8")
    assert '"tensorrt-wheels-v${TRT_VERSION}"' in trt
    assert '"torch-tensorrt-wheels-v${VERSION}"' in torchtrt
    installer = (REPO / "install" / "bfs2_installer.py").read_text(encoding="utf-8")
    assert "releases/download/tensorrt-wheels-v{TENSORRT_CP314_VERSION}" in installer


def _job_runs(job: dict, inputs: dict[str, object]) -> bool:
    """Evaluate a job's `if:` for dispatch inputs (only the `!`, `&&`, `||`, `==` forms used here)."""
    expr = job.get("if")
    if expr is None:
        return True
    expr = expr.strip().removeprefix("${{").removesuffix("}}")
    assert "always()" not in expr or expr.strip() == "always()", expr
    if expr.strip() == "always()":
        return True
    py = re.sub(r"!\s*(?=inputs\.)", "not ", expr).replace("&&", " and ").replace("||", " or ")
    return bool(eval(py, {}, {"inputs": type("Inputs", (), inputs)}))  # noqa: S307 - our own workflow file


@pytest.mark.parametrize(
    ("dispatch", "expected"),
    [
        (
            {},
            {
                "build-linux",
                "build-windows",
                "build-triton-windows",
                "build-pywin32",
                "build-pyside6-windows",
                "build-pyside6-linux",
                "build-google-crc32c",
            },
        ),
        ({"only": "pywin32"}, {"build-pywin32"}),
        ({"only": "google-crc32c"}, {"build-google-crc32c"}),
        ({"only": "duckdb"}, {"build-linux", "build-windows"}),
        ({"only": "duckdb", "platform": "windows"}, {"build-windows"}),
        ({"only": "centrosome", "platform": "linux"}, {"build-linux"}),
        ({"only": "google-crc32c-windows"}, {"build-google-crc32c"}),
        ({"only": "google-crc32c-linux"}, {"build-google-crc32c"}),
        ({"only": "pyside6"}, {"build-pyside6-windows", "build-pyside6-linux"}),
        # One platform at a time, so a rebuild never re-publishes the other's assets.
        ({"only": "pyside6-windows"}, {"build-pyside6-windows"}),
        ({"only": "pyside6-linux"}, {"build-pyside6-linux"}),
        ({"only": "triton-windows"}, {"build-triton-windows"}),
        # The pre-selector input keeps meaning "triton-windows only".
        ({"triton_only": True}, {"build-triton-windows"}),
    ],
)
def test_free_threaded_selector_builds_only_the_chosen_package(dispatch, expected):
    inputs = {**_dispatch_defaults("build-freethreaded-wheels.yml"), **dispatch}
    jobs = _workflow("build-freethreaded-wheels.yml")["jobs"]
    built = {name for name in jobs if name != "publish" and _job_runs(jobs[name], inputs)}
    assert built == expected
    assert set(jobs["publish"]["needs"]) == set(jobs) - {"publish"}


def test_free_threaded_publish_never_replaces_a_published_asset():
    """Released installers pin these SHA256s, so an existing asset must never be swapped."""
    steps = _workflow("build-freethreaded-wheels.yml")["jobs"]["publish"]["steps"]
    names = [step.get("name", "") for step in steps]
    publish = next(step for step in steps if "softprops/action-gh-release" in step.get("uses", ""))
    assert publish["with"]["overwrite_files"] is False
    guard = next(step for step in steps if "already published" in step.get("name", ""))
    assert names.index(guard["name"]) < names.index(publish["name"])
    tag = publish["with"]["tag_name"]
    assert f"releases/tags/{tag}" in guard["run"] and publish["with"]["repository"] in guard["run"]
    assert 'grep -qxF "$name"' in guard["run"] and '[ "$CLASH" = 0 ]' in guard["run"]


def test_google_crc32c_build_matches_the_installer_pin():
    """The script, the dispatch defaults and FREETHREADED_WHEELS name one build."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("bfs2_installer", REPO / "install" / "bfs2_installer.py")
    inst = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(inst)
    version = inst.FREETHREADED_WHEELS["google-crc32c"]["version"]
    ft = _dispatch_defaults("build-freethreaded-wheels.yml")
    assert ft["google_crc32c_version"] == version
    assert _script_default("google_crc32c.sh", r'CRC32C_PY_VERSION="\$\{CRC32C_PY_VERSION:-([^}]+)\}"') == version
    assert _script_default("google_crc32c.sh", r'CRC32C_REF="\$\{CRC32C_REF:-([^}]+)\}"') == ft["crc32c_ref"]
    commit = _script_default("google_crc32c.sh", r'CRC32C_COMMIT="\$\{CRC32C_COMMIT:-([^}]+)\}"')
    assert commit == ft["crc32c_commit"] and re.fullmatch(r"[0-9a-f]{40}", commit)


@pytest.mark.parametrize(
    ("only", "platforms"),
    [
        ("all", {"linux", "windows"}),
        ("google-crc32c", {"linux", "windows"}),
        ("google-crc32c-windows", {"windows"}),
        ("google-crc32c-linux", {"linux"}),
    ],
)
def test_google_crc32c_matrix_builds_only_the_selected_platform(only, platforms):
    """A one-platform rebuild must not re-publish the other platform's pinned wheel."""
    import json

    expr = _workflow("build-freethreaded-wheels.yml")["jobs"]["build-google-crc32c"]["strategy"]["matrix"]["include"]
    body = expr.strip().removeprefix("${{").removesuffix("}}").strip().removeprefix("fromJSON(").removesuffix(")")
    branches = re.findall(r"inputs\.only == '([^']+)' && '(\[[^']*\])'", body)
    default = json.loads(re.findall(r"'(\[[^']*\])'", body)[-1])
    chosen = next((json.loads(m) for key, m in branches if key == only), default)
    assert {entry["platform"] for entry in chosen} == platforms


def test_google_crc32c_build_refuses_the_pure_python_fallback():
    """A source build without the C library silently yields pure Python; the build must fail instead."""
    script = (BUILDS / "google_crc32c.sh").read_text(encoding="utf-8")
    assert script.startswith("#!/usr/bin/env bash") and "set -euxo pipefail" in script
    wheel_line = next(line for line in script.splitlines() if "-m pip wheel" in line)
    assert "|| true" not in wheel_line
    assert "CRC32C_PURE_PYTHON=0" in script and 'CRC32C_INSTALL_PREFIX="$PREFIX"' in script
    assert "g.implementation == 'c'" in script
    assert '"$ACTUAL" != "$CRC32C_COMMIT"' in script


def test_pywin32_build_matches_the_installer_pin():
    pins = _installer_constants()
    ft = _dispatch_defaults("build-freethreaded-wheels.yml")
    assert ft["pywin32_version"] == pins["PYWIN32_CP314T_VERSION"]
    assert ft["pywin32_ref"] == f"b{pins['PYWIN32_CP314T_VERSION']}"
    assert re.fullmatch(r"[0-9a-f]{40}", str(ft["pywin32_sha"]))
    # The installer's provenance comment names the commit the job verifies.
    assert str(ft["pywin32_sha"]) in (REPO / "install" / "bfs2_installer.py").read_text(encoding="utf-8")


def test_pywin32_job_builds_on_hosted_windows_2022_and_keeps_build_failures_fatal():
    """Only the hosted image has MSVC v143 with ATL/MFC; a skipped Pythonwin must fail the job."""
    job = _workflow("build-freethreaded-wheels.yml")["jobs"]["build-pywin32"]
    assert job["runs-on"] == "windows-2022"
    build = job["steps"][1]["run"]
    assert build.startswith("set -euxo pipefail")
    wheel_line = next(line for line in build.splitlines() if "-m pip wheel" in line)
    assert "|| true" not in wheel_line and "--no-build-isolation" in wheel_line
    assert 'ACTUAL" != "$PYWIN32_SHA"' in build


def _installer_text() -> str:
    return (REPO / "install" / "bfs2_installer.py").read_text(encoding="utf-8")


def test_pyside6_build_matches_the_installer_pin():
    pins = _installer_constants()
    ft = _dispatch_defaults("build-freethreaded-wheels.yml")
    version = pins["PYSIDE6_CP314T_VERSION"]
    assert ft["pyside6_version"] == version
    assert ft["pyside6_ref"] == f"v{version}"
    commit = str(ft["pyside6_commit"])
    assert re.fullmatch(r"[0-9a-f]{40}", commit)
    assert _script_default("pyside6_windows.ps1", r'\[string\]\$Version = "([^"]+)"') == version
    assert _script_default("pyside6_windows.ps1", r'\[string\]\$Ref = "([^"]+)"') == ft["pyside6_ref"]
    assert _script_default("pyside6_windows.ps1", r'\[string\]\$Commit = "([^"]+)"') == commit
    assert _script_default("pyside6_linux.sh", r'PYSIDE_VERSION="\$\{PYSIDE_VERSION:-([^}]+)\}"') == version
    assert _script_default("pyside6_linux.sh", r'PYSIDE_REF="\$\{PYSIDE_REF:-([^}]+)\}"') == ft["pyside6_ref"]
    assert _script_default("pyside6_linux.sh", r'PYSIDE_COMMIT="\$\{PYSIDE_COMMIT:-([^}]+)\}"') == commit
    # The Qt SDK the wheels bundle must be the pyside tag's own: the first 6.12.0 build
    # defaulted to Qt 6.11.2 and shipped "PySide6 6.12.0 Qt 6.11.2" through every gate.
    assert _script_default("pyside6_windows.ps1", r'\[string\]\$QtVersion = "([^"]+)"') == version
    assert _script_default("pyside6_linux.sh", r'QT_VERSION="\$\{QT_VERSION:-([^}]+)\}"') == version
    # The Windows smoke venv takes the pywin32 wheel the installer pins (napari needs it).
    pywin32 = _script_default("pyside6_windows.ps1", r'\$Pywin32Sha256 = "([0-9a-f]{64})"')
    assert f'"win_amd64": "{pywin32}"' in _installer_text()


def test_pyside6_jobs_gate_build_smoke_and_publish_only_the_essentials_pair():
    wf = _workflow("build-freethreaded-wheels.yml")
    for name, platform_tag in (
        ("build-pyside6-windows", "win_amd64"),
        ("build-pyside6-linux", "manylinux_2_34_x86_64"),
    ):
        job = wf["jobs"][name]
        upload = next(s for s in job["steps"] if "actions/upload-artifact" in s.get("uses", ""))
        assert upload["with"]["name"].startswith("freethreaded-")
        assert upload["with"]["path"].split() == ["dist/shiboken6-*.whl", "dist/pyside6_essentials-*.whl"]
        script = BUILDS / ("pyside6_windows.ps1" if "windows" in name else "pyside6_linux.sh")
        text = script.read_text(encoding="utf-8")
        assert "--limited-api=no" in text and "pyside6_cp314t.patch" in text
        assert "pyside6_wheel_gate.py" in text and platform_tag in text and "pyside6_smoke.py" in text
    assert wf["jobs"]["build-pyside6-linux"]["env"]["CUDA_IMAGE"] == "quay.io/pypa/manylinux_2_34_x86_64"
    # The release notes carry the LGPL source pointer the redistribution needs.
    body = next(s for s in wf["jobs"]["publish"]["steps"] if "softprops/action-gh-release" in s.get("uses", ""))
    notes = body["with"]["body"]
    assert "code.qt.io/cgit/pyside/pyside-setup.git" in notes and "${{ inputs.pyside6_commit }}" in notes
    assert "LGPL-3.0-only" in notes and "pyside6-${{ inputs.pyside6_version }}-cp314t-pyside-setup.patch" in notes


def test_pyside6_patch_targets_only_the_build_scripts_it_documents():
    patch = (BUILDS / "pyside6_cp314t.patch").read_text(encoding="utf-8")
    files = re.findall(r"^diff --git a/(\S+) b/", patch, re.MULTILINE)
    assert files == [
        "build_scripts/build_info_collector.py",
        "build_scripts/config.py",
        "wheel_artifacts/pyproject.toml.base",
        "wheel_artifacts/setup.py.base",
    ]
    assert '-py_limited_api = "cp310"' in patch and "py_limited_api=False" in patch
    assert "LGPL-3.0-only.txt" in patch and 'Py_GIL_DISABLED") else ""' in patch


def _load_module(name: str):
    spec = importlib.util.spec_from_file_location(name, BUILDS / f"{name}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _fake_pyside_wheel(dist_dir: Path, dist: str, platform_tag: str, *, tag=None, files=(), licence=True) -> Path:
    name = f"{dist}-6.11.2-cp314-cp314t-{platform_tag}.whl"
    info = f"{'PySide6_Essentials' if dist == 'pyside6_essentials' else dist}-6.11.2.dist-info"
    path = dist_dir / name
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr(f"{info}/WHEEL", f"Wheel-Version: 1.0\nTag: {tag or f'cp314-cp314t-{platform_tag}'}\n")
        if licence:
            zf.writestr(f"{info}/licenses/LGPL-3.0-only.txt", "LGPL")
        for member in files:
            zf.writestr(member, b"")
    return path


_WIN_GOOD = {
    "shiboken6": ("shiboken6/Shiboken.cp314t-win_amd64.pyd", "shiboken6/msvcp140.dll"),
    "pyside6_essentials": ("PySide6/QtCore.cp314t-win_amd64.pyd", "PySide6/Qt6Core.dll"),
}
_LINUX_GOOD = {
    "shiboken6": (
        "shiboken6/Shiboken.cpython-314t-x86_64-linux-gnu.so",
        "shiboken6/libshiboken6.cpython-314t-x86_64-linux-gnu.so.6.11",
    ),
    "pyside6_essentials": ("PySide6/QtCore.cpython-314t-x86_64-linux-gnu.so", "PySide6/Qt/lib/libQt6Core.so.6"),
}


@pytest.mark.parametrize(("platform_tag", "good"), [("win_amd64", _WIN_GOOD), ("manylinux_2_34_x86_64", _LINUX_GOOD)])
def test_pyside6_gate_accepts_a_genuine_cp314t_pair(tmp_path, platform_tag, good):
    gate = _load_module("pyside6_wheel_gate")
    for dist, files in good.items():
        _fake_pyside_wheel(tmp_path, dist, platform_tag, files=files)
    assert gate.check_dist(tmp_path, "6.11.2", platform_tag) == []
    assert gate.main([str(tmp_path), "6.11.2", platform_tag]) == 0


@pytest.mark.parametrize(
    ("kwargs", "problem"),
    [
        ({"tag": "cp310-abi3-win_amd64"}, "WHEEL tags"),
        ({"files": ("PySide6/QtCore.pyd",)}, "without the cp314t suffix"),
        ({"files": ("PySide6/QtCore.cp314t-win_amd64.pyd", "PySide6/pyside6.abi3.dll")}, "abi3"),
        ({"files": ("PySide6/QtCore.cp314t-win_amd64.pyd",), "licence": False}, "LGPL-3.0-only.txt missing"),
        ({"files": ()}, "no extension modules"),
    ],
)
def test_pyside6_gate_refuses_a_wheel_that_is_not_genuine_cp314t(tmp_path, kwargs, problem):
    gate = _load_module("pyside6_wheel_gate")
    _fake_pyside_wheel(tmp_path, "shiboken6", "win_amd64", files=_WIN_GOOD["shiboken6"])
    _fake_pyside_wheel(tmp_path, "pyside6_essentials", "win_amd64", **kwargs)
    problems = gate.check_dist(tmp_path, "6.11.2", "win_amd64")
    assert any(problem in p for p in problems), problems
    assert gate.main([str(tmp_path), "6.11.2", "win_amd64"]) == 1


def test_pyside6_gate_requires_exactly_the_two_wheels_and_the_right_version(tmp_path):
    gate = _load_module("pyside6_wheel_gate")
    _fake_pyside_wheel(tmp_path, "shiboken6", "win_amd64", files=_WIN_GOOD["shiboken6"])
    assert any("expected wheels" in p for p in gate.check_dist(tmp_path, "6.11.2", "win_amd64"))
    _fake_pyside_wheel(tmp_path, "pyside6_essentials", "win_amd64", files=_WIN_GOOD["pyside6_essentials"])
    assert any("expected shiboken6-6.12.0" in p for p in gate.check_dist(tmp_path, "6.12.0", "win_amd64"))
    assert gate.main([]) == 2
    with pytest.raises(ValueError, match="no known extension suffix"):
        gate.extension_suffix("macosx_11_0_arm64")


def test_pyside6_gate_ignores_other_builds_wheels_but_not_a_second_pyside_pair(tmp_path):
    """dist/ is shared with the triton/TensorRT builds, so only the PySide6 pair is gated."""
    gate = _load_module("pyside6_wheel_gate")
    for dist, files in _WIN_GOOD.items():
        _fake_pyside_wheel(tmp_path, dist, "win_amd64", files=files)
    (tmp_path / "triton_windows-3.8.0.post29-cp314-cp314t-win_amd64.whl").write_bytes(b"")
    assert [w.name.split("-", 1)[0] for w in gate._pyside_wheels(tmp_path)] == ["pyside6_essentials", "shiboken6"]
    assert gate.check_dist(tmp_path, "6.11.2", "win_amd64") == []
    assert gate.main([str(tmp_path), "6.11.2", "win_amd64"]) == 0
    # A stale PySide6 build in the same directory still fails: exactly one wheel per dist.
    (tmp_path / "old").mkdir()
    stale = _fake_pyside_wheel(tmp_path / "old", "shiboken6", "win_amd64", files=_WIN_GOOD["shiboken6"])
    stale.rename(tmp_path / stale.name.replace("6.11.2", "6.10.3"))
    assert any("expected wheels" in p for p in gate.check_dist(tmp_path, "6.11.2", "win_amd64"))


def _fake_qt_modules(monkeypatch, version: str) -> list[str]:
    """Stand-ins for PySide6 and napari so the smoke script's control flow runs without Qt."""
    import types

    calls: list[str] = []
    pyside = types.ModuleType("PySide6")
    pyside.__version__ = version
    pyside.__file__ = "PySide6/__init__.py"
    monkeypatch.setitem(sys.modules, "PySide6", pyside)
    for sub in ("QtCore", "QtGui", "QtOpenGL", "QtOpenGLWidgets", "QtSvg", "QtSvgWidgets", "QtTest", "QtWidgets"):
        mod = types.ModuleType(f"PySide6.{sub}")
        setattr(pyside, sub, mod)
        monkeypatch.setitem(sys.modules, f"PySide6.{sub}", mod)
    pyside.QtCore.qVersion = lambda: version

    class Viewer:
        def __init__(self, show):
            calls.append(f"Viewer(show={show})")

        def add_image(self, data):
            calls.append(f"add_image{data.shape}")

        def close(self):
            calls.append("close")

    napari = types.ModuleType("napari")
    napari.__version__ = "0.9.2"
    napari.Viewer = Viewer
    qt = types.ModuleType("napari.qt")
    qt.get_qapp = lambda: calls.append("get_qapp") or object()
    napari.qt = qt
    monkeypatch.setitem(sys.modules, "napari", napari)
    monkeypatch.setitem(sys.modules, "napari.qt", qt)
    return calls


def test_pyside6_smoke_builds_a_viewer_unless_told_to_skip_it(monkeypatch):
    pytest.importorskip("numpy")
    smoke = _load_module("pyside6_smoke")
    calls = _fake_qt_modules(monkeypatch, "6.11.2")
    assert smoke.main(["6.11.2"]) == 0
    assert calls == ["get_qapp", "Viewer(show=False)", "add_image(8, 8)", "close"]
    calls.clear()
    assert smoke.main(["6.11.2", "--skip-viewer"]) == 0
    assert calls == ["get_qapp"]


def test_pyside6_smoke_fails_on_a_version_mismatch(monkeypatch):
    pytest.importorskip("numpy")
    smoke = _load_module("pyside6_smoke")
    calls = _fake_qt_modules(monkeypatch, "6.10.3")
    assert smoke.main(["6.11.2"]) == 1
    assert calls == []


def test_pyside6_smoke_needs_an_interpreter_that_reports_the_gil(monkeypatch):
    smoke = _load_module("pyside6_smoke")
    monkeypatch.delattr(sys, "_is_gil_enabled", raising=False)
    assert smoke.main(["6.11.2"]) == 1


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


def test_tensorrt_scripts_configure_the_same_cmake_build():
    """Only the Linux script can be run outside Windows, so the Windows one must not drift from it."""

    def cache_options(script: str) -> set[str]:
        return set(re.findall(r'"?-D([A-Za-z0-9_]+)=', (BUILDS / script).read_text(encoding="utf-8")))

    linux, windows = cache_options("tensorrt_linux.sh"), cache_options("tensorrt_windows.ps1")
    # Linux: a single-config generator and the image's nvcc. Windows: x86_64 instead of AMD64.
    assert linux - windows == {"CMAKE_BUILD_TYPE", "CMAKE_CUDA_COMPILER"}
    assert windows - linux == {"TRT_BUILD_PLATFORM"}
    assert {"BUILD_PYTHON", "CMAKE_PREFIX_PATH", "Python3_EXECUTABLE", "FETCHCONTENT_SOURCE_DIR_PYBIND11"} <= linux
    for script in ("tensorrt_linux.sh", "tensorrt_windows.ps1"):
        text = (BUILDS / script).read_text(encoding="utf-8")
        assert "TRT_BUILD_ENABLE_NEW_PYTHON_FLOW" not in text, f"{script}: the pre-11.4 standalone flow is gone"
        assert "tensorrt_bindings_tensorrt_" in text and "tensorrt_smoke.py" in text


_SMOKE_NVINFER = "/venv/lib/python3.14t/site-packages/tensorrt_libs/libnvinfer.so.11"


def _fake_tensorrt(monkeypatch, version: str, *, plan: bytes | None = b"plan") -> list[str]:
    """A stand-in tensorrt module so the smoke script's control flow runs without TensorRT."""
    calls: list[str] = []
    trt = types.ModuleType("tensorrt")
    trt.__version__ = version
    trt.__file__ = "tensorrt/__init__.py"
    trt.float32 = "float32"
    trt.ActivationType = types.SimpleNamespace(RELU="relu")
    trt.NetworkDefinitionCreationFlag = types.SimpleNamespace(STRONGLY_TYPED=0)

    class Logger:
        WARNING = 2

        def __init__(self, severity):
            pass

    class Network:
        def add_input(self, name, dtype, shape):
            calls.append(f"add_input({name}, {dtype}, {shape})")
            return name

        def add_activation(self, tensor, kind):
            calls.append(f"add_activation({tensor}, {kind})")
            return types.SimpleNamespace(get_output=lambda i: f"{kind}:{i}")

        def mark_output(self, tensor):
            calls.append(f"mark_output({tensor})")

    class Builder:
        def __init__(self, logger):
            calls.append("Builder")

        def create_network(self, flags):
            calls.append(f"create_network({flags})")
            return Network()

        def create_builder_config(self):
            return object()

        def build_serialized_network(self, network, config):
            calls.append("build_serialized_network")
            return plan

    class Runtime:
        def __init__(self, logger):
            pass

        def deserialize_cuda_engine(self, data):
            calls.append(f"deserialize_cuda_engine({data!r})")
            return types.SimpleNamespace(num_io_tensors=2)

    trt.Logger, trt.Builder, trt.Runtime = Logger, Builder, Runtime
    monkeypatch.setitem(sys.modules, "tensorrt", trt)
    return calls


def _smoke(monkeypatch, *, nvinfer: str | None = _SMOKE_NVINFER, devices: int = 0):
    smoke = _load_module("tensorrt_smoke")
    monkeypatch.setattr(smoke, "loaded_library", lambda name: nvinfer)
    monkeypatch.setattr(smoke, "cuda_device_count", lambda: devices)
    return smoke


def test_tensorrt_smoke_checks_the_import_without_a_gpu(monkeypatch, capsys):
    calls = _fake_tensorrt(monkeypatch, "11.4.0.106")
    assert _smoke(monkeypatch).main(["11.4.0.106"]) == 0
    assert calls == []
    out = capsys.readouterr().out
    assert f"loaded from {_SMOKE_NVINFER}" in out and "Builder and engine build skipped" in out


def test_tensorrt_smoke_builds_a_tiny_engine_when_a_device_is_visible(monkeypatch, capsys):
    calls = _fake_tensorrt(monkeypatch, "11.4.0.106")
    assert _smoke(monkeypatch, devices=1).main(["11.4.0.106"]) == 0
    assert calls == [
        "Builder",
        "create_network(1)",
        "add_input(x, float32, (1, 8))",
        "add_activation(x, relu)",
        "mark_output(relu:0)",
        "build_serialized_network",
        "deserialize_cuda_engine(b'plan')",
    ]
    assert "tiny engine built, 2 I/O tensors" in capsys.readouterr().out


def test_tensorrt_smoke_fails_on_a_version_mismatch(monkeypatch):
    _fake_tensorrt(monkeypatch, "11.4.1.1")
    assert _smoke(monkeypatch, devices=1).main(["11.4.0.106"]) == 1


@pytest.mark.parametrize("nvinfer", ["/usr/lib/x86_64-linux-gnu/libnvinfer.so.11", None])
def test_tensorrt_smoke_requires_libnvinfer_from_the_tensorrt_libs_wheel(monkeypatch, nvinfer):
    """A system libnvinfer would build engines with a different TensorRT than 3.13/3.14 use."""
    calls = _fake_tensorrt(monkeypatch, "11.4.0.106")
    assert _smoke(monkeypatch, nvinfer=nvinfer, devices=1).main(["11.4.0.106"]) == 1
    assert calls == []


def test_tensorrt_smoke_refuses_a_failed_engine_build(monkeypatch):
    _fake_tensorrt(monkeypatch, "11.4.0.106", plan=None)
    with pytest.raises(RuntimeError, match="build_serialized_network returned None"):
        _smoke(monkeypatch, devices=1).main(["11.4.0.106"])


def test_tensorrt_smoke_needs_a_version_and_a_free_threading_capable_interpreter(monkeypatch):
    smoke = _load_module("tensorrt_smoke")
    assert smoke.main([]) == 2
    monkeypatch.delattr(sys, "_is_gil_enabled", raising=False)
    assert smoke.main(["11.4.0.106"]) == 1


@pytest.mark.skipif(sys.platform == "darwin", reason="Linux reads /proc/self/maps, Windows asks the loader")
def test_tensorrt_smoke_loaded_library_finds_what_this_process_loaded():
    smoke = _load_module("tensorrt_smoke")
    # Linux: the interpreter's own executable is always mapped, under its resolved name
    # (a libc name would differ by glibc version: libc.so.6 vs libc-2.31.so).
    name = "kernel32.dll" if sys.platform == "win32" else os.path.basename(os.path.realpath("/proc/self/exe"))
    path = smoke.loaded_library(name)
    assert path is not None and path.lower().endswith(name)
    assert smoke.loaded_library("libnot_loaded_anywhere.so.99") is None


def test_tensorrt_smoke_counts_no_devices_without_a_working_driver(monkeypatch):
    smoke = _load_module("tensorrt_smoke")
    monkeypatch.setattr(smoke, "CUDA_DRIVER", "libno_such_cuda_driver.so.1")
    assert smoke.cuda_device_count() == 0

    def fake_driver(init_rc: int, count: int):
        def get_count(ref):
            ref._obj.value = count
            return 0

        return types.SimpleNamespace(cuInit=lambda flags: init_rc, cuDeviceGetCount=get_count)

    monkeypatch.setattr(smoke.ctypes, "CDLL", lambda name: fake_driver(100, 2))  # CUDA_ERROR_NO_DEVICE
    assert smoke.cuda_device_count() == 0
    monkeypatch.setattr(smoke.ctypes, "CDLL", lambda name: fake_driver(0, 2))
    assert smoke.cuda_device_count() == 2
