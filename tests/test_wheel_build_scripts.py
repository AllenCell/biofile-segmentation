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
            },
        ),
        ({"only": "pywin32"}, {"build-pywin32"}),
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
