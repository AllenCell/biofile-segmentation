"""Tests for the installer redirecting uv's Python/cache/temp dirs.

On locked-down domain workstations, uv's default AppData locations are blocked
by group policy (os error 1260). The exe/GUI installer must pin uv's Python
install dir, cache dir, and scratch/temp into the chosen install path before
any uv command runs, mirroring install.sh / install.ps1.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

# Mock tkinter only when it's actually unavailable (e.g., headless CI), so we
# don't replace a real tkinter and leak MagicMocks into unrelated tests.
try:
    import tkinter  # noqa: F401
except Exception:
    for _tk_mod in ["tkinter", "tkinter.ttk", "tkinter.filedialog", "tkinter.messagebox", "tkinter.scrolledtext"]:
        if _tk_mod not in sys.modules:
            sys.modules[_tk_mod] = MagicMock()

import install.bfs2_installer as inst_mod  # noqa: E402


@pytest.mark.unit
def test__uv_dir_env_points_into_install_path_not_appdata():
    """uv dir env vars resolve under the install dir, never AppData/Roaming."""
    bfs_dir = Path("/opt/bfs/BFS")
    env = inst_mod._uv_dir_env(bfs_dir)

    assert set(env) == {"UV_PYTHON_INSTALL_DIR", "UV_CACHE_DIR", "TMP", "TEMP", "TMPDIR"}
    for value in env.values():
        assert Path(value) == bfs_dir or bfs_dir in Path(value).parents
        assert "AppData" not in value
        assert "Roaming" not in value


@pytest.mark.unit
def test__redirect_uv_dirs_sets_environ_and_creates_dirs(tmp_path, monkeypatch):
    """_redirect_uv_dirs_into_install_path mutates os.environ and makes dirs."""
    monkeypatch.setattr(inst_mod.os, "environ", {})

    installer = inst_mod.BFS2Installer(
        install_dir=tmp_path,
        install_cp3=False,
        log_fn=lambda _msg: None,
    )
    installer._redirect_uv_dirs_into_install_path()

    bfs_dir = tmp_path.resolve() / "BFS"
    assert inst_mod.os.environ["UV_PYTHON_INSTALL_DIR"] == str(bfs_dir / ".uv-python")
    assert inst_mod.os.environ["UV_CACHE_DIR"] == str(bfs_dir / ".uv-cache")
    assert inst_mod.os.environ["TMP"] == str(bfs_dir / ".uv-tmp")
    assert inst_mod.os.environ["TEMP"] == str(bfs_dir / ".uv-tmp")
    assert inst_mod.os.environ["TMPDIR"] == str(bfs_dir / ".uv-tmp")

    assert (bfs_dir / ".uv-python").is_dir()
    assert (bfs_dir / ".uv-cache").is_dir()
    assert (bfs_dir / ".uv-tmp").is_dir()


@pytest.mark.unit
def test__redirect_uv_dirs_repoints_tempfile_on_a_second_install(tmp_path, monkeypatch):
    """A second install in the same process must not reuse the first .uv-tmp.

    tempfile caches gettempdir() in a module global on first use and never
    re-reads TMP/TEMP/TMPDIR, and the GUI stays alive between installs — so
    updating os.environ alone left wheel downloads and the uv --overrides file
    going into the PREVIOUS install dir (and raising FileNotFoundError once it
    was deleted).
    """
    monkeypatch.setattr(inst_mod.os, "environ", {})
    monkeypatch.setattr(inst_mod.tempfile, "tempdir", None)

    first, second = tmp_path / "install_3.13", tmp_path / "install_3.14"
    for install_dir in (first, second):
        installer = inst_mod.BFS2Installer(
            install_dir=install_dir,
            install_cp3=False,
            log_fn=lambda _msg: None,
        )
        installer._redirect_uv_dirs_into_install_path()
        # Consume the cache the way a real install does, so a stale value would stick.
        assert inst_mod.tempfile.gettempdir() == str(install_dir.resolve() / "BFS" / ".uv-tmp")

    with inst_mod.tempfile.TemporaryDirectory(prefix="probe_") as tmpdir:
        assert Path(tmpdir).parent == second.resolve() / "BFS" / ".uv-tmp"


@pytest.mark.unit
def test__redirect_uv_dirs_forces_python_preference_managed(tmp_path, monkeypatch):
    """A machine pinned to only-system is overridden to uv's default preference.

    only-system makes uv refuse the managed interpreter it just downloaded, which
    breaks 3.14/3.14t outright (no system build of either exists).
    """
    monkeypatch.setattr(inst_mod.os, "environ", {"UV_PYTHON_PREFERENCE": "only-system"})

    installer = inst_mod.BFS2Installer(install_dir=tmp_path, install_cp3=False, log_fn=lambda _msg: None)
    installer._redirect_uv_dirs_into_install_path()

    assert inst_mod.os.environ["UV_PYTHON_PREFERENCE"] == "managed"


@pytest.mark.unit
def test__redirect_uv_dirs_drops_conflicting_managed_python_env_vars(tmp_path, monkeypatch):
    """UV_MANAGED_PYTHON / UV_NO_MANAGED_PYTHON must be removed, not just overridden.

    uv treats them as mutually exclusive with --python-preference and hard-errors
    on their *presence* regardless of value ("the argument '--python-preference'
    cannot be used with '--no-managed-python'"). Leaving either one set would break
    every uv command the installer runs, not just venv creation.
    """
    monkeypatch.setattr(
        inst_mod.os,
        "environ",
        {"UV_NO_MANAGED_PYTHON": "1", "UV_MANAGED_PYTHON": "0"},
    )

    installer = inst_mod.BFS2Installer(install_dir=tmp_path, install_cp3=False, log_fn=lambda _msg: None)
    installer._redirect_uv_dirs_into_install_path()

    assert "UV_NO_MANAGED_PYTHON" not in inst_mod.os.environ
    assert "UV_MANAGED_PYTHON" not in inst_mod.os.environ
    assert inst_mod.os.environ["UV_PYTHON_PREFERENCE"] == "managed"


@pytest.mark.unit
def test__redirect_uv_dirs_logs_overridden_python_preference(tmp_path, monkeypatch):
    """The override names the previous value — the missing clue in the field report."""
    monkeypatch.setattr(inst_mod.os, "environ", {"UV_PYTHON_PREFERENCE": "only-system"})
    log: list[str] = []

    installer = inst_mod.BFS2Installer(install_dir=tmp_path, install_cp3=False, log_fn=log.append)
    installer._redirect_uv_dirs_into_install_path()

    message = " ".join(log)
    assert "UV_PYTHON_PREFERENCE" in message
    assert "only-system" in message


def _installer(tmp_path, log):
    return inst_mod.BFS2Installer(
        install_dir=tmp_path,
        install_cp3=False,
        log_fn=log.append,
    )


@pytest.mark.unit
def test_report_copied_models_reports_legacy_cellpose_tree(tmp_path):
    """A legacy `cellpose/` bundle is reported at its installed path, not skipped."""
    source = tmp_path / "src" / "models"
    nuclei = source / "cellpose" / "nuclei"
    nuclei.mkdir(parents=True)
    (nuclei / "cpsam_finetuned").touch()
    (nuclei / ".hidden").touch()
    dest = tmp_path / "BFS" / "models"
    log: list[str] = []

    _installer(tmp_path, log)._report_copied_models(source, dest)

    installed = dest / "cellpose" / "nuclei"
    assert any(f"Found 1 nuclei model(s) at {installed}" in line for line in log)
    assert not any("WARNING" in line for line in log)


@pytest.mark.unit
def test_report_copied_models_warns_when_source_has_no_role_dirs(tmp_path):
    """A source that flattened away the role folders warns instead of staying silent."""
    source = tmp_path / "src" / "models"
    source.mkdir(parents=True)
    (source / "cpsam_finetuned").touch()
    log: list[str] = []

    _installer(tmp_path, log)._report_copied_models(source, tmp_path / "BFS" / "models")

    assert any("WARNING: no nuclei/cell models found" in line for line in log)


@pytest.mark.unit
def test_report_copied_models_ignores_empty_role_dir(tmp_path):
    """An empty role dir contributes no count and still triggers the warning."""
    source = tmp_path / "src" / "models"
    (source / "segmentation_models" / "nuclei").mkdir(parents=True)
    log: list[str] = []

    _installer(tmp_path, log)._report_copied_models(source, tmp_path / "BFS" / "models")

    assert any("WARNING: no nuclei/cell models found" in line for line in log)


@pytest.mark.unit
def test_report_copied_models_ignores_stale_destination_models(tmp_path):
    """Models left by a previous install are never reported as freshly copied.

    The copy merges into the destination, so scanning it would let an empty
    source inherit a prior install's models and look successful.
    """
    source = tmp_path / "src" / "models"
    source.mkdir(parents=True)
    dest = tmp_path / "BFS" / "models"
    stale = dest / "segmentation_models" / "nuclei"
    stale.mkdir(parents=True)
    (stale / "model_from_previous_install").touch()
    log: list[str] = []

    _installer(tmp_path, log)._report_copied_models(source, dest)

    assert any("WARNING: no nuclei/cell models found" in line for line in log)
    assert not any("Found" in line for line in log)


@pytest.mark.unit
def test_install_ps1_is_utf8_with_bom_so_windows_powershell_decodes_it():
    """install.bat launches Windows PowerShell 5.1, which decodes a BOM-less file using the
    system code page. install.ps1 carries non-ASCII (em dashes) inside user-facing Write-Host
    error strings, so without the BOM those messages render as mojibake on a stock Windows box.
    """
    raw = (Path(__file__).resolve().parents[1] / "install" / "install.ps1").read_bytes()

    assert raw.startswith(b"\xef\xbb\xbf"), "install.ps1 must be saved as UTF-8 with BOM"
    raw.decode("utf-8-sig")  # raises if the bytes are not valid UTF-8


@pytest.mark.unit
def test_install_ps1_enforces_an_explicitly_requested_python_variant():
    """No CI job runs PowerShell, so this contract is asserted statically.

    Find-SystemPython used $PreferVersion only to order candidates and then accepted any
    interpreter >= MinVersion, so an explicit `-PythonVersion 3.14t` could silently produce a
    GIL-enabled 3.14 — or a 3.13 — environment. Every call site must opt into the exact match.
    """
    ps1 = (Path(__file__).resolve().parents[1] / "install" / "install.ps1").read_text(encoding="utf-8-sig")

    assert "[switch]$RequireExact" in ps1
    assert "function Test-PythonFreeThreaded" in ps1
    assert "Py_GIL_DISABLED" in ps1, "free-threading must be probed, not inferred from --version"
    # A 3.14t request has to consider the t-suffixed install dir, which was never in the list.
    assert "Python${prefVer}t\\python.exe" in ps1

    call_sites = [line for line in ps1.splitlines() if "Find-SystemPython -MinVersion" in line]
    assert call_sites, "expected Find-SystemPython call sites"
    for line in call_sites:
        assert "-RequireExact:$script:PythonVersionExplicit" in line, f"unguarded call site: {line.strip()}"


@pytest.mark.parametrize("script", ["install.ps1", "install.sh"])
@pytest.mark.unit
def test_script_installers_build_the_cp3_venv_on_cp3_python(script):
    """Cellpose 3 caps numpy<2.1 and numpy 2.0.x ships wheels only through cp312, so a
    .venv-cp3 on the main env's 3.13/3.14/3.14t forces a from-source numpy build that fails
    on Windows. Both script installers must pin CP3 to the bundled installer's CP3_PYTHON and
    refuse source builds of the compiled scientific libs, as _step_create_cp3_env does.
    """
    text = (Path(__file__).resolve().parents[1] / "install" / script).read_text(encoding="utf-8-sig")

    if script == "install.ps1":
        assert f'$cp3Requested = "{inst_mod.CP3_PYTHON}"' in text
        assert "RequestedPython = $cp3Requested" in text
        assert "$cp3Requested = $script:UsedPython" not in text, "CP3 must not follow the main env's Python"
    else:
        assert f'CP3_PYTHON="{inst_mod.CP3_PYTHON}"' in text
        assert 'CP3_PYTHON="${USED_PYTHON%t}"' not in text, "CP3 must not follow the main env's Python"
    assert f"--only-binary {inst_mod.CP3_ONLY_BINARY_PACKAGES}" in text


@pytest.mark.unit
def test_install_ps1_stops_when_the_bfs2_install_fails():
    """A failed `uv pip install -e .` used to fall through to "BFS2 installed successfully"
    and an end-of-install summary with pandas and cellpose MISSING."""
    ps1 = (Path(__file__).resolve().parents[1] / "install" / "install.ps1").read_text(encoding="utf-8-sig")

    install_at = ps1.index('& uv pip install -e "." @qtOverrideArgs')
    success_at = ps1.index('"  BFS2 installed successfully"')
    between = ps1[install_at:success_at]
    check_at = between.index("if ($LASTEXITCODE -ne 0) {")
    assert 'throw "BFS2 package install failed"' in between[check_at : check_at + 600]


@pytest.mark.unit
def test_install_ps1_does_not_report_a_failed_cp3_env_as_created():
    """Both CP3 installs (Cellpose 3, then torch) must be checked before the env is reported
    as created and its path is written into the config."""
    ps1 = (Path(__file__).resolve().parents[1] / "install" / "install.ps1").read_text(encoding="utf-8-sig")

    gate_at = ps1.index("if ($cp3InstallRC -ne 0 -or $cp3TorchRC -ne 0) {")
    assert ps1.index("$cp3InstallRC = $LASTEXITCODE") < gate_at
    assert ps1.index("$cp3TorchRC = $LASTEXITCODE") < gate_at
    assert gate_at < ps1.index('"  CP3 environment created at: $Cp3AbsPath"')
    assert "$InstallCp3 = $false" in ps1[gate_at : gate_at + 400]


@pytest.mark.parametrize("script", ["install.ps1", "install.sh"])
@pytest.mark.unit
def test_script_installers_verify_the_gpu_without_removed_cupy_api(script):
    """CuPy 14 removed Device.name; the verification step reported 'GPU check failed'."""
    text = (Path(__file__).resolve().parents[1] / "install" / script).read_text(encoding="utf-8-sig")

    assert "Device(0).name" not in text
    assert "getDeviceProperties(0)['name']" in text


@pytest.mark.parametrize("script", ["install.ps1", "install.sh"])
@pytest.mark.unit
def test_script_installers_keep_the_uv_managed_python(script):
    """.uv-python holds the interpreter uv downloaded (e.g. 3.14t), which .venv and
    .venv-cp3 launch through. Deleting it at the end of the install left
    `uv trampoline failed to spawn Python child process` on the first `python` call."""
    text = (Path(__file__).resolve().parents[1] / "install" / script).read_text(encoding="utf-8-sig")

    loop_start = "foreach ($tmpDir in" if script == "install.ps1" else "for tmp_dir in"
    loop_line = next(line for line in text.splitlines() if line.startswith(loop_start))
    assert ".uv-cache" in loop_line
    assert ".uv-python" not in loop_line


@pytest.mark.parametrize("script", ["install.ps1", "install.sh"])
@pytest.mark.unit
def test_script_installers_replace_the_cpu_torch_cellpose_pulls_into_cp3(script):
    """Cellpose 3 pulls torch from PyPI first; torch==2.15.0 is then already satisfied, so
    the CUDA install was a no-op and .venv-cp3 kept a CPU build (denoise ran on the CPU)."""
    text = (Path(__file__).resolve().parents[1] / "install" / script).read_text(encoding="utf-8-sig")

    cuda_install = next(line for line in text.splitlines() if "--python .venv-cp3" in line and "--index-url" in line)
    assert "--reinstall-package torch " in cuda_install
    assert "--reinstall-package torchvision" in cuda_install


@pytest.mark.unit
def test_install_ps1_installs_the_main_env_torch_from_the_cuda_index():
    """PyPI's Windows torch wheels are CPU-only, so the main env's [gpu] install must see the
    PyTorch CUDA index, chosen from the driver exactly as the CP3 env does."""
    ps1 = (Path(__file__).resolve().parents[1] / "install" / "install.ps1").read_text(encoding="utf-8-sig")

    assert "$torchCudaIndex = Get-TorchCudaIndex" in ps1
    assert '$torchIndexArgs = @("--extra-index-url", $torchCudaIndex, "--index-strategy", "unsafe-best-match")' in ps1
    assert '& uv pip install -e ".[$extrasStr]" @qtOverrideArgs @torchIndexArgs' in ps1
    assert '& uv pip install -e "." @qtOverrideArgs @torchIndexArgs' in ps1
    assert "$TorchIndex = Get-TorchCudaIndex" in ps1, "CP3 and the main env must share one index choice"
    assert ps1.index("function Get-TorchCudaIndex") < ps1.index("$torchIndexArgs = @()")


@pytest.mark.unit
def test_install_sh_installs_the_main_env_torch_from_the_cu134_index():
    """PyPI's Linux torch 2.15.0 is a CUDA 13.2 build, so the [gpu] install must see the cu134
    index, and a driver below R580 (which cannot run CUDA 13) must stop the install first."""
    sh = (Path(__file__).resolve().parents[1] / "install" / "install.sh").read_text(encoding="utf-8")
    block = sh[sh.index("torch_index_args=()") : sh.index('echo -e "${GREEN}  BFS2 installed successfully${NC}"')]

    assert 'TORCH_CUDA_INDEX="https://download.pytorch.org/whl/cu134"' in block
    assert '"$DRIVER_MAJOR" -lt 580' in block and "exit 1" in block
    assert 'torch_index_args=(--extra-index-url "$TORCH_CUDA_INDEX" --index-strategy unsafe-best-match)' in block
    assert 'uv pip install -e ".[$EXTRAS]" "${qt_override_args[@]}" "${torch_index_args[@]}"' in block
    assert "whl/cu130" not in sh and "whl/cu132" not in sh


@pytest.mark.parametrize("script", ["install.ps1", "install.sh"])
@pytest.mark.unit
def test_script_installers_drop_torch_tensorrt_and_remove_a_stale_copy(script):
    """No torch-tensorrt release supports torch 2.15 + TensorRT 11.4, and a 2.14 copy left in
    the env fails to load against torch 2.15, so the scripts uninstall it and never install it."""
    text = (Path(__file__).resolve().parents[1] / "install" / script).read_text(encoding="utf-8-sig")
    lines = text.splitlines()

    assert any(
        line.lstrip().startswith(("uv pip uninstall torch-tensorrt", "& uv pip uninstall torch-tensorrt"))
        for line in lines
    )
    installs = [line for line in lines if "uv pip install" in line]
    assert not any("torch-tensorrt" in line or "torch_tensorrt" in line for line in installs)
    trt = next(line for line in installs if '"tensorrt>=' in line and ".venv-cp3" not in line)
    assert '"tensorrt>=11.4,<11.5"' in trt
    assert "whl/cu13" not in trt, "the TensorRT stack does not depend on torch"


@pytest.mark.parametrize("script", ["install.ps1", "install.sh"])
@pytest.mark.unit
def test_script_installers_put_tensorrt_in_the_cp3_env(script):
    """The denoise TensorRT engine is built inside .venv-cp3, so tensorrt and onnx must be
    installed there (bfs2_installer.py's _install_cp3_tensorrt_stack). Without them
    denoise_use_tensorrt silently ran on plain PyTorch."""
    text = (Path(__file__).resolve().parents[1] / "install" / script).read_text(encoding="utf-8-sig")

    trt_install = next(line for line in text.splitlines() if "--python .venv-cp3" in line and "tensorrt>=" in line)
    assert '"tensorrt>=11.4,<11.5"' in trt_install
    assert '"onnx>=1.17"' in trt_install
    assert "https://pypi.nvidia.com" in trt_install
    assert "torch-tensorrt" not in trt_install


@pytest.mark.parametrize("script", ["install.ps1", "install.sh"])
@pytest.mark.unit
def test_script_installers_install_the_pinned_dinov3_backbone(script):
    """Cellpose cpdino models need Meta's dinov3, which only the bundled installer installed;
    a script install failed with `name 'dinov3_vitl16' is not defined`. The scripts must use
    the same pinned archive, so a SHA bump cannot leave them behind."""
    text = (Path(__file__).resolve().parents[1] / "install" / script).read_text(encoding="utf-8-sig")

    assert f'uv pip install "{inst_mod.DINOV3_ARCHIVE_URL}"' in text


@pytest.mark.unit
def test_dockerfile_installs_the_pinned_dinov3_backbone_and_bakes_all_four_models():
    """The Docker image left out dinov3, so every cpdino / cpdino-vitb run in a container failed
    while the same project ran on a script or bundled install. sync_deps never reads the
    Dockerfile, so this test is what keeps its dinov3 pin equal to the installers'."""
    text = (Path(__file__).resolve().parents[1] / "Dockerfile").read_text(encoding="utf-8")

    assert f'uv pip install --python /app/.venv/bin/python "{inst_mod.DINOV3_ARCHIVE_URL}"' in text
    assert "import dinov3" in text
    bake = next(line for line in text.splitlines() if "--cache-dir" in line and "--models" in line)
    assert {"cpsam", "cpsam_v2", "cpdino", "cpdino-vitb"} <= set(bake.split("--models", 1)[1].split()), bake


def _install_ps1_python_c_arguments(ps1: str) -> dict[str, str]:
    """Map each `-c` argument passed to a native Python in install.ps1 to its Python source."""
    args: dict[str, str] = {}
    for match in re.finditer(r"&\s*\S+\s+-c\s+(\$\w+|\"[^\"\n]*\")", ps1):
        arg = match.group(1)
        if arg.startswith('"'):
            args[arg] = arg[1:-1]
            continue
        name = re.escape(arg)
        here = re.search(rf"^\s*{name} = @[\"']\n(.*?)\n[\"']@", ps1, re.M | re.S)
        line = re.search(rf"^\s*{name} = ([\"'])(.*)\1\s*$", ps1, re.M)
        assert here or line, f"cannot find the assignment of {arg}"
        args[arg] = here.group(1) if here else line.group(2)
    return args


@pytest.mark.unit
def test_install_ps1_passes_python_c_code_without_double_quotes():
    """install.bat runs Windows PowerShell 5.1, which does not escape `"` inside native
    arguments, so `python -c` code containing one reaches Python truncated. The interpreter
    probe did, failed on every install, and left $actualPyMinor empty, which silently skipped
    the cp314t Qt exclusion (pyside6 then made the 3.14t resolve unsatisfiable), the fork-wheel
    pre-installs and the mahotas wheel."""
    ps1 = (Path(__file__).resolve().parents[1] / "install" / "install.ps1").read_text(encoding="utf-8-sig")

    args = _install_ps1_python_c_arguments(ps1)

    assert "$pyProbe" in args
    for arg, code in args.items():
        assert '"' not in code, f"{arg} passes a double quote to python -c"
        compile(code, arg, "exec")
    probe = subprocess.run([sys.executable, "-c", args["$pyProbe"]], capture_output=True, text=True, check=True)
    assert re.fullmatch(r"\d+\.\d+t?\|[\w-]+\|(32|64)", probe.stdout.strip())


@pytest.mark.unit
def test_install_ps1_stops_when_the_interpreter_probe_fails():
    """Every wheel gate keys on the probed interpreter, so an unknown one must stop the install."""
    ps1 = (Path(__file__).resolve().parents[1] / "install" / "install.ps1").read_text(encoding="utf-8-sig")

    probe_at = ps1.index("& $venvPython -c $pyProbe")
    assert 'throw "venv interpreter probe failed"' in ps1[probe_at : probe_at + 800]
