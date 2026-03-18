"""BFS2 Standalone Installer.

Cross-platform installer that sets up both the main BFS2 environment
and the CP3 denoising environment using uv package manager.

Can run as:
  - GUI: double-click the compiled exe (or `python bfs2_installer.py`)
  - CLI: `python bfs2_installer.py --no-gui [options]`

Regenerate the exe whenever pyproject.toml changes:
  python installer/build_installer.py
"""

from __future__ import annotations

import argparse
import os
import platform
import re
import shutil
import subprocess
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, scrolledtext, ttk

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
APP_NAME = "BFS2"
# Populated at build time by build_installer.py (fallback for dev runs)
BFS2_VERSION = "__VERSION__"
BFS2_REPO_URL = "https://github.com/AllenCell/biofile-segmentation.git"
BFS2_BRANCH = "main"

PYTHON_VERSIONS = ["3.13", "3.14"]
DEFAULT_PYTHON = "3.13"

IS_WINDOWS = platform.system() == "Windows"
IS_LINUX = platform.system() == "Linux"


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------
def _run(
    cmd: list[str],
    *,
    cwd: str | Path | None = None,
    env: dict[str, str] | None = None,
    log_fn=None,
) -> subprocess.CompletedProcess:
    """Run a command, streaming output to log_fn if provided."""
    merged_env = {**os.environ, **(env or {})}
    if log_fn:
        log_fn(f"$ {' '.join(cmd)}")
    proc = subprocess.run(
        cmd,
        cwd=cwd,
        env=merged_env,
        capture_output=True,
        text=True,
        timeout=1800,  # 30 min max for large installs
    )
    if log_fn:
        if proc.stdout.strip():
            # Show last 20 lines to avoid flooding
            lines = proc.stdout.strip().splitlines()
            for line in lines[-20:]:
                log_fn(line)
        if proc.returncode != 0 and proc.stderr.strip():
            for line in proc.stderr.strip().splitlines()[-10:]:
                log_fn(f"ERR: {line}")
    return proc


def _find_uv() -> str | None:
    """Return path to uv binary if found."""
    return shutil.which("uv")


def _uv_install_url() -> str:
    """Return the uv install script URL for this platform."""
    if IS_WINDOWS:
        return "https://astral.sh/uv/install.ps1"
    return "https://astral.sh/uv/install.sh"


# ---------------------------------------------------------------------------
# Core installer logic
# ---------------------------------------------------------------------------
class BFS2Installer:
    """Handles the full BFS2 installation."""

    def __init__(
        self,
        install_dir: str | Path,
        python_version: str = DEFAULT_PYTHON,
        gpu: bool = True,
        install_cp3: bool = True,
        dev: bool = False,
        log_fn=None,
    ):
        self.install_dir = Path(install_dir).resolve()
        self.python_version = python_version
        self.gpu = gpu
        self.install_cp3 = install_cp3
        self.dev = dev
        self.log = log_fn or print
        self._uv: str | None = None

    # -- Steps ---------------------------------------------------------------

    def run_all(self) -> bool:
        """Execute the full installation. Returns True on success."""
        steps = [
            ("Checking/installing uv", self._step_install_uv),
            ("Cloning BFS2 repository", self._step_clone_repo),
            ("Creating main environment", self._step_create_main_env),
            ("Installing BFS2", self._step_install_bfs2),
        ]
        if self.install_cp3:
            steps.append(("Creating CP3 environment", self._step_create_cp3_env))
        steps.append(("Creating launch scripts", self._step_create_launchers))
        steps.append(("Verifying installation", self._step_verify))

        for i, (desc, fn) in enumerate(steps, 1):
            self.log(f"\n[{i}/{len(steps)}] {desc}...")
            try:
                fn()
            except Exception as e:
                self.log(f"\nERROR in step '{desc}': {e}")
                return False

        self.log("\n" + "=" * 50)
        self.log("  Installation complete!")
        self.log("=" * 50)
        self._print_summary()
        return True

    def _step_install_uv(self):
        self._uv = _find_uv()
        if self._uv:
            self.log(f"  uv found: {self._uv}")
            return

        self.log("  Installing uv package manager...")
        if IS_WINDOWS:
            _run(
                ["powershell", "-ExecutionPolicy", "Bypass", "-c", "irm https://astral.sh/uv/install.ps1 | iex"],
                log_fn=self.log,
            )
            # Refresh PATH
            for p in [
                Path.home() / ".local" / "bin",
                Path.home() / ".cargo" / "bin",
                Path(os.environ.get("LOCALAPPDATA", "")) / "uv" / "bin",
            ]:
                if p.exists():
                    os.environ["PATH"] = f"{p}{os.pathsep}{os.environ['PATH']}"
        else:
            _run(
                ["bash", "-c", "curl -LsSf https://astral.sh/uv/install.sh | sh"],
                log_fn=self.log,
            )
            local_bin = Path.home() / ".local" / "bin"
            if local_bin.exists():
                os.environ["PATH"] = f"{local_bin}{os.pathsep}{os.environ['PATH']}"

        self._uv = _find_uv()
        if not self._uv:
            raise RuntimeError("Failed to install uv. Install manually: https://docs.astral.sh/uv/")
        self.log(f"  uv installed: {self._uv}")

    def _step_clone_repo(self):
        bfs_dir = self.install_dir / "BFS"
        if (bfs_dir / "pyproject.toml").exists():
            self.log(f"  BFS2 source already exists at {bfs_dir}")
            return

        # Check if we're running from within the repo (bundled source)
        bundled = self._find_bundled_source()
        if bundled:
            self.log(f"  Using bundled source from {bundled}")
            if bundled.resolve() != bfs_dir.resolve():
                shutil.copytree(bundled, bfs_dir, dirs_exist_ok=True)
            return

        self.log(f"  Cloning {BFS2_REPO_URL} (branch: {BFS2_BRANCH})...")
        self.install_dir.mkdir(parents=True, exist_ok=True)
        result = _run(
            ["git", "clone", "--depth", "1", "--branch", BFS2_BRANCH, BFS2_REPO_URL, str(bfs_dir)],
            log_fn=self.log,
        )
        if result.returncode != 0:
            raise RuntimeError(f"git clone failed (exit {result.returncode})")

    def _find_bundled_source(self) -> Path | None:
        """Check common locations for bundled BFS2 source."""
        # When running from PyInstaller bundle
        if getattr(sys, "_MEIPASS", None):
            candidate = Path(sys._MEIPASS) / "bfs2_source"
            if (candidate / "pyproject.toml").exists():
                return candidate

        # When running from repo directly
        repo_root = Path(__file__).resolve().parent.parent
        if (repo_root / "pyproject.toml").exists():
            return repo_root

        return None

    def _step_create_main_env(self):
        bfs_dir = self.install_dir / "BFS"
        venv_dir = bfs_dir / ".venv"

        if venv_dir.exists():
            self.log("  Removing existing .venv...")
            shutil.rmtree(venv_dir)

        self.log(f"  Creating venv with Python {self.python_version}...")
        result = _run(
            [self._uv, "venv", "--python", self.python_version, str(venv_dir)],
            cwd=bfs_dir,
            log_fn=self.log,
        )
        if result.returncode != 0:
            raise RuntimeError(f"Failed to create venv: {result.stderr}")

    def _step_install_bfs2(self):
        bfs_dir = self.install_dir / "BFS"
        extras = []
        if self.gpu:
            extras.append("gpu")
        if self.dev:
            extras.append("dev")

        pkg_spec = "."
        if extras:
            pkg_spec = f".[{','.join(extras)}]"

        self.log(f"  Installing BFS2 with extras: {extras or ['base']}")
        self.log("  This may take several minutes...")

        result = _run(
            [self._uv, "pip", "install", "-e", pkg_spec],
            cwd=bfs_dir,
            env={"VIRTUAL_ENV": str(bfs_dir / ".venv")},
            log_fn=self.log,
        )
        if result.returncode != 0:
            raise RuntimeError(f"pip install failed: {result.stderr}")

    def _step_create_cp3_env(self):
        bfs_dir = self.install_dir / "BFS"
        cp3_dir = bfs_dir / ".venv-cp3"

        if cp3_dir.exists():
            self.log("  Removing existing .venv-cp3...")
            shutil.rmtree(cp3_dir)

        # CP3 uses same Python version as main
        self.log(f"  Creating CP3 venv with Python {self.python_version}...")
        result = _run(
            [self._uv, "venv", "--python", self.python_version, str(cp3_dir)],
            cwd=bfs_dir,
            log_fn=self.log,
        )
        if result.returncode != 0:
            raise RuntimeError(f"Failed to create CP3 venv: {result.stderr}")

        # Install CP3 packages
        self.log("  Installing Cellpose 3 in CP3 environment...")
        cp3_packages = ["cellpose>=3.0,<4.0", "bioio", "tifffile", "numpy", "psutil"]
        result = _run(
            [self._uv, "pip", "install"] + cp3_packages,
            cwd=bfs_dir,
            env={"VIRTUAL_ENV": str(cp3_dir)},
            log_fn=self.log,
        )
        if result.returncode != 0:
            self.log(f"  WARNING: CP3 base install failed: {result.stderr}")

        # Install PyTorch in CP3
        torch_cmd = [self._uv, "pip", "install", "torch", "torchvision"]
        if self.gpu:
            self.log("  Installing PyTorch with CUDA for CP3...")
            torch_cmd.extend(["--index-url", "https://download.pytorch.org/whl/cu121"])
        else:
            self.log("  Installing PyTorch CPU-only for CP3...")

        result = _run(torch_cmd, cwd=bfs_dir, env={"VIRTUAL_ENV": str(cp3_dir)}, log_fn=self.log)
        if result.returncode != 0:
            self.log(f"  WARNING: PyTorch install in CP3 failed: {result.stderr}")

        # Update config with CP3 paths
        self._update_cp3_config(bfs_dir, cp3_dir)

    def _update_cp3_config(self, bfs_dir: Path, cp3_dir: Path):
        config_file = bfs_dir / "bfs2" / "config" / "processing_parameters.csv"
        if not config_file.exists():
            return

        self.log("  Updating config with CP3 paths...")
        content = config_file.read_text()
        cp3_abs = str(cp3_dir.resolve())

        if IS_WINDOWS:
            cp3_python = str(cp3_dir.resolve() / "Scripts" / "python.exe")
        else:
            cp3_python = str(cp3_dir.resolve() / "bin" / "python")

        content = re.sub(r"cp3_env_path,[^,]*,", f"cp3_env_path,{cp3_abs},", content)
        content = re.sub(r"cp3_python,[^,]*,", f"cp3_python,{cp3_python},", content)
        config_file.write_text(content)

    def _step_create_launchers(self):
        bfs_dir = self.install_dir / "BFS"

        if IS_WINDOWS:
            self._create_windows_launchers(bfs_dir)
        else:
            self._create_linux_launchers(bfs_dir)

    def _create_windows_launchers(self, bfs_dir: Path):
        # Batch file launcher for CLI
        cli_bat = bfs_dir / "bfs2-cli.bat"
        cli_bat.write_text(
            f'@echo off\ncall "{bfs_dir}\\.venv\\Scripts\\activate.bat"\nbfs %*\n',
        )
        self.log(f"  Created: {cli_bat}")

        # Batch file launcher for UI
        ui_bat = bfs_dir / "bfs2-ui.bat"
        ui_bat.write_text(
            f'@echo off\ncall "{bfs_dir}\\.venv\\Scripts\\activate.bat"\nbfs-ui\n',
        )
        self.log(f"  Created: {ui_bat}")

        # PowerShell launcher for UI (more reliable)
        ui_ps1 = bfs_dir / "bfs2-ui.ps1"
        ui_ps1.write_text(
            f'& "{bfs_dir}\\.venv\\Scripts\\Activate.ps1"\nbfs-ui\n',
        )
        self.log(f"  Created: {ui_ps1}")

    def _create_linux_launchers(self, bfs_dir: Path):
        # Shell script launcher for CLI
        cli_sh = bfs_dir / "bfs2-cli.sh"
        cli_sh.write_text(
            f'#!/bin/bash\nsource "{bfs_dir}/.venv/bin/activate"\nbfs "$@"\n',
        )
        cli_sh.chmod(0o755)
        self.log(f"  Created: {cli_sh}")

        # Shell script launcher for UI
        ui_sh = bfs_dir / "bfs2-ui.sh"
        ui_sh.write_text(
            f'#!/bin/bash\nsource "{bfs_dir}/.venv/bin/activate"\nbfs-ui\n',
        )
        ui_sh.chmod(0o755)
        self.log(f"  Created: {ui_sh}")

        # Desktop file
        desktop = bfs_dir / "BFS2.desktop"
        desktop.write_text(
            "[Desktop Entry]\n"
            "Type=Application\n"
            f"Name=BFS2\n"
            f"Exec=bash -c 'source \"{bfs_dir}/.venv/bin/activate\" && bfs-ui'\n"
            "Terminal=false\n"
            "Categories=Science;Education;\n",
        )
        self.log(f"  Created: {desktop}")

    def _step_verify(self):
        bfs_dir = self.install_dir / "BFS"
        if IS_WINDOWS:
            python = str(bfs_dir / ".venv" / "Scripts" / "python.exe")
        else:
            python = str(bfs_dir / ".venv" / "bin" / "python")

        verify_script = (
            "import sys; "
            "print(f'  Python: {sys.version}'); "
            "import bfs2; print('  bfs2: OK'); "
            "import numpy; print('  numpy: OK'); "
            "import cellpose; print('  cellpose: OK'); "
            "print('  All core imports verified!')"
        )
        result = _run([python, "-c", verify_script], cwd=bfs_dir, log_fn=self.log)
        if result.returncode != 0:
            self.log("  WARNING: Verification had errors (non-fatal)")

    def _print_summary(self):
        bfs_dir = self.install_dir / "BFS"
        self.log(f"\n  Install location: {bfs_dir}")
        self.log(f"  Python version:   {self.python_version}")
        self.log(f"  GPU support:      {'Yes' if self.gpu else 'No'}")
        self.log(f"  CP3 denoising:    {'Yes' if self.install_cp3 else 'No'}")
        self.log(f"  Dev tools:        {'Yes' if self.dev else 'No'}")
        if IS_WINDOWS:
            self.log(f"\n  To launch UI:  double-click {bfs_dir / 'bfs2-ui.bat'}")
            self.log(f"  To use CLI:    run {bfs_dir / 'bfs2-cli.bat'} --help")
        else:
            self.log(f"\n  To launch UI:  {bfs_dir / 'bfs2-ui.sh'}")
            self.log(f"  To use CLI:    {bfs_dir / 'bfs2-cli.sh'} --help")


# ---------------------------------------------------------------------------
# GUI (tkinter)
# ---------------------------------------------------------------------------
class InstallerGUI:
    """Tkinter-based installer GUI."""

    def __init__(self):
        self.root = tk.Tk()
        self.root.title(f"{APP_NAME} Installer")
        self.root.geometry("700x600")
        self.root.resizable(True, True)

        self._install_running = False
        self._build_ui()

    def _build_ui(self):
        root = self.root

        # Title
        title = ttk.Label(root, text=f"{APP_NAME} Installer", font=("", 16, "bold"))
        title.pack(pady=(15, 5))

        version_text = BFS2_VERSION if BFS2_VERSION != "__VERSION__" else "dev"
        subtitle = ttk.Label(root, text=f"Version {version_text}")
        subtitle.pack(pady=(0, 15))

        # Options frame
        opts = ttk.LabelFrame(root, text="Installation Options", padding=10)
        opts.pack(fill="x", padx=20, pady=5)

        # Install directory
        dir_frame = ttk.Frame(opts)
        dir_frame.pack(fill="x", pady=3)
        ttk.Label(dir_frame, text="Install to:").pack(side="left")
        self.dir_var = tk.StringVar(value=self._default_install_dir())
        ttk.Entry(dir_frame, textvariable=self.dir_var, width=45).pack(side="left", padx=5)
        ttk.Button(dir_frame, text="Browse...", command=self._browse_dir).pack(side="left")

        # Python version
        py_frame = ttk.Frame(opts)
        py_frame.pack(fill="x", pady=3)
        ttk.Label(py_frame, text="Python version:").pack(side="left")
        self.py_var = tk.StringVar(value=DEFAULT_PYTHON)
        for v in PYTHON_VERSIONS:
            ttk.Radiobutton(py_frame, text=v, variable=self.py_var, value=v).pack(side="left", padx=10)

        # Checkboxes
        self.gpu_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(opts, text="GPU support (NVIDIA CUDA)", variable=self.gpu_var).pack(anchor="w", pady=2)

        self.cp3_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(opts, text="CP3 denoising environment (Cellpose 3)", variable=self.cp3_var).pack(
            anchor="w", pady=2
        )

        self.dev_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(opts, text="Development tools (pytest, ruff, mypy)", variable=self.dev_var).pack(
            anchor="w", pady=2
        )

        # Log output
        log_frame = ttk.LabelFrame(root, text="Installation Log", padding=5)
        log_frame.pack(fill="both", expand=True, padx=20, pady=10)

        self.log_text = scrolledtext.ScrolledText(log_frame, height=15, font=("Consolas", 9))
        self.log_text.pack(fill="both", expand=True)

        # Buttons
        btn_frame = ttk.Frame(root)
        btn_frame.pack(fill="x", padx=20, pady=(0, 15))

        self.install_btn = ttk.Button(btn_frame, text="Install", command=self._start_install)
        self.install_btn.pack(side="right", padx=5)

        self.quit_btn = ttk.Button(btn_frame, text="Quit", command=self._quit)
        self.quit_btn.pack(side="right", padx=5)

    def _default_install_dir(self) -> str:
        return str(Path.home() / "BFS2")

    def _browse_dir(self):
        d = filedialog.askdirectory(title="Select Installation Directory")
        if d:
            self.dir_var.set(d)

    def _log(self, msg: str):
        self.log_text.insert("end", msg + "\n")
        self.log_text.see("end")
        self.root.update_idletasks()

    def _log_threadsafe(self, msg: str):
        self.root.after(0, self._log, msg)

    def _start_install(self):
        if self._install_running:
            return

        self._install_running = True
        self.install_btn.configure(state="disabled")
        self.log_text.delete("1.0", "end")

        installer = BFS2Installer(
            install_dir=self.dir_var.get(),
            python_version=self.py_var.get(),
            gpu=self.gpu_var.get(),
            install_cp3=self.cp3_var.get(),
            dev=self.dev_var.get(),
            log_fn=self._log_threadsafe,
        )

        def _run_install():
            success = installer.run_all()
            self.root.after(0, self._install_done, success)

        thread = threading.Thread(target=_run_install, daemon=True)
        thread.start()

    def _install_done(self, success: bool):
        self._install_running = False
        self.install_btn.configure(state="normal")
        if success:
            messagebox.showinfo("Success", "BFS2 installed successfully!")
        else:
            messagebox.showerror("Error", "Installation failed. Check the log for details.")

    def _quit(self):
        if self._install_running:
            if not messagebox.askyesno("Confirm", "Installation in progress. Quit anyway?"):
                return
        self.root.destroy()

    def run(self):
        self.root.mainloop()


# ---------------------------------------------------------------------------
# CLI mode
# ---------------------------------------------------------------------------
def cli_main():
    parser = argparse.ArgumentParser(description=f"{APP_NAME} Installer")
    parser.add_argument(
        "--install-dir",
        default=str(Path.home() / "BFS2"),
        help="Installation directory (default: ~/BFS2)",
    )
    parser.add_argument(
        "--python",
        default=DEFAULT_PYTHON,
        choices=PYTHON_VERSIONS,
        help=f"Python version (default: {DEFAULT_PYTHON})",
    )
    parser.add_argument("--no-gpu", action="store_true", help="Skip GPU/CUDA dependencies")
    parser.add_argument("--no-cp3", action="store_true", help="Skip CP3 denoising environment")
    parser.add_argument("--dev", action="store_true", help="Include development tools")
    parser.add_argument("--no-gui", action="store_true", help="Run in CLI mode (no GUI)")

    args = parser.parse_args()

    installer = BFS2Installer(
        install_dir=args.install_dir,
        python_version=args.python,
        gpu=not args.no_gpu,
        install_cp3=not args.no_cp3,
        dev=args.dev,
    )
    success = installer.run_all()
    sys.exit(0 if success else 1)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main():
    # If --no-gui flag is present, use CLI mode
    if "--no-gui" in sys.argv:
        cli_main()
        return

    # Try GUI, fall back to CLI
    try:
        gui = InstallerGUI()
        gui.run()
    except tk.TclError:
        print("No display available. Falling back to CLI mode.")
        print("Use --no-gui flag to skip this message.\n")
        cli_main()


if __name__ == "__main__":
    main()
