# Installation Guide

Complete installation instructions for BFS2, including dual environment setup for Cellpose 3 and Cellpose 4.

## System Requirements

### Minimum Requirements
- **OS:** Windows 10/11 or Linux (Ubuntu 20.04+)
- **Python:** 3.13 (recommended), 3.14, or 3.14t (free-threaded, experimental)
- **RAM:** 32GB minimum
- **Disk Space:** 10GB for environments and dependencies

### Recommended Requirements
- **RAM:** 32GB (for large 3D datasets)
- **GPU:** NVIDIA GPU with 6GB+ VRAM (for GPU acceleration)
- **CUDA:** 13.x drivers (for GPU support)
- **Disk Space:** 50GB+ (for data and outputs)

### GPU Requirements (Optional but Recommended)
- NVIDIA GPU with compute capability ≥ 6.0 (Pascal or newer)
- CUDA 13.x drivers installed
- At least 6GB VRAM (8GB+ recommended for large volumes)

To check GPU compatibility:
```bash
nvidia-smi
```

### Windows Build Tools (manual / conda installs only, Python 3.13 / 3.14)

> **Using the standalone installer (recommended, see below)? Skip this — no Build
> Tools needed.** The installer automatically downloads prebuilt `mahotas` wheels
> for Python 3.13/3.14, so it never compiles anything. This section applies only to
> the **install scripts** and **conda** paths.

When installing **manually** on Windows with Python 3.13 or 3.14, some dependencies
(e.g. `mahotas`, pulled in transitively by `cp_measure`) may have no prebuilt wheel and
get **compiled from source**, which requires a C++ compiler. Without it, installation
fails with:

```text
error: Microsoft Visual C++ 14.0 or greater is required.
```

Install the **[Microsoft C++ Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/)**
and, in the installer, check the **"Desktop development with C++"** workload (this provides
MSVC v14.x and the Windows SDK). After installing, **close and reopen your terminal** so the
toolchain is detected, then re-run the BFS2 installer or install script.

> **Tip:** Use the **standalone installer** to avoid the compile step entirely — it
> downloads prebuilt wheels for these dependencies. Python 3.12 is no longer an option for
> the main BFS2 environment (`requires-python` is `>=3.13`). The separate Cellpose 3
> denoising environment is a different interpreter: the **conda** route pins Python 3.12
> (`environment-cp3.yml`, and the manual steps below), while `install.ps1`/`install.sh`
> build `.venv-cp3` from whichever interpreter the main env resolved, minus free-threading.
> On Linux/macOS a system compiler (`build-essential` / Xcode CLT) covers this.

---

## Installation Overview

BFS2 uses Cellpose 4 for nuclei/cell segmentation and Nellie for structure/organelle segmentation (both can run together). Optionally, Cellpose 3 can be used for denoising. Because CP3 and CP4 have conflicting dependencies, denoising requires a **separate Python environment** that BFS2 calls as a subprocess. Nellie is included as a core dependency and requires no separate environment.

```mermaid
graph LR
    A[BFS2 Installation] --> B[Environment 1: CP3]
    A --> C[Environment 2: Main]
    B --> D[Cellpose 3<br/>Denoising Only]
    C --> E[Cellpose 4<br/>Main Pipeline + GUI]

    style B fill:#FFE4B5
    style C fill:#90EE90
```

---

## Standalone Installer (Recommended)

Download and run the BFS2 installer — no Python, Git, or command line experience needed.

| Platform | Download |
|----------|----------|
| **Windows** | [BFS2-Installer.exe](https://github.com/AllenCell/biofile-segmentation/releases/latest/download/BFS2-Installer.exe) |
| **Linux** | [BFS2-Installer](https://github.com/AllenCell/biofile-segmentation/releases/latest/download/BFS2-Installer) |

> ### Windows: unblock the download if the build is unsigned
>
> Windows tags every download with **mark-of-the-web**. For a binary that is not
> code-signed, SmartScreen then blocks the launch — and double-clicking it does
> **nothing at all**, no window and no error dialog, because Explorer swallows the
> error code SmartScreen returns.
>
> Check whether this build is signed:
>
> ```powershell
> Get-AuthenticodeSignature "$HOME\Downloads\BFS2-Installer.exe" |
>   Select-Object Status, SignerCertificate
> ```
>
> Act on the `Status` it reports:
>
> - **`NotSigned`** — expected while builds are unsigned. Unblock it:
>
>   ```powershell
>   Unblock-File "$HOME\Downloads\BFS2-Installer.exe"
>   ```
>
> - **`Valid`** — run it directly. Note this only means the signature is intact and
>   matches the file; it is not by itself proof that the certificate is trusted here.
> - **`HashMismatch`, `NotTrusted`, `UnknownError`, `NotSupportedFileFormat`,
>   `Incompatible`** — do **not** unblock. `Unblock-File` only strips
>   `Zone.Identifier`; it cannot repair a signature or establish trust. Re-download
>   from the release page, and if the status persists, stop and investigate.
>
> or right-click the file → **Properties** → tick **Unblock** → **OK**. Then run it
> normally. If SmartScreen still shows a warning, click **More info** → **Run anyway**.
>
> While builds are unsigned this recurs for **every new build** you download —
> mark-of-the-web travels with the file. See
> [Code Signing and SmartScreen](code-signing.md) for the diagnosis steps,
> and for what to check if unblocking does not help (an enterprise WDAC/AppLocker
> policy behaves differently).

The installer provides a GUI where you choose:
- **Install location**
- **Python version** (3.13 recommended, or 3.14 / 3.14t)
- **GPU support** (NVIDIA CUDA)
- **CP3 denoising** (Cellpose 3 in a separate environment)

It automatically downloads `uv`, clones BFS2, creates both `.venv` (main) and `.venv-cp3` (denoising) environments, and creates launch scripts.

On GPU installs it also adds the TensorRT stack after the main resolve: `onnx`,
`tensorrt` 11.1 and `torch-tensorrt` 2.14 in `.venv` (PyTorch 2.14.1), and `onnx` +
`tensorrt` in `.venv-cp3` for TensorRT denoising. On Windows it adds `triton-windows`
3.8 for the main environment. These steps are non-fatal: if one fails, inference falls
back to plain PyTorch at runtime.

TensorRT is on by default for Cellpose segmentation (`seg_use_tensorrt`), Cellpose 3
denoising (`denoise_use_tensorrt`) and label-free prediction (`label_free_backend=tensorrt`).
Where it cannot run (a CPU-only install, macOS, no `tensorrt` in the environment, or an
engine build that fails) the run continues on PyTorch and logs the reason once at WARNING;
a model placed on the CPU skips TensorRT with an INFO note. CPU-only installs do not get
the TensorRT stack.

After installation, use the generated launchers:
- **Windows**: **BFS2** in the Start Menu or on the Desktop (GUI, opens in its own Edge/Chrome app window), or **BFS2 Command Line** in the Start Menu (CLI). `bfs2-ui.bat` and `bfs2-cli.bat --help` still work. Remove BFS2 from **Settings > Apps > BFS2 > Uninstall**.
- **Linux**: `./bfs2-ui.sh` (GUI) or `./bfs2-cli.sh --help` (CLI)

> **CLI mode**: Run the installer without a GUI: `./BFS2-Installer --no-gui --python 3.13 --install-dir ~/BFS2`

---

## Optional: Zeiss CZI plugin support

**Most CZI work needs nothing extra.** BFS2 reads `.czi` through `pylibczirw`
(LGPLv3), which is installed by default. Preprocessing and extraction, metadata,
the Load Data crop preview, black-reference projection, and filelist generation
all work out of the box on local files, `http(s)://` URLs and `s3://` URLs.
An `s3://` CZI is handed to libCZI as a presigned `https://` URL (see
[Reading CZI from s3://](#reading-czi-from-s3) below).

Converting a `.czi` to OME-Zarr (Postprocessing page, or `bfs postprocess`) needs
nothing extra either: it reads through `pylibczirw` as well.

The stages after extraction (denoise, segmentation, tracking, features) read the
extracted TIFFs, not the `.czi`, so they need nothing extra either.

You need the `czi` extra only where BFS2 still opens a `.czi` through BioIO,
which has no other plugin for it:

- **A CZI on a cloud scheme libCZI cannot stream**, such as `gs://` or `az://`.
  Local paths, `http(s)://` and `s3://` do not need it.
- **A `.czi` passed straight to feature extraction as the raw input**:
  `scripts/measure_features.py --raw experiment.czi`, or `RawReader` from
  `bfs2.features`. The pipeline's Features stage reads the extracted TIFFs and
  does not need it.
- **A `.czi` bead image for channel alignment** (`bfs align`, or bead alignment
  on the Preprocessing page).
- **`run_pixel_offset_subtraction` (Python API) pointed at raw `.czi` files.**
  The pipeline's fixed-offset black reference runs on the extracted TIFFs and
  does not need it.

One more case degrades rather than fails: with a `.czi` **black-reference file**,
the projection, sensor metrics and subtraction still work, but the column-profile
QC is skipped with a `Column profile analysis failed` warning.

### Reading CZI from s3://

libCZI streams local paths and `http(s)` URLs only, so BFS2 translates
`s3://bucket/key` into an `https://` URL at the moment it opens the file:

- **Credentials** come from the standard AWS chain (environment variables,
  `~/.aws`, `AWS_PROFILE`, a role) — the same ones BFS2 uses for `s3://` ND2.
  With none configured, the object is read anonymously through a plain
  unsigned URL, which works for public buckets. `AWS_ENDPOINT_URL` and a
  configured region are honoured; with no region set, the bucket's region is
  looked up once.
- **Expiry.** A signed URL is valid for **12 hours** and is reused by later
  opens of the same object for at most 6 hours (5 minutes with temporary/STS
  credentials, whose session can end sooner), so every open has hours of
  validity left. Extraction and OME-Zarr conversion open the file once per
  z-stack, so a job longer than that keeps getting fresh URLs. If a single
  read outlives its URL anyway, S3 refuses it as expired; BFS2 confirms that
  with S3, re-signs the URL once and retries the read. Any other error, or a
  second failure on the freshly signed URL, is raised as-is.
- **Credential hygiene.** Logs, errors and manifests show the `s3://` form;
  the signed URL, which carries credentials in its query string, is only ever
  passed to libCZI.
- `gs://` and other schemes are still not streamable by libCZI and need the
  extra.

### Licence warning — read before installing

The extra installs **`bioio-czi`**, which is **GPL-3.0** and pulls in
**`aicspylibczi`** (also GPL-3.0, with no linking exception). BFS2 itself is
BSD-3-Clause. Adding these to your installation means **that installation now
contains GPL-3.0 code**, and you can no longer redistribute it as BSD-3 alone.
This is why the installer does not offer it as a checkbox — the decision is
yours to make deliberately, per machine.

Installing it locally to analyse your own data is fine. Shipping or sharing an
environment that has it is what triggers the GPL obligations.

### Adding it to an installer-based install

The installer puts everything under your chosen install directory (default
`~/BFS2`), with the repository in `BFS/` and the environment in `BFS/.venv/`.

**Windows** — run the CLI launcher with no arguments; it activates the
environment and drops you into a shell:

```bat
%USERPROFILE%\BFS2\BFS\bfs2-cli.bat
```

Then, at the prompt it opens:

```bat
pip install "bioio-czi>=2.6"
```

Or in one step, without opening the shell:

```bat
"%USERPROFILE%\BFS2\BFS\.venv\Scripts\python.exe" -m pip install "bioio-czi>=2.6"
```

**Linux/WSL** — `bfs2-cli.sh` forwards straight to `bfs`, so call the
environment's Python directly:

```bash
~/BFS2/BFS/.venv/bin/python -m pip install "bioio-czi>=2.6"
```

Replace `~/BFS2` / `%USERPROFILE%\BFS2` if you chose a different install
location.

### Adding it to a source or conda install

From a repository checkout, with the environment active. BFS2 is not published
to PyPI, so install the extra from the local project — run this at the
repository root:

```bash
pip install ".[czi]"
```

### Verify

```bash
# Windows: "%USERPROFILE%\BFS2\BFS\.venv\Scripts\python.exe" -c "..."
~/BFS2/BFS/.venv/bin/python -c "import bioio_czi; print(bioio_czi.__version__)"
```

### Removing it

```bash
~/BFS2/BFS/.venv/bin/python -m pip uninstall -y bioio-czi aicspylibczi
```

Extraction, metadata, crop preview, black-reference projection, filelist
generation and OME-Zarr conversion of a CZI on local files, `http(s)://` and
`s3://` keep working afterwards. Only the cases listed at the top of this
section stop working (or, for black-reference QC, degrade).

---

## What formats can my install read?

```bash
bfs formats
```

This prints the formats BFS2 reads natively, the plugin-backed formats split by
whether the plugin is installed, and the exact `pip install` command to enable
each missing one.

Read out of the box (no extra needed): **ND2, CZI, OME-TIFF, TIFF, Zeiss LSM,
folder-of-TIFFs, OME-Zarr/Zarr, DeltaVision `.dv`/`.r3d`**.

Two caveats on that list:

- **CZI** is read by BFS2's own reader (`bfs2/io/czi_reader.py`, built on LGPL
  pylibczirw), which covers local paths, `http(s)` URLs and `s3://` URLs — that
  is why no extra is needed. OME-Zarr conversion of a `.czi` reads through
  pylibczirw too. The opt-in `bfs2[czi]` extra is needed only for the few paths
  that still open a `.czi` through BioIO: `gs://`/`az://` URLs, a `.czi` given
  directly as feature-extraction raw input, a `.czi` bead image for channel
  alignment, and `run_pixel_offset_subtraction` on raw `.czi` files (see
  [Optional: Zeiss CZI plugin support](#optional-zeiss-czi-plugin-support)).
- **Leica LIF** needs `bfs2[lif]` (see below). It is not in the default install.

## Optional: Leica LIF plugin support

```bash
~/BFS2/BFS/.venv/bin/python -m pip install "bfs2[lif]"
```

### Licence warning — read before installing

`bioio-lif` is MIT, but it requires **`readlif`, which is GPLv3**. BFS2 is
BSD-3-Clause, so installing this extra means **that installation now contains
GPL-3.0 code** and can no longer be redistributed as BSD-3 alone. The transitive
dependency is what matters here, not the plugin's own licence. Same practical
rule as the CZI extra: installing it locally to analyse your own data is fine;
shipping or sharing an environment that has it is what triggers the obligations.

### Removing it

```bash
~/BFS2/BFS/.venv/bin/python -m pip uninstall -y bioio-lif readlif
```

## Optional: 3i Slidebook (`.sldy`) support

```bash
~/BFS2/BFS/.venv/bin/python -m pip install "bfs2[sldy]"
```

MIT-licensed, no licence implications. It is opt-in only because it installs
from a git commit rather than PyPI: the released `bioio-sldy` still caps
`numpy<2` while BFS2 requires `numpy>=2.4`. That cap is stale — upstream already
split the constraint per Python version but has not cut a release. **Requires
`git` on PATH at install time.**

## Optional: Bio-Formats plugin support

Adds roughly 30 further microscope formats: Olympus (`.oir`, `.oib`, `.oif`,
`.vsi`), Zeiss `.zvi`, Imaris `.ims`, SlideBook `.sld`, MetaMorph `.stk`/`.nd`,
Hamamatsu `.ndpi`, Aperio `.svs`, Gatan `.dm3`/`.dm4`, PerkinElmer `.flex`, and
more.

### Licence warning — read before installing

The extra installs **`bioio-bioformats`**, which pulls **`bffile`
(GPL-2.0-or-later)** and the **Bio-Formats Java artifacts (GPL-2.0)**. BFS2
itself is BSD-3-Clause. Adding these means **that installation now contains GPL
code**, and you can no longer redistribute it as BSD-3 alone. Same reasoning as
the CZI extra above: installing it locally to analyse your own data is fine;
shipping or sharing an environment that has it is what triggers the GPL
obligations.

### Runtime cost

Bio-Formats runs on the JVM. On first use it downloads a Java runtime (via
`cjdk`) and the Bio-Formats jars (via `scyjava`/Maven), so **the first read
needs network access**, and every read afterwards pays JVM startup. Nothing
else in BFS2 requires Java.

### Installing it

```bash
# Windows: "%USERPROFILE%\BFS2\BFS\.venv\Scripts\python.exe" -m pip install "bfs2[bioformats]"
~/BFS2/BFS/.venv/bin/python -m pip install "bfs2[bioformats]"
```

### Verify

```bash
~/BFS2/BFS/.venv/bin/python -m bfs2.cli formats
```

The Bio-Formats extensions should move from the "NOT installed" list to the
installed one.

### Removing it

```bash
~/BFS2/BFS/.venv/bin/python -m pip uninstall -y bioio-bioformats bffile scyjava cjdk
```

BFS2's native ND2/CZI/TIFF/OME-Zarr paths are unaffected — they never route
through Bio-Formats even while it is installed.

---

## Install Scripts (Alternative)

If you prefer using the shell-based install scripts (requires Git):

### Windows
```powershell
git clone https://github.com/AllenCell/biofile-segmentation.git
cd BFS
.\install\install.bat
```

### Linux/WSL
```bash
git clone https://github.com/AllenCell/biofile-segmentation.git
cd BFS
chmod +x install/install.sh
./install/install.sh
```

The install scripts will:
1. Download and install `uv` (fast Python package manager)
2. Download Python (your choice of 3.13, 3.14, or 3.14t)
3. Create `.venv` with all BFS2 dependencies (Cellpose 4, PyTorch, etc.)
4. Optionally create `.venv-cp3` for Cellpose 3 denoising
5. Configure GPU support if selected

#### Install Script Options

| Option | Windows | Linux | Description |
|--------|---------|-------|-------------|
| Specific Python | `.\install\install.ps1 -PythonVersion 3.13` | `./install/install.sh --python 3.13` | Choose Python version |
| CPU only | `.\install\install.ps1 -NoGpu` | `./install/install.sh --no-gpu` | Skip GPU support |
| Non-interactive | `.\install\install.ps1 -NoPrompt` | `./install/install.sh --no-prompt` | Use defaults (CI/CD) |
| With dev tools | `.\install\install.ps1 -Dev` | `./install/install.sh --dev` | Include testing tools |
| No CP3 env | `.\install\install.ps1 -NoCp3` | `./install/install.sh --no-cp3` | Skip the Cellpose 3 denoising environment |

#### Launching After Install Script

```bash
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
bfs2-ui

# Linux/WSL
source .venv/bin/activate
bfs2-ui
```

### Verify Installation

```bash
# Activate (Windows PowerShell)
.\.venv\Scripts\Activate.ps1

# Activate (Linux/Mac)
source .venv/bin/activate

# Check BFS2 imports
python -c "from bfs2.preprocessing import crop, denoise; print('BFS2 imports successful')"

# Check Cellpose 4
python -c "import cellpose; print(f'Cellpose version: {cellpose.__version__}')"

# Check Nellie (alternative segmentation backend)
python -c "import nellie; print(f'Nellie version: {nellie.__version__}')"

# Check GPU (if GPU install)
python -c "import torch; print(f'GPU available: {torch.cuda.is_available()}')"
```

### Run Tests (Optional)

```bash
pytest -m "unit and not slow" -v
```

---

## Alternative: Conda Installation

For labs already standardized on conda/mamba. Conda provides platform-specific packages (PyQt, NumPy with optimized BLAS). All other Python dependencies — including **PyTorch** — are installed via `pip` inside the conda environment, because PyTorch upstream dropped conda packaging after 2.5.1 and only ships newer builds (≥2.6) to its own wheel index. Don't be alarmed when `conda list` shows no `pytorch`; check `pip list` instead.

Two GPU YAMLs are provided:

- `environment-bfs2-gpu.yml` — **default**, CUDA 13.2 + torch 2.14.1, requires NVIDIA driver R580+
- `environment-bfs2-gpu-cu130.yml` — fallback for R570–R579 drivers, CUDA 13.0 + torch 2.14.1 (cu130 ships 2.14.x too, so both paths are on the same version)

### Step 1: Install Conda/Mamba

If you don't have conda installed:

**Option A: Miniconda (Minimal)**
```bash
# Download and install from:
# https://docs.conda.io/en/latest/miniconda.html
```

**Option B: Mambaforge (Faster, Recommended)**
```bash
# Download and install from:
# https://github.com/conda-forge/miniforge#mambaforge
```

### Step 2: Clone Repository

```bash
git clone https://github.com/AllenCell/biofile-segmentation.git
cd BFS
```

### Step 3: Create Environments

**Main BFS2 environment (GPU-enabled, CUDA 13.2 — driver R580+):**
```bash
conda env create -f install/environments/environment-bfs2-gpu.yml
conda activate bfs2-gpu
```

**OR Main BFS2 environment (GPU, CUDA 13.0 fallback — driver R570–R579):**
```bash
conda env create -f install/environments/environment-bfs2-gpu-cu130.yml
conda activate bfs2-gpu-cu130
```

**OR Main BFS2 environment (CPU-only):**
```bash
conda env create -f install/environments/environment-bfs2.yml
conda activate bfs2
```

**Then, whichever main environment you chose, add Nellie (organelle segmentation):**
```bash
# Run with the main environment activated (bfs2, bfs2-gpu, or bfs2-gpu-cu130).
# Installed separately without its GUI deps, which would otherwise pull GPL-3.0
# PyQt6 into this BSD-3 install. Skip if you don't use organelle segmentation.
pip install --no-deps "nellie>=1.0.3"
```

**Cellpose 3 environment (for denoising):**
```bash
conda env create -f install/environments/environment-cp3.yml
```

!!! note "Conda environments download centrosome from a BFS2 release"
    centrosome 1.3.3 caps `pillow<12` on PyPI, and a conda environment's pip
    section cannot override that, so resolving it from PyPI would pin Pillow
    11.x (roughly 25 open advisories: PYSEC-2026-165, -2249..-2257, -2874,
    -3451..-3496). On x86-64 Linux and Windows the environment files therefore
    install centrosome from the
    [`centrosome-wheels-v1.3.3-pillow12`](https://github.com/derekthirstrup/bfs2-wheels/releases/tag/centrosome-wheels-v1.3.3-pillow12)
    release, the same SHA256-pinned wheels the installers use, with the bound
    removed, and require `pillow>=12.3.0`. `conda env create` needs that release
    to be reachable.

    On other platforms (macOS, aarch64) no such wheel is published, so centrosome
    comes from PyPI and Pillow stays on 11.x. To upgrade there, accept the
    unsatisfied centrosome constraint:

    ```bash
    pip install --no-deps --upgrade "pillow>=12.3.0"
    ```

### Step 4: Verify Installation

```bash
# Activate main environment
conda activate bfs2

# Check BFS2 imports
python -c "from bfs2.preprocessing import crop, denoise; print('BFS2 imports successful')"

# Check Cellpose 4
python -c "import cellpose; print(f'Cellpose version: {cellpose.__version__}')"

# Check GPU (if using GPU environment)
python -c "import torch; print(f'GPU available: {torch.cuda.is_available()}')"
```

**Expected output:**
```
BFS2 imports successful
Cellpose version: 4.1.1
GPU available: True  # (if using GPU environment)
```

### Step 5: Run Tests (Optional)

```bash
# Quick test to verify setup
pytest -m "unit and not slow" -v
```

---

## Detailed Installation

### Method 1: Using Environment Files (Recommended)

This method uses the provided YAML files for reproducible installation.

#### 1.1 Main Environment (CPU)

```bash
# Create environment
conda env create -f install/environments/environment-bfs2.yml

# Activate
conda activate bfs2

# Verify
python -c "import cellpose; print(cellpose.__version__)"
# Expected: 4.0.7 or higher
```

#### 1.2 Main Environment (GPU)

```bash
# Ensure CUDA 13.x drivers are installed
nvidia-smi

# Create GPU environment (CUDA 13.2 default — needs driver R580+)
conda env create -f install/environments/environment-bfs2-gpu.yml

# OR for driver R570–R579 (CUDA 13.0 fallback, same torch 2.14.1):
# conda env create -f install/environments/environment-bfs2-gpu-cu130.yml

# Activate (use the env name that matches the YAML you created)
conda activate bfs2-gpu
# OR for the fallback:
# conda activate bfs2-gpu-cu130

# Verify GPU
python -c "import torch; print(torch.cuda.is_available())"
# Expected: True

python -c "import cupy; print(cupy.cuda.runtime.getDeviceCount())"
# Expected: 1 (or number of GPUs)
```

#### 1.3 Cellpose 3 Environment

```bash
# Create CP3 environment
conda env create -f install/environments/environment-cp3.yml

# Activate
conda activate bfs2-cp3

# Verify
python -c "import cellpose; print(cellpose.__version__)"
# Expected: 3.1.x
```

### Method 2: Manual Installation

If you need to customize the installation:

#### 2.1 Main Environment (Manual)

```bash
# Create base environment
conda create -n bfs2 python=3.13 -y
conda activate bfs2

# Install PyTorch — via pip (PyTorch dropped conda packaging after 2.5.1).
# CPU build:
pip3 install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cpu

# OR GPU build (CUDA 13.2 — default, needs NVIDIA driver R580+)
pip3 install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu132
# Fallback (CUDA 13.0, R570–R579 drivers — same torch version):
# pip3 install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130

# Install uv for fast package management
pip install uv

# Install core dependencies
uv pip install --system -r install/requirements/requirements.txt

# Install GPU dependencies (if GPU environment)
uv pip install --system -r install/requirements/requirements-gpu.txt

# Install optional extras as needed
uv pip install --system -e ".[features,logging,pydantic,fastapi,analytics]"
```

#### 2.2 Cellpose 3 Environment (Manual)

```bash
# Create CP3 environment.
# Python 3.12, NOT 3.13+: Cellpose 3 caps numpy<2.1, and numpy 2.0.2 (the newest
# release under that cap) ships no cp313 wheel, so 3.13+ forces a from-source
# numpy build that fails on Windows. Matches install/environments/environment-cp3.yml.
conda create -n bfs2-cp3 python=3.12 -y
conda activate bfs2-cp3

# Install PyTorch
conda install pytorch torchvision -c pytorch

# Install uv for fast package management
pip install uv

# Install Cellpose 3
uv pip install --system "cellpose>=3.1,<4.0"

# Install minimal dependencies
uv pip install --system numpy scipy scikit-image tifffile bioio bioio-nd2 pylibczirw tqdm psutil
```

---

## Development Installation

For contributing to BFS2:

```bash
# Clone repository
git clone https://github.com/AllenCell/biofile-segmentation.git
cd BFS

# Create environment
conda env create -f install/environments/environment-bfs2.yml
conda activate bfs2

# Install uv for fast package management
pip install uv

# Install development dependencies
uv pip install --system -r install/requirements/requirements-dev.txt

# Install BFS2 in editable mode
uv pip install --system -e .


# Verify development setup
pytest -m "unit and not slow"
ruff check bfs2/
```

> **Note:** The conda environment files install BFS2 in editable mode via
> `pip install -e ".[extras]"`, which reads all dependencies from `pyproject.toml`.
> This means `pyproject.toml` is the single source of truth for package versions —
> no need to update multiple files when adding or changing dependencies.

---

## Platform-Specific Instructions

### Windows

**Prerequisites:**
- Visual Studio Build Tools (for some dependencies)
- CUDA 13.x drivers (for GPU support)

```bash
# Use Anaconda Prompt or PowerShell

# Create environments
conda env create -f install/environments/environment-bfs2.yml
conda env create -f install/environments/environment-cp3.yml

# Activate
conda activate bfs2
```

**Common Issues:**
- Long path errors: Enable long paths in Windows settings
- Permission errors: Run Anaconda Prompt as Administrator
- CUDA not found: Ensure CUDA_PATH environment variable is set

### macOS

**Prerequisites:**
- Xcode Command Line Tools
- Note: GPU support not available on macOS (no NVIDIA GPUs)

```bash
# Install Xcode tools
xcode-select --install

# Create CPU environment only
conda env create -f install/environments/environment-bfs2.yml
conda env create -f install/environments/environment-cp3.yml

# Activate
conda activate bfs2
```

**Common Issues:**
- SSL certificate errors: `conda config --set ssl_verify false`
- Qt platform errors: `pip install pyqt5`

### Linux (Ubuntu/Debian)

**Prerequisites:**
```bash
# Update system
sudo apt-get update

# Install build essentials
sudo apt-get install build-essential

# Install CUDA (for GPU support)
# Follow NVIDIA CUDA installation guide for your distribution
```

**Installation:**
```bash
# Create environments
conda env create -f install/environments/environment-bfs2-gpu.yml
conda env create -f install/environments/environment-cp3.yml

# Activate
conda activate bfs2-gpu
```

**Common Issues:**
- CUDA library errors: Check LD_LIBRARY_PATH includes CUDA libs
- Display errors: Set `export QT_QPA_PLATFORM=offscreen` for headless servers

---

## Verification and Testing

### Basic Verification

```bash
# Activate main environment
conda activate bfs2

# Test imports
python << EOF
from bfs2.preprocessing import crop, denoise, black_reference, z_attenuation
from bfs2.segmentation import segment
from bfs2.tracking import track
from bfs2.features import extract_features
print("All imports successful!")
EOF
```

### Run Test Suite

```bash
# Quick tests (2-3 minutes)
pytest -m "unit and not slow"

# Full tests (5-10 minutes)
pytest

# With coverage
pytest --cov=bfs2 --cov-report=html
```

### Test GPU Setup

```bash
# Activate GPU environment
conda activate bfs2-gpu

# Test PyTorch GPU
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}'); print(f'CUDA device: {torch.cuda.get_device_name(0)}')"

# Test CuPy GPU
python -c "import cupy as cp; x = cp.array([1, 2, 3]); print(f'CuPy array on GPU: {x.device}')"

# Test Cellpose GPU
python -c "from cellpose import core; print(f'Cellpose GPU enabled: {core.use_gpu()}')"
```

### Test Dual Environment Setup

```bash
# Test CP3 environment
conda activate bfs2-cp3
python -c "import cellpose; assert cellpose.__version__.startswith('3.'), 'Wrong Cellpose version!'; print('CP3 environment OK')"

# Test main environment
conda activate bfs2
python -c "import cellpose; assert cellpose.__version__.startswith('4.'), 'Wrong Cellpose version!'; print('BFS2 environment OK')"
```

---

## Troubleshooting

### Environment Creation Fails

**Error:** `ResolvePackageNotFound` or dependency conflicts

**Solution:**
```bash
# Clear conda cache
conda clean --all

# Update conda
conda update -n base conda

# Try with mamba (faster solver)
conda install mamba -n base
mamba env create -f install/environments/environment-bfs2.yml
```

### Import Errors

**Error:** `ModuleNotFoundError: No module named 'bfs2'`

**Solution:**
```bash
# Ensure you're in the correct environment
conda activate bfs2

# Install in editable mode
uv pip install --system -e .
```

### GPU Not Detected

**Error:** `torch.cuda.is_available()` returns `False`

**Solution:**
```bash
# Check NVIDIA drivers
nvidia-smi

# Check CUDA version
nvcc --version

# Reinstall PyTorch with correct CUDA version
# Default (R580+ drivers, Blackwell-optimized):
pip3 install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu132
# Or R570+ drivers (cu130 fallback):
# pip3 install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130
```

### Cellpose Version Conflicts

**Error:** Both CP3 and CP4 installed in same environment

**Solution:**
```bash
# DO NOT try to install both versions in one environment!
# Use separate environments:

# For denoising (CP3)
conda activate bfs2-cp3

# For main pipeline (CP4)
conda activate bfs2
```

### Out of Memory Errors

**Error:** CUDA out of memory during processing

**Solution:**
Lower `seg_batch_size` (default 32; 8 fits a 12 GB card) and keep
`seg_gpu_slots_per_device=1`. For volumes too large for memory, see
[troubleshooting.md](troubleshooting.md#system-runs-out-of-ram) (`seg_memfix`, `track_ooc`).

For more troubleshooting, see [troubleshooting.md](troubleshooting.md).

---

## Next Steps

After installation:

1. **Quick Start:** Follow [quickstart.md](quickstart.md) to run your first analysis
2. **Parameter Guide:** Read [BFS2_Parameter_Guide.md](BFS2_Parameter_Guide.md)
3. **Testing:** See [testing/running-tests.md](testing/running-tests.md)
4. **GUI Tutorial:** Launch with `bfs2-ui.bat` (Windows) or `./bfs2-ui.sh` (Linux), or `streamlit run BFS.py`

---

## Updating BFS2

To update to the latest version:

```bash
# Activate environment
conda activate bfs2

# Pull latest code
git pull origin main

# Update dependencies
conda env update -f install/environments/environment-bfs2.yml --prune

# Reinstall BFS2
uv pip install --system -e .

# Run tests to verify
pytest -m "unit and not slow"
```

> **Tip:** Since conda environments install via `-e ".[extras]"` from pyproject.toml,
> running `uv pip install -e "."` after `git pull` automatically picks up any
> dependency changes. No need to recreate the environment.

---

## Uninstalling

To completely remove BFS2:

```bash
# Remove environments
conda env remove -n bfs2
conda env remove -n bfs2-gpu
conda env remove -n bfs2-cp3

# Remove repository
rm -rf BFS/

# Clean conda cache
conda clean --all
```

---

## Support

If you encounter issues:
- Check [troubleshooting.md](troubleshooting.md)
- Search [GitHub Issues](https://github.com/AllenCell/biofile-segmentation/issues)
- Ask in [GitHub Discussions](https://github.com/AllenCell/biofile-segmentation/discussions)
- Contact the development team
