# AGENTS.md

The authoritative project guide (conventions, architecture, PR workflow, common
commands, testing markers) lives in `CLAUDE.md` at the repo root. Read it first —
it is the single source of truth and is shared by Claude Code and Cursor. Do not
duplicate its content here.

This file only adds Cursor Cloud–specific operating notes that are not obvious
from `CLAUDE.md`.

## Cursor Cloud specific instructions

### Services / how to run
BFS2 is a single Python product exposed through interchangeable front-ends over
the same in-process engine (`bfs2.api`). For end-to-end work, run **one** of:

- **Streamlit GUI (primary, port 8501):** `streamlit run BFS.py` — interactive
  pipeline (Load Data → Preprocess → Segment → Features → Track → Postprocess).
- **Headless CLI:** `bfs ...` (e.g. `bfs info`, `bfs pipeline <file> --stages ...`,
  `bfs batch <params.csv> <files.csv> --stages ... --output-dir <proj>`). See
  `README.md` / `docs/cli.md` for the full command set.

Optional add-ons: FastAPI REST API (`bfs service --port 8000`, needs the
`fastapi` extra) and the in-process napari viewer (needs a display + Qt).

Standard lint/test/build commands are already documented in `CLAUDE.md`
("Common Commands") and `pyproject.toml` — use those (`ruff check bfs2/ tests/`,
`mypy bfs2/`, `pytest -m "not slow and not gpu"`).

### Non-obvious caveats
- **Python 3.13+ is required** (`pyproject.toml` `requires-python = ">=3.13"`;
  CI tests 3.13). The base cloud image historically ships only Python 3.12, so
  the environment provisions 3.13 via `uv` into a project `.venv`. Run tools from
  that venv (`.venv/bin/streamlit`, `.venv/bin/pytest`, `.venv/bin/bfs`) or
  activate it (`source .venv/bin/activate`).
- **No GPU on the cloud VM.** All GPU paths have CPU fallbacks
  (`xp = get_array_module()` returns numpy). Run the CLI with `--no-gpu` and
  expect `@pytest.mark.gpu` tests to skip. `cellpose` pulls a CPU build of
  `torch` from PyPI when the `gpu` extra is not installed — do **not** install
  `bfs2[gpu]` here (its `torch==...+cu134` / `cupy-cuda13x` wheels need an NVIDIA
  GPU + driver).
- **napari visualization needs system Qt/GL libraries** (`pyqt6` →
  `libgl1`, `libegl1`, `libxkbcommon0`, `libdbus-1-3`, etc.). The Streamlit GUI
  and CLI core do not require a live napari window; only the in-app "Visualize"
  page launches napari. Skip napari-dependent flows if those system libs are
  absent.
- **CP3 denoising is a separate conda env (`bfs2-cp3`) invoked as a subprocess**
  and is optional — only the denoising preprocessing step needs it. The rest of
  the pipeline runs in the single main environment.

### Network egress (critical gotcha)
The cloud agent's runtime egress is firewalled to an allowlist (observed: only
`github.com` / `api.github.com`). PyPI (`pypi.org`, `files.pythonhosted.org`),
the PyTorch wheel CDN (`download.pytorch.org`), `astral.sh`, GitHub release-asset
CDNs (`objects.githubusercontent.com`), conda, and Ubuntu apt mirrors are all
blocked. Dependency installation (the update/install step that bootstraps `uv` +
Python 3.13 and runs `uv pip install -e ".[dev]"`) therefore only succeeds in a
phase that has broader internet access. If `pip`/`uv`/`curl` fail with TLS
resets to these hosts, it is this egress restriction — not a code or config bug.
Ask the maintainer to allow the package-registry domains for the cloud agent.
