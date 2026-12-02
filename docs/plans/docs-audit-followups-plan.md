# Plan: fix the gaps found by the v2.36 docs audit (PR #810)

Six independent workstreams, each on its own branch and PR, so they can run in parallel.
Each owns its files outright, with two shared files edited in different sections:
`README.md` (Workstream 1: Docker; Workstream 3: Quick Python API Example) and
`install/bfs2_installer.py` (Workstream 5: the pywin32 block; Workstream 6: the PySide6 and
pylibCZIrw blocks). `pyproject.toml` is touched by Workstream 4 (a comment) and Workstream 6
(the `pylibczirw` pin), also in different places. Code file:line references are against
`origin/main` at `dc2f0bbd6` (2026-10-08); #810 changed no code, so they still hold.

## 0. Before starting

**Base branch.** PR #810 (the docs refresh) is merged as `58aa1c0`. Branch every
workstream from current `origin/main`.

**Rules every worker must follow** (from `CLAUDE.md`):

- Work in your own git worktree: `git worktree add <dir> -b <branch> origin/main`.
  Never run `git stash`: `refs/stash` is shared across worktrees. Never run
  `git checkout <ref> -- .`.
- The editable `bfs2` install may point at a different checkout. Run every
  `python -m pytest` / `python -c` from the worktree root, and assert once that
  `python -c "import bfs2; print(bfs2.__file__)"` points inside the worktree.
- Branch names: plain `<type>/<short-description>`, never a `claude/` prefix.
- PR titles: conventional (`fix(cli): ...`), and never a `!` before the colon (that cuts
  a major release).
- Every new test must fail on the pre-fix tree. Check that before you push, using a
  pre-fix worktree (`git worktree add <scratch> origin/main`).
- Before pushing, run:
  - `ruff check bfs2/ tests/`
  - `ruff format --check bfs2/ tests/`
  - `mypy bfs2/ --ignore-missing-imports --no-strict-optional`
  - `pytest -m "not slow and not gpu"` on the touched test files
- Every new function needs a unit test (Codecov patch gate).
- After editing `docs/workflows/*.md`, regenerate the HTML with
  `python scripts/build_workflow_html.py`. Commit the Markdown first and the HTML in a
  second commit: the HTML embeds the git log of its `.md`. The clone must not be shallow
  (`git fetch --unshallow`), or the changelog tables come out wrong.

---

## Workstream 1: TensorRT in the Docker images

**Branch:** `feat/docker-tensorrt`
**PR title:** `feat(docker): install the TensorRT stack in both image environments`
**Owns:** `Dockerfile`, `docs/docker-beaker.md`, `README.md` (Docker section only)

### Problem

`Dockerfile:100-107` installs `-e ".[headless,label-free]"` into `.venv`. Neither extra
includes `tensorrt` (`pyproject.toml` extra `tensorrt` = `onnx>=1.17`,
`tensorrt>=11.1,<11.2`, `torch-tensorrt>=2.14,<2.15`). `Dockerfile:129-134` installs only
`cellpose>=3.0,<4.0 numpy scipy packaging` into `.venv-cp3`. As a result,
`seg_use_tensorrt` and `denoise_use_tensorrt` silently run on PyTorch in every container.
Per `docs/performance-benchmark.md`, CP3 denoise on PyTorch is about 2.1x slower than
with TensorRT.

The desktop installer already does this:

- Main env: `install/bfs2_installer.py:2733` (`_install_tensorrt_stack`) installs the
  extra's specs. It adds `--extra-index-url https://pypi.nvidia.com` (which serves
  `tensorrt-cu13*`), the torch cu132 index, and `--index-strategy unsafe-best-match`.
- CP3 env: `install/bfs2_installer.py:3375` (`_install_cp3_tensorrt_stack`) installs only
  `onnx` + `tensorrt`. It does not install `torch-tensorrt`: the denoise path uses
  ONNX -> engine, and `torch-tensorrt` would pull in a second torch resolution.

### Change

1. **Main venv.** Install `".[headless,label-free,tensorrt]"` and add
   `--extra-index-url https://pypi.nvidia.com` to the same `uv pip install`. Keep the
   cu132 index and `unsafe-best-match`.
   - TensorRT is in `pyproject` but is installed post-resolve by the installer, because
     NVIDIA publishes `tensorrt-cu13` / `-libs` as sdist download-stubs that break
     `uv pip compile`.
   - If the single resolve fails for that reason, use a second `uv pip install` step
     after the main one with the same specs as `_install_tensorrt_stack`, and say why
     in a comment.
2. **CP3 venv.** Append `"onnx>=1.17" "tensorrt>=11.1,<11.2"` to the `.venv-cp3`
   install and add the NVIDIA index. Do not add `torch-tensorrt`.
   - The CP3 venv in the image uses `${PYTHON_VERSION}` (3.13), not the installer's
     3.12. Confirm that cp313 wheels exist for `tensorrt-cu13-bindings` (the installer
     comment at `bfs2_installer.py:482` says they do).
3. **Build-time checks.** Extend both verify lines so a missing package fails the build
   instead of degrading at runtime:
   - `.venv`: `import tensorrt, torch_tensorrt, onnx`, printing the versions.
   - `.venv-cp3`: `import tensorrt, onnx`.
   - Import only; there is no GPU at build time.
4. **Cleanup step.** Check that the aggressive cleanup step (the
   `find "$VENV" ... -delete` block after the CP3 install) does not remove anything
   under `tensorrt*` / `tensorrt_libs`. Today it only removes `__pycache__`, `*.pyc`,
   `*.pyo` and `tests`/`test` directories. Keep `testing/` untouched; see the
   `CLAUDE.md` "Docker Image Builds" note.
5. **`Dockerfile.full`.** It builds `FROM ${BFS2_IMAGE}` and inherits both venvs, so it
   needs no change.
6. **Docs.**
   - Rewrite the TensorRT paragraph in `docs/docker-beaker.md` (currently "does **not**
     include the TensorRT stack") to say both environments include TensorRT. Engines
     are built on first use and cached; mention where they are cached if it is a path
     the user should mount (check `TRT_ENGINE_VERSION` / the engine cache dir in
     `bfs2/segmentation/trt_compile.py`).
   - Fix the matching README paragraph in the Docker section ("The images install the
     GPU stack without the `tensorrt` extra ...").
   - Note the image size increase in `docs/docker-beaker.md`.

### Verification

- A GPU build cannot run in GitHub-hosted CI. Never re-run a docker job (metered
  minutes).
- If `podman`/`docker` and an NVIDIA GPU are available:
  1. Build with `scripts/docker_build.sh` (or `podman build`).
  2. Run `podman run --rm --device nvidia.com/gpu=all <image> python -c "import tensorrt, torch_tensorrt; print(tensorrt.__version__)"`.
  3. Run one `bfs batch` segment stage with `seg_use_tensorrt=True`, and confirm the log
     shows a TensorRT engine build or load, not the eager fallback.
- If no container runtime is available, validate the resolves instead, with
  `uv pip install --dry-run` against a Python 3.13 venv on Linux:
  - main: `.[headless,label-free,tensorrt]` with both extra indexes;
  - CP3: `cellpose>=3,<4 onnx tensorrt>=11.1,<11.2`.

  Say in the PR that the image was not built.

### Acceptance

- Both venvs import `tensorrt` (and `.venv` imports `torch_tensorrt`) at build time.
- The docs no longer say the container lacks TensorRT.

---

## Workstream 2: CLI flags that are accepted and then ignored

**Branch:** `fix/cli-ignored-flags`
**PR title:** `fix(cli): map classify, method, channel and use-3d flags to the keys the engine reads`
**Owns:**
- `bfs2/cli_parity.py`
- `bfs2/cli_entry.py`
- `bfs2/cli.py`, only the `BFS2CLI.segment` method if needed (item 2.2)
- `tests/test_cli_csv_parity.py` (or a new `tests/test_cli_ignored_flags.py`)
- `docs/cli.md`
- `docs/workflows/direct-cli.md` (+ its regenerated `.html`)

### 2.1 `bfs classify` writes `classification_*` keys the engine never reads

**Now:**
- `bfs2/cli_parity.py:1033-1037` builds overrides with `classification_features_path`,
  `classification_model`, `classification_annotations_path` and `classification_type`.
- `_PARAM_ALIASES` (`cli_parity.py:53-56`) maps `features_path`, `model_path`,
  `annotations_path` and `classifier_type` to the same dead keys.
- The classify stage reads `cls_features_file`, `cls_model_file`,
  `cls_annotations_file` and `cls_model_type` (`bfs2/cli.py`, the classify branch
  around lines 6158-6220). These four keys are the registered ones
  (`bfs2/config/_default_params.py:3760, 4402, 4414, 4420`).
- So `--model-path`, `--annotations-path` and `--classifier-type` have no effect.

**Change:**
- Write `cls_features_file`, `cls_model_file`, `cls_annotations_file` and
  `cls_model_type` in `classify()`.
- Repoint the four aliases to the same keys.
- Make `_kwargs_get` also accept `cls_features_file`.
- Validate `classifier_type` against the values the trainer accepts. Find the allowed
  set in `bfs2/classification/` and use `as_literal` from `bfs2.types.requests` if a
  Literal exists.
- Do not keep the `classification_*` names as a second spelling (`CLAUDE.md`: no synonym
  keys). Grep for any other writer before deleting them.

### 2.2 `--use-3d` and `--method` set the deleted `seg_method` key

**Now:**
- `cli_parity.py:502-504` turns `use_3d` into `params["seg_method"]`, and the
  `method` alias (`cli_parity.py:47`) targets `seg_method`.
- The engine resolves the nuclei method with
  `optional_param("seg_nuclei_method", "seg_method", ...)` (`bfs2/cli.py:5428`), and
  `seg_nuclei_method` is registered with value `3d_flows` (`_default_params.py:1701`).
  It is therefore always present, and `seg_method` is never consulted. Neither flag
  changes anything.

**Change:**
- Map both `use_3d` and `method` to `seg_nuclei_method`. Never write `seg_method`: it is
  a migrate-deleted duplicate, and a test greps for `params.get("seg_method"`.
- Precedence. `use_3d` defaults to `True` in the `segment`/`run` signatures
  (`cli_parity.py:845` and `:1128`), so a naive mapping would force `3d_flows` even when
  the user passed `--seg-nuclei-method 2d_stitched`. Change those defaults to
  `bool | None = None` and apply `use_3d` only when it was given explicitly.
- If both `--use-3d` and `--seg-nuclei-method` are given and disagree, raise a
  `ValueError` naming both flags.
- Validate `--method` values with `as_literal(..., ("2d_stitched", "3d_flows"))`.
- Check `BFS2CLI.segment` in `bfs2/cli.py:1310-1354`, which passes
  `seg_method="3d_flows" if use_3d else "2d_stitched"`:
  - If that value reaches a `SegmentationRequest`, it is overwritten from
    `nuclei_method` in `__post_init__` (`bfs2/types/requests.py:587-590`). Pass
    `nuclei_method=` instead.
  - Remember that Fire routes `bfs segment` through `CSVParityBFS2CLI`, so confirm which
    of the two paths is actually reachable before changing it.

### 2.3 `--channel <name>` sets `seg_channel_name`, which nothing reads

**Now:**
- `cli_parity.py:509-525` (`_apply_channel`) writes `seg_channel` (also unread) and, for
  a non-integer value, `seg_channel_name`.
- A channel index works, because it fills `nuclei_channel_index`,
  `seg_nuclei_channel_index`, `seg_input_channel_index`, `seg_roi_source_channel_index`
  and `track_mask_channel_index`. A channel name does nothing.

**Change:**
- Resolve a name to an index using the `ch{i}_name` rows in `params`
  (`_default_params.py:290-293`). Compare names case-insensitively, then fill the same
  five index keys.
- If no `ch{i}_name` matches, raise a `ValueError` that lists the known channel names and
  says to pass an index.
- Stop writing `seg_channel` and `seg_channel_name`. Grep first to confirm that nothing
  reads them (as of `dc2f0bbd6`, the only references are the writers in
  `cli_parity.py`).
- Find out whether direct-CLI mode populates `ch{i}_name` from file metadata before
  `_apply_channel` runs. If it does not, resolve after metadata is read, or document that
  names require a params CSV.

### 2.4 `bfs run` docstring advertises `--no-crop`

**Now:** the docstring at `bfs2/cli_entry.py:509` says "``--crop`` or ``--no-crop``". Fire
negates a bool flag as `--nocrop`; `--no-crop` is rejected.

**Change:** change the docstring to `--nocrop`. Grep `bfs2/` and `docs/` for any other
`--no-<bool>` advice; `--no-gpu` was already fixed to `--nogpu` in #810.

### Tests

Each test must fail on `origin/main`. Assert through the console surface
(`CSVParityBFS2CLI` / `BFS2Console`), not `BFS2CLI()` directly; see `CLAUDE.md` "A new
`bfs` subcommand needs a wrapper". Reuse the patterns in `tests/test_cli_csv_parity.py`.

- `bfs classify --model-path m.joblib --annotations-path a.csv --classifier-type logistic_regression`
  produces params with the `cls_*` keys set, and with no `classification_*` keys.
- `--use-3d false` produces `seg_nuclei_method == "2d_stitched"`.
- `--method 2d_stitched` produces the same.
- With `--seg-nuclei-method 2d_stitched` and no `--use-3d`, the method stays
  `2d_stitched` (guards the default-`True` trap).
- Conflicting `--use-3d true --seg-nuclei-method 2d_stitched` raises.
- `--channel DAPI`, with `ch1_name=DAPI` in the params CSV, sets all five index keys to
  `1`.
- An unknown channel name raises, and the message lists the known names.
- No test writes or reads `seg_method`.

### Docs

`docs/cli.md`:
- Delete the caveat at line 444 that `--use-3d` does not change the method.
- Make sure the classify section (around line 527) lists the flag-to-key mapping.
- Document channel-name resolution.

`docs/workflows/direct-cli.md`: it uses channel indices because names were broken.
Either may now be used; keep indices in the examples and add one note.

### Acceptance

- Every flag above changes the effective params, as shown by `--save-params-csv`.
- No new key is introduced; only registered keys are written.

---

## Workstream 3: `use_3d` in the Python API and REST, and the `/health` version

**Branch:** `fix/service-segment-method-version`
**PR title:** `fix(api): make use_3d select 3-D segmentation, honour nuclei_method in REST, report the real version`
**Owns:**
- `bfs2/types/requests.py` (`SegmentationRequest` only)
- `tests/test_types/` (a new test file for the `use_3d` / `nuclei_method` rule), and
  `tests/test_api.py` if its default-pinning assertion needs a comment update
- `bfs2/service/app.py`
- `tests/test_service_rest_models.py` (and `tests/test_service_hardening.py` if it pins
  the version)
- `docs/workflows/python-api-and-service.md` (+ its regenerated `.html`)
- `README.md` (the one note under "Quick Python API Example" only)

### 3.1 REST segmentation always runs `2d_stitched`

**Now:**
- `SegmentationRequestModel` (`bfs2/service/app.py:94-112`) has `use_3d: bool = True`
  and no `nuclei_method`.
- The job builds `SegmentationRequest(..., use_3d=request.use_3d, ...)`
  (`app.py:560-576`) without `nuclei_method`. The dataclass default is `"2d_stitched"`
  (`requests.py:416`), and `__post_init__` overwrites `use_3d` from it
  (`requests.py:587-588`).
- So every REST job runs 2-D, while `use_3d=True` (the default) says 3-D.

**Change:**
- Add `nuclei_method: Literal["2d_stitched", "3d_flows"] = "3d_flows"` to
  `SegmentationRequestModel`. The default matches the CLI and GUI default
  (`seg_nuclei_method=3d_flows`).
- Change `use_3d` to `bool | None = None`, marked deprecated in its `Field` description.
  The effective method is:
  - `nuclei_method` if `use_3d` is None;
  - otherwise derived from `use_3d`;
  - and if the client sent both and they conflict, return 422 with a clear message.

  Implement this in a `model_validator` so it applies to every route that uses the
  model.
- Pass `nuclei_method=` into `SegmentationRequest` and stop passing `use_3d`.
- Check whether `/api/v1/pipeline` builds a `SegmentationRequest` by the same route, and
  fix it the same way if so.

### 3.2 `SegmentationRequest(use_3d=True)` silently runs 2-D

**Now:**
- `SegmentationRequest` declares `use_3d: bool = False` (`bfs2/types/requests.py:449`, a
  legacy single-compartment field) and
  `nuclei_method: Literal["2d_stitched", "3d_flows"] = "2d_stitched"` (`requests.py:416`).
- `__post_init__` unconditionally runs `self.use_3d = self.nuclei_method == "3d_flows"`
  (`requests.py:587-588`), so a caller's `use_3d=True` is discarded and the request runs
  2-D stitched segmentation, with no warning.

**Change.** Make `use_3d` a working alias for `nuclei_method`:
- Declare `use_3d: bool | None = None`.
- Resolve the two fields in `__post_init__`, before `seg_method` is synced:
  - `use_3d is None`: set `use_3d = (nuclei_method == "3d_flows")`. This is today's
    behaviour.
  - `use_3d is True` and `nuclei_method == "2d_stitched"`: set
    `nuclei_method = "3d_flows"`. A dataclass cannot tell an explicit `"2d_stitched"`
    from the default, so `use_3d=True` wins. Document that in the field's comment.
  - `use_3d is False` and `nuclei_method == "3d_flows"`: raise `ValueError` naming both
    fields. `"3d_flows"` can only have been passed explicitly, so this is a real
    conflict.
  - Otherwise the two already agree.
- Keep the default `nuclei_method="2d_stitched"`. Changing the dataclass default to
  `3d_flows` would silently change every existing Python-API caller's results; it is
  not part of this fix.
- Callers that pass both (`bfs2/cli.py:5799` and `:5934`) pass
  `use_3d=nuclei_method == "3d_flows"`, which always agrees, so they are unaffected.
  `params_to_segmentation_request` (`bfs2/adapters/params_adapter.py`) passes no
  `use_3d`. Grep `bfs2/` for every other `SegmentationRequest(` with `use_3d=` and
  confirm the same.
- Every read of `request.use_3d` after construction still gets a `bool`. CI runs mypy
  with `--no-strict-optional`, but avoid relying on that: narrow with an `assert` or a
  local where a reader needs `bool`.
- REST (3.1) then works whichever field the client sends. Still add `nuclei_method` to
  the REST model as described there, so clients do not depend on the legacy field.

### 3.3 Hardcoded `"2.0.0"`

**Now:** `FastAPI(..., version="2.0.0")` (`app.py:1038`) and
`/health -> {"status": "healthy", "version": "2.0.0"}` (`app.py:1064`). The real version
is `bfs2.__version__` (`bfs2/__init__.py:29`, maintained by release-please).

**Change:** use `bfs2.__version__` in both places. Do not add `app.py` to release-please
`extra-files`; reading the package attribute is enough.

### Tests (each must fail on `origin/main`)

Dataclass (3.2):
- `SegmentationRequest(..., use_3d=True)` gives `nuclei_method == "3d_flows"` and
  `use_3d is True`.
- `SegmentationRequest(..., nuclei_method="3d_flows")` gives `use_3d is True` (already
  true today; a guard against regressions, so it need not fail pre-fix).
- No method fields at all gives `"2d_stitched"` and `use_3d is False`. This keeps
  `tests/test_api.py:31` valid.
- `use_3d=False, nuclei_method="3d_flows"` raises `ValueError`.
- `seg_method` mirrors the resolved `nuclei_method` in every case.
- `tests/test_segmentation/test_method_and_trt_fixes.py:521-534` (the canonical key wins
  over the legacy `cellpose_3d` boolean) must still pass.

REST (3.1, 3.3):
- POST `/api/v1/segment` with `{"nuclei_method": "3d_flows"}`: the `SegmentationRequest`
  handed to the runner has `nuclei_method == "3d_flows"`. Monkeypatch the runner; no
  Cellpose is needed.
- With no method fields at all: `3d_flows`.
- With `{"use_3d": false}`: `2d_stitched`.
- With `{"use_3d": true, "nuclei_method": "2d_stitched"}`: 422.
- GET `/health` returns `bfs2.__version__`, and `app.version` equals it.
- Use FastAPI's `TestClient`, and `pytest.importorskip("fastapi")` if fastapi is not in
  `install/requirements/requirements-ci.txt` (check the file first).

### Docs

In `docs/workflows/python-api-and-service.md`:
- Under the segmentation example (about line 69), add that `use_3d=True` is an
  alternative to `nuclei_method="3d_flows"`, and that passing `use_3d=False` with
  `nuclei_method="3d_flows"` is an error. Make the same one-line addition below the
  README's "Quick Python API Example".
- Delete the paragraph at about line 244 stating that REST jobs run `2d_stitched`, and
  document `nuclei_method` and the deprecated `use_3d`.
- Change the `/health` example at about line 225 to show the real version (use a
  placeholder such as `"2.x.y"`).

### Acceptance

- `SegmentationRequest(use_3d=True)` runs 3-D flows; a conflicting pair raises.
- REST segmentation runs the requested method.
- `/health` and the OpenAPI document report the installed version.

---

## Workstream 4: stale comments and the mkdocs nav

**Branch:** `docs/czi-comments-and-labelfree-nav`
**PR title:** `docs: correct the CZI extra comments and add the label-free design notes to the nav`
**Owns:** `pyproject.toml` (comment only), `bfs2/postprocessing/omezarr_converter.py`
(module docstring only), `mkdocs.yml`

### 4.1 Comments that still say CZI OME-Zarr conversion needs the `czi` extra

**Now:**
- In `pyproject.toml`, the comment block above the `czi` extra (about lines 215-231)
  lists "OME-Zarr conversion of a .czi" as still needing the BioIO plugin path.
- The module docstring at `bfs2/postprocessing/omezarr_converter.py:29` says
  `pip install bioio bioio-nd2 bioio-czi  # For ND2/CZI files`.

The code no longer needs the extra:
- `czi_to_dask` (`omezarr_converter.py:2424`) reads CZI through pylibCZIrw, and the
  converter dispatches `.czi` there (`omezarr_converter.py:4076-4081`).
- `s3://` and `http(s)` CZI reads go through `CZIReader`
  (`bfs2/io/czi_reader.py:147-148`).
- The only remaining need is remote schemes libCZI cannot stream (`gs://`, `az://`;
  `bfs2/io/remote_file_utils.py:892-901`, `czi_url_needs_bioio_plugin`).

**Change:**
- Rewrite the `pyproject.toml` list item to say the extra is needed only for `gs://` /
  `az://` CZI URLs. Comment text only; do not change any requirement.
- Rewrite the docstring line: CZI conversion uses pylibCZIrw (a core dependency), and
  `bioio-nd2` remains for ND2.

**Verify:**
- `python scripts/sync_deps.py --check --skip-locks` still passes (a comment edit must
  not cause drift).
- `ruff check bfs2/postprocessing/omezarr_converter.py`.

### 4.2 Three label-free pages missing from the nav

**Now:**
- `docs/workflows/training/labelfree-finetune-vs-cytodl.md`,
  `labelfree-oversample-report-spec.md` and `labelfree-performant-training-spec.md`
  exist but are not in the `mkdocs.yml` `nav`.
- MkDocs builds them as orphan pages, unreachable from the site menu.

**Change:**
- Under `Workflows -> Training Recipes`, after the last recipe, add:

  ```yaml
          - Label-free design notes:
              - Fine-tune vs CytoDL: workflows/training/labelfree-finetune-vs-cytodl.md
              - Oversampling report spec: workflows/training/labelfree-oversample-report-spec.md
              - Performant training spec: workflows/training/labelfree-performant-training-spec.md
  ```

  Take the titles from each page's H1 if they read better.
- Check whether `scripts/build_workflow_html.py` renders `docs/workflows/training/*.md`
  into HTML; if it does, regenerate it.
- Check `tests/test_training_recipe_contracts.py`: these pages are not recipes, so
  confirm the recipe contract test still passes and does not now expect a recipe entry
  for them.

**Verify:** `mkdocs build` (install `mkdocs` and the extensions from
`install/requirements/requirements-docs.txt`) reports no "not included in the nav"
message for the three pages, and no new warnings.

### Acceptance

- No comment or docstring says CZI conversion needs the `czi` extra.
- All three pages are reachable from the site navigation.

---

## Workstream 5: Claude assistant on Windows 3.14t, model label and setup hint

**Branch:** `fix/assistant-windows-ft-and-model-label`
**PR title:** `fix(ui): start the Claude assistant on Windows 3.14t, and show the model version`
**Owns:**
- `bfs2/ui/assistant/router.py`, `bfs2/ui/assistant/server.py`
- `bfs2/ui/streamlit_app/assistant_panel.py`
- `install/bfs2_installer.py` (the pywin32 cp314t block only)
- `.github/workflows/build-freethreaded-wheels.yml`, `install/wheel_builds/` (a pywin32 job)
- `tests/test_ui/` (assistant tests), `tests/test_installer*` if the pywin32 constants are pinned
- `docs/claude-assistant.md`

### 5.1 The assistant cannot start on a Windows free-threaded (3.14t) install

**Seen on a 2.36.0 Windows install** (2026-10-08). The first message fails with:

```text
File ".../bfs2/ui/assistant/server.py", line 7, in <module>
    from mcp.server import MCPServer
  ...
File ".../mcp/os/win32/utilities.py", line 22, in <module>
    import pywintypes
File ".../win32/lib/pywintypes.py", line 50, in __import_pywin32_system_module__
    import _win32sysloader
ImportError: DLL load failed while importing _win32sysloader: The specified module could not be found.
```

The interpreter was free-threaded: the same log shows CPython's "The global interpreter
lock (GIL) has been enabled to load module 'cv2'" warning, which only a free-threaded
build prints. Confirm on the machine with
`.venv\Scripts\python.exe -c "import sys, sysconfig; print(sys.version, sysconfig.get_config_var('Py_GIL_DISABLED'))"`.

**Cause:**
- PyPI has no cp314t `pywin32` wheel (checked 2026-10-08: no `win_amd64` cp314t
  distribution for any version).
- The installer therefore pre-installs the cp314 (GIL) `pywin32` 311 wheel with its tag
  rewritten to cp314t (`install/bfs2_installer.py:223-237`, `_preinstall_pywin32_py314`
  at `:2187`).
- A retag cannot work for a C extension on Windows: the GIL build's `.pyd` files link
  `python314.dll`, and a free-threaded interpreter ships `python314t.dll`. This is
  exactly the `triton-windows` failure already recorded in the header of
  `.github/workflows/build-freethreaded-wheels.yml` ("retagging the cp314 wheel does NOT
  work ... fails with 'DLL load failed'").
- It stayed hidden because only napari used `pywin32`, lazily. `mcp` (required by the
  assistant, `pyproject.toml` `mcp>=2.2,<3`) imports `pywintypes`, `win32api`,
  `win32con` and `win32job` at import time on every Windows interpreter
  (`mcp/os/win32/utilities.py:18-25`).
- Every Windows 3.14t install is affected, not only this one; napari paths that touch
  `pywin32` probably fail the same way.

**Change:**
1. **Build a genuine cp314t `pywin32`.**
   - Add a `build-pywin32` job to `build-freethreaded-wheels.yml`, modelled on
     `build-triton-windows`: build pywin32 311 from the official `mhammond/pywin32` tag
     under 3.14t, then smoke-import `pywintypes`, `win32api` and `win32job`.
   - Publish it to the fork release and replace the retag pin in
     `PYWIN32_CP314T_SHA256`, removing the retag comment.
   - Check first whether pywin32 builds under free-threading at all. If it does not,
     report that in the PR and do steps 2 and 3 only.
2. **Fail clearly instead of with a traceback.**
   - In `router.py`, import `.server` (and so `mcp`) inside a guard that catches
     `ImportError`.
   - On failure, mark the assistant unavailable with a hint that names the cause, and
     disable **Send** / **Check sign-in** as the not-found case does.
   - For example: "The Claude assistant needs pywin32, which failed to load on this
     free-threaded Python (3.14t). Reinstall BFS2 with Python 3.13 to use the assistant."
   - Log the original exception at WARNING with the traceback.
3. **Make the installer verify it.** After installing pywin32 on Windows 3.14t, run
   `python -c "import pywintypes, win32job"` in the venv. On failure, log a WARNING that
   the Claude assistant and some napari features will not work, and recommend Python
   3.13.
4. **Docs.** In `docs/claude-assistant.md`, say that on Windows the assistant needs
   Python 3.13 or 3.14 (not 3.14t) until step 1 lands.

**Tests:**
- With `mcp`'s import monkeypatched to raise `ImportError("DLL load failed ...")`, the
  router reports unavailable with the new hint and does not raise.
- This must fail on `origin/main`, where the first `submit` raises from `mcp_config()`.

### 5.2 The panel shows the model alias, not its version

**Now:**
- The meta line under each reply (`assistant_panel.py` `_meta_line`, about line 285)
  shows `summary["model"]` when a run finished. That is the raw ID from the CLI's
  `modelUsage`, picked by `answering_model` (`router.py:246-259`), for example
  `claude-sonnet-5-5`.
- Otherwise it shows the requested alias (`sonnet`, from `MODEL_CHOICES` at
  `router.py:62`). A failed run shows only "sonnet, medium effort", and the **Model**
  picker never says which version an alias resolves to.

**Change:**
- Add a pure function `model_display_name(model_id: str) -> str` that turns a Claude
  model ID into a readable name: `claude-sonnet-5-5` becomes "Sonnet 5.5",
  `claude-opus-5-5` becomes "Opus 5.5". Strip a date suffix and a `[1m]` context suffix
  if present. Return unknown IDs unchanged.
- Use it in `_meta_line`.
- The CLI's `system`/`init` stream-json event carries the resolved `model` before the
  answer. Record it in the request summary as soon as it arrives, so even a failed or
  stopped run shows "Sonnet 5.5 (sonnet)".
- Show the version beside the **Model** picker, as "Last run: Sonnet 5.5". Take it from
  the most recent resolved model for that alias in the session.

**Tests:**
- `model_display_name` handles the current IDs, a dated ID and an unknown string.
- A request whose stream contained an `init` event with `"model": "claude-sonnet-5-5"`
  but no result renders "Sonnet 5.5" in the meta line.

### 5.3 The "not found" hint gives advice that does not work

**Now:**
- When `shutil.which("claude")` finds nothing, the Home panel says:
  `'claude' was not found. Install Claude Code (https://claude.com/claude-code) and sign
  in with 'claude auth login', then reload this page.` (`router.py:460-464`).
- Reloading the page does not help. `claude` is looked up on the `PATH` the BFS2 process
  started with, so a CLI installed while BFS2 runs is not found until BFS2 restarts.
- The link is also the product page, not the install instructions.

**Change:**
- Point the link at `https://code.claude.com/docs/en/setup`.
- Replace the reload advice with "then restart BFS2 (close its window and its console)
  so it can find the new `claude` command".
- Keep `claude auth login` (confirmed on Claude Code 2.1.281).

**Test:** the not-found hint contains "restart BFS2" and the setup URL. It must fail on
`origin/main`.

### Acceptance

- On a Windows 3.14t install, the assistant either works (genuine cp314t pywin32) or
  shows the clear unavailable hint. It never shows a traceback.
- Each reply names the model version.
- The not-found hint gives advice that works.

---

## Workstream 6: 3.14 / 3.14t wheels: PySide6 for napari, and pylibCZIrw 6.1.0

**Branch:** `build/cp314-pyside6-pylibczirw`
**PR title:** `build(installer): pylibCZIrw 6.1.0 everywhere, and a genuine cp314t PySide6 for napari`
**Owns:**
- `install/bfs2_installer.py` (the `PYLIBCZIRW_*` and `PYSIDE6_*` blocks and their
  `_preinstall_*_py314` methods only)
- `pyproject.toml` (the `pylibczirw` pin only), and the files `scripts/sync_deps.py`
  regenerates from it
- `.github/workflows/build-freethreaded-wheels.yml` and `install/wheel_builds/` (a PySide6
  job)
- `tests/test_installer_build.py` (only where it pins these versions)

Coordinate with Workstream 5, which edits the pywin32 block of the same installer file and
adds its own job to the same wheel-build workflow; merge `main` before pushing.

### 6.1 pylibCZIrw 6.1.0

**Now:**
- Requirements pin `pylibczirw>=6.0.1,<7` (`pyproject.toml:86`, and the installer's base
  list at `install/bfs2_installer.py:97`).
- For Python 3.14 and 3.14t the installer pre-installs `6.0.1+py314.fork` wheels from
  `https://github.com/derekthirstrup/pylibczirw/releases/download/v6.0.1%2Bpy314`
  (`install/bfs2_installer.py:128-156`, `_preinstall_pylibczirw_py314` at about `:1939`),
  SHA256-pinned for win_amd64, manylinux_2_39_x86_64 and macosx_11_0_arm64.
- PyPI released **6.1.0** on 2026-07-06, with wheels for cp39-cp313 only (win_amd64,
  manylinux_2_17 x86_64/aarch64, macosx_11_0_arm64). There is still no cp314 or cp314t
  wheel, so the fork is still needed for 3.14 and 3.14t.

**Change:**
1. Raise the floor to `pylibczirw>=6.1.0,<7` in `pyproject.toml` and in the installer's
   base list. Regenerate the derived dependency files with `python scripts/sync_deps.py`
   (and the locks, per its usage), and confirm `sync_deps.py --check --skip-locks` passes.
   Python 3.13 then resolves 6.1.0 from PyPI.
2. **Rebuild the fork at 6.1.0** for cp314 and cp314t on all three platforms, as a new
   `v6.1.0+py314` release in `derekthirstrup/pylibczirw`.
   - That repository is outside this one. If the worker cannot push there, it stops after
     step 1 and lists the exact build and release steps for the user.
   - Build the free-threaded wheels as genuine cp314t builds, never a retag.
3. Point `PYLIBCZIRW_CP314_RELEASE` / `PYLIBCZIRW_CP314_VERSION` at the new release, and
   replace both SHA256 maps with the new assets' hashes.
4. Read the 6.0.1 -> 6.1.0 upstream changelog for API changes that touch BFS2's callers
   (`bfs2/io/czi_reader.py`, `bfs2/io/czi_channel_metadata.py`,
   `bfs2/postprocessing/omezarr_converter.py` `czi_to_dask`). Run their tests:
   `pytest tests/test_io_czi* tests/test_io/ -k czi`, plus the libCZI-written fixture test
   in `tests/test_io_czi_timing.py`.

**Verify:** on Python 3.13, `uv pip compile` picks 6.1.0. On 3.14 and 3.14t the installer
downloads the new fork wheels and their SHA256s match. Read a real CZI (or the libCZI-written
fixture) on each.

### 6.2 PySide6 for napari on 3.14t

**Now:**
- napari's Qt binding is PySide6 (`pyproject.toml:113`, `napari[pyside6]`, and `:157`
  `pyside6>=6.10,!=6.11.0,!=6.11.1`).
- PySide6, PySide6-Essentials and shiboken6 ship only **abi3** wheels (checked
  2026-10-08 up to 6.12.0; none is cp314t), and uv refuses abi3 on a free-threaded
  interpreter.
- The installer's plan was to retag the abi3 wheel as cp314t (`install/bfs2_installer.py`
  comment at `:239-253`), but no wheel was ever published: `PYSIDE6_CP314T_SHA256` is
  empty (`:258`). On 3.14t the installer therefore logs a NOTE that PySide6 and napari
  are dropped (`:1046-1052`), and the napari viewer, the annotator and the Visualize page
  cannot open.
- A retag would fail the same way as pywin32 and triton-windows (Workstream 5.1).
  Limited-API (abi3) extension modules are not supported on free-threaded CPython 3.14,
  and the Windows build links `python3.dll`.

**Change:**
1. **Feasibility first.** Check whether Qt for Python supports building shiboken6 and
   PySide6 for free-threaded 3.14 at a version the pin allows (6.10.x, or 6.12.x if
   napari 0.9 accepts it).
   - Look at the Qt for Python release notes and its `setup.py` / build options for
     free-threading support.
   - Report what you found in the PR before investing in a build.
2. If supported, add a `build-pyside6` job to `build-freethreaded-wheels.yml`, modelled
   on `build-triton-windows`.
   - Build shiboken6 and PySide6 (Essentials is enough for napari; confirm which modules
     napari imports) from the official source tarball against a Qt SDK, for win_amd64 and
     manylinux x86_64.
   - Smoke-import `PySide6.QtCore`, `PySide6.QtWidgets` and `napari.qt` under 3.14t.
   - Publish to the fork release, fill `PYSIDE6_CP314T_SHA256`, and remove the retag
     comment.
3. If not supported, 3.14t stays without napari. The installer's existing NOTE and the
   3.14t description added in PR #813 ("Experimental free-threaded build. Some features
   may not work.") already cover it. Only update the retag comment at `:239-253` so it no
   longer suggests a retag would work.

**Verify:**
- On a 3.14t install, `python -c "import napari, PySide6; print(PySide6.__version__)"`
  succeeds and the BFS2 viewer opens.
- If step 3 applies instead, the retag comment no longer suggests a retag would work.

### Acceptance

- Python 3.13 installs get pylibCZIrw 6.1.0 from PyPI.
- Python 3.14 and 3.14t installs get 6.1.0 fork wheels with pinned hashes.
- A 3.14t install either has a working napari Qt binding, or the installer says plainly
  that it does not.

---

## Merge order and final check

1. Workstreams 1-6 in any order. If 1 and 3 both edit `README.md`, the second to merge
   brings `main` in first (`git merge origin/main`); the sections differ, so it should
   merge cleanly.
2. After all six merge, one follow-up pass confirms:
   - `grep -rn "classification_model\b\|seg_channel_name\|\"seg_method\"" bfs2/` finds no
     writers;
   - `grep -rn "2.0.0" bfs2/service/` finds nothing;
   - `mkdocs build` is clean.
