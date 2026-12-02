# Plan: fix the gaps found by the v2.36 docs audit (PR #810)

Four independent workstreams. Each one owns a disjoint set of files, so they can run in
parallel, each on its own branch and PR. File:line references are against `origin/main`
at `dc2f0bbd6` (2026-10-08).

## 0. Before starting

**Base branch.** Workstreams 1-3 also update documentation that PR #810
(`docs/refresh-readme-roadmap`) rewrites (`README.md`, `docs/docker-beaker.md`,
`docs/cli.md`, `docs/workflows/python-api-and-service.md`). Merge #810 first and branch
every workstream from the updated `origin/main`. If #810 is not merged yet, branch from
`origin/docs/refresh-readme-roadmap` and rebase onto `main` once it lands.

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

## Workstream 3: REST `/segment` method and `/health` version

**Branch:** `fix/service-segment-method-version`
**PR title:** `fix(api): honour nuclei_method in REST segmentation and report the real version`
**Owns:**
- `bfs2/service/app.py`
- `tests/test_service_rest_models.py` (and `tests/test_service_hardening.py` if it pins
  the version)
- `docs/workflows/python-api-and-service.md` (+ its regenerated `.html`)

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

### 3.2 Hardcoded `"2.0.0"`

**Now:** `FastAPI(..., version="2.0.0")` (`app.py:1038`) and
`/health -> {"status": "healthy", "version": "2.0.0"}` (`app.py:1064`). The real version
is `bfs2.__version__` (`bfs2/__init__.py:29`, maintained by release-please).

**Change:** use `bfs2.__version__` in both places. Do not add `app.py` to release-please
`extra-files`; reading the package attribute is enough.

### Tests (each must fail on `origin/main`)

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
- Delete the paragraph at about line 244 stating that REST jobs run `2d_stitched`, and
  document `nuclei_method` and the deprecated `use_3d`.
- Change the `/health` example at about line 225 to show the real version (use a
  placeholder such as `"2.x.y"`).

### Acceptance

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

## Merge order and final check

1. PR #810 (docs refresh).
2. Workstreams 1-4 in any order; they touch disjoint files.
3. After all four merge, one follow-up pass removes the defect list from the #810
   description and confirms:
   - `grep -rn "classification_model\b\|seg_channel_name\|\"seg_method\"" bfs2/` finds no
     writers;
   - `grep -rn "2.0.0" bfs2/service/` finds nothing;
   - `mkdocs build` is clean.
