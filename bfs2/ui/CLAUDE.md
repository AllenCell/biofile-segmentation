# Streamlit UI lessons

Loaded by Claude Code when working on files under this directory. Moved verbatim from the
root `CLAUDE.md` (which keeps a one-line index of every section here). Same rules apply:
add a lesson here when Claude gets something wrong in this area.

## Param Deregistration — a flat grep proves nothing dead (audit false positives)
Two keys nearly deleted in one PR (#690 prep) that a word-boundary grep called dead:
- **Dynamic f-string writers**: `lf_nuclei_ckpt_path`/`lf_cell_ckpt_path` are written via `set_param(f"lf_{model}_ckpt_path", ...)` — grep the *suffix* for f-string construction before removing any row. A registry description saying "for provenance" means write-only **by design**: the CSV row IS the output.
- **sm-widget binding**: `preview_z` had no `get_param` read, but `sm.number_input("Z Slice", "preview_z", ...)` both initializes FROM and persists TO params (`initialize_key` → `get_param`; `csv_name = param_name or key`). Grep `sm.` calls for the bare key too.
- Also verify a "read but unregistered" key isn't gated behind an sm widget on a *different page* than the one audited — the plan's evidence for `preview_z` only covered load_data.py; visualize.py had the live binding.

## A stage run from the Pipeline page must read the SAVED params, not session_state (CRITICAL)
Every `run_*_action` re-collects its page's widgets and saves them (`batch_update_params(..., save=True)`)
before building its request, and `_collect_from_session` prefers `st.session_state[key]` over the params
dict for string values — correct on the owning page, wrong everywhere else. The Pipeline page renders none
of those widgets, so it collected a **stale mirror** left by `sync_widget_state_from_params` and wrote it
into both the params dict and the CSV. A Cellpose weights path picked on the Segment tab therefore ran
fine from Segment, then came back as the *previous workstation's* path on the next pipeline run — with the
CSV row reverted underneath it, which is why "I saved it and it didn't stick" looked like a save bug.
- **Wrap every cross-page `run_*_action` call in `widgets_offscreen()`** (`bfs2/ui/streamlit_app/widget_collectors.py`).
  Inside it the collectors and `get_widget_param()` read the params dict; on the owning page nothing changes.
  It logs the keys whose mirror disagreed, so the next occurrence names itself instead of running silently.
- **Never write `st.session_state.get(key, get_param(params, key, default))` in an action** — that idiom is
  the bug in miniature. Use `get_widget_param(params, key, default)`.
- **A widget-mirrored param that isn't in `DEFAULT_PARAMS` is deleted on every GUI save** —
  `save_params_csv_simple` writes only registered rows. `cellpose_model_dir`/`cellpose_variant` were read by
  the Segment page and unregistered, so any project pointing at a models tree outside the default folder lost
  that row the first time anything saved. Registering is not paperwork; it is what lets a project CSV carry it.
- **One params file**: `set_param`/`batch_update_params` write `get_cached_params_csv_path()`, so
  `reload_params_from_csv` and `save_params_csv_simple` must read/write that same path — the project-root
  path is a *different file* once a CSV has been imported or debug-auto-loaded.
- Nothing here shows up in CI: no test rendered two pages in one session, and the run only misbehaves after
  you navigate. The tell in a real log is `_assert_loaded_model_matches` firing — "Requested nuclei model X
  but Cellpose loaded cpsam_v2" — because the stale path does not exist on this machine.
- **Anything else the pipeline must tell a stage travels the same way** — as run-scoped context in
  `bfs2/ui/streamlit_app/stage_context.py`, never as a key in the dict passed to the action.
  `run_full_pipeline` had been writing `stage_params["pipeline_force_rerun"] = True` since the beginning and
  **every action throws that dict away** (`params = get_params()` / `reload_params_from_csv()`), so "Force
  Rerun All" only ever cleared the stage markers: skip-if-exists still skipped, and a rerun after a failed
  run silently reused the old outputs. It now sets a ContextVar the actions consult via
  `apply_force_rerun(params)`, which returns a copy with all seven skip flags off — a copy, because writing
  them into the params dict would persist the override to the CSV and change the user's saved checkboxes.
  `post_overwrite` is deliberately NOT in that set: overwriting a published OME-Zarr is destructive in a way
  that recomputing a mask is not.

## A GUI page that builds its own request drifts from the adapter — and a "does the name appear" test certifies the drift (CRITICAL)
The Streamlit track page builds `TrackingRequest(...)` **inline** from ~40 explicit kwargs plus
`**tracking_tuning_params_from_csv(params)`. The four corrective gates (`bead_filter`,
`fragment_rejoin`, `merge_split`, `fragment_correction`) and every bead/fiducial threshold were mapped
in `params_to_tracking_request` (the `bfs batch` path) and in **neither** half of the GUI path — so
every corrective checkbox on that page was silently discarded and a GUI run had all four gates OFF
while the identical CSV run headless had them ON. `TrackingRequest` had already written the warning
("a field missing here is silently unreachable from both the CLI and the GUI"); nothing enforced it.
- **Assert the binding, not the mention.** The test meant to guard this checked that each gate string
  appeared *somewhere in the page source* — satisfied by the widget keys, a comment, or a help string —
  so it passed for the entire period the gates were being thrown away. Parse the module with `ast` and
  require the key to be `args[1]` of a real `sm.checkbox` call; for the request, read the
  `TrackingRequest(` call to its balanced closing paren and require each field to be supplied, either
  explicitly or by a mapper the call spreads. A grep-shaped assertion cannot tell a control from a string.
- **A new `TrackingRequest` field belongs in the shared mapper (`_TRACKING_TUNING_PARAMS`), not in one
  call site's kwargs.** There are six construction sites and only the adapter is complete. Before adding
  a key: verify it is registered in `DEFAULT_PARAMS` (GUI Save serializes only registered rows, so an
  unregistered key is deleted on every save) and that its default equals the dataclass default.
- **`sm.text_input(label, key, *, default=...)` and `st.text_input(label, value, ...)` are not
  interchangeable.** The bead intensity folder shipped calling `st.` with the `sm.` convention: the param
  key landed in `value` and `default=` raised `TypeError`, so ticking the bead-filter checkbox took the
  whole page down. Every widget goes through `sm.`; a test asserts `st.text_input(` never appears in
  `pages/track.py`.

## A stage loop inside the Streamlit script run dies on every page reload (CRITICAL)
Streamlit stops the running script the moment the browser websocket closes:
`WebsocketSessionManager.disconnect_session` calls `request_script_stop()` **immediately**, and
`server.disconnectedSessionTTL` only decides how long the session *state* is kept for a reconnect.
PR #635 set the TTL to 24h and wrote comments claiming that keeps runs alive — it never did. A
465-position segmentation (build 2.32.0, Sept 2026) stalled four times, each a few minutes after a
`SYNC COMPLETE` page load, always on the first `st.progress`/`st.caption` after the in-flight scene
finished, with no log line: `StopException` derives from `BaseException`.
- **Reproduce, don't reason:** a 120-step loop under `--server.disconnectedSessionTTL 86400` is
  killed within one second of an F5 or a tab close; a *second* tab leaves it running (so "I only
  opened it in another tab" is consistent with no stall). Headless Playwright + a file log is enough.
- **Fix pattern:** the loop runs on a daemon thread owned by `bfs2/ui/streamlit_app/background_jobs.py`
  and makes **no `st.*` calls**; it reports through a `JobState` the page polls (`wait_for_job` in the
  run that started it, an `st.fragment(run_every=2)` panel after a reload). Session-state side effects
  (`set_param`, `add_completed_stage`) are applied by whichever script run first sees the job finished,
  exactly once (`acknowledged`). `stage_jobs.py` is the page-side half (`start_or_attach`, `render_job_panel`);
  segment, preprocessing, features, track (incl. auto-tuning), classification (training + batch prediction),
  plugins and postprocessing (conversion, network copy, manifests, and **Run All as ONE job** via `StepPlan`)
  all use it. A new long-running action goes through `start_or_attach` with an `on_complete` hook for its
  session-state writes — never `st.*` inside the worker. The Pipeline page's stage *sequencing* still runs in
  the script run, but a teardown mid-stage now files the run as `detached` in `.bfs_history.json` and remembers
  it (`PendingPipelineRun`); the Run tab re-attaches to the stage's job and resumes the remaining stages when it
  finishes (`render_pending_run`). Its classify/plugins/postprocess CLI fallback runs as one job
  (`_run_fallback_stage`, key `pipeline_<stage>`). Still in the script run by design: the visualize exports
  (seconds, and ~15 tests pin `run_export` as synchronous).
- **A reload lands on Home, and a job's panel only renders on its own page.** The sidebar lists every running or
  not-yet-shown job for the project with an "Open <page>" button (`stage_jobs.render_sidebar_jobs`; new job stages
  must be added to `JOB_PAGES`, a test enforces it). Keep buttons that call `st.rerun()` OUT of a `run_every`
  fragment: an app rerun requested from inside one left every timed fragment on the next page frozen (seen live).
  Text that must track a running job (counts, elapsed) goes inside the fragment, not above it — drawn once outside,
  it read `1/25 done` for a whole 40-minute run.
- **Fallback:** catch `SCRIPT_CONTROL_EXCEPTIONS` (`bfs2/ui/streamlit_app/script_control.py`) around
  any `st.*` polling loop, log where the job was, re-raise. Never `except Exception` for this.
- **Read the JSONL across files, by timestamp.** `configure_logging` opens a new file whenever a rerun
  arrives with a different `log_dir` (a fresh session before its project root is restored, or a second
  project open in another tab), and the *running* job's lines follow the handler into the new file. A
  log that "ends mid-Cellpose" usually continues in the next file — or in the other project's `logs/`.

## Streamlit Widget State (CRITICAL)
- **Always validate session state against current options** before creating selectbox/multiselect widgets
- Stale session state (e.g., channel index 4 from a 5-channel file) causes `InvalidOptionValue` crash when options change
- Guard pattern, selectbox (one value): `if key not in st.session_state or st.session_state[key] not in options:`
- Guard pattern, multiselect (a list): a valid selection is never itself in `options`, so the
  selectbox guard rejects it on every rerun. Prune stale values instead, which keeps an intentional
  empty selection: `if key in st.session_state: st.session_state[key] = [v for v in st.session_state[key] if v in options]`
- **Never use `st.multiselect` with `max_selections=1`** — use `st.selectbox` instead. Multiselect produces an ambiguous empty-list `[]` state that doesn't survive `sync_widget_state_from_params` resets, causing widgets to silently revert to stale CSV values
- When adding new widgets with `key=`, ensure the pre-seed logic handles BOTH missing keys AND out-of-range values
- The `sync_widget_state_from_params` function deletes all `*_sel` keys periodically — widget code must be resilient to this

## `anisotropy_ratio` is DERIVED — writing it "only when blank" freezes the first wrong value
Load Data wrote `anisotropy_ratio` only when the param was empty, at three sites with three different
rules. A real project carried `3.0769230769230766` (= 0.5 / 0.16, the old packaged defaults) long
after its voxels were corrected to an isotropic 0.145, so Cellpose was handed a threefold anisotropy
for a cubic voxel. `voxel_param_updates()` in `pages/load_data.py` is now the single rule: voxels fill
in only when blank (an override must survive), the ratio is **recomputed every time** from the
resolved voxels and **cleared** when they are unknown. Deliberate overrides live in
`seg_anisotropy_override` / `seg_anisotropy_override_value`.
- The packaged `bfs2/config/processing_parameters.csv` still shipped `voxel_xy_um,0.16` /
  `voxel_z_um,0.5` while `_default_params.py` was already blank. `_default_param_rows()` lets the
  registry win, so a *fresh* project was fine — but any project seeded from the packaged file or an
  older build carried them. Blank both when you blank the registry.
- **A widget that displays a detected value and does not persist it is worse than no widget.**
  `render_tiff_folder_setup` showed "Voxel autodetected from ome_xml — 0.1450" and wrote nothing
  unless the user *edited* the box, so every stage kept reading the stale CSV. It now always persists.
- **`get_param(params, key, None)` returns `""` for a registered-but-blank row, not `None`.**
  `float(voxel_z_raw) if voxel_z_raw is not None else 1.0` therefore raises on a blank row and
  silently yields 1.0 only for a *missing* one. Treat blank / absent / unparseable as one case.

## A control that reads the CSV instead of its widget can filter invisibly (CRITICAL)
`_run_zarr_conversion` filtered TIFF conversion targets by `post_selected_zarr_dirs` — the
**packaging** multiselect, which lists zarr stores that ALREADY exist. Leaving "Select folders
to convert" blank then converted one folder, and nothing on screen explained why.
- **A widget that renders blank does not mean the param is empty.** The filter read the CSV via
  `get_param(...)` at the call site, while the widget only displays saved labels that still match
  a discovered store — and the filter normalised the `ZarrOut/` prefix away before comparing, so
  it matched labels the widget had already dropped. Never read a param at a call site when a
  widget on that page owns it; the two disagree exactly when it matters.
- **Never seed a multiselect with "everything currently available" when the options are past
  outputs.** `save_params_csv_simple()` collects the key, so the first run wrote "whatever has
  been converted so far" into the CSV as if the user had chosen it, pinning every later run.
- **Warn on a partial match, not only an empty one.** It warned only when the intersection was
  empty; a narrowing to 1 of 4 printed nothing and showed `[1/1]`.
- **Fix both sides or the CSV means two things.** `_do_postprocess` read the same row and applied
  the same override, so `bfs batch` inherited it headlessly. Removed there too.

## Postprocess Folder Picker — separate DISPLAY from CONVERSION (CRITICAL)
**File**: `bfs2/ui/streamlit_app/pages/postprocessing.py`. These bugs pass CI (unit tests covered the wrong shape) and only break on a real project, especially nested/crop layouts.
- **Decluttering the picker must not change what gets converted.** `_discover_tiff_targets` feeds BOTH the multiselect display AND the OME-Zarr conversion. Collapsing it to one aggregate `folder/*` per folder (just to shorten the list) silently broke conversion for nested datasets: `convert_folder` only treats *immediate* children of `input_dir` as positions, so an aggregate `input_dir=preprocessed` over `preprocessed/Raw_Crop/S0/*.tif` (crop outputs) found zero positions and converted nothing. Keep the full nested target set for conversion; filter only the *displayed* labels via `_aggregate_target_labels` (`mode=="all"`). (#416 broke it, #417 fixed it.)
- **"Clear all" must stick.** Re-seeding an empty multiselect to `default_labels` on every rerun (`pruned if pruned else default_labels`) made Clear-all instantly repopulate every option. Seed defaults only on first render (`if key not in st.session_state`); afterward prune stale options but respect an intentionally empty selection — empty already means "all in checked categories" downstream (PR #416). The sibling zarr-dir/artifact multiselects already did this correctly; copy that pattern.

## Load Data — Debug console level & concurrent metadata reads (PR #516)
- **The "Debug Mode" toggle must set the console to `DEBUG`, not `INFO`.** Load-time diagnostics are `logger.debug(...)` (metadata_extractor / remote_file_utils), and `configure_logging` runs the root logger at INFO — so a console capped at INFO drops them silently and the toggle looks dead. `set_console_level` must ALSO lower the `bfs2` logger namespace (cap at INFO so third-party debug stays quiet and the JSONL file stays INFO-clean); `configure_logging` resets it each rerun so nothing leaks. **Files**: `bfs2/utils/logging_setup.py`, `app.py` (`resolve_console_debug`).
- **Wire filelist parallelism into the path that runs on load, not the guarded sync path.** The concurrent metadata reader must warm `get_cached_metadata` in `_expand_paths_to_per_scene_rows` (the skeleton-CSV load hot path). Putting it only in the signature-guarded `_sync_metadata_to_all_files` leaves the actual load reading one file per row. Slow case = many *distinct* files; many scenes in one file was never slow. **File**: `bfs2/ui/streamlit_app/pages/load_data.py`.
