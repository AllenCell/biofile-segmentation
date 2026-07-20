# Plan — LLM-grade lineage / tracking QC diagnostics export

**Branch:** `feat/data-viewer-polish` (local; not on remote — this plan is the context the cloud `/ultraplan` could not see)
**Author:** investigation + plan, 2026-06-18
**Status:** ready to implement

## 1. Goal

Make the Data Viewer's lineage QC export rich enough that an LLM can read it and say *which knob caused a mislabeled track*. Today the export only flags continuation-relabel chains and volume-conservation violations. We will add, per **tracked object instance** (`track_id` × `timepoint`):

- predicted class + class probability
- xyz centroid (µm)
- displacement from previous timepoint + velocity (µm/min)
- IoU with the previously-linked instance **and** with potential matches inside the search radius
- neighbor candidate object/track ids inside the search radius (+ count)
- the search radius actually used for tracking
- **every term of the tracking cost function** for the chosen link (distance term, IoU term, size term, motion term, total) so the dominant driver is explicit
- a heuristic **failure-mode label** (merge / under-segmentation, split / over-segmentation, continuation-relabel, volume-conservation violation, weak high-cost link, ambiguous candidates, gate violation) + a one-line reason that names the knob to tune

Plus: export the **full lineage tree as a labeled SVG** with nodes labeled (track_id + class + volume) and colored by predicted class / badged by failure mode, so the LLM can read the dataset structure.

## 2. Locked design decisions (from user)

| Decision | Choice | Consequence |
| --- | --- | --- |
| Source of IoU / candidates / per-link cost | **Both**: post-hoc reconstruction (default, works on existing data) **+** an optional tracking-phase dump that the export *prefers* when present | Two code paths; reconstruction is the floor, dump is ground-truth |
| IoU computation | **Proxy by default, true-IoU opt-in** | Proxy = centroid-distance + volume-overlap estimate (no mask I/O). Opt-in loads consecutive `*_tracked.tif` for voxel IoU |
| SVG renderer | **Reuse the existing pure-SVG renderer** (`render_tree_svg`/`render_all_trees_svg`) | No new deps; refactor to split layout from drawing so the analytics side can feed it |

## 3. What we already have vs. must reconstruct vs. is genuinely missing

### Have — analytics `merged` DuckDB table (`bfs2/analytics/track_data.py`)
`track_id`, `parent_id`, `timepoint`, `object_id`, `centroid_x/y/z` (µm), `gpu_volume_um3*` (µm³), `predicted_class`, `confidence`, `trk_displacement`, `trk_trajectory_x/y/z`, `trk_integrated_distance`, `trk_linearity`, `trk_lifetime`.

### Have — lineage + on-disk artifacts
- `bfs2/analytics/lineage.py`: `load_lineage()` → `{child:[parents]}`, `load_track_time_spans()` → `{track_id:(t0,t1)}`, `lineage_layout(graph)` → `{track_id:(x_grid,y_gen)}`, `_reverse_graph()`.
- Disk: per-timepoint `*_tracked.tif` (track-id masks), `object_id_to_track_id.csv`, `tracking_statistics.csv`, `frame_statistics.csv`.
- Config: `processing_parameters.csv` via `bfs2/config/parameter_manager.py`; `BFS2Configuration` / `TrackingParameters` (`bfs2/config/parameter_schema.py:462`).

### Reconstruct post-hoc (default path, no tracking re-run)
| Metric | How |
| --- | --- |
| velocity | `trk_displacement / frame_interval_min` |
| candidate object/track ids within radius | KD-tree on centroids at `t-1` vs `t`, gate by `search_radius` |
| proxy IoU | volume-overlap estimate from centroid distance + the two volumes |
| per-link cost terms | apply the real formula (below) with weights read from config |
| search radius used | config `track_search_radius` or `estimate_search_radius()` (`bfs2/tracking/file_utils.py`) when "auto" |

### Genuinely missing without instrumentation (→ optional dump)
The **exact candidate set + cost the tracker evaluated**, including the interplay of plausibility gating, swap-if-better (mitosis), and distance-rescue. Reconstruction approximates this; the optional dump records it verbatim.

### The cost function we are reconstructing
`bfs2/tracking/cost_functions.py::build_overlap_cost_matrix` (+ GPU twin in `iou_matching.py`):

```
cost = distance / search_radius
     + dist_weight_in_cost * (1 - IoU)
     + size_weight        * |area_prev - area_curr| / max(area_prev, area_curr)
     + motion_weight      * motion_distance / search_radius
```
Defaults (`TrackingParameters`): `track_dist_weight_in_cost=0.03`, `track_size_weight=0.0`, `track_motion_weight=0.0`, `cost_threshold=1.0`, `min_overlap_fraction=0.05` (hardcoded). Hard gates: `track_max_jump_factor=1.8`, `track_max_z_step=6.0`, anisotropy `track_z_scale` (mandatory). Mitosis: `track_mitosis_cost_threshold=0.7`, `track_daughter_max_distance_factor=2.0`, `track_daughter_volume_ratio_max=2.5`.

## 4. Architecture

Keep all heavy numeric logic **pure and mask/GPU/DuckDB-free** so CI can test it; isolate I/O, masks, and config reads in a thin glue module; keep the Dash callback as orchestration only.

```
                          ┌─────────────────────────────────────────────┐
 Dash "Export QC" button  │ bfs2/ui/dashboard/app.py :: _export_lineage_qc│  (orchestration only)
 + true-IoU toggle ──────▶│  loads graph/spans, store frame, config snap  │
                          └───────────────┬───────────────────────────────┘
                                          │
        ┌─────────────────────────────────┼──────────────────────────────────┐
        ▼                                 ▼                                    ▼
bfs2/analytics/track_diagnostics.py   bfs2/analytics/track_diagnostics_io.py   bfs2/analytics/lineage_qc.py
  (PURE: cost terms, candidates,        (IMPURE glue: config snapshot,           (assemble report: embeds
   proxy IoU, velocity, failure-mode    true_iou_from_masks factory,             tracking_config + instance
   classifier, build_instance_*)        prefer dump parquet if present)          diagnostics + svg + wide csv)
        │                                                                          │
        └────────────── optional ground truth ───────────────┐                    ▼
bfs2/tracking/diagnostics_dump.py (opt-in dump at track time) │       bfs2/visualization/lineage_tree.py
  writes track_link_diagnostics.parquet                       │         (refactor: _emit_tree_svg shared;
                                                               │          labels/colors/flags args)
                                                               ▼
                                                  tracked/<...>/<scene>/track_link_diagnostics.parquet
```

## 5. Files to create / modify

### 5.1 NEW `bfs2/analytics/track_diagnostics.py` (pure)
Dataclasses:
- `TrackingConfigSnapshot` — `search_radius`, `search_radius_source` (`"config"|"auto"`), `dist_weight`, `size_weight`, `motion_weight`, `cost_threshold`, `min_overlap_fraction`, `max_jump_factor`, `max_z_step`, `z_scale`, `frame_interval_min`, mitosis fields. `asdict()`-serializable.
- `LinkCostTerms` — `distance_term`, `iou_term`, `size_term`, `motion_term`, `total_cost`, `dominant_term: str`.
- `InstanceDiagnostics` — `track_id`, `timepoint`, `object_id`, `predicted_class`, `class_probability`, `centroid_x/y/z`, `displacement`, `velocity`, `prev_track_id`, `iou_with_prev`, `iou_source` (`"proxy"|"mask"|"dump"`), `candidate_track_ids: list[int]`, `candidate_object_ids: list[int]`, `n_candidates`, `best_alt_cost`, `search_radius_used`, `cost: LinkCostTerms`, `failure_mode: str`, `failure_reason: str`.

Pure functions (each gets a unit test):
- `compute_velocity(displacement, interval_min)`
- `enumerate_candidates(curr_xyz, prev_points, prev_ids, search_radius, z_scale)` → `(ids, distances)` within radius (scipy `cKDTree`; anisotropy via z-scaling).
- `proxy_iou(vol_a, vol_b, distance, mean_radius)` → ∈[0,1], monotonic ↓ in distance, ↑ in volume similarity; documented closed form.
- `reconstruct_cost_terms(distance, iou, area_prev, area_curr, motion_distance, cfg) -> LinkCostTerms` (exact formula; sets `dominant_term`).
- `classify_failure_mode(inst, ctx, cfg) -> (mode, reason)` — heuristics in §6.
- `build_instance_diagnostics(rows, graph, time_spans, cfg, *, iou_fn=None, dump=None) -> list[InstanceDiagnostics]` — `rows`: per-(track,t) records (dicts/namedtuples) with centroid/volume/class/displacement; `iou_fn(track_id, t) -> float|None` injected for true-IoU; `dump`: optional dict keyed `(track_id,t)` from the parquet (preferred when present). Keeps module mask-free.
- `summarize_failure_modes(diags) -> dict[str,int]`.

### 5.2 NEW `bfs2/analytics/track_diagnostics_io.py` (impure glue)
- `load_tracking_config_snapshot(project_root) -> TrackingConfigSnapshot` — reads `processing_parameters.csv` via `parameter_manager`, falls back to `TrackingParameters` defaults; resolves "auto" radius via `estimate_search_radius()`; pulls `frame_interval_min` (same source `lineage_qc` already uses).
- `make_true_iou_fn(project_root, scene, store) -> Callable[[int,int], float|None]` — lazy/cached factory that, per `(track_id,t)`, loads `tracked_t` and `tracked_{t-1}` masks and returns voxel IoU of the track's instance. Caches per consecutive-pair. Only built when toggle on. `# pragma: no cover` the GPU/large-array lines.
- `load_link_diagnostics_dump(project_root, scene) -> dict | None` — reads `track_link_diagnostics.parquet` if present.

### 5.3 NEW (optional) `bfs2/tracking/diagnostics_dump.py` + hook
- `DiagnosticsCollector` accumulates per-link rows inside `build_overlap_cost_matrix` / `_track_overlap`: `timepoint`, `curr_object_id`, `chosen_prev_object_id`, `chosen_track_id`, `iou`, `distance`, cost terms, top-K `(object_id, cost)` candidates, `search_radius`, `gate_pass`, `decision_path` (`matched|swap|rescue|new`).
- Gate behind new config `track_dump_diagnostics: bool = False` (add to `BFS2Configuration` + `TrackingParameters` + CSV docs). Writes `tracked/<run>/<scene>/track_link_diagnostics.parquet`. **No behavior change when False.** Lowest priority — build last; reconstruction must stand alone.

### 5.4 MODIFY `bfs2/analytics/lineage_qc.py`
- `build_lineage_qc_report(..., *, config_snapshot=None, instance_diagnostics=None, classifier=None)` → embed `tracking_config` block, `instance_diagnostics` list, `failure_mode_summary`, and a **`classifier` provenance block** (§5.10).
- `_markdown_report` → add a "Provenance" header line (scene + classifier run + path), a "Tracking cost-function configuration" table, "Per-instance diagnostics (flagged)" table, and the failure-mode legend (§6) naming which knob to tune.
- Add `_write_instance_diagnostics_csv(report, path)` — **wide flat table**, one row per `(track_id,timepoint)` with all metrics (the LLM-joinable artifact). Stamp `scene` + `classifier_run` columns on every row so the flat CSV is self-describing once detached from the report.
- **Filename traceability** — extend `_safe_stem` to `lineage_qc_{scene}_{classifier}_{generated_at}` (sanitize each token; `classifier="noclf"` when no predictions). Every artifact (`.json/.md/.csv/.svg/_instances.csv`) shares this stem so scene + classifier version are visible in the file list itself.
- `write_lineage_qc_report(report, out_dir, *, svg=None)` → also write `*.svg` (when provided) and `*_instances.csv`; return all paths.

### 5.5 MODIFY `bfs2/visualization/lineage_tree.py`
- Refactor `render_tree_svg` to split layout from drawing: extract `_emit_tree_svg(nodes, edges, *, labels=None, colors=None, flags=None, width, height, title)`. Existing napari path unchanged (defaults reproduce current output).
- Add optional `labels`/`colors`/`flags` to `render_tree_svg` and `render_all_trees_svg` (backward-compatible).
- `flags` draws a small badge/outline (failure mode); `colors` overrides per-track stroke (predicted class palette).

### 5.6 NEW `bfs2/analytics/lineage_svg.py` (analytics-side entry)
The Dash app has `graph`, `time_spans`, per-track metrics, and `lineage_layout(graph)` — **not** the napari `track_data` ndarray that `layout_tree` needs. So add:
- `render_lineage_qc_svg(graph, layout, time_spans, *, labels, colors, flags, width, height) -> str` that adapts `(layout, time_spans)` into the `nodes`/`edges` shape and calls the shared `_emit_tree_svg`. This honors "reuse the renderer" by sharing the drawing primitives while sourcing layout from analytics.
- `class_color_map(classes) -> dict[str,str]` and `failure_mode_color_map()`.

### 5.7 MODIFY `bfs2/analytics/track_data.py`
- `get_instance_diagnostics_frame(scene) -> DataFrame` — one query on `merged`: `track_id, parent_id, timepoint, object_id, centroid_x/y/z, <volume_col> AS volume_um3, predicted_class, confidence, trk_displacement`, ordered by `track_id, timepoint`, `WHERE track_id IS NOT NULL`. Decorate with `@_memoize_query`.

### 5.8 MODIFY `bfs2/ui/dashboard/app.py` (`_export_lineage_qc`, 5363–5395)
- Add toggle `dmc.Switch(id="dv-lineage-qc-trueiou", ...)` beside `dv-lineage-qc-export-btn` (3441); add it as `State` to the callback.
- In the callback, after links/chains/viols:
  1. `cfg_snap = load_tracking_config_snapshot(cfg.project_root)`
  2. `clf = classifier_provenance(store)` — pull `store.sources.predictions_name` (primary run = the "classifier version"), its resolved path, and `[s.name for s in store.sources.extra_predictions]` (§5.10). Guard for the `_StoreProxy` wrapper.
  2b. `repro = reproducibility_stamp(cfg.project_root, cfg_snap)` — git commit/branch/dirty + config_hash + bfs2 version (§5.10).
  3. `frame = store.get_instance_diagnostics_frame(scene)`
  4. `iou_fn = make_true_iou_fn(...) if trueiou else None`; `dump = load_link_diagnostics_dump(...)`
  5. `diags = build_instance_diagnostics(rows, graph, spans, cfg_snap, iou_fn=iou_fn, dump=dump)`
  6. `layout = lineage_layout(graph)`; build `labels/colors/flags` from `diags` + class map; `svg = render_lineage_qc_svg(graph, layout, spans, ...)`
  7. `report = build_lineage_qc_report(scene or "all", links, chains, viols, config_snapshot=cfg_snap, instance_diagnostics=diags, classifier=clf, reproducibility=repro)`
  8. `paths = write_lineage_qc_report(report, Path(cfg.project_root)/"lineage_qc", svg=svg)`
- Status text lists all written paths incl. `.svg` and `_instances.csv` (the scene + classifier version are now embedded in each filename). Graceful when volume/class columns absent (mirror existing `if volume_col` guard); `classifier=None`/no-predictions still produces a valid report (filename token `noclf`).

### 5.9 Config
- `BFS2Configuration` + `TrackingParameters` (`parameter_schema.py`): add `track_dump_diagnostics: bool = False`. Document the CSV param. (Only consumed by §5.3.)

### 5.10 Provenance / traceability (scene id + classifier version)
Every export must be self-identifying so a pasted report is unambiguous about *which scene* and *which classifier* produced it.

- **NEW** `classifier_provenance(store) -> dict` (small helper, in `track_diagnostics_io.py`) returns:
  - `predictions_name` — primary run name (`store.sources.predictions_name`; the "classifier version"). `None` → token `noclf`.
  - `predictions_path` — resolved CSV/dir path for that run (from `list_prediction_sources()` / `_resolve_predictions`), so the exact prediction file is recoverable.
  - `extra_predictions` — `[name, ...]` of comparison runs (`store.sources.extra_predictions`).
  - The store is `TrackDataStore` behind a thread-safe `_StoreProxy`; access `store.sources` through the proxy (add a forwarded property if the proxy doesn't already expose it).
- **NEW** `reproducibility_stamp(project_root, config_snapshot) -> dict` (impure, in `track_diagnostics_io.py`, so `lineage_qc` stays pure) returns:
  - `git` — `get_git_info()` from `bfs2/io/manifest.py` → `{commit, branch, dirty}` (the BFS2 **code** version that produced the report; already degrades to `None`s outside a git checkout / packaged install, so safe in any deploy).
  - `config_hash` — `hash_dict(asdict(config_snapshot))` (also from `bfs2/io/manifest.py`) → deterministic hash of the exact tracking params used, for staleness/diff detection against a re-run.
  - `bfs2_version` — installed package version (`importlib.metadata.version("bfs2")`, guarded).
- **Report metadata block** (`build_lineage_qc_report`): a top-level `provenance` dict — `scene`, `classifier` (the dict above), `reproducibility` (git + config_hash + version), `generated_at`, `frame_interval_min`, `conservation_bounds`, plus `tracking_config` (from §5.1). This makes "what parameter / which classifier / which code revision drove this" explicit at the top of the JSON and the markdown. Pass `reproducibility=` and `classifier=` into the builder (gathered in the impure IO/callback layer; the builder stays pure).
- **Filenames** carry `scene` + `classifier` (§5.4 `_safe_stem`). Git/config hashes live in metadata only (not the filename — too noisy); optionally append the short `config_hash` (first 8 chars) to the stem if you want one-glance config diffing in the file list.
- **Markdown Provenance line** also prints `git {commit[:8]}{"-dirty" if dirty}` + `config_hash[:8]` so a pasted report is reproducible at a glance.
- **Wide CSV** stamps `scene` + `classifier_run` on every row (§5.4) so the flat table stays attributable after extraction.
- Tests: `classifier_provenance` with/without predictions + extras; `reproducibility_stamp` shape + graceful `git=None` outside a repo (monkeypatch `get_git_info`); report `provenance` block shape; `_safe_stem` includes scene + classifier (and `noclf` fallback).

## 6. Failure-mode classifier → knob to tune (the LLM-facing payload)

| Mode | Detection heuristic (post-hoc, from reconstructed metrics) | Reason names the knob |
| --- | --- | --- |
| `merge_undersegmentation` | volume jumps ≫ (>~1.5×) vs track median **and** a prev candidate disappears (n prev candidates ≥2 → 1 survivor); IoU term small | "volume spike + neighbor lost → raise `track_size_weight`, check segmentation merge" |
| `split_oversegmentation` | sharp volume drop **and** a new short-lived nearby track appears; or conservation violation `low` | "fragmentation → check `min_overlap_fraction`, mitosis thresholds" |
| `continuation_relabel` | single-child link (from `find_continuation_links`) with a frame gap | "track id relabel → search radius too small / enable gap closing (`track_max_gap_length`)" |
| `volume_conservation_violation` | parent from `find_conservation_violations` (ratio outside band) | "(D1+D2)/parent off-band → division miscalled" |
| `weak_link_high_cost` | reconstructed `total_cost` near `cost_threshold` (e.g. >0.8×) | "link barely survived; dominant term = `{dominant_term}` → tune its weight" |
| `ambiguous_candidates` | ≥2 candidates within radius with Δcost small (e.g. <0.1) | "near-tie linking → search radius too large or `dist_weight` too low" |
| `gate_violation` | displacement near `max_jump_factor·base` or |Δz| near `max_z_step` | "near hard gate → loosen `track_max_jump_factor` / `track_max_z_step`" |
| `none` | otherwise | — |

The wide `_instances.csv` carries every raw metric so the LLM can re-derive or override these heuristics.

## 7. Tests (CI requires a test per new function)

- **NEW** `tests/test_track_diagnostics.py` — `compute_velocity`; `enumerate_candidates` radius gating + z-anisotropy; `proxy_iou` bounds + monotonicity; `reconstruct_cost_terms` equals the hand-computed formula and sets `dominant_term`; `classify_failure_mode` one test per mode on synthetic instances; `build_instance_diagnostics` end-to-end on a tiny graph with injected `iou_fn`/`dump`; `summarize_failure_modes`.
- **NEW** `tests/test_track_diagnostics_io.py` — `load_tracking_config_snapshot` from a tmp `processing_parameters.csv` (incl. "auto" radius); `make_true_iou_fn` on tiny synthetic tracked TIFs; `load_link_diagnostics_dump` present/absent.
- **EXTEND** `tests/test_lineage_qc.py` — report embeds `tracking_config`/`instance_diagnostics`/`failure_mode_summary`; markdown has config table + legend; `write_*` emits `.svg` + `_instances.csv`.
- **EXTEND** `tests/test_visualization/test_lineage_tree.py` — `render_tree_svg` backward-compat (no args) + new labels/colors/flags content; shared `_emit_tree_svg`.
- **NEW** `tests/test_analytics/test_lineage_svg.py` — `render_lineage_qc_svg` from `(graph, layout, spans)` produces labeled nodes; `class_color_map`/`failure_mode_color_map`.
- **EXTEND** `tests/test_track_data.py` — `get_instance_diagnostics_frame` columns/order/scene filter.
- **EXTEND** `tests/test_ui/test_dashboard_app.py` — toggle present; callback writes svg path; graceful when no volume/class.
- **NEW (optional)** `tests/test_tracking/test_diagnostics_dump.py` — collector rows on a mocked cost matrix; no-op when flag False. Mark GPU lines `# pragma: no cover`.

## 8. Build sequence (dependency order)

1. `track_diagnostics.py` (pure) + tests — **the floor; everything else consumes it.**
2. `track_diagnostics_io.py` + `track_data.get_instance_diagnostics_frame` + config snapshot + tests.
3. Refactor `lineage_tree.py` (`_emit_tree_svg`) + `lineage_svg.py` + tests.
4. Extend `lineage_qc.py` (report + wide CSV + svg write) + tests.
5. Wire `app.py` callback + toggle + tests.
6. **Optional, last:** `diagnostics_dump.py` + config flag + tests (reconstruction must already stand alone).
7. `/verify` → `/verify-app` (Dash export round-trip on a real project) → `/simplify` → `/verify-app`.

Steps 1–5 ship the full feature on existing datasets with zero tracking re-run. Step 6 is purely additive fidelity.

## 9. Risks / watch-list

- **No tracking re-run for steps 1–5** — reconstruction reads only persisted artifacts + config. Confirm `processing_parameters.csv` is discoverable from `project_root` the same way `read_frame_interval_min` already finds it.
- **True-IoU memory** — loading consecutive `*_tracked.tif` per pair must follow the lazy/sample pattern in CLAUDE.md (Napari OOM notes); never materialize a full time-series. Cache per consecutive pair, free between pairs.
- **`xp = get_array_module()`** for any array math in mask IoU / candidate KD-tree paths (project rule; no direct `numpy` import in production).
- **Backward-compat SVG** — `render_tree_svg()` with no new args must byte-for-byte match today's napari output (existing test guards this).
- **CSV/LF endings**, `ruff`/`mypy` clean, and **tests for every new function** (Codecov gate). Format only changed files.
- Scene "all" vs single-scene: every store query + lineage load already respects `scene`; keep that.

## 10. Dynamic workflow to implement it

Save as `.claude/wf-lineage-qc-diagnostics.js` and run with the `Workflow` tool. Pure-core first (awaited barrier — every later module imports its contracts); then io/svg/report concurrently (they touch **disjoint files**), each reviewed as its impl lands; then the UI wiring (which depends on all three) after that awaited barrier; then the optional dump; then one verify gate.

> **Ordering note:** the UI consumer must run *after* io/svg/report exist, so it is a separate awaited `pipeline` rather than a fourth item in the same fan-out (a single pipeline runs all impl stages concurrently and would race the UI against its dependencies).

```javascript
export const meta = {
  name: 'lineage-qc-diagnostics',
  description: 'Implement LLM-grade lineage/tracking QC diagnostics export (plan: docs/plans/lineage-tracking-qc-diagnostics.md)',
  phases: [
    { title: 'Pure core',    detail: 'track_diagnostics.py + tests (barrier — defines data contracts)' },
    { title: 'Foundation',   detail: 'io/store/config, svg refactor, lineage_qc — disjoint files, parallel impl+review' },
    { title: 'UI wiring',    detail: 'app.py callback + toggle (depends on foundation)' },
    { title: 'Optional dump',detail: 'tracking diagnostics parquet (additive)' },
    { title: 'Verify',       detail: 'pytest + ruff + mypy' },
  ],
}

const PLAN = 'docs/plans/lineage-tracking-qc-diagnostics.md'
const read = `Read ${PLAN} in full before doing anything; follow CLAUDE.md (xp=get_array_module, LF endings, a unit test per new function, format only changed files).`

const reviewStage = (c) => agent(
  `${read} Adversarially review the just-written changes for module "${c.key}". Confirm: imports of the pure core are correct, ` +
  `no behavior change to existing paths (especially render_tree_svg default output and the volume_col guard in app.py), ` +
  `a unit test exists for every new function, and the code is ruff/mypy-clean by inspection. ` +
  `Report concrete file:line problems, or the single word "clean".`,
  { label: `review:${c.key}`, phase: c.reviewPhase, agentType: 'feature-dev:code-reviewer' }
).then(v => ({ ...c, review: v }))

const implStage = (phaseName) => (c) =>
  agent(c.prompt, { label: `impl:${c.key}`, phase: phaseName }).then(r => ({ ...c, summary: r }))

// Phase 1 — pure core is a hard prerequisite: implement + test before any fan-out.
phase('Pure core')
const core = await agent(
  `${read} Implement bfs2/analytics/track_diagnostics.py exactly per plan §5.1 and §6 ` +
  `(dataclasses TrackingConfigSnapshot/LinkCostTerms/InstanceDiagnostics; functions compute_velocity, ` +
  `enumerate_candidates, proxy_iou, reconstruct_cost_terms, classify_failure_mode, build_instance_diagnostics, ` +
  `summarize_failure_modes — PURE: no mask/DuckDB/GPU/subprocess imports). Then write tests/test_track_diagnostics.py ` +
  `covering every function incl. one test per failure mode. Run: pytest tests/test_track_diagnostics.py -q and make it green. ` +
  `Return the final exported symbol names + exact signatures so consumers can import them.`,
  { label: 'impl:track_diagnostics', phase: 'Pure core' }
)

// Phase 2 — io/svg/report touch DISJOINT files; safe to build concurrently. Each reviews as soon as its impl lands.
phase('Foundation')
const FOUNDATION = [
  { key: 'io+store', reviewPhase: 'Foundation', prompt: `${read} Implement bfs2/analytics/track_diagnostics_io.py (§5.2 + classifier_provenance + reproducibility_stamp §5.10, reusing get_git_info/hash_dict from bfs2/io/manifest.py) + bfs2/analytics/track_data.get_instance_diagnostics_frame (§5.7) + the config snapshot loader; add tests/test_track_diagnostics_io.py and extend tests/test_track_data.py. Touch ONLY these files. Pure-core API to import: ${core}` },
  { key: 'svg',     reviewPhase: 'Foundation', prompt: `${read} Refactor bfs2/visualization/lineage_tree.py to extract _emit_tree_svg(nodes, edges, ...) and add optional labels/colors/flags to render_tree_svg/render_all_trees_svg (§5.5, byte-for-byte backward-compatible when the new args are omitted), and add bfs2/analytics/lineage_svg.py (§5.6: render_lineage_qc_svg + class_color_map + failure_mode_color_map). Touch ONLY these files. Extend tests/test_visualization/test_lineage_tree.py + add tests/test_analytics/test_lineage_svg.py.` },
  { key: 'report',  reviewPhase: 'Foundation', prompt: `${read} Extend bfs2/analytics/lineage_qc.py per §5.4 + §5.10: build_lineage_qc_report gains keyword args config_snapshot/instance_diagnostics/classifier/reproducibility and embeds tracking_config + instance_diagnostics + failure_mode_summary + provenance{scene,classifier,reproducibility:git+config_hash+version}. KEEP THE BUILDER PURE — git/hash are passed in, never computed here. Filename stem -> lineage_qc_{scene}_{classifier}_{ts} (noclf fallback). Markdown gains a provenance line (git+config_hash short) + cost-config table + per-instance table + failure-mode legend. Add _write_instance_diagnostics_csv (wide table stamped with scene+classifier_run) and svg write in write_lineage_qc_report. Touch ONLY this file. Extend tests/test_lineage_qc.py. Pure-core API to import: ${core}` },
]
const foundation = await pipeline(FOUNDATION, implStage('Foundation'), reviewStage)

// Phase 3 — UI wiring depends on io/svg/report being present; runs only after the awaited barrier above.
phase('UI wiring')
const ui = await pipeline(
  [{ key: 'ui', reviewPhase: 'UI wiring', prompt: `${read} Wire bfs2/ui/dashboard/app.py _export_lineage_qc (lines ~5363-5395) + add the true-IoU dmc.Switch toggle per §5.8: load cfg_snap via load_tracking_config_snapshot, clf via classifier_provenance(store), repro via reproducibility_stamp(project_root, cfg_snap), frame via store.get_instance_diagnostics_frame(scene); build diags + the labeled SVG; pass config_snapshot/instance_diagnostics/classifier/reproducibility into build_lineage_qc_report and svg into write_lineage_qc_report; status text lists all paths. Keep the existing volume_col guard and graceful no-predictions (noclf) behavior. Touch ONLY app.py. Extend tests/test_ui/test_dashboard_app.py.` }],
  implStage('UI wiring'),
  reviewStage,
)

// Phase 4 — optional dump, additive; only after reconstruction stands alone.
phase('Optional dump')
const dump = await agent(
  `${read} Implement bfs2/tracking/diagnostics_dump.py + the build_overlap_cost_matrix/_track_overlap hook gated ` +
  `behind a new config track_dump_diagnostics (default False; §5.3, §5.9 — also add it to BFS2Configuration + TrackingParameters + CSV docs). ` +
  `NO behavior change when False. Mark GPU-only lines '# pragma: no cover'. Add tests/test_tracking/test_diagnostics_dump.py. ` +
  `Make track_diagnostics_io.load_link_diagnostics_dump read the parquet and have build_instance_diagnostics prefer it when present.`,
  { label: 'impl:diagnostics_dump', phase: 'Optional dump' }
)

// Phase 5 — single verify gate over the whole change.
phase('Verify')
const verify = await agent(
  `${read} Run, in order: pytest -m "not slow and not gpu" -q ; ruff check bfs2/ tests/ ; mypy bfs2/. ` +
  `Fix any failures introduced by this feature (do NOT touch files unrelated to this feature). ` +
  `Then summarize: files changed, tests added, pass/fail of each gate, and any remaining gaps vs the plan.`,
  { label: 'verify', phase: 'Verify' }
)

return { core, foundation, ui, dump, verify }
```

After the workflow returns, run `/verify-app` manually (Dash export round-trip on a real project — the SVG + wide CSV can't be validated headless), then `/simplify`, then `/commit-push-pr`.
