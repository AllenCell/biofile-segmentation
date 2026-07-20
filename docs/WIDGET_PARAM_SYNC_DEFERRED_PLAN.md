# Widget ↔ Param-Sync — Deferred-Item Implementation Plans

Implementation plans for the deferred widget↔param-sync items (H7, H8, M-SEG1, M-VIZ1, M-FEAT2, M-PIPE2, and the M-PRE2/M-POST2/L-DEAD1/L-DEAD2 cleanups). Awaiting user sign-off on the flagged decisions before implementation. Companion to `WIDGET_PARAM_SYNC_REMEDIATION_PLAN.md` / `WIDGET_PARAM_SYNC_VALIDATION_RESULTS.md`.

> **All line numbers below were verified against branch `fix/widget-param-sync`.** Per the companion docs' mkdocs `--strict` convention, every source location is an inline code span (e.g. `bfs2/config/_default_params.py:283`) — never a markdown link to a `.py` file.

---

## Decision summary

| Item | Keys (short) | Recommendation | Effort | Changes default output? | Decision resolved |
|------|--------------|----------------|--------|-------------------------|-------------------|
| **WPS-H7** | `track_*` quality filters (10 keys) | wire | high | No (opt-in; no-op at defaults) | **Resolved** — wired opt-in; all gate defaults set to disabled sentinels |
| **WPS-H8** | `track_split_on_outlier_step`, `track_outlier_k_sigma`, `track_global_window` | decision | low | No (default unchanged) | **Resolved** — KEEP default True (k_sigma=3.0); no code change |
| **WPS-M-SEG1** | `seg_gpu_roi`, `seg_roi_*`, `seg_crop_*`, `seg_merged_*`, `seg_use_gpu_filtering`, `seg_resize_method`, `seg_write_async`, `seg_io_max_workers` (22 keys) | wire-or-remove (user picks) | high | No (no-op at defaults) | **Resolved** — wired `seg_gpu_roi`/`seg_use_gpu_filtering`/`seg_crop_*` (no-op; smooth_radius option a); removed the dead keys |
| **WPS-M-VIZ1** | `viz_colormap`, `viz_auto_contrast`, `viz_3d`, `viz_label_colormap`, `viz_tracks_display`, `viz_outlines` | wire | medium | No (no-op at defaults) | **Resolved** — wired all 6; `viz_label_colormap` applies to non-tracked masks only |
| **WPS-M-FEAT2** | `feat_compartment_encoding`, `cp_neighbor_mask` | wire-or-remove (user picks) | medium | No (sidecar only) | **Resolved** — wired separate-tables emitter (no-op at default encoding); `cp_neighbor_mask` KEEP |
| **WPS-M-PIPE2** | `pipeline_postprocess_*` (Group A), `batch_*` (Group B) (11 keys) | remove | high | No | **Resolved** — REMOVED both groups (sub-flags + Batch Processing tab) |
| **WPS-cleanups** (M-PRE2, M-POST2, L-DEAD1, L-DEAD2) | `zatt_boost_only`, `post_selected_channels`, `blackref_auto_detect`, 9 `zatt_*` orphans, `denoise_save_raw`, (`denoise_shard_min_tp` keep) | remove | low | No | **Resolved** — REMOVED 12 keys; `denoise_shard_min_tp` kept runner-only |

---

## WPS-H7 — Track quality post-filters (10 keys)

> **STATUS: IMPLEMENTED — wired opt-in, verified no-op at defaults.** Pure `filter_tracks_by_rules()` added in `bfs2/tracking/track_postprocessing.py`, invoked in `process_position_group` after mitosis cleanup and before stats, gated on "any filter enabled" and try/except-guarded. Every gate default was set to its DISABLED sentinel across ALL entry points (`bfs2/config/_default_params.py`, `bfs2/config/processing_parameters.csv`, `TrackingRequest` in `bfs2/types/requests.py`, `bfs2/adapters/params_adapter.py`, `bfs2/api.py` base_params, `bfs2/ui/streamlit_app/pages/track.py`): `track_min_length=1`, `track_max_length=0`, `track_min_displacement=0`, `track_max_displacement=0`, `track_start_before=0`, `track_end_after=0`, `track_max_gap_frac=1.0`, `track_remove_edge=False`, `track_remove_incomplete=False`, `track_remove_div_artifacts=False`. Default scientific output is UNCHANGED; the filter acts only when a scientist sets a value. KNOWN LIMITATION: it affects the analysis tables (`tracking_statistics.csv`/`tracking_data.json`) only — already-written per-timepoint tracked-mask TIFFs are NOT retroactively filtered.

**Recommendation:** wire — the 10 `track_*` quality-filter keys forward end-to-end but no tracking consumer reads them; add a pure `filter_tracks_by_rules()` and invoke it post-cleanup, pre-stats.

CONFIRMED DEAD-END: all 10 keys are forwarded end-to-end but NO tracking consumer reads them. Forwarding chain verified: UI/CSV → `bfs2/adapters/params_adapter.py:291,307-315` → `TrackingRequest` fields (`bfs2/types/requests.py:426,475-483`) → `bfs2/api.py:1039,1064-1072` base_params → `process_position_group(params=...)`. A grep for the consumed forms across `bfs2/tracking/` returns ZERO hits — the keys land in `params` and are never consumed; no track post-filter step exists in the orchestrator.

Data shapes (verified): `tracker.tracks` is `dict[int, list[Nucleus]]` (`nucleus_tracker.py:284`); each `Nucleus` exposes `.timepoint`, `.centroid=(z,y,x)`, `.area`, `.volume_um3`, `.track_id`, `.parent_id`, `.children_ids` (`nucleus_tracker.py:125-146`). **`Nucleus.bbox` is ALWAYS None** (extraction only sets centroid+area+volume, `nucleus_tracker.py:1194-1234,1266-1329`), so edge detection MUST use the centroid vs image_shape with a voxel margin, not bbox. `image_shape` is read via `load_single_mask(file_list[0][0]).shape` (already imported at `orchestrator.py:30`); `n_timepoints = len({tp for _, tp in file_list})`. No collision with the separate legacy `run_post_filter` (`track_postprocessing.py:254-329`, gated on `params['post_filter']`).

### Exact edits

- `bfs2/tracking/track_postprocessing.py` (after `run_post_filter`, ends line 329, before `clean_mitotic_lineages` line 332; reuse the module numpy import at line 15) → ADD `filter_tracks_by_rules(tracks, *, image_shape, min_track_length, max_track_length, min_displacement, max_displacement, must_start_before, must_end_after, max_gap_fraction, remove_edge, remove_incomplete, remove_division_artifacts, n_timepoints) -> tuple[dict, dict]`. Pure CPU numpy on the in-memory dict; returns `(kept_tracks, removed_counts)`. See sketch for exact gate semantics + disabled sentinels.
- `bfs2/tracking/orchestrator.py` (read the 10 keys near the other post-processing reads ~line 371-390, coercing CSV strings via the existing `str(...).lower() in ("true","1","yes")` idiom at lines 287-291,351-355,375-379; INVOKE after the mitosis-cleanup block lines 633-648 and BEFORE `stats = tracker.get_tracking_statistics()` line 651) → ADD a gated invocation: build `any_filter_enabled`; if `write_outputs and any_filter_enabled`: derive `image_shape` via `load_single_mask(file_list[0][0]).shape` and `n_timepoints`; call `filter_tracks_by_rules(...)`; assign `tracker.tracks = kept`; log `removed_counts`. Wrap in try/except like the sibling blocks (lines 593-601, 632-648) so a filter failure degrades gracefully.
- `bfs2/config/processing_parameters.csv` (line 141: `track_min_length,3,track,Minimum track length (frames)`) → (Option B) change default `3 -> 1` so the hard length filter is no-op by default; update description to `Minimum track length (frames); 1=disabled`.
- `bfs2/config/_default_params.py` (line 2432: `track_min_length` row) → (Option B) change `"Value": "3" -> "1"` to mirror the CSV.
- `bfs2/adapters/params_adapter.py` (line 291: `min_track_length=_get_param(params, "track_min_length", 3)`) → (Option B) change fallback `3 -> 1`. Also align the other scattered `3` literals: `pages/track.py:2417`, `api.py` default path, `actions/pipeline_actions.py:264`, `cli.py:3322` (via `track_defaults.min_track_length`), and `TrackingRequest` field default `requests.py:426` — for Option B all should be `1`, or the no-op-at-default guarantee breaks per entry point.
- `bfs2/tracking/__init__.py` (lazy-export table near lines 71-72/79-80/139) → OPTIONAL: add `filter_tracks_by_rules` to the lazy-import map and `__all__` for symmetry/testability; not strictly required since the orchestrator imports it directly.
- `tests/test_tracking/test_track_post_filters.py` (NEW file; model on `tests/test_tracking/test_mitosis_cleanup.py` helper style, `_make_nucleus(...)` at lines 9-15) → ADD `@pytest.mark.unit` tests for each gate plus a no-op-at-defaults test and a forwarding test.

### New code

```python
### bfs2/tracking/track_postprocessing.py  (new pure function)

def filter_tracks_by_rules(
    tracks: dict,                      # dict[int, list[Nucleus]]
    *,
    image_shape: tuple,                # (Z, Y, X) of one mask frame
    min_track_length: int,
    max_track_length: int,
    min_displacement: float,
    max_displacement: float,
    must_start_before: int,
    must_end_after: int,
    max_gap_fraction: float,
    remove_edge: bool,
    remove_incomplete: bool,
    remove_division_artifacts: bool,
    n_timepoints: int,
    edge_margin_vox: float = 0.0,      # centroid within this many voxels of any border = edge
) -> tuple[dict, dict]:
    """Quality-filter tracks in-memory. Returns (kept_tracks, removed_counts).

    Each gate is a NO-OP at its DISABLED sentinel so the function is safe to call
    unconditionally:
      - min_track_length    : <= 1   -> disabled (keep all lengths)
      - max_track_length    : <= 0   -> disabled (no upper bound)
      - min_displacement    : <= 0.0 -> disabled
      - max_displacement    : <= 0.0 -> disabled
      - must_start_before   : <= 0   -> disabled
      - must_end_after      : <= 0   -> disabled
      - max_gap_fraction    : >= 1.0 -> disabled (or treat <0 as disabled; 0.2 = strict)
      - remove_edge         : False  -> disabled
      - remove_incomplete   : False  -> disabled
      - remove_division_artifacts : False -> disabled
    """
    counts = {
        "short": 0, "long": 0, "low_displacement": 0, "high_displacement": 0,
        "late_start": 0, "early_end": 0, "gappy": 0, "edge": 0,
        "incomplete": 0, "division_artifact": 0,
    }
    if not tracks:
        return tracks, counts

    z_max, y_max, x_max = (image_shape + (0, 0, 0))[:3] if len(image_shape) >= 3 \
        else (1,) + tuple(image_shape)  # promote 2D (Y,X) -> (1,Y,X)

    kept = {}
    for tid, nuclei in tracks.items():
        if not nuclei:
            continue
        pts = sorted(nuclei, key=lambda n: n.timepoint)
        tps = [int(p.timepoint) for p in pts]
        start_tp, end_tp = tps[0], tps[-1]
        length = len(pts)                       # observed (non-gap) frames
        span = end_tp - start_tp + 1            # frames covered including gaps

        # --- length gates ---
        if min_track_length > 1 and length < min_track_length:
            counts["short"] += 1; continue
        if max_track_length > 0 and length > max_track_length:
            counts["long"] += 1; continue

        # --- displacement = net start->end euclidean dist of centroids (voxels) ---
        if (min_displacement > 0.0 or max_displacement > 0.0):
            c0 = pts[0].centroid; c1 = pts[-1].centroid
            if c0 is not None and c1 is not None:
                disp = float(np.linalg.norm(np.asarray(c1, float) - np.asarray(c0, float)))
                if min_displacement > 0.0 and disp < min_displacement:
                    counts["low_displacement"] += 1; continue
                if max_displacement > 0.0 and disp > max_displacement:
                    counts["high_displacement"] += 1; continue

        # --- temporal-window gates (frame indices) ---
        if must_start_before > 0 and start_tp > must_start_before:
            counts["late_start"] += 1; continue
        if must_end_after > 0 and end_tp < must_end_after:
            counts["early_end"] += 1; continue

        # --- gap fraction: (span - observed) / span ---
        if 0.0 <= max_gap_fraction < 1.0 and span > 0:
            gap_frac = (span - length) / span
            if gap_frac > max_gap_fraction:
                counts["gappy"] += 1; continue

        # --- incomplete: must span the full series start_tp==first, end_tp==last ---
        # n_timepoints is the count of distinct frames in the group; a complete
        # track is observed in every frame (span == n_timepoints and no gaps).
        if remove_incomplete and n_timepoints > 0:
            if span < n_timepoints or length < n_timepoints:
                counts["incomplete"] += 1; continue

        # --- edge: ANY centroid within edge_margin_vox of an image border ---
        # bbox is unavailable on Nucleus, so use the centroid (z,y,x). With the
        # default margin 0.0 this only catches centroids exactly on the border;
        # callers wanting a real edge band must pass a positive edge_margin_vox.
        if remove_edge:
            on_edge = False
            for p in pts:
                c = p.centroid
                if c is None:
                    continue
                z, y, x = c
                if (z <= edge_margin_vox or z >= (z_max - 1) - edge_margin_vox or
                    y <= edge_margin_vox or y >= (y_max - 1) - edge_margin_vox or
                    x <= edge_margin_vox or x >= (x_max - 1) - edge_margin_vox):
                    on_edge = True; break
            if on_edge:
                counts["edge"] += 1; continue

        # --- division artifact: short daughter track (parent_id set) ---
        # Defined on the daughter's own length; mirrors clean_mitotic_lineages'
        # "removed_short" but here only as a coarse post-filter. A daughter is a
        # track whose first nucleus has parent_id set.
        if remove_division_artifacts:
            is_daughter = pts[0].parent_id is not None
            if is_daughter and length < max(2, min_track_length):
                counts["division_artifact"] += 1; continue

        kept[tid] = nuclei

    return kept, counts


### bfs2/tracking/orchestrator.py  (read keys ~line 390, after post_filter_params block)

    # WPS-H7 track post-filters (10 keys forwarded but previously dropped).
    flt_min_len   = int(params.get("min_track_length", 1))
    flt_max_len   = int(params.get("max_track_length", 0))
    flt_min_disp  = float(params.get("min_displacement", 0.0))
    flt_max_disp  = float(params.get("max_displacement_filter", 0.0))
    flt_start_before = int(params.get("must_start_before", 0))
    flt_end_after    = int(params.get("must_end_after", 0))
    flt_gap_frac  = float(params.get("max_gap_fraction", 0.2))
    def _as_bool(v, d):
        return (str(v).strip().lower() in ("true","1","yes")) if not isinstance(v, bool) else v
    flt_remove_edge       = _as_bool(params.get("remove_edge", True), True)
    flt_remove_incomplete = _as_bool(params.get("remove_incomplete", False), False)
    flt_remove_div        = _as_bool(params.get("remove_division_artifacts", True), True)

    any_filter_enabled = (
        flt_min_len > 1 or flt_max_len > 0 or flt_min_disp > 0.0 or flt_max_disp > 0.0
        or flt_start_before > 0 or flt_end_after > 0
        or (0.0 <= flt_gap_frac < 1.0)            # NOTE: 0.2 default makes gap gate "on"
        or flt_remove_edge or flt_remove_incomplete or flt_remove_div
    )

### orchestrator.py invocation — insert AFTER mitosis cleanup (after line 648),
### BEFORE `stats = tracker.get_tracking_statistics()` (line 651):

    if write_outputs and any_filter_enabled and tracker.tracks:
        try:
            from .track_postprocessing import filter_tracks_by_rules
            # image_shape from one frame; n_timepoints from this group's file_list
            try:
                _probe = load_single_mask(file_list[0][0])
                image_shape = tuple(_probe.shape) if _probe is not None else (1, 1, 1)
                del _probe
            except Exception:
                image_shape = (1, 1, 1)
            n_timepoints = len({tp for _, tp in file_list})
            before_n = len(tracker.tracks)
            kept, removed_counts = filter_tracks_by_rules(
                tracker.tracks,
                image_shape=image_shape,
                min_track_length=flt_min_len,
                max_track_length=flt_max_len,
                min_displacement=flt_min_disp,
                max_displacement=flt_max_disp,
                must_start_before=flt_start_before,
                must_end_after=flt_end_after,
                max_gap_fraction=flt_gap_frac,
                remove_edge=flt_remove_edge,
                remove_incomplete=flt_remove_incomplete,
                remove_division_artifacts=flt_remove_div,
                n_timepoints=n_timepoints,
            )
            tracker.tracks = kept
            logger.info(
                f"Track post-filter: kept {len(kept)}/{before_n} tracks; removed={removed_counts}"
            )
        except Exception as e:
            logger.warning(f"Track post-filter failed: {e}")
            if debug_mode:
                logger.debug(traceback.format_exc())

# Placement rationale: AFTER mitosis cleanup (633-648) so division-artifact
# removal sees the cleaned lineage, and BEFORE get_tracking_statistics (651) and
# the tracking-data save (744) so stats/CSV/JSON reflect the filtered set. The
# tracked-mask TIFFs are already written per-timepoint earlier (lines 506-531,
# 566-583) using build_tracked_mask, so they will NOT reflect post-filter
# removals — see open_questions (mask/stat divergence).
```

### Tests

- `test_filter_tracks_by_rules_no_op_at_disabled_sentinels`: all gates disabled keeps every track unchanged.
- `test_filter_min_track_length_drops_short`: `min_track_length=3` drops a 2-frame track, keeps a 3-frame track, increments `counts['short']`.
- `test_filter_min_track_length_le_1_is_noop`: `min_track_length=1` keeps a 1-frame track.
- `test_filter_max_track_length_drops_long`: `max_track_length=5` drops a 6-frame track; `0` keeps it.
- `test_filter_min_displacement_drops_stationary`: start==end centroid dropped when `min_displacement>0`; kept at `0.0`.
- `test_filter_max_displacement_drops_fast`: large net centroid shift dropped when `max_displacement` set; kept at `0.0`.
- `test_filter_must_start_before_drops_late_start`: track starting at tp=5 dropped when `must_start_before=3`; kept at `0`.
- `test_filter_must_end_after_drops_early_end`: track ending at tp=2 dropped when `must_end_after=8`; kept at `0`.
- `test_filter_max_gap_fraction_drops_gappy`: track at tp `[1,5]` (gap_frac 0.6) dropped at `0.2`; kept at `>=1.0`.
- `test_filter_remove_edge_drops_border_centroid`: centroid at `(0,y,x)` dropped when `remove_edge=True`; interior kept; `False` keeps border.
- `test_filter_remove_edge_2d_image_shape`: passing 2D `(Y,X)` promotes to `(1,Y,X)` without error.
- `test_filter_remove_incomplete_drops_partial`: with `n_timepoints=10`, a tp 1..4 track dropped when `remove_incomplete=True`; full-span gapless kept.
- `test_filter_remove_division_artifacts_drops_short_daughter`: 1-frame daughter (parent_id set) dropped; non-daughter 1-frame NOT dropped by this gate.
- `test_filter_returns_removed_counts`: counts sum to (input - kept) and tag each reason.
- `test_filter_empty_tracks_returns_empty`: `filter_tracks_by_rules({}, ...)` returns `({}, all-zero counts)`.
- `test_orchestrator_any_filter_enabled_guard`: assert the expression is False at no-op defaults, True when any key set (extract a tiny pure helper if needed).
- `test_wps_h7_base_params_forwarding`: mirror `test_wps_h8_forwarding.py` — assert `params_to_tracking_request` maps all 10 keys and `api.run_tracking` getattr forwarding (`api.py:1064-1072`) reproduces them in base_params.

### Behavior change

At CURRENT registry defaults (`track_min_length=3`, `track_remove_edge=True`, `track_max_gap_frac=0.2`, `track_remove_div_artifacts=True`), wiring these filters WITHOUT mitigation CHANGES SCIENTIFIC OUTPUT for every run: it would drop all <3-frame tracks, drop tracks touching the border, drop tracks with >20% gaps, and drop short daughter tracks — a large silent change to track counts. The blueprint pairs the wire with three mitigations (Option B): (1) change `track_min_length` registry/adapter default `3->1`; (2) every gate is no-op at its disabled sentinel; (3) the whole block is skipped unless `any_filter_enabled`. HOWEVER `remove_edge` (True), `remove_division_artifacts` (True), and `max_gap_frac` (0.2 = active) are NOT no-op at their registry defaults — so even with Option B, enabling the consumer still changes output unless those three defaults are flipped to their disabled sentinels (False / False / >=1.0) OR the user explicitly accepts edge/gap/daughter filtering as intended default behavior.

### Decisions needed

> ⚠ **DECISION 1 (`track_min_length` default):** (A) keep registry default 3 and filter by default — drops all <3-frame tracks every run; matches the UI's apparent intent but silently changes output. NOT recommended. (B) [RECOMMENDED] make the length gate no-op at `<=1` and change the registry/adapter/request defaults `3->1` (edits: `processing_parameters.csv:141`, `_default_params.py:2432`, `params_adapter.py:291`, `requests.py:426`, plus the scattered `3` literals at `api.py` default path, `pages/track.py:2417`, `actions/pipeline_actions.py:264`, `cli.py` track_defaults). Filter becomes opt-in; zero output change unless raised. (C) add a master toggle `track_post_filter_enabled` (default False) gating the whole block, leaving the 10 sub-defaults untouched — simplest single switch, adds an 11th key.
>
> ⚠ **DECISION 2 (`remove_edge`=True, `max_gap_frac`=0.2, `remove_div_artifacts`=True):** to preserve current output exactly, also flip these three to their disabled sentinels (`track_remove_edge=False`, `track_max_gap_frac=1.0`, `track_remove_div_artifacts=False`) so the wired filter is a true no-op until a scientist opts in? OR accept that turning on the consumer applies edge-removal, 20%-gap-removal, and daughter-artifact-removal by default (the values currently shipped in the CSV)?
>
> ⚠ **DECISION 3 (Option C as alternative):** prefer a single master toggle (`track_post_filter_enabled`, default False) instead of relying on per-key sentinels? Safest for "no-op at defaults", avoids touching any of the 10 existing defaults, at the cost of one new key.
>
> ⚠ **DECISION 4 (edge semantics):** `Nucleus.bbox` is never populated, so edge detection uses the CENTROID vs image border with `edge_margin_vox` (default 0.0). A nucleus near the edge but whose centroid is interior will NOT be flagged. Acceptable, or populate bbox in `extract_nuclei_from_mask` (larger change, touches the hot extraction path) for true touching-edge detection?

### Open questions (domain)

> ❓ **DOMAIN:** 1. **MASK/STAT DIVERGENCE:** tracked-mask TIFFs are written per-timepoint (`orchestrator.py:506-531, 566-583`) BEFORE this filter runs, so post-filter `tracking_statistics.csv`/`tracking_data.json` (saved at 651/744) will list FEWER tracks than appear in the `*_tracked.tif` files. Acceptable (filter affects tables not images), or must removed IDs be zeroed in the already-written TIFFs (extra I/O pass)? 2. **INCOMPLETE definition:** does "full series" mean the full acquisition (global min..max across ALL positions) or this group's observed frame count? Blueprint uses the group's `n_timepoints`. 3. **DISPLACEMENT units:** blueprint computes net start→end displacement in VOXELS (per CSV description "(pixels)"); elsewhere stats convert to µm via `spacing_zyx`. Voxels or µm? 4. **GAP FRACTION default** (`track_max_gap_frac=0.2`) is "active" at its default; confirm 0.2 intended as default-on, or the disabled sentinel is `>=1.0`. 5. **DIVISION-ARTIFACT overlap:** `clean_mitotic_lineages` already removes short daughters (`min_daughter_track_length`, default 2) when mitosis is on (`orchestrator.py:633-648`); `remove_division_artifacts` is a SECOND overlapping removal. Skip the gate when cleanup already ran?

### Effort

high

---

## WPS-H8 — Outlier-step splitting default (True vs False)

> **DECISION: KEEP True (option A) — no code change.** `track_split_on_outlier_step` stays True with `k_sigma=3.0`; the runner honors the registry/UI default (outlier-step splitting on). The True-vs-False scientific call was resolved in favor of preserving the just-landed H8 wiring and the UI checkbox users have always seen.

**Recommendation:** decision — H8 forwarding already lands end-to-end; the question is whether `track_split_on_outlier_step` should stay True (option A, current) or flip to False (option B, historical runner behavior).

What the feature does (verified): `bfs2/tracking/outlier_splitter.py:24` `split_tracks_on_outlier_steps(...)` for every track with len >= 3 (line 80) computes frame-to-frame displacements (line 85), threshold `max(1.5*base, median + k_sigma*std)` (line 95), finds the FIRST exceeding step (lines 98-104), and CUTS the track there: head keeps the original id, tail gets a new track_id (lines 107-121). Net effect: track COUNT increases; long tracks with a "teleport" are severed. Invocation gate: `bfs2/tracking/orchestrator.py:374-379` coerces the param, then line 593 `if write_outputs and split_on_outlier:` calls `tracker.split_on_outlier_step(k_sigma=outlier_k_sigma)` (method at `nucleus_tracker.py:1097`) — hard on/off gate. Current registry path is all True/3.0 (`_default_params.py:2388-2392`, `processing_parameters.csv:138`, `params_adapter.py:319`, `pages/track.py:2451`, `requests.py:487`, UI checkbox `pages/track.py:1986-1991` default True; auto-tuner `auto_tuner.py:296,309` True).

KEY DIVERGENCE: a SEPARATE parallel dataclass `TrackingParameters` at `bfs2/config/parameter_schema.py:492` still holds the OLD `split_on_outlier_step: bool = False` and `outlier_k_sigma: 4.0` (line 493). It does NOT feed params_adapter or orchestrator (no live-path refs) — dead/parallel — but it makes the codebase inconsistent and is what `tests/test_config/test_parameter_schema.py:280` asserts.

Recommendation: KEEP option A (registry default True). The UI checkbox has displayed True for the entire life of the feature; `k_sigma` was simultaneously tightened 4.0→3.0; the only real defect is the stale parallel schema + its test. Defer the True-vs-False scientific call to the user.

### Exact edits

- `bfs2/config/_default_params.py` (line 2389, the `track_split_on_outlier_step` row's "Value") → OPTION B ONLY: change `"Value": "True" -> "Value": "False"`; also flip `bfs2/config/processing_parameters.csv:138`. Leave `outlier_k_sigma` at 3.0 unless user wants 4.0. RECOMMENDED option A = no edit here.
- `bfs2/config/parameter_schema.py` (lines 492-493) → REGARDLESS of A/B, reconcile the stale parallel dataclass. Option A (recommended): `split_on_outlier_step: bool = False -> = True`, `outlier_k_sigma: float = 4.0 -> = 3.0`. Option B: leave as-is. Off the live runner path but should not contradict the registry.
- `tests/test_config/test_parameter_schema.py` (line 280 `assert params.split_on_outlier_step is False`) → update to match the chosen schema default. Option A: `assert params.split_on_outlier_step is True` (+ `assert params.outlier_k_sigma == 3.0`). Option B: leave unchanged. Only edit if the schema default changes.
- `tests/test_tracking/test_wps_h8_forwarding.py` (module docstring lines 8-12 describing obsolete defaults; assertions at 50,66,78,170) → No assertion changes for option A (already assert True). For option B, flip the registry-default-forwarding tests to False; the explicit-False/bool-coercion tests stay. Recommend updating the stale docstring (lines 8-12) to state CURRENT defaults (6/True/3.0) regardless of A/B.

### New code

No new code. This is a default-value/decision item plus a stale-schema reconciliation. The only edits are one-line Value changes in registry/schema/tests as enumerated above. No new functions or signatures.

### Tests

- Option A: update `tests/test_config/test_parameter_schema.py:280 -> assert ... is True`; add `assert params.outlier_k_sigma == 3.0`.
- Add a registry-default test: build a params dict WITHOUT `track_split_on_outlier_step`, run through `build_tracking_request`/`params_adapter`, assert `request.split_on_outlier_step is True` and `outlier_k_sigma == 3.0`.
- Add an orchestrator gate NO-OP test: with `split_on_outlier_step=False`, assert `tracker.split_on_outlier_step` never invoked (mock) and ids unchanged; with True, assert invoked with k_sigma from the param (locks `orchestrator.py:593-595`).
- Option B only: flip the registry-default-forwarding assertions (`test_wps_forwarding.py:170` and the unprefixed-default cases) to expect False; keep explicit-False/bool-coercion tests unchanged.
- Update the obsolete docstring in `test_wps_h8_forwarding.py:8-12` to current registry defaults (6/True/3.0) regardless of A/B (doc-only).

### Behavior change

Option A (KEEP, recommended): zero runtime change vs the just-landed H8 wiring — outlier-step splitting stays ON with k_sigma=3.0. This DOES differ from the pre-H8 hardcoded runner (OFF/4.0): default output now includes splitting, so default runs may produce MORE tracks. Must be called out. Option B (FLIP to False): restores the exact pre-H8 default output; the UI checkbox would still display True unless `track.py:1989` is also reconciled (UI-vs-registry mismatch), so option B should also touch it. The schema/test reconciliation edits are behavior-neutral for the runner.

### Decisions needed

> ⚠ **DECISION:** Should `track_split_on_outlier_step` default TRUE (option A — splitting ON, matches the UI checkbox users have always seen and the tightened k_sigma=3.0) or FALSE (option B — preserve the historical pre-H8 runner default of no splitting)? This changes default track COUNTS and downstream track-level features — a scientific-output decision, not a pure wiring call. Migration note for option B: existing user CSVs already containing `track_split_on_outlier_step,True` keep splitting ON (registry default only affects files that omit the row / fresh installs) — frame the change as "new/fresh-default OFF, existing-explicit-True unaffected".

### Open questions (domain)

> ❓ **DOMAIN:** Is outlier-step track splitting (severing at the first frame-to-frame displacement exceeding `max(1.5*nucleus_diameter, median + 3*std)`) a desirable DEFAULT? (1) For typical motility/jump magnitudes, is k_sigma=3.0 appropriately conservative, or does it risk over-splitting genuinely fast-moving nuclei into spurious short tracks? (2) Do downstream analyses (lineage, mitosis detection, track-length statistics) assume tracks are NOT post-split by default — would silently turning this ON corrupt expected outputs? (3) Has any published/validated result been generated with the old OFF default that must stay reproducible? Answers determine A vs B and whether k_sigma should be 3.0 or 4.0.

### Effort

low

---

## WPS-M-SEG1 — Segmentation knobs (22 keys, wire-or-remove)

> **STATUS: IMPLEMENTED — wired the keep-keys (no-op at defaults), removed the dead keys.** WIRED `seg_gpu_roi`, `seg_use_gpu_filtering`, and the `seg_crop_*` family (`bfs2/segmentation/orchestrator.py`, `bfs2/segmentation/roi_detection.py`), all no-op at current defaults; `seg_crop_smooth_radius=0`/blank falls back to `merged_smoothing_sigma` (option a — prior reseg smoothing preserved). REMOVED the dead keys `seg_roi_timeout` (+ the `SegmentationRequest.roi_timeout` field and its api/cli mappings), `seg_skip_roi_if_slow`, `seg_roi_temporal_smoothing`, `seg_roi_smoothing_window`, `seg_write_async`, `seg_io_max_workers`, `seg_resize_method`, `seg_merged_threshold` (orphan; the consumed key is `seg_merged_volume_threshold`), `seg_merged_min_volume`, `seg_merged_max_volume`, `seg_merged_reseg_method` — from registry, schema, collector, widgets, and CSV. (`seg_debug_mode` + `seg_verbose_logging` were already wired in Phase 2.)

**Recommendation:** wire-or-remove (user picks) — 15 persisted-but-unread segmentation knobs (22 keys; crop is a family of 9). Verdicts vary by group; most wires are no-op at defaults.

Verdicts by group (all line numbers re-confirmed on `fix/widget-param-sync`):

- **(A) `seg_gpu_roi` — WIRE (low, no-op at default).** Never read in orchestrator (only `seg_roi_enable/_threshold_method/_padding` etc. at `orchestrator.py:1988-1998`; grep ZERO consumers). The CLI already treats it as the live ROI GPU toggle (`cli_parity.py:307`). `detect_roi_smart` (`roi_detection.py:2517`, `gpu_roi_detection: bool = True` at :2523) and `detect_multi_roi_smart` (:2633, param at :2640) accept it but the two call sites (`orchestrator.py:2882` single, :2866 multi) DON'T pass it. Wire = read once + pass to both.
- **(B) `seg_roi_timeout` + `seg_skip_roi_if_slow` — WIRE-OR-REMOVE.** `seg_roi_timeout` round-trips through `SegmentationRequest.roi_timeout` (`requests.py:298` default=15; written `api.py:668`, `cli.py:2814/2919`) but `request.roi_timeout` is NEVER read. `seg_skip_roi_if_slow` has zero consumers. NO timeout/watchdog infra exists in `segmentation/`. Recommend REMOVE unless user wants the watchdog.
- **(C) `seg_roi_temporal_smoothing` + `seg_roi_smoothing_window` — REMOVE recommended; DOMAIN.** Zero consumers. An ADJACENT already-typed temporal-ROI mechanism (`seg_roi_temporal/seg_roi_window` in `parameter_schema.py:382-383`) ALSO appears unwired — a second redundant naming of an unbuilt feature. Orchestrator processes one timepoint per call; no timepoint history is threaded.
- **(D) `seg_crop_*` family (`seg_enable_crop_preprocessing` + 8 knobs) — WIRE (medium, no-op at defaults).** Highest-value real bug. `preprocess_merged_nucleus_crop` (`percentile_stretch.py:700`) accepts enable/normalize/norm3D/invert/percentile/smooth_radius/sharpen_radius/tile_norm_blocksize, but the ONLY call (`orchestrator.py:1850`, inside `_run_merge_detection_and_resegmentation`, def at :1775) hardcodes `enable=True` and passes only `smooth_radius=merged_smoothing_sigma` — the 8 GUI-exposed knobs (`segment.py:1506-1545`) are silently ignored. Function defaults match CSV defaults, so passing them through is a NO-OP at defaults — EXCEPT `smooth_radius` (see behavior change).
- **(E) `seg_merged_threshold` / `_min_volume` / `_max_volume` / `_reseg_method` — DOMAIN (rename/merge vs remove).** Zero consumers. The consumed merge knobs are the longer-named `seg_merged_volume_threshold` (`orchestrator.py:2202`), `seg_merged_z_peak_threshold` (:2203), `seg_merged_score_threshold` (:2204). `seg_merged_threshold` (default 2.0) is a near-duplicate of `seg_merged_volume_threshold` (default 2.0). `_min_volume`/`_max_volume` have NO consumed twin. `_reseg_method` ('watershed'/'cellpose') has NO twin — reseg always uses cellpose 3D-flows (`eval_3d_flows_for_resegmentation`, `orchestrator.py:1858`).
- **(F) `seg_use_gpu_filtering` — WIRE-OR-REMOVE (low).** `filter_single_slice_objects` (`postprocessing.py:304`) takes `use_gpu: bool = True`; both sites (:3472 nuclei, :3805 cyto) omit it. Note the schema field is `seg_gpu_filter` (`parameter_schema.py:418`) but the CSV/UI key is `seg_use_gpu_filtering` — a name mismatch; neither is read. No-op at default True.
- **(G) `seg_resize_method` — REMOVE recommended.** `resize_volume` (`orchestrator.py:878`) downsamples by integer SLICING (`v[::factor]`, :937) and `upsample_masks` (:946) uses nearest-neighbor to preserve label IDs (:966). No interpolation-order hook; linear on integer labels would corrupt IDs. No safe wire target.
- **(H) `seg_write_async` + `seg_io_max_workers` — WIRE-OR-REMOVE (low/medium).** `save_segmentation_results` (`orchestrator.py:4943`) already writes nuclei+cyto in parallel via a hardcoded `ThreadPoolExecutor(max_workers=2)` (:5004). Marginal benefit (only ever 2 masks). Recommend REMOVE unless user wants configurable I/O concurrency.

### Exact edits

- `bfs2/segmentation/orchestrator.py:2882` (detect_roi_smart single-ROI call) → WIRE `seg_gpu_roi`: add `gpu_roi_detection=get_param(params, 'seg_gpu_roi', True)` (get_param already imported via `params_io.get_param`).
- `bfs2/segmentation/orchestrator.py:2866` (detect_multi_roi_smart multi-ROI call) → WIRE `seg_gpu_roi`: add the kwarg; read the value once into a local before the `if multi_roi_enable` branch at :2860.
- `bfs2/segmentation/orchestrator.py:2201-2213` (merge-knob param-read block inside `if enable_merged:`) → WIRE `seg_crop_*`: build a `crop_preprocess_kwargs` dict (enable/normalize/norm3D/invert/percentile/smooth_radius/sharpen_radius/tile_norm_blocksize via `get_param`).
- `bfs2/segmentation/orchestrator.py:1775-1797` (`_run_merge_detection_and_resegmentation` signature) → WIRE `seg_crop_*`: add keyword-only `crop_preprocess_kwargs: dict | None = None`.
- `bfs2/segmentation/orchestrator.py:1850-1855` (`preprocess_merged_nucleus_crop` call) → WIRE `seg_crop_*`: replace hardcoded `enable=True, smooth_radius=merged_smoothing_sigma` with `**{**(crop_preprocess_kwargs or {}), 'gpu_device': gpu_device}`. See behavior change for the smooth_radius shift.
- `bfs2/segmentation/orchestrator.py:3517-3538` (`_run_merge_detection_and_resegmentation` call site) → WIRE `seg_crop_*`: pass `crop_preprocess_kwargs=crop_preprocess_kwargs`; init it to `{}` outside the `if enable_merged:` so the name is always defined (mirror `merged_volume_threshold=2.0` defaults at :2191-2200).
- `bfs2/segmentation/orchestrator.py:3472` (nuclei) and `:3805` (cyto) → WIRE `seg_use_gpu_filtering` (if wire): add `use_gpu=get_param(params,'seg_use_gpu_filtering',True)`; read once into a local near :2003 where `enable_filtering` is read.
- `bfs2/segmentation/orchestrator.py:4943` (`save_segmentation_results` signature + :5004 ThreadPoolExecutor) → WIRE `seg_write_async`/`seg_io_max_workers` (if wire): add `write_async: bool = True, io_max_workers: int = 4`; gate the parallel block on `write_async`, `max_workers=min(io_max_workers, 2)`; thread values from params (function currently takes no params dict).
- `bfs2/config/_default_params.py` (REMOVE rows for dropped keys): `seg_merged_threshold/_min_volume/_max_volume/_reseg_method` :1697-1719; `seg_roi_temporal_smoothing/_smoothing_window` :1491-1501; `seg_io_max_workers/seg_write_async` :1880-1881; `seg_resize_method` :1896-1900; `seg_use_gpu_filtering` :1890-1894; `seg_roi_timeout` :1434-1438 + `seg_skip_roi_if_slow` :1445 → each removal paired with widget + collector removals.
- `bfs2/ui/streamlit_app/widget_collectors.py` (`SEGMENT_PARAM_KEYS` :237,:239,:240,:249,:250,:267-270,:298,:299,:311,:312) → REMOVE the matching key strings for any dropped key (`seg_roi_timeout`:237, `seg_skip_roi_if_slow`:239, `seg_gpu_roi` stays-WIRE:240, `seg_roi_temporal_smoothing`:249, `seg_roi_smoothing_window`:250, `seg_merged_*`:267-270, `seg_io_max_workers`:298, `seg_write_async`:299, `seg_use_gpu_filtering` stays-or-go:311, `seg_resize_method`:312).
- `bfs2/ui/streamlit_app/pages/segment.py` (widgets: `seg_roi_timeout`:1122, `seg_skip_roi_if_slow`:1188, `seg_roi_temporal_smoothing`:1231, `seg_roi_smoothing_window`:1238, `seg_crop_*`:1506-1545, `seg_use_gpu_filtering`:1571, `seg_resize_method`:1709, `seg_write_async`:1723, `seg_io_max_workers`:1728) → REMOVE widget calls for any dropped key. `seg_gpu_roi` widget (:1052) STAYS; `seg_crop_*` widgets STAY.
- `bfs2/config/parameter_schema.py` (SegmentationParameters class at :308: `seg_gpu_roi`:375 keep, `seg_roi_timeout`:376, `seg_resize_method`:384, `seg_skip_roi_if_slow`:385, `seg_gpu_filter`:418) → if removing those keys, drop the matching dataclass fields. Note `seg_gpu_filter`:418 is an orphan name vs CSV `seg_use_gpu_filtering` — flag for cleanup.
- `bfs2/types/requests.py:298` (`roi_timeout: int = 15`) → REMOVE if `seg_roi_timeout` is dropped (and remove writes at `api.py:668`, `cli.py:2814,:2919`). If wiring the watchdog, KEEP and add a reader.
- `tests/test_segmentation/test_wps_phase2_seg.py` (new test methods; file imports get_param, has `seg_gpu_roi` in EXPECTED dict :28) → add tests per wired key (gpu_roi_detection pass-through, crop_preprocess_kwargs forwarded, use_gpu forwarded). For removed keys, update the registered-keys roundtrip test (:50,:58).

### New code

```python
WIRE seg_crop_* (orchestrator.py):

# in the if enable_merged: block (~:2201), after the merged_* reads:
crop_preprocess_kwargs = {
    "enable": get_param(params, "seg_enable_crop_preprocessing", True),
    "normalize": get_param(params, "seg_crop_normalize", True),
    "norm3D": get_param(params, "seg_crop_norm3d", True),
    "invert": get_param(params, "seg_crop_invert", False),
    "percentile": (
        get_param(params, "seg_crop_percentile_low", 1.0),
        get_param(params, "seg_crop_percentile_high", 90.0),
    ),
    # Option (a): preserve current 1.0 smoothing default -> use merged_smoothing_sigma fallback
    "smooth_radius": get_param(params, "seg_crop_smooth_radius", merged_smoothing_sigma),
    "sharpen_radius": get_param(params, "seg_crop_sharpen_radius", 0.0),
    "tile_norm_blocksize": get_param(params, "seg_crop_tile_norm_blocksize", 0.0),
}
# default {} outside the if so the call-site name always exists:
# (init crop_preprocess_kwargs = {} alongside merged_* defaults ~:2191)

# signature (~:1796, keyword-only):
    crop_preprocess_kwargs: dict | None = None,

# call (~:1850) replaces hardcoded enable=True, smooth_radius=...:
crop_preprocessed = preprocess_merged_nucleus_crop(
    volume_crop,
    gpu_device=gpu_device,
    **(crop_preprocess_kwargs or {}),
)

# call site (~:3517) adds:
    crop_preprocess_kwargs=crop_preprocess_kwargs,

---
WIRE seg_gpu_roi (orchestrator.py ~:2860):
gpu_roi_detection = get_param(params, "seg_gpu_roi", True)
# multi (:2866): detect_multi_roi_smart(..., gpu_roi_detection=gpu_roi_detection)
# single (:2882): detect_roi_smart(..., gpu_roi_detection=gpu_roi_detection, return_mask=True)

---
WIRE seg_use_gpu_filtering (orchestrator.py :3472 & :3805):
use_gpu_filtering = get_param(params, "seg_use_gpu_filtering", True)
filter_single_slice_objects(masks, min_z_slices=..., min_volume=..., use_gpu=use_gpu_filtering)

---
OPTIONAL watchdog for seg_roi_timeout (only if user wants the feature):
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FtTimeout
roi_timeout = get_param(params, "seg_roi_timeout", 0)        # 0 == disabled
skip_if_slow = get_param(params, "seg_skip_roi_if_slow", False)
if roi_enable and roi_timeout > 0:
    with ThreadPoolExecutor(max_workers=1) as ex:
        fut = ex.submit(detect_roi_smart, roi_vol, ..., gpu_roi_detection=gpu_roi_detection, return_mask=True)
        try:
            roi, roi_mask_2d = fut.result(timeout=roi_timeout)
        except FtTimeout:
            if skip_if_slow:
                logger.warning(f"ROI detection exceeded {roi_timeout}s; falling back to whole-volume")
                roi, roi_mask_2d = None, None
            else:
                raise
else:
    roi, roi_mask_2d = detect_roi_smart(...)   # current path
# (GPU re-entrancy from a worker thread needs validation — see Q3)
```

### Tests

- `test_segment_passes_gpu_roi_to_detect_roi_smart`: monkeypatch `roi_detection.detect_roi_smart`, set `seg_gpu_roi=False`, assert `gpu_roi_detection=False`.
- `test_segment_passes_gpu_roi_to_detect_multi_roi_smart`: same for `detect_multi_roi_smart` with `seg_multi_roi_enable=True`.
- `test_crop_preprocess_kwargs_forwarded`: monkeypatch `preprocess_merged_nucleus_crop`, set `seg_crop_invert=True` + `seg_crop_percentile_high=80`, assert kwargs `invert=True`, `percentile=(1.0,80.0)`.
- `test_crop_smooth_radius_default_preserves_smoothing`: with `seg_crop_smooth_radius` unset, assert `smooth_radius==merged_smoothing_sigma` (guards the no-op decision).
- `test_use_gpu_filtering_forwarded`: monkeypatch `filter_single_slice_objects`, set `seg_use_gpu_filtering=False`, assert `use_gpu=False` at both sites.
- `test_removed_keys_absent_from_defaults`: dropped keys not in `ensure_default_params` output.
- `test_registered_keys_roundtrip`: extend the roundtrip test (`test_wps_phase2_seg.py:58`) to cover newly-wired keys.
- (if watchdog wired) `test_roi_timeout_falls_back_when_slow`: stub `detect_roi_smart` to sleep past timeout with `seg_skip_roi_if_slow=True`, assert roi is None and run continues whole-volume.
- (if watchdog wired) `test_roi_timeout_raises_when_not_skip`: same stub with `seg_skip_roi_if_slow=False`, assert raises.

### Behavior change

NO-OP at current defaults for: `seg_gpu_roi` (True → detect default True), `seg_use_gpu_filtering` (True → filter default True), and 7 of 8 `seg_crop_*` knobs (function defaults equal CSV defaults). DEFAULT-CHANGING (call out): the `seg_crop_smooth_radius` wiring. Today `orchestrator.py:1850` hardcodes `smooth_radius=merged_smoothing_sigma` (=`seg_merged_smoothing_sigma`, default 1.0); `seg_crop_smooth_radius` defaults to 0. Threading it verbatim silently REMOVES the 1.0 Gaussian smoothing currently applied to every merged-nucleus reseg crop. To preserve output, EITHER (a) keep `smooth_radius=merged_smoothing_sigma` and wire only the other 7 knobs, OR (b) change the `seg_crop_smooth_radius` CSV default to 1.0. Recommend (a). REMOVALS are pure cleanup (zero consumers): `seg_roi_timeout`, `seg_skip_roi_if_slow`, `seg_roi_temporal_smoothing`, `seg_roi_smoothing_window`, `seg_resize_method`, `seg_merged_threshold/_min_volume/_max_volume/_reseg_method` (pending DOMAIN), `seg_write_async`, `seg_io_max_workers`. The watchdog (if chosen) WOULD change behavior on slow-ROI volumes (abort + fall back), but only past the timeout — opt-in via `seg_skip_roi_if_slow`.

### Decisions needed

> ⚠ **DECISION:** 1) `seg_crop_smooth_radius`: keep current 1.0 (`=merged_smoothing_sigma`) behavior or honor CSV default 0? (Affects default reseg output.) 2) For each WIRE-OR-REMOVE key (`seg_roi_timeout`, `seg_skip_roi_if_slow`, `seg_use_gpu_filtering`, `seg_write_async`, `seg_io_max_workers`): wire or remove? 3) If wiring `seg_io_max_workers`, cap value — current pool is fixed at 2 (only 2 masks ever written); is >2 ever useful?

### Open questions (domain)

> ❓ **DOMAIN:** Q1 (`seg_merged_threshold`/`_min_volume`/`_max_volume`/`_reseg_method`, ZERO consumers): (a) Is `seg_merged_threshold` (default 2.0) a stale duplicate of `seg_merged_volume_threshold` (default 2.0) — consolidate to one key? (b) `_min_volume` (5000) / `_max_volume` (100000) have NO consumed twin — was a volume-band gate intended for the reseg path, or dead? (c) `_reseg_method` offers 'watershed' vs 'cellpose' but reseg ALWAYS uses cellpose 3D-flows (`eval_3d_flows_for_resegmentation`, :1858) — is a watershed backend planned, or remove? Q2 (`seg_roi_temporal_smoothing`/`_smoothing_window`): TWO unwired temporal-ROI naming schemes (these CSV keys AND typed `seg_roi_temporal/seg_roi_window` at `parameter_schema.py:382-383`); orchestrator segments one timepoint per call with no ROI history threaded. Do you want cross-timepoint ROI-bbox smoothing (a real feature)? If not, remove all four; if yes, which naming wins, and bbox-coords or foreground-mask smoothing? Q3 (`seg_roi_timeout` watchdog): if wired, mechanism is `future.result(timeout=seg_roi_timeout)`; on TimeoutError, if `seg_skip_roi_if_slow`, fall back to whole-volume. Acceptable to run ROI detection in a worker thread (GPU re-entrancy), or advisory-log-only?

### Effort

high

---

## WPS-M-VIZ1 — Napari Display-Options wiring (6 keys)

> **STATUS: IMPLEMENTED — all 6 display options wired, no-op at defaults.** Wired `viz_colormap`, `viz_auto_contrast`, `viz_3d`, `viz_label_colormap`, `viz_tracks_display`, and `viz_outlines` into `launch_napari_subprocess`'s generated script plus `bfs2/visualization/napari_viewer.py`. `viz_label_colormap` applies to non-tracked mask layers only (preserves the track↔label color sync). At current registered defaults the apply step is a strict no-op — reproduces today's viewer behavior exactly.

**Recommendation:** wire — the 6 Display-Options keys are read/persisted (`visualize.py:1114-1155`) but `launch_napari_subprocess` (`visualize.py:1929-`) never receives or interpolates them; apply them to `state.viewer.layers` after each scene load.

Confirmed gap: the generated program is an inline `rf'''...'''` f-string (NOT `.format()`; locals interpolated as `{var}`), spawned via `subprocess.Popen([sys.executable,'-c',script])` at :2372/:2379. Layers are NOT created in the script — they are created deep inside `bfs2/visualization/widgets.py` (the `scene_id_selector_widget` body, `add_image_layer`/`add_labels_layer`/`add_tracks_layer` at `widgets.py:279/299/360`) which runs when the script calls `position_selector_widget()` at `visualize.py:2236`. So the clean wiring APPLIES the options to `state.viewer.layers` AFTER each scene load — NOT threading new kwargs through `napari_viewer.py` (no changes there). Two complications: (1) `widgets.py` forces `ndisplay = 2` at :163 during load and restores at :534, so `viz_3d` must be applied post-load; (2) layers re-create on every scene switch, so the apply must re-run via `state.on_scene_loaded_callbacks` (`widgets.py:563-568`). NO-OP at current defaults (gray/auto-on/2D/default-cmap/both-tracks/no-outline reproduce today's behavior).

### Exact edits

- `bfs2/ui/streamlit_app/pages/visualize.py` (Launch button block ~:1159-1174) → before calling `launch_napari_subprocess`, read the 6 values (`viz_colormap` etc. with `or` defaults) and pass all 6 as keyword args (append after `source_type=...`).
- `bfs2/ui/streamlit_app/pages/visualize.py` (`def launch_napari_subprocess(...)` signature, :1929-1940) → add 6 keyword params with current-behavior defaults: `viz_colormap: str = "gray", viz_auto_contrast: bool = True, viz_3d: bool = False, viz_label_colormap: str = "default", viz_tracks_display: str = "both", viz_outlines: bool = False`.
- `bfs2/ui/streamlit_app/pages/visualize.py` (sanitization block after :2081, before `script = rf'''` at :2084) → coerce the 6 values against fixed allow-lists (`safe_viz_colormap`, `safe_viz_label_colormap`, `safe_viz_tracks_display`); booleans embed via `str(bool(...))` (defensive injection guard; values already come from selectboxes).
- `bfs2/ui/streamlit_app/pages/visualize.py` (generated-script config block, immediately after :2118) → add 6 interpolated config lines (booleans render as Python `True`/`False`, matching the existing `enable_annotations = {str(enable_annotations)}` at :2115).
- `bfs2/ui/streamlit_app/pages/visualize.py` (generated-script body — define apply fn after position-selector creation ~:2203; invoke after the initial load after :2237; register callback before/after :2247) → insert `_apply_display_options(state)`; after the initial `position_selector_widget()` print at :2237 call it; append `state.on_scene_loaded_callbacks.append(lambda _sid: _apply_display_options(state))` (wrap to ignore the `scene_id` arg) so options re-apply on every scene switch; place the registration before the additional-layers comment at :2248.
- `tests/test_visualization/test_wps_phase2_viz.py` (new tests after :132, or a sibling `test_wps_viz1_forwarding.py`) → string-level assertions on the generated `script`; since the function returns nothing, either mock Streamlit/subprocess or refactor the script-building into a tiny pure helper.

### New code

```python
## (1) render_napari_tab launch block (visualize.py ~:1159)
ann_save_name = sm.get("viz_annotation_save_name") or "annotations"
ann_add_timestamp = bool(sm.get("viz_ann_add_timestamp"))
launch_napari_subprocess(
    selected_layers, params, project_root,
    enable_annotations=enable_annotations,
    annotation_classes=annotation_classes,
    annotation_save_name=ann_save_name,
    annotation_add_timestamp=ann_add_timestamp,
    image_dirs=image_dirs, mask_dirs=mask_dirs,
    source_type="zarr" if is_zarr_mode else "tif",
    viz_colormap=sm.get("viz_colormap") or "gray",
    viz_auto_contrast=bool(sm.get("viz_auto_contrast")),
    viz_3d=bool(sm.get("viz_3d")),
    viz_label_colormap=sm.get("viz_label_colormap") or "default",
    viz_tracks_display=sm.get("viz_tracks_display") or "both",
    viz_outlines=bool(sm.get("viz_outlines")),
)

## (2) GENERATED-SCRIPT apply fn (interpolated into the rf'''...''' template).
## NOTE: this text lives INSIDE the f-string, so literal braces must be doubled ({{ }})
## and the 6 config locals (viz_colormap, viz_3d, ...) are real names in the child script.
def _apply_display_options(state):
    """Apply BFS2 Streamlit Display-Options to the current viewer layers.
    NO-OP at defaults (gray / auto-contrast / 2D / default cmap / both / no outline)."""
    import napari.layers
    v = state.viewer
    for layer in list(v.layers):
        try:
            if isinstance(layer, napari.layers.Image):
                if viz_colormap and viz_colormap != "gray":
                    layer.colormap = viz_colormap          # add_image_layer set gray/green
                if not viz_auto_contrast:
                    pass  # leave napari default; auto-reset already ran in add_image_layer
                # (auto_contrast=True == current behavior, already applied at creation)
            elif isinstance(layer, napari.layers.Labels):
                if viz_outlines:
                    layer.contour = 1                       # outline-only
                if viz_label_colormap == "random":
                    try: layer.colormap = napari.utils.colormaps.label_colormap(49)
                    except Exception as e: print(f"[WARN] label colormap: {{e}}")
                elif viz_label_colormap == "glasbey":
                    try: layer.colormap = "glasbey"
                    except Exception as e: print(f"[WARN] glasbey: {{e}}")
                elif viz_label_colormap == "direct":
                    try: layer.show_selected_label = True
                    except Exception as e: print(f"[WARN] direct: {{e}}")
                # "default" -> leave napari/auto labels colormap untouched
            elif isinstance(layer, napari.layers.Tracks):
                if viz_tracks_display == "points":
                    layer.tail_length = 0
                elif viz_tracks_display == "lines":
                    layer.head_length = 0
                # "both" -> leave add_tracks_layer defaults (tail_length=10, head_length=0)
        except Exception as e:
            print(f"[WARN] Could not apply display options to {{layer.name}}: {{e}}")
    if viz_3d:
        try:
            v.dims.ndisplay = 3
            print("[INFO] 3D view enabled from Display Options")
        except Exception as e:
            print(f"[WARN] Could not set 3D view: {{e}}")

## (3) invoke once after initial load (after visualize.py:2237) + re-apply per scene:
_apply_display_options(state)
state.on_scene_loaded_callbacks.append(lambda _sid: _apply_display_options(state))
```

### Tests

- `test_launch_napari_subprocess_forwards_viz_options_into_script`: call with non-default values and assert the generated script contains `viz_colormap = "viridis"`, `viz_3d = True`, the config lines, the `_apply_display_options` def, and the `on_scene_loaded_callbacks.append` registration. Either mock streamlit/`subprocess.Popen` and capture via Popen args, or extract a pure `_build_napari_script(...) -> str` helper and test it (recommended).
- `test_launch_napari_subprocess_defaults_are_noop_literals`: with all 6 at registered defaults, assert the script embeds `viz_colormap = "gray"`, `viz_3d = False`, `viz_outlines = False` (proves the NO-OP contract is wired, not dropped).
- `test_apply_display_options_colormap_and_contour`: unit test the apply logic in isolation against a fake viewer (or `@pytest.mark.gui` with a real napari viewer + tiny arrays): assert `image.colormap=='viridis'`, `labels.contour==1`, `tracks.tail_length==0` for 'points'.
- `test_viz_colormap_invalid_value_falls_back_to_gray`: assert the whitelist coercion embeds `"gray"` not the raw string (injection guard).

### Behavior change

The launched napari viewer now reflects the 6 chosen options instead of ignoring them: `viz_colormap` sets each image layer's colormap; `viz_auto_contrast=False` stops resetting contrast limits; `viz_3d=True` sets `ndisplay=3` after load; `viz_label_colormap` maps default→no override, random/glasbey→napari label colormap, direct→show_selected_label; `viz_tracks_display` controls Tracks head/tail visibility; `viz_outlines=True` sets each Labels `.contour=1`. At current registered defaults the apply function is a strict NO-OP — reproduces today's output exactly. NO change to default scientific output.

### Decisions needed

> ⚠ **DECISION:** 1) `viz_label_colormap` semantics: napari has no single 'glasbey'/'random' string for Labels in all versions. Proposed: default=leave napari auto (current), random=`napari.utils.colormaps.label_colormap(49)`, glasbey=try the 'glasbey' name, direct=enable `show_selected_label`. Confirm or provide the intended napari API per option. 2) `viz_tracks_display`: napari Tracks has no points sublayer; proposed points→`tail_length=0`, lines→`head_length=0`, both→defaults. Confirm, or specify if 'points' should toggle a separate Points overlay. 3) `viz_auto_contrast=False`: current code ALWAYS calls `reset_contrast_limits()` in `add_image_layer` (`napari_viewer.py:883`). Should False (a) skip that reset (requires a kwarg into `add_image_layer` — a `napari_viewer.py` change), or (b) just leave it post-load (no real effect, reset already ran)? Proposed (b) for minimal blast radius; confirm whether scientists need a true fixed-contrast mode.

### Open questions (domain)

> ❓ **DOMAIN:** (a) For label colormaps, do scientists rely on the existing tracked-label coloring (`track_coloring.py` syncs Labels↔Tracks colormaps, `widgets.py:393` sets `tracks_layer.colormap='tab20'`)? Overriding a tracked Labels layer's colormap via `viz_label_colormap` could desync the track-color synchronization wired at `widgets.py:400`. Should `viz_label_colormap` apply ONLY to non-tracked masks layers, or override even tracked layers (breaking sync)? (b) `viz_3d=True` with large 4D Dask volumes: the `resolution_scale_widget` exists precisely because 3D defaults to the coarsest pyramid level; auto-enabling 3D on launch may render a coarse/heavy view by default — is auto-3D-on-launch desirable for typical lattice/large-volume datasets, or should `viz_3d` be advisory only (manual Ctrl+Y)?

### Effort

medium

---

## WPS-M-FEAT2 — Compartment encoding (separate tables) + cp_neighbor_mask keep

> **STATUS: IMPLEMENTED — separate-tables emitter wired, no-op at default encoding.** `feat_compartment_encoding` now flows CSV/state → `FeatureRequest.compartment_encoding` (`bfs2/types/requests.py`) → `api.run_features` feat_params → `bfs2/features/batch_processor.py`, which emits per-compartment sidecar files when "Separate tables per compartment" is selected. No-op at the default "Column prefix" encoding (canonical `output_file` written identically). `cp_neighbor_mask` (WPS-M-FEAT1) confirmed already fully wired — KEEP, no change.

**Recommendation:** wire-or-remove (user picks) — `feat_compartment_encoding` round-trips but no runner reads it; either add a sidecar per-compartment emitter (no-op at default) or demote/remove the dead control. `cp_neighbor_mask` (WPS-M-FEAT1) is already fully wired — KEEP, no change.

WPS-M-FEAT2 (`feat_compartment_encoding`): the selectbox at `features.py:1524-1531` (default "Column prefix (nuclei_Area, cyto_Area)") is registered (`_default_params.py:2220-2225`), collected (`widget_collectors.py:694`), and round-trips, but NO runner reads it. The runner `run_feature_extraction_pipeline` (def `batch_processor.py:2067`) always merges every compartment into a single wide CSV. Compartment-bearing columns are suffixed `_C{channel}_{label}`: CP columns at `cp_measure_wrapper.py:1496-1502` (e.g. `cp_Area_C0_nuclei`), GPU columns at `measurement_pipeline.py:405`. Labels come from `compartments[].label` (`batch_processor.py:2487-2498`). Per-scene CP frames are merged at `batch_processor.py:1937-2054` and 2870-2959; the combined file is written once at `batch_processor.py:3020`. There is ALREADY a precedent for post-hoc splitting immediately below: the `split_by_scene` block (`batch_processor.py:3029-3047`) re-reads `output_file` and emits extra per-scene CSVs WITHOUT touching `output_file`. The separate-tables branch should mirror this exactly — re-read, group feature columns by trailing `_{label}` token, write one sidecar per compartment, leave `output_file` UNCHANGED (strict no-op at the default encoding).

WPS-M-FEAT1 (`cp_neighbor_mask`): CONFIRMED fully wired — KEEP, no change.

### Exact edits

- `bfs2/features/batch_processor.py` (insert a new block at ~line 3048, AFTER the `split_by_scene` block 3029-3047 and BEFORE `_copy_latest_params_csv` at 3050; `params` and `output_file` are in scope) → WIRE option: add a separate-tables-per-compartment emitter gated on the existing default (no-op unless selected). Re-read `output_file`, build `id_cols` from `('scene_id','timepoint','object_id','track_id')`, group columns by anchored `_{label}` suffix, write `<stem>_<label>.csv` sidecars; wrap in try/except writing `[warn]` to stderr.
- `bfs2/features/batch_processor.py` (result dict assembly, lines 3066-3074) → add `per_compartment_files` to the returned result dict (parallel to the existing `per_scene_files` key at 3072-3073) so the UI/API can report the sidecar files.
- `bfs2/ui/streamlit_app/pages/features.py` (Compartment Encoding selectbox, lines 1520-1542) → ALTERNATIVE / REMOVE only: replace the two-option selectbox with a fixed `st.caption` stating output is always column-prefixed; delete the if/else `st.info`/`st.warning` at 1533-1542. Mutually exclusive with the WIRE edit.
- `bfs2/config/_default_params.py` (`feat_compartment_encoding` row, lines 2220-2225) → REMOVE option only: delete this row. Do NOT touch if WIRING.
- `bfs2/ui/streamlit_app/widget_collectors.py` (line 694) → REMOVE option only: drop `'feat_compartment_encoding'` from the collected keys. Do NOT touch if WIRING.
- `tests/test_features/test_wps_phase2_feat.py` (WPS-M-FEAT2 section, lines 84-118) → WIRE: keep the round-trip test; ADD behavioral tests exercising the column-grouping splitter on a synthetic CSV. REMOVE: delete `test_feat_compartment_encoding_roundtrips` (lines 95-102) and update the module docstring at lines 6-10.
- `bfs2/features/batch_processor.py` (WPS-M-FEAT1 `cp_neighbor_mask`: read `features.py:845`, derived keys 855-864, runner pass `features.py:2139-2140`, runner read `batch_processor.py:2719-2720`) → NO CHANGE (KEEP). Confirmed end-to-end wired (`features.py:845` reads the selectbox; 850-864 resolves `cp_neighbor_mask_path/_pattern` via `scan_segmentation_outputs`; 2139-2140 passes into the FeatureRequest; `batch_processor.py:2719-2720` reads them, builds `neighbor_mask_by_tp` (2771-2784) consumed by `_process_timepoint_cp_unified`).

### New code

```python
def _emit_separate_compartment_tables(output_file, compartments, params):
    """Sidecar emitter: write one CSV per compartment, grouped by _{label} column suffix.
    Mirrors the existing split_by_scene post-hoc splitter (batch_processor.py:3029-3047).
    No-op unless feat_compartment_encoding selects 'separate'. Does NOT modify output_file.
    Returns list[Path] of written sidecar files.
    """
    enc = str(params.get('feat_compartment_encoding', 'Column prefix (nuclei_Area, cyto_Area)'))
    out: list[Path] = []
    if 'separate' not in enc.lower() or not safe_path_exists(output_file):
        return out
    full_df = pd.read_csv(win_safe_path(output_file))
    id_cols = [c for c in ('scene_id', 'timepoint', 'object_id', 'track_id') if c in full_df.columns]
    for label in sorted({c['label'] for c in compartments}):
        comp_cols = [c for c in full_df.columns if c.endswith(f'_{label}') or f'_{label}_' in c]
        if not comp_cols:
            continue
        comp_csv = output_file.with_name(f'{output_file.stem}_{label}.csv')
        full_df[id_cols + comp_cols].to_csv(win_safe_path(comp_csv), index=False)
        out.append(comp_csv)
    return out

# NOTE: kept inline (matching split_by_scene style) is also acceptable; a helper is
# preferred here ONLY because it is directly unit-testable without Streamlit/GPU.
```

### Tests

- `test_emit_separate_compartment_tables_default_encoding_is_noop`: with default encoding, no sidecar files written and `output_file` unchanged.
- `test_emit_separate_compartment_tables_splits_by_label`: synthetic CSV with `cp_Area_C0_nuclei` + `cp_Area_C0_cyto` + id cols → two sidecar files each with only its label's feature cols plus id cols.
- `test_emit_separate_compartment_tables_label_suffix_no_substring_collision`: label 'cell' does not pull in 'nuclei'/'cytoplasm' columns (anchored endswith match).
- `test_emit_separate_compartment_tables_missing_output_file_returns_empty`: `output_file` absent → returns `[]` and does not raise.
- `test_emit_separate_compartment_tables_carries_id_columns`: each sidecar includes `scene_id`/`timepoint`/`object_id`/`track_id` when present, id-first order.
- (REMOVE alternative) update/delete `test_feat_compartment_encoding_roundtrips` and the module docstring at `tests/test_features/test_wps_phase2_feat.py:6-10`.

### Behavior change

WPS-M-FEAT2 WIRE: NONE at the default encoding. The canonical `output_file` (column-prefixed wide table) is written identically; the new branch only runs when the user selects "Separate tables per compartment", and even then only ADDS sidecar `<stem>_<label>.csv` files without modifying `output_file`. WPS-M-FEAT2 REMOVE: removes a dead UI control with no behavioral effect. WPS-M-FEAT1: NONE — already fully wired, recommend keep.

### Decisions needed

> ⚠ **DECISION:** 1) Does the user actually want separate-tables output, or should the selectbox be demoted/removed? (WIRE vs REMOVE — mutually exclusive.) 2) If WIRE: file layout/naming — proposed `<stem>_<label>.csv` next to `features.csv` (e.g. `features_nuclei.csv`, `features_cyto.csv`), keeping the prefixed `features.csv` as canonical. Confirm or specify an alternative (e.g. a `compartments/` subdir). 3) If WIRE: which id/join columns to carry into each table — proposed `scene_id,timepoint,object_id,track_id` (whichever exist). Confirm `track_id` should be included (the widget help at `features.py:1530` says "merged on track_id/object_id"). 4) Output format: the writer always emits `.csv` via `to_csv` regardless of `feature_output_format` (no parquet/hdf5 branch) — confirm sidecar tables should also be `.csv`.

### Open questions (domain)

> ❓ **DOMAIN:** (a) For separate-tables, is splitting purely by the column suffix token `_{label}` sufficient, or are there shared cross-compartment metric columns (e.g. `cp_Overlap_*`, neighbor metrics referencing two compartments, or meta columns without a compartment suffix) that should appear in every table or in their own table? The `mask_only_cols`/overlap logic at `batch_processor.py:1676-1745` produces `cp_Overlap_*`/`cp_PercentTouching_*` columns that may carry a compartment suffix but semantically relate to a pair — decide placement. (b) Should id columns include physical-calibration / scene-meta columns (voxel sizes, source_suffix) in each table, or only key columns? (c) Is per-compartment output expected to be downstream-joinable on `track_id` (post-tracking) or `object_id` (pre-tracking) — affects which key columns are mandatory.

### Effort

medium

---

## WPS-M-PIPE2 — Pipeline postprocess sub-flags + Batch Processing tab (11 keys)

> **STATUS: IMPLEMENTED (removed).** REMOVED both the 3 duplicate `pipeline_postprocess_*` sub-flags (Group A) and the entire Batch Processing tab (8 `batch_*` keys, Group B) from the page, registry, and collector. The consumed `post_*` toggles still drive postprocess; behavior is unchanged because no executor ever read the 11 removed keys.

**Recommendation:** remove — two groups of dead/aspirational UI in `bfs2/ui/streamlit_app/pages/pipeline.py`.

GROUP A (RECOMMEND REMOVE — high confidence, no functionality loss): the 3 postprocess sub-flags (`pipeline_postprocess_convert`, `pipeline_postprocess_network_copy`, `pipeline_postprocess_manifest`) at `pipeline.py:387-405` are pure DUPLICATES. The real toggles are surfaced/consumed elsewhere: `post_zarr_export` (schema `parameter_schema.py:726`, registry `_default_params.py:2851`; Convert action on the Postprocessing page `postprocessing.py:1214`; CLI runs whenever 'postprocess' in stages `cli.py:3495` via `_do_postprocess` `cli.py:1264`); `post_network_base` (schema:744, registry:3109, `postprocessing.py:1394`, consumed :1497/:1515/:1590 and `cli.py:3550/3568`); `post_manifest` (schema:716, registry:2819, `postprocessing.py:1504`, `cli.py:3550-3591`). The 3 `pipeline_postprocess_*` keys are referenced ONLY in `pipeline.py`, `_default_params.py`, and WPS tests — NO executor reads them; postprocess is gated solely on stage membership.

GROUP B (RECOMMEND REMOVE the whole Batch Processing tab — see open_questions): the 8 `batch_*` keys (`render_batch_tab`, `pipeline.py:441-518`) configure a parallel-batch executor that DOES NOT EXIST. `run_full_pipeline` runs stages sequentially (`pipeline.py:1062` `for stage in stages`); the per-file fallback loop (`pipeline.py:1085` `for info in file_infos`) is also sequential. The 8 keys are referenced ONLY in `render_batch_tab`, `_default_params.py`, and WPS tests — zero executor consumption. CLI concurrency (`api.py:1127`, `cli.py:1208/2988`) is internal per-stage parallelism unrelated to these knobs. All 11 keys are absent from the on-disk `processing_parameters.csv` (registry-only), so removing them orphans no user CSV value.

### Exact edits

- `bfs2/ui/streamlit_app/pages/pipeline.py` (lines 383-405, the `if param_name == "pipeline_run_postprocess" and enabled:` block in `render_steps_tab`) → GROUP A REMOVE: delete the entire postprocess-sub-options block (the `with st.container():` through the 3 `sm.checkbox` calls). Optionally replace with a one-line `st.caption('OME-Zarr conversion, network copy, and manifest are configured on the Postprocessing page.')`. The `st.divider()` at line 407 stays.
- `bfs2/ui/streamlit_app/pages/pipeline.py` (lines 441-518, entire `render_batch_tab`) → GROUP B REMOVE: delete the whole function (all 8 `batch_*` widgets).
- `bfs2/ui/streamlit_app/pages/pipeline.py` (line 38 `st.tabs` definition; lines 48-50 the `with tabs[2]:` block) → GROUP B REMOVE: drop 'Batch Processing' from the tabs list at line 38 (4 tabs remain) and remove the `with tabs[2]:` / `render_batch_tab(...)` call at ~48-50. Re-index the remaining `with tabs[N]:` blocks (Run Pipeline/Progress shift from tabs[3]/[4] to tabs[2]/[3]). VERIFY exact indices in `render_pipeline_page` (`pipeline.py:30-55`) when applying.
- `bfs2/config/_default_params.py` (lines 2911-2929, the 3 'Pipeline - Postprocess sub-flags' registry dicts + comment) → GROUP A REMOVE: delete the comment and the 3 dict entries.
- `bfs2/config/_default_params.py` (lines 2930-2978, the 8 'Pipeline - Batch processing knobs' registry dicts + comment) → GROUP B REMOVE: delete the comment and the 8 dict entries.
- `tests/test_config/test_wps_phase2.py` (lines 56-67 M-PIPE2 entries in `_NEWLY_REGISTERED`; line 95 `pipeline_postprocess_convert`; lines 96/98/101 `batch_*` in `TestRoundTripSubset`) → REMOVE the 11 M-PIPE2 tuples and the `batch_*`/`pipeline_postprocess_*` rows. Keep non-PIPE2 subset rows (`track_*`, `classification_model_dir`, `post_selected_channels`, `viz_template_format`).
- `tests/test_wps_phase2_pipe.py` (lines 67-103, `TestPipelinePostprocessFlagsRoundTrip` and `TestBatchKnobsRoundTrip`) → REMOVE both test classes entirely. If the file becomes empty of meaningful tests, leave the remaining `csv_filepath` tests intact.

### New code

```python
// GROUP A — replace pipeline.py:383-405 sub-options block with a pointer (optional):
if param_name == "pipeline_run_postprocess" and enabled:
    st.caption(
        "OME-Zarr conversion, network copy, and manifest generation are "
        "configured on the Postprocessing page."
    )

// GROUP B (REMOVE path): no new code — delete render_batch_tab (pipeline.py:441-518),
// the 'Batch Processing' tab entry (pipeline.py:38), and its `with tabs[2]:` call.

// GROUP B (WIRE path, ONLY if user picks option A — HIGH effort, gate as no-op at default):
def _run_fallback_stage_parallel(cli, stage, file_infos, *, max_workers, on_error,
                                 max_retries, gpu, project_root, status_text, progress_bar,
                                 step_box):
    """Run a FALLBACK-ONLY stage (classify/postprocess) per-file concurrently.

    NOTE: never call this for action-runner stages (preprocess/segment/features/track) —
    those share GPU schedulers/model caches and are not thread-safe to fan out.
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed
    stage_ok = True
    def _run_one(info):
        attempts = max_retries if on_error == "retry" else 1
        last = False
        for _ in range(max(1, attempts)):
            r = cli._run_batch_pipeline(
                input_path=info["input_path"], output_dir=str(project_root),
                stages=[stage], params=dict(info["params"]), gpu=gpu, verbose=False,
                masks_path_hint=info.get("masks_path"),
                features_path_hint=info.get("features_path"),
                predictions_path_hint=info.get("predictions_path"))
            last = r if isinstance(r, dict) else bool(r)
            if (isinstance(last, dict) and last.get("success", True)) or last is True:
                return info, last
        return info, last
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = {ex.submit(_run_one, info): info for info in file_infos}
        for fut in as_completed(futs):  # progress/status updated only on main thread here
            info, result = fut.result()
            ok = result.get("success", True) if isinstance(result, dict) else bool(result)
            if isinstance(result, dict):
                for k in ("masks_path", "features_path", "predictions_path"):
                    info[k] = result.get(k) or info.get(k)
            if not ok:
                stage_ok = False
                if on_error == "stop":
                    ex.shutdown(cancel_futures=True); return False
            progress_bar.progress(...)  # advance
    return stage_ok
// Call site (pipeline.py ~1085): if stage in _FALLBACK_ONLY_STAGES and
// _as_bool-resolved batch_parallel_mode != "sequential": use the parallel runner,
// else keep the existing sequential loop (default => unchanged behavior).
```

### Tests

- GROUP A/B REMOVE: `tests/test_config/test_wps_phase2.py` — add `test_pipe2_keys_removed_from_registry` asserting the 11 keys are NOT in `DEFAULT_PARAMS` (e.g. `assert 'pipeline_postprocess_convert' not in _LOOKUP and 'batch_max_workers' not in _LOOKUP`).
- GROUP A/B REMOVE: update/delete the two WPS classes in `tests/test_wps_phase2_pipe.py` and the M-PIPE2 rows in `test_wps_phase2.py` so the suite is green with the keys gone.
- GROUP A REMOVE: existing CLI postprocess tests (e.g. `tests/test_tuning_analyze.py:22` `post_manifest_name`) already prove postprocess reads the real `post_*` keys — no new wiring test needed; optionally add a test asserting `run_full_pipeline`'s `_compute_enabled_stages` includes 'postprocess' purely from `pipeline_run_postprocess`.
- GROUP B WIRE (only if option A): `tests/test_wps_pipeline.py` — `test_run_fallback_stage_parallel_runs_all_files` (mock `cli._run_batch_pipeline`, assert called once per file_info); `test_on_error_stop_halts_on_first_failure`; `test_on_error_retry_retries_up_to_max_retries`; `test_parallel_mode_sequential_is_noop` (default 'sequential' takes the serial loop). Mark `@pytest.mark.unit` with a mocked CLI.

### Behavior change

No change to scientific output or default pipeline behavior under either group. GROUP A: postprocess still runs whenever the 'Postprocess' step is enabled (gated on stage membership at `cli.py:3495`), reading `post_zarr_export/post_network_base/post_manifest` from CSV exactly as before — the removed sub-flag checkboxes were never consumed. GROUP B: the Batch Processing tab is removed; since no executor read the 8 `batch_*` keys, batch/parallel behavior is unchanged (always sequential). All 11 keys are registry-only (absent from on-disk `processing_parameters.csv`), so no user config is orphaned. NO-OP at current defaults — it removes net-new UI that gated nothing.

### Decisions needed

> ⚠ **DECISION:** No default-value decisions for the REMOVE path (keys deleted, not re-defaulted). IF the user chooses to WIRE Group B (see open questions), the key→behavior mapping to confirm: `batch_parallel_mode` (only `sequential` vs a new `per_file` mode is implementable; `per_scene`/`per_timepoint` have no sharding hook — recommend collapsing to `sequential|per_file`); `batch_max_workers`→ThreadPoolExecutor max_workers for the per-file fallback loop; `batch_on_error`→stop/skip/retry onto the existing `continue_on_error` logic (`pipeline.py:1111/1128`); `batch_max_retries`→retry count when on_error=retry; `batch_consolidate_features`→merge per-file feature CSVs into one (consolidation helper does not exist yet); `batch_gpu_per_worker` / `batch_save_logs` / `batch_output_structure` have NO implementation hook and would need new infra.

### Open questions (domain)

> ❓ **DOMAIN:** WIRE-vs-REMOVE for GROUP B (the Batch Processing tab) is the one decision a pipeline owner must make. (A) WIRE — net-new concurrent batch executor; HIGH effort, HIGH risk. Only the per-file FALLBACK loop (`pipeline.py:1085`, used by classify/postprocess, `_FALLBACK_ONLY_STAGES` at `pipeline.py:955`) can be parallelized. The action-runner stages (preprocess/segment/features/track, `pipeline.py:923` `_stage_action_runners`) call SHARED GPU schedulers + model caches and per-CLAUDE.md guidance (CuPy default-pool / stream-bound free-blocks) are NOT thread-safe to fan out per-file from the UI. So 'parallel batch' would only ever speed up the CPU-bound classify/postprocess fallback — limited payoff for substantial new code; `batch_gpu_per_worker`/`batch_save_logs`/`batch_output_structure` have no hook at all. (B) REMOVE — recommended; the tab is aspirational dead UI (0/8 keys consumed, `run_full_pipeline` fully sequential, realistic parallelism win small + GPU-unsafe; keys registry-only). RECOMMENDATION: REMOVE (option B) for both groups now; revisit a wired per-file fallback executor only if profiling shows classify/postprocess batch time is a real bottleneck. Additional DOMAIN question: does any current workflow rely on the visual presence of these checkboxes/knobs as documentation (even if non-functional)? If yes, prefer a single `st.caption` pointer (Group A) rather than silent deletion.

### Effort

high

---

## WPS-cleanups (M-PRE2, M-POST2, L-DEAD1, L-DEAD2) — dead-key removal (13 keys)

> **STATUS: IMPLEMENTED (removed).** REMOVED `zatt_boost_only` (superseded by `_z`/`_t`), `post_selected_channels` (mirror of `post_selected_channel_indices`), the 9 L-DEAD1 orphans (`blackref_auto_detect` + 8 `zatt_*`), and `denoise_save_raw` (orphan dup of `save_raw`) — from registry, collector, widgets, and CSV (including the two sample configs `configs/` and `project/configs/`). KEPT `denoise_shard_min_tp` runner-only (unregistered). Pure dead-code deletion, NO-OP at all defaults.

**Recommendation:** remove — 12 keys to REMOVE, 1 to KEEP (`denoise_shard_min_tp`, runner-only, leave unregistered). Pure dead-code deletion, inherently NO-OP.

All four cleanups confirmed against current code on `fix/widget-param-sync`. Key corrections vs. the prompt's line numbers: `zatt_boost_only` has a 4th removal target — it is also in `_PREPROCESSING_PARAM_WIDGET_KEYS` at `preprocessing.py:84` (consumed by sync at 178/234), so it must be removed there too. The widget checkbox is at `preprocessing.py:1451-1455` with default=False. `post_selected_channels` is a write-only mirror (`postprocessing.py:1081-1085`); conversion reads the canonical `post_selected_channel_indices` (`cli.py:3506`, set at `postprocessing.py:1076-1080` which STAYS). The 9 DEAD1 orphans have zero readers. `denoise_save_raw` appears only in `denoise.py` comments (874/909/944); the consumed flag is `save_raw` (registry :745, read `cli.py:2388`, `api.py:346`).

CSV PARITY RISK (real here): the three repo CSVs diverge. `bfs2/config/processing_parameters.csv` (packaged/canonical) contains ONLY `denoise_save_raw` (line 11). The two SAMPLE configs `configs/processing_parameters.csv` and `project/configs/processing_parameters.csv` contain bare `zatt_boost_only` (:61), `blackref_auto_detect` (:50), all 9 orphans (:78-86), and `denoise_save_raw` (:117). DO NOT touch `parameter_schema.py` — it is a SEPARATE legacy dataclass layer keyed by DE-PREFIXED names (not the `zatt_`-prefixed registry keys). KEEP `denoise_shard_min_tp` (read at `denoise_parallel.py:1082`, default 16; not in any registry/collector/CSV today — leave unregistered, advanced runner knob).

### Exact edits

- `bfs2/config/_default_params.py:283-288` (`zatt_boost_only` dict) → delete the entire registry dict (WPS-M-PRE2).
- `bfs2/config/_default_params.py:3095-3100` (`post_selected_channels` dict) → delete (WPS-M-POST2). Keep `post_selected_channel_indices` dict at 3089-3094.
- `bfs2/config/_default_params.py:231-236` → delete `blackref_auto_detect` dict (DEAD1).
- `bfs2/config/_default_params.py:393-398` → delete `zatt_nz_samples` dict (DEAD1).
- `bfs2/config/_default_params.py:399-404` → delete `zatt_full_xy_stride` dict (DEAD1).
- `bfs2/config/_default_params.py:405-410` → delete `zatt_z_apply_chunk` dict (DEAD1).
- `bfs2/config/_default_params.py:411-416` → delete `zatt_safety_headroom` dict (DEAD1).
- `bfs2/config/_default_params.py:417` → delete `zatt_snr_lo_q` one-line dict (DEAD1).
- `bfs2/config/_default_params.py:418` → delete `zatt_snr_hi_q` one-line dict (DEAD1).
- `bfs2/config/_default_params.py:420-425` → delete `zatt_read_memmap` dict (DEAD1).
- `bfs2/config/_default_params.py:426-431` → delete `zatt_tiff_compress` dict (DEAD1).
- `bfs2/config/_default_params.py:587-592` → delete `denoise_save_raw` dict (DEAD2). Keep `save_raw` at line 745.
- `bfs2/ui/streamlit_app/widget_collectors.py:392` (in `collect_preprocess_widgets`) → remove the `"zatt_boost_only",` entry.
- `bfs2/ui/streamlit_app/widget_collectors.py:379,410,411,412,413,414,415,417,418` → remove the 9 DEAD1 collector entries (`blackref_auto_detect` 379, `zatt_nz_samples` 410, `zatt_full_xy_stride` 411, `zatt_z_apply_chunk` 412, `zatt_safety_headroom` 413, `zatt_snr_lo_q` 414, `zatt_snr_hi_q` 415, `zatt_read_memmap` 417, `zatt_tiff_compress` 418). Delete bottom-up to keep line numbers stable.
- `bfs2/ui/streamlit_app/widget_collectors.py:442` → remove the `"denoise_save_raw",` entry (DEAD2).
- `bfs2/ui/streamlit_app/widget_collectors.py:930` (in `collect_postprocessing_widgets`) → remove the `"post_selected_channels",` entry (WPS-M-POST2). Keep `post_selected_channel_indices` at 931.
- `bfs2/ui/streamlit_app/pages/preprocessing.py:1451-1455` → delete the `sm.checkbox("Boost Only (no attenuation)", "zatt_boost_only", default=False)` call (WPS-M-PRE2).
- `bfs2/ui/streamlit_app/pages/preprocessing.py:84` (in `_PREPROCESSING_PARAM_WIDGET_KEYS`) → ADDITIONAL TARGET missed by prompt: remove the `"zatt_boost_only",` entry (consumed by sync loops at 178/234). Keep `zatt_boost_only_z` (86) and `zatt_boost_only_t` (87).
- `bfs2/ui/streamlit_app/pages/postprocessing.py:1081-1085` → delete only the `set_param("post_selected_channels", ...)` block. KEEP the `set_param("post_selected_channel_indices", ...)` block at 1076-1080 and everything else (1086-1089).
- `bfs2/config/processing_parameters.csv:11` (`denoise_save_raw,True,preprocessing,...`) → delete the row from the packaged config (only removed key present in this file).
- `configs/processing_parameters.csv` (lines 50, 61, 78, 79, 80, 81, 82, 83, 85, 86, 117 — sample config) → optional but recommended for parity: delete `blackref_auto_detect` (50), `zatt_boost_only` (61), `zatt_nz_samples` (78), `zatt_full_xy_stride` (79), `zatt_z_apply_chunk` (80), `zatt_safety_headroom` (81), `zatt_snr_lo_q` (82), `zatt_snr_hi_q` (83), `zatt_read_memmap` (85), `zatt_tiff_compress` (86), `denoise_save_raw` (117). Delete bottom-up.
- `project/configs/processing_parameters.csv` (lines 50, 61, 78, 79, 80, 81, 82, 83, 85, 86, 117 — identical to `configs/`) → same 11 deletions for parity.

### New code

```python
# tests/test_wps_dead_key_removal.py
import pytest
from bfs2.config._default_params import DEFAULT_PARAMS
from bfs2.ui.streamlit_app import widget_collectors

_REMOVED = {
    "zatt_boost_only", "post_selected_channels", "blackref_auto_detect",
    "zatt_nz_samples", "zatt_full_xy_stride", "zatt_z_apply_chunk",
    "zatt_safety_headroom", "zatt_snr_lo_q", "zatt_snr_hi_q",
    "zatt_read_memmap", "zatt_tiff_compress", "denoise_save_raw",
}
_KEPT = {  # canonical survivors must remain
    "zatt_boost_only_z", "zatt_boost_only_t",
    "post_selected_channel_indices", "save_raw",
}

@pytest.mark.unit
def test_removed_keys_absent_from_default_params():
    names = {p["Parameter"] for p in DEFAULT_PARAMS}
    assert _REMOVED.isdisjoint(names), _REMOVED & names
    assert _KEPT.issubset(names), _KEPT - names

@pytest.mark.unit
def test_removed_keys_absent_from_collectors():
    # collect_* read st.session_state; call against an empty fake session
    from unittest.mock import MagicMock, patch
    class _S(dict): pass
    def _collect(fn):
        fake = _S(); fake.setdefault("params", {})
        with patch.object(widget_collectors, "st", MagicMock(session_state=fake)):
            return set(fn().keys())
    pre = _collect(widget_collectors.collect_preprocess_widgets)
    post = _collect(widget_collectors.collect_postprocessing_widgets)
    assert _REMOVED.isdisjoint(pre | post)
    assert "post_selected_channel_indices" in post
    assert "save_raw" in pre  # canonical preprocess key survives

@pytest.mark.unit
def test_zatt_boost_only_not_in_widget_key_list():
    from bfs2.ui.streamlit_app.pages.preprocessing import _PREPROCESSING_PARAM_WIDGET_KEYS
    assert "zatt_boost_only" not in _PREPROCESSING_PARAM_WIDGET_KEYS
    assert "zatt_boost_only_z" in _PREPROCESSING_PARAM_WIDGET_KEYS
    assert "zatt_boost_only_t" in _PREPROCESSING_PARAM_WIDGET_KEYS

# Pattern source: tests/test_wps_collectors.py (_FakeSessionState + patch.object on widget_collectors.st).
```

### Tests

- `tests/test_wps_dead_key_removal.py::test_removed_keys_absent_from_default_params` — asserts all 12 removed keys gone from `DEFAULT_PARAMS` and 4 canonical survivors present.
- `tests/test_wps_dead_key_removal.py::test_removed_keys_absent_from_collectors` — asserts removed keys not emitted by `collect_preprocess_widgets`/`collect_postprocessing_widgets`, canonical keys retained.
- `tests/test_wps_dead_key_removal.py::test_zatt_boost_only_not_in_widget_key_list` — asserts bare key removed from `_PREPROCESSING_PARAM_WIDGET_KEYS` while `_z`/`_t` survive.

### Behavior change

No change to scientific output at any default. Every removed key has zero runtime consumer (grep-confirmed): bare `zatt_boost_only` is read nowhere (`z_attenuation.py` reads only `zatt_boost_only_z` at :3712 and `zatt_boost_only_t` at :3713); `post_selected_channels` is a write-only mirror, conversion reads `post_selected_channel_indices` (`cli.py:3506`); the 9 DEAD1 keys have no reader; `denoise_save_raw` appears only in comments, the consumed flag is `save_raw`. Removing the GUI checkbox for `zatt_boost_only` removes a control that influenced nothing. No gating needed — pure dead-code deletions, inherently NO-OP. The only user-visible change is one fewer checkbox in the preprocessing Z-attenuation UI.

### Decisions needed

> ⚠ **DECISION:** None required for the removals themselves (all NO-OP). Two implementer choices: (1) Whether to also scrub the two SAMPLE configs (`configs/processing_parameters.csv`, `project/configs/processing_parameters.csv`) — user-facing example files; deleting the orphan rows is recommended for registry parity but cosmetic (unregistered CSV keys are silently ignored on load). (2) `denoise_shard_min_tp`: confirm KEEP as an unregistered runner-only knob (read at `denoise_parallel.py:1082`, default 16) rather than promoting it to the registry/GUI.

### Open questions (domain)

> ❓ **DOMAIN:** The GUI checkbox being removed (`zatt_boost_only`) was the legacy single boost-only toggle; the active controls are the split `zatt_boost_only_z` (Z axis) and `zatt_boost_only_t` (time axis, auto). Confirm scientists are not relying on the old combined checkbox as a mental shortcut — if any saved user CSV still carries `zatt_boost_only` it becomes a no-op orphan key (harmless, ignored on load, but worth a one-line release note). No other domain ambiguity.

### Effort

low

---

## Proposed execution order

### (a) Auto-proceed — no decision needed, no default-output change

These can be implemented immediately; each is a strict no-op at current defaults (or a pure dead-code deletion):

- **WPS-cleanups (M-PRE2, M-POST2, L-DEAD1, L-DEAD2)** — pure dead-key removal (12 keys), inherently NO-OP. Keep `denoise_shard_min_tp` unregistered.
- **WPS-M-PIPE2 Group A removal** — delete the 3 `pipeline_postprocess_*` sub-flag checkboxes + registry rows (duplicates of the consumed `post_*` keys); NO-OP.
- **WPS-M-FEAT1 keep** — `cp_neighbor_mask` is already fully wired; no change.
- **WPS-M-SEG1 no-op-at-default wirings** — `seg_gpu_roi` (no-op at True), `seg_use_gpu_filtering` (no-op at True), and most `seg_crop_*` (7 of 8 knobs, function defaults equal CSV defaults). Implement these wirings now using the no-op `smooth_radius` option (a) so the crop family changes nothing at defaults.
- **WPS-M-VIZ1** — wire the 6 Display-Options keys (strict NO-OP at defaults) once the label-colormap and tracks-display mapping is confirmed (see (b)). The forwarding/interpolation/`_apply_display_options` skeleton can proceed; only the label-cmap/tracks-display semantics are gated.

### (b) Blocked on user decision

These require a user sign-off (scientific-output default, wire-vs-remove, or domain semantics) before implementation:

- **WPS-H7** — track quality post-filters: DECISIONS 1-4 (the `track_min_length` default strategy, whether to flip `remove_edge`/`max_gap_frac`/`remove_div_artifacts` to disabled sentinels, the optional master toggle, and edge-detection semantics).
- **WPS-H8** — outlier-step splitting default True (option A) vs False (option B); scientific-output default decision.
- **WPS-M-SEG1 `seg_merged_*` domain question** — Q1 (rename/merge `seg_merged_threshold` vs `seg_merged_volume_threshold`; whether `_min_volume`/`_max_volume` volume-band gate or watershed `_reseg_method` are intended or dead).
- **WPS-M-SEG1 `seg_roi_timeout` / temporal-smoothing wire-or-remove** — `seg_roi_timeout` + `seg_skip_roi_if_slow` watchdog (Q3), and `seg_roi_temporal_smoothing` + `seg_roi_smoothing_window` cross-timepoint feature vs removal (Q2). (Also the wire-or-remove call for `seg_write_async`/`seg_io_max_workers` and the `seg_crop_smooth_radius` default decision.)
- **WPS-M-PIPE2 Group B** — wire-vs-remove the Batch Processing tab (recommended REMOVE; option A is a net-new GPU-unsafe concurrent executor).
- **WPS-M-FEAT2 wire-vs-remove** — separate-tables-per-compartment emitter vs demoting/removing the dead `feat_compartment_encoding` selectbox (plus naming/id-column/format sub-decisions if wiring).
- **WPS-M-VIZ1 label-colormap / tracks-display semantics** — confirm the napari mapping for `viz_label_colormap` (default/random/glasbey/direct) and `viz_tracks_display` (points/lines/both), the `viz_auto_contrast=False` behavior, and whether `viz_label_colormap` should override tracked-label color sync / whether auto-3D-on-launch is safe for large volumes.
