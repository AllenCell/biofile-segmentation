"""
Tracking Page for BFS2 Streamlit UI.

Handles GPU-accelerated cell tracking with LAP solver configuration,
mitosis detection, and comprehensive track filtering options.
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from bfs2.utils.channel_naming import parse_channel_index

from ..assistant_panel import pressed_by_assistant
from ..background_jobs import JobState
from ..params import get_param, get_params, set_param
from ..stage_jobs import active_job, attach_to_job, render_job_panel, start_or_attach, stop_active_job
from ..state import add_completed_stage, get_state, is_stage_completed, set_state
from ..state_manager import sm
from ..ui_kit import advanced_expander, page_header, run_bar, section, subsection


@st.cache_resource(ttl=30)
def _cached_detect_gpus():
    """Cached NVML GPU probe (U16) — keeps detect_gpus() out of the rerun path."""
    try:
        from bfs2.utils.gpu_scheduler import detect_gpus

        return detect_gpus()
    except Exception:  # noqa: BLE001
        return []


def _parse_gpu_ids(value: str | int | None) -> list[int]:
    """Parse comma-separated GPU IDs into unique non-negative integers."""
    if value is None:
        return []
    if isinstance(value, str) and value.strip().lower() == "auto":
        try:
            import torch

            if torch.cuda.is_available():
                return list(range(torch.cuda.device_count()))
        except Exception:
            pass
        return [0]
    if isinstance(value, int):
        return [int(value)]
    out: list[int] = []
    seen: set[int] = set()
    for part in str(value).split(","):
        part = part.strip()
        if not part:
            continue
        try:
            gpu_id = int(part)
        except ValueError:
            continue
        if gpu_id < 0 or gpu_id in seen:
            continue
        seen.add(gpu_id)
        out.append(gpu_id)
    return out


def _primary_gpu(value: str | int | None) -> int:
    """Return first GPU ID from list/int config."""
    ids = _parse_gpu_ids(value)
    return ids[0] if ids else 0


def _gpu_multiselect_defaults(
    gpus: list[tuple[int, str, int]],
    saved_value: str | int | None,
) -> tuple[list[str], dict[str, int]]:
    """Build multiselect defaults for GPU selector widgets from saved CSV values."""
    gpu_labels = [f"GPU {gid}: {name} ({mem // (1024**3)} GB)" for gid, name, mem in gpus]
    gpu_id_by_label = {label: gid for label, (gid, _, _) in zip(gpu_labels, gpus, strict=False)}
    saved_ids = set(_parse_gpu_ids(saved_value))
    default_labels = [label for label, gid in gpu_id_by_label.items() if gid in saved_ids]
    if not default_labels and gpu_labels:
        default_labels = list(gpu_labels)  # Select all GPUs by default
    return default_labels, gpu_id_by_label


def _parse_optional_int(value) -> int | None:
    """Parse optional integer parameter values stored as strings in params."""
    if value in (None, ""):
        return None
    try:
        return int(value)
    except (ValueError, TypeError):
        return None


def _is_placeholder_tracking_masks_folder(value: str | None) -> bool:
    """Return True for non-concrete pending tracking mask folder placeholders.

    These are generic short-hand names that don't map to a real on-disk folder
    and should be resolved to the actual segmentation output folder instead.
    Concrete selections like ``segmented/LabelFree`` or ``segmented/nuclei``
    that the user explicitly chose in the UI are NOT placeholders — they must
    be preserved exactly as saved in the CSV.
    """
    # All explicit user selections are valid — never treat them as placeholders.
    # The function originally rejected short names, but this caused the CSV
    # value to be silently overwritten on reload.  Returning False means
    # _resolve_tracking_mask_selection will honour whatever is in the CSV.
    return False


def _get_tracking_mask_channel_index(params: dict, masks_folder: str | None = None) -> int | None:
    """Resolve the channel filter for the selected tracking mask source."""
    explicit = _parse_optional_int(get_param(params, "track_mask_channel_index", None))
    if explicit is not None:
        return explicit

    folder = (masks_folder or get_param(params, "track_masks_folder", "") or "").lower()
    if "labelfree" in folder:
        lf_nuclei_idx = _parse_optional_int(get_param(params, "lf_nuclei_channel_index", None))
        if lf_nuclei_idx is not None:
            return lf_nuclei_idx

    return _parse_optional_int(get_param(params, "nuclei_channel_index", None))


def _resolve_tracking_mask_selection(
    params: dict,
    session_seg_output_folder: str | None = None,
) -> tuple[str | None, int | None]:
    """Resolve saved tracking mask source, falling back to the saved segmentation output."""
    current_selection = get_param(params, "track_masks_folder", None)
    current_channel_index = _parse_optional_int(get_param(params, "track_mask_channel_index", None))
    if current_selection and not _is_placeholder_tracking_masks_folder(current_selection):
        return current_selection, current_channel_index

    seg_output_folder = get_param(params, "seg_output_folder", None) or session_seg_output_folder
    if not seg_output_folder:
        return None, current_channel_index

    resolved_selection = (
        seg_output_folder if str(seg_output_folder).startswith("segmented/") else f"segmented/{seg_output_folder}"
    )
    if current_channel_index is None:
        current_channel_index = _get_tracking_mask_channel_index(params, resolved_selection)
    return resolved_selection, current_channel_index


def _scan_tracking_mask_options(project_root: Path, params: dict) -> list[tuple[str, str, int | None]]:
    """Discover trackable segmentation mask sources, including label-free channels."""
    from bfs2.utils.folder_naming import get_display_name

    segmented_root = project_root / "segmented"
    if not segmented_root.exists():
        return []

    nuclei_channel = _parse_optional_int(get_param(params, "nuclei_channel_index", None))
    cyto_channel = _parse_optional_int(get_param(params, "cyto_channel_index", None))
    lf_nuclei_channel = _parse_optional_int(get_param(params, "lf_nuclei_channel_index", None))
    lf_cell_channel = _parse_optional_int(get_param(params, "lf_cell_channel_index", None))

    mask_options: list[tuple[str, str, int | None]] = []

    for subdir in segmented_root.iterdir():
        if not subdir.is_dir() or subdir.name.endswith("_tracked"):
            continue

        mask_files = list(subdir.rglob("*_cp_masks*.tif")) + list(subdir.rglob("*_cp_masks*.tiff"))
        if not mask_files:
            continue

        channel_masks: dict[int, list[Path]] = {}
        for mask_file in mask_files:
            ch_idx = parse_channel_index(mask_file.name)
            if ch_idx is None:
                continue
            channel_masks.setdefault(ch_idx, []).append(mask_file)

        if not channel_masks:
            continue

        dir_name = subdir.name
        display_root = get_display_name(dir_name)
        relative_path = f"segmented/{dir_name}"
        is_label_free = "labelfree" in dir_name.lower()

        preferred_options: list[tuple[str, str, int | None]] = []
        if is_label_free:
            if lf_nuclei_channel is not None and lf_nuclei_channel in channel_masks:
                preferred_options.append((f"Label-Free Nuclei - {display_root}", relative_path, lf_nuclei_channel))
            if lf_cell_channel is not None and lf_cell_channel in channel_masks:
                preferred_options.append((f"Label-Free Cell - {display_root}", relative_path, lf_cell_channel))
        else:
            if nuclei_channel is not None and nuclei_channel in channel_masks:
                preferred_options.append((f"Nuclei - {display_root}", relative_path, nuclei_channel))
            if cyto_channel is not None and cyto_channel in channel_masks:
                preferred_options.append((f"Cell - {display_root}", relative_path, cyto_channel))

        if preferred_options:
            mask_options.extend(preferred_options)
            # Also add channels not already covered by a preferred label
            covered_channels = {ch for _, _, ch in preferred_options}
            for ch_idx in sorted(channel_masks):
                if ch_idx not in covered_channels:
                    ch_name = get_param(params, f"ch{ch_idx}_name", f"Channel {ch_idx}")
                    prefix = "Label-Free" if is_label_free else "Segmentation"
                    mask_options.append((f"{prefix} {ch_name} - {display_root}", relative_path, ch_idx))
            continue

        for ch_idx in sorted(channel_masks):
            ch_name = get_param(params, f"ch{ch_idx}_name", f"Channel {ch_idx}")
            prefix = "Label-Free" if is_label_free else "Segmentation"
            mask_options.append((f"{prefix} {ch_name} - {display_root}", relative_path, ch_idx))

    # Sort with Nuclei options first, then alphabetically within each group.
    # Without this, "Cell" sorts before "Nuclei" alphabetically and becomes
    # the default selection.
    def _sort_key(item: tuple[str, str, int | None]) -> tuple[int, str]:
        name = item[0]
        if "Nuclei" in name:
            return (0, name)
        if "Cell" in name:
            return (1, name)
        return (2, name)

    mask_options.sort(key=_sort_key)
    return mask_options


def render_parameter_guide():
    """Render comprehensive tracking parameter tuning guide."""
    st.markdown("""
## Tracking Parameter Tuning Guide

Tracking links segmented nuclei across timepoints using the **Linear Assignment Problem (LAP)**
framework with IoU (Intersection over Union) matching. This guide explains each parameter
and provides recommendations for different scenarios.

---

### Quick Start: Recommended Defaults

For most 3D timelapse microscopy of nuclei:

| Parameter | Recommended | Notes |
|-----------|-------------|-------|
| Search Radius | 20-50 px | ~2× typical nucleus diameter |
| Gap Frames | 2-3 | Allow brief disappearances |
| Solver Type | `gpu_lap` | Fastest for >64 nuclei/frame |
| Distance Weight | 1.0 | Standard weighting |
| Size Weight | 0.3-0.5 | Nuclei maintain size |
| Allow Division | True | For proliferating cells |
| Min Track Length | 3-5 | Remove spurious tracks |

---

### Dataset: tracking profile and fiducial beads

**Lattice profile.** Zeiss Lattice Lightsheet data is recognised from the acquisition metadata
(CZI `Microscope = Lattice Lightsheet` / `AcquisitionMode = LatticeLightsheet`, carried into
stitched OME-TIFFs), or from `dataset_modality = lattice_lightsheet`. When tracking is set up for
such a project the **lattice** profile -- the Figure 5 lattice settings -- is written into every
tracking setting still at its default: 9.5 um search radius in physical units, 1.8x jump, 10 um
z step, min overlap 0.05, size weight 0.5, distance weight 0.03, gap closing over 6 frames,
minimum track length 3, max gap fraction 0.2, fragment rejoin, merge split, continuation merge,
division recovery, parquet output. A setting you changed first is kept. Untick **Use the lattice
tracking profile** in the Dataset section to restore the defaults (`track_profile = none`).
Other data keeps the defaults.

**Fiducial beads.** Tick **This dataset contains fiducial beads** when the SAMPLE has beads. It
is unrelated to the bead stack on Load Data, which is for channel alignment only. The filter
finds the intensity volumes itself (tracking intensity folder, else the preprocessed folder the
masks came from); set **Min p99 intensity** for your camera and preprocessing (48000 on the
AICS61 lattice denoised data). If either is missing the run says so and tracks without it.

---

### 1. LINKING TAB - Core Tracking Parameters

#### Search Radius (pixels)
**What it does:** Maximum distance (in pixels) to search for matching nuclei between frames.

**How to set it:**
- Measure typical nucleus diameter in your images (e.g., 15-25 pixels for 40x)
- Set search radius to **1.5-2× nucleus diameter**
- Too small → loses fast-moving cells, breaks tracks
- Too large → incorrect matches between distant nuclei, slower processing

**Typical values:**
- Slow-moving cells (adherent): 15-30 px
- Fast-moving cells (suspension): 40-80 px
- Dense populations: Use smaller values to avoid cross-linking

#### Gap Frames
**What it does:** Maximum number of frames a nucleus can disappear and still be re-linked.

**Why nuclei disappear:**
- Z-drift moves nucleus out of focal plane temporarily
- Segmentation fails for 1-2 frames (low contrast, noise)
- Mitosis intermediate states

**How to set it:**
- 0 = No gap closing (strict frame-to-frame only)
- 2-3 = Standard (handles brief segmentation failures)
- 5+ = For very sparse data or large Z-drift

**Trade-offs:**
- Higher values → better track continuity, but risk incorrect re-linking
- Lower values → more fragmented tracks, but higher confidence

#### Max Gap Distance (pixels)
**What it does:** Maximum distance for gap-closing links (can be larger than search radius).

**How to set it:**
- Typically 1.5-2× search radius
- Accounts for displacement during gap period
- Example: Search radius 30px, gap frames 3 → Max gap distance ~60-90px

#### Use Physical Units
**What it does:** Specify search radius in micrometers instead of pixels.

**When to enable:**
- Comparing datasets with different magnifications
- Ensures consistent physical search distance regardless of pixel size
- Requires correct pixel size metadata from Load Data stage

#### Anisotropy Correction
**What it does:** Accounts for different XY vs Z resolution (3D distance calculations).

**Anisotropy Ratio = Z spacing / XY pixel size**

**Typical values:**
- 40x water immersion, 0.5µm Z-step, 0.16µm/px → ratio ≈ 3.1
- 20x air, 1µm Z-step, 0.32µm/px → ratio ≈ 3.1
- 60x oil, 0.3µm Z-step, 0.11µm/px → ratio ≈ 2.7

**Effect:**
- Enabled (correct ratio) → proper 3D distance weighting
- Disabled → Z-movement weighted equally to XY (usually wrong)

#### LAP Solver Configuration

**Solver Types:**

| Solver | When to Use | Speed |
|--------|-------------|-------|
| `lap` | Default CPU solver (lapjv package) | Fast for <100 nuclei |
| `scipy` | Fallback if lapjv unavailable | Slower but reliable |
| `gpu_lap` | GPU acceleration via CuPy | **Fastest for >64 nuclei** |

**Block Size:**
- How many objects to solve in one LAP block
- Default 1000 is fine for most cases
- Reduce if running out of GPU memory

**Alternative Cost Factor:**
- Penalty multiplier for starting/ending tracks vs. linking
- 1.05 (default) = slight preference for continuing tracks
- Higher (1.2-1.5) = stronger preference for track continuity
- Lower (1.0) = no preference, more track fragmentation allowed

---

### 2. COST WEIGHTS TAB - Matching Criteria

The tracker computes a **cost** for each potential link. Lower cost = better match.

**Cost Formula:**
```
cost = d/R + dist_weight × (1 - IoU) + size_weight × |a1-a2|/max(a1,a2)
       + motion_weight × ||candidate - predicted|| / R
```

- **d / R** = centroid distance normalized by search radius (primary signal)
- **IoU** (Intersection over Union) modulates cost via dist_weight (overlap bonus)
- **Size term** = area difference, normalized
- **Motion term** = distance from velocity-predicted position (linear extrapolation from last 2 frames)

#### Distance Weight in Cost (default: 0.10)
**What it does:** Controls how much centroid distance matters relative to IoU.

**Tuning:**
- 0.01-0.05 → IoU-dominated (good for dense, slow-moving nuclei)
- 0.1-0.3 → Distance matters more (useful when IoU is noisy)

#### Size Weight (default: 0.3)
**What it does:** Penalizes linking nuclei of different sizes.

**Tuning:**
- 0.0 → Ignore size differences
- 0.1-0.3 (default 0.3) → Moderate size consistency required
- For dividing cells, keep low (daughters are smaller)

#### Motion Prediction Weight (default: 0.0)
**What it does:** Uses velocity from last 2 positions to predict next position.

**When to enable (set > 0):**
- Cells move in consistent directions (migration assays, wound healing)
- Reduces errors when cells cross paths
- Nuclei without 2+ history frames get motion_cost = 0 (graceful fallback)

**Scenarios:**

| Scenario | Recommended | Why |
|----------|-------------|-----|
| Slow/adherent cells | 0.0 (disabled) | IoU sufficient; small displacements make prediction noisy |
| Directional migration | 0.1-0.2 | Breaks ties when crossing tracks |
| Very fast, sparse | 0.2-0.5 | Compensates for poor IoU between frames |
| Erratic/Brownian | 0.0 (disabled) | Linear prediction is wrong for random walks |

- Uses Z-Scale for anisotropy-corrected distances

#### Max Jump Factor (default: 1.5)
**What it does:** Maximum displacement as multiple of avg nucleus diameter.

**Tuning:**
- 1.5-2.0 → Standard (rejects teleports)
- 3.0+ → Allow larger jumps (fast-moving cells)

#### Max Z Step (default: 5)
**What it does:** Maximum Z-slice change per frame.

**Note:** Z-Scale (anisotropy) is derived automatically from pixel metadata (Z-spacing / XY pixel size)
and is not user-configurable.

---

### 3. DIVISION & MERGE TAB - Mitosis Detection

#### Allow Cell Division
**What it does:** Enables detection of mother→daughter cell divisions.

**How it works:** During tracking, when an unmatched current nucleus overlaps a
previously-matched parent nucleus with cost < 0.7, both are assigned as daughter
tracks with lineage linkage to the parent. This is a hardcoded threshold in the
swap-if-better step.

**Enable for:** Proliferating cells, lineage tracing, cell cycle studies.
**Disable for:** Non-dividing cells, short timelapses.

---

### 4. POST-FILTERING TAB - Track Quality Control

These filters run **after** tracking to remove poor-quality tracks.

#### Minimum Track Length (frames)
**What it does:** Remove tracks shorter than this duration.

**Tuning:**
- 3 (default) = Remove very transient tracks
- 5-10 = For cleaner data, remove short artifacts
- Higher = Only keep long, confident tracks

**Trade-off:** Higher values lose real short-lived cells (apoptosis, leaving FOV)

#### Maximum Track Length
**What it does:** Remove suspiciously long tracks (0 = no limit).

**When to use:**
- Known artifact of tracking through dense regions
- Usually leave at 0

#### Min/Max Total Displacement
**What it does:** Filter by how far the cell moved total.

**Use cases:**
- Remove stationary debris (min displacement > 5-10 px)
- Remove erratically jumping tracks (max displacement)

#### Must Start Before / Must End After Frame
**What it does:** Keep only tracks present at specific timepoints.

**Use cases:**
- Ensure tracks span your analysis window
- Must start before frame 5 = cells present from beginning
- Must end after frame 95 = cells survive to end

#### Max Gap Fraction
**What it does:** Maximum fraction of track that can be gaps (missing detections).

**Tuning:**
- 0.2 (default) = 20% gaps allowed
- 0.1 = Stricter, more continuous tracks required
- 0.3-0.4 = More permissive for difficult data

#### Remove Edge Tracks
**What it does:** Remove tracks that touch image boundaries.

**Enable for:**
- Cells entering/leaving FOV cause artifacts
- Clean lineage analysis

**Disable for:**
- When edge cells are scientifically relevant

#### Remove Incomplete Tracks
**What it does:** Remove tracks not spanning full time series.

**Very strict** - only use for continuous lineage analysis.

#### Remove Division Artifacts
**What it does:** Remove very short daughter tracks after division.

**Enable (default)** - catches segmentation errors near divisions.

---

### 5. PERFORMANCE TAB - Speed & Output

#### Use GPU
**What it does:** GPU acceleration for distance calculations and LAP solving.

**Enable when:**
- NVIDIA GPU with CuPy installed
- >50 nuclei per frame
- Large datasets

**Disable when:**
- No GPU available
- Very small datasets (<50 nuclei)
- Debugging (CPU easier to trace)

#### GPU Device ID
**What it does:** Which GPU to use (0 = first GPU).

**For multi-GPU systems** - select GPU with most free memory.

#### Worker Threads
**What it does:** CPU parallelism for I/O and preprocessing.

**Tuning:**
- 4-8 for most systems
- Match to CPU core count
- Too high → memory contention

#### Frames Per Chunk
**What it does:** Batch size for processing frames together.

**Tuning:**
- 100 (default) for most datasets
- Reduce for very large frames (>2000×2000×50)
- Increase for small frames to reduce overhead

#### Output Format
**Options:**
- `parquet` (default) - Fast, compressed, good for pandas
- `csv` - Universal compatibility
- `hdf5` - Large dataset support

#### Save Lineage Tree
**What it does:** Saves parent-daughter relationships.

**Enable for:** Cell division analysis, lineage tracing
**Disable for:** Simple tracking without division analysis

---

### Troubleshooting Common Issues

| Problem | Likely Cause | Solution |
|---------|--------------|----------|
| Tracks break frequently | Search radius too small | Increase search radius |
| Wrong nuclei linked | Search radius too large | Decrease search radius, increase dist_weight_in_cost |
| Missing divisions | Division detection not finding events | Ensure Allow Division is enabled |
| Tracks jump between cells | Dense population | Decrease search radius, increase dist_weight_in_cost |
| Many short tracks | Noisy segmentation | Increase gap frames, lower min track length |
| Crossing tracks swap IDs | No motion prediction | Enable motion_weight (0.1-0.2) |
| Slow processing | Too many nuclei for CPU | Enable GPU, use gpu_lap solver |

---

### Workflow for Parameter Optimization

1. **Start with defaults** - they work for most nuclear tracking

2. **Check search radius first:**
   - Measure typical nucleus diameter
   - Set search radius = 1.5-2× diameter
   - Run on subset, check if tracks break

3. **Adjust gap closing:**
   - If tracks break during blur/drift → increase gap frames
   - If wrong re-linking → decrease gap frames

4. **Tune division detection (if needed):**
   - Ensure Allow Division is enabled
   - Check detected divisions in output

5. **Apply post-filters:**
   - Start permissive (low min length)
   - Tighten based on track quality

6. **Validate visually:**
   - Use napari or other viewer to overlay tracks
   - Check 10-20 random tracks for correctness
    """)


def render_track_page():
    """Render the Tracking page."""
    page_header("Track", "Link segmented nuclei across timepoints into tracks and lineages.")

    params = get_params()

    # Show prerequisite status (but don't block configuration)
    if not is_stage_completed("segmentation"):
        st.info("Segmentation not yet complete. You can configure tracking parameters now and run after segmentation.")
    else:
        st.success("Segmentation complete - ready for tracking")

    # ==================== PARAMETER TUNING GUIDE ====================
    with st.expander("Parameter Tuning Guide", expanded=False):
        render_parameter_guide()

    # ==================== INPUT MASK SELECTION ====================
    project_root = Path(get_state("project_root", "project"))
    render_mask_folder_selection(params, project_root)

    # ==================== DATASET (profile + beads) ====================
    render_dataset_section(params, project_root)

    st.divider()

    # ==================== AUTO-TUNE SECTION ====================
    render_auto_tune_section(params, project_root)

    st.divider()

    # Create tabs for organized settings
    tabs = st.tabs(
        [
            "Linking",
            "Cost Weights",
            "Division & Merge",
            "Post-Filtering",
            "Phenotype Splitting",
            "Performance",
        ],
        # Keyed, so the Claude assistant can open the tab of a button it presses.
        key="track_tab",
        on_change="rerun",
    )

    # ==================== LINKING ====================
    with tabs[0]:
        render_linking_tab(params)

    # ==================== COST WEIGHTS ====================
    with tabs[1]:
        render_cost_weights_tab(params)

    # ==================== DIVISION & MERGE ====================
    with tabs[2]:
        render_division_merge_tab(params)

    # ==================== POST-FILTERING ====================
    with tabs[3]:
        render_postfilter_tab(params)

    # ==================== PHENOTYPE SPLITTING ====================
    with tabs[4]:
        render_phenotype_splitting_tab(params)

    # ==================== PERFORMANCE ====================
    with tabs[5]:
        render_performance_tab(params)

    # ==================== RUN BUTTON ====================
    st.divider()

    project_root = Path(get_state("project_root", "project"))

    render_job_panel("tracking", project_root, label="tracking")

    bar = run_bar(
        "run_track",
        run_label="Save & Run Tracking",
        save_key="save_params_track",
        save_label="Save Parameters",
        stop_key="stop_track",
        stop_label="Stop Processing",
    )

    if bar.save:
        from ..params import save_params_csv_simple

        save_params_csv_simple()
        st.success("Parameters saved")

    if bar.run:
        from bfs2.utils.stop_flag import clear_stop

        from ..params import save_params_csv_simple

        if active_job("tracking", project_root) is not None:
            st.warning("Tracking is already running for this project; its progress is shown above.")
        else:
            save_params_csv_simple()
            clear_stop(project_root)  # Clear any stale stop flag
            run_tracking_action(params)

    if bar.stop:
        from bfs2.utils.stop_flag import request_stop

        request_stop(project_root)
        stop_active_job("tracking", project_root)
        st.warning("Stop requested - processing will stop after current task completes")

    with advanced_expander():
        col_skip, col_debug = st.columns(2)

        with col_skip:
            sm.checkbox(
                "Skip if exists",
                "track_skip_existing",
                default=False,
                help="Skip if tracking output already exists",
            )

        with col_debug:
            sm.checkbox(
                "Debug Mode",
                "track_debug",
                default=False,
                help="Save intermediate outputs for debugging",
            )


def render_dataset_section(params: dict, project_root: Path) -> None:
    """What the user tells tracking about the DATA: its profile and whether it has beads."""
    with st.expander("Dataset", expanded=True):
        st.caption("Settings that describe the sample and the microscope rather than the tracker.")
        _render_tracking_profile(params)
        st.divider()
        _render_bead_switch(params, project_root)


@st.cache_data(ttl=300, show_spinner=False)
def _cached_profile_metadata(raw_input: str) -> dict[str, str]:
    """One header read of the raw input, cached: this runs on every Track page render."""
    from bfs2.tracking.profiles import read_profile_metadata

    return read_profile_metadata(raw_input)


def _write_tracking_params(rows: dict) -> None:
    for name, value in rows.items():
        set_param(name, value, save=True)
        st.session_state[name] = value


def _render_tracking_profile(params: dict) -> None:
    """Apply the detected profile on first set-up, and say so, with a way to turn it off."""
    from bfs2.tracking.profiles import (
        AUTO,
        LATTICE,
        NONE,
        apply_profile,
        detect_tracking_profile,
        profile_reverts,
        raw_input_for_profile,
        tracking_profile_setup,
    )

    raw_input = raw_input_for_profile(params)
    metadata = _cached_profile_metadata(raw_input) if raw_input else {}
    current = str(get_param(params, "track_profile", AUTO) or AUTO).strip().lower()
    if current == AUTO:
        setup = tracking_profile_setup(metadata, params)
        if setup.profile and setup.updates:
            _write_tracking_params(setup.updates)
            params.update(setup.updates)
            current = setup.profile
            changed = [k for k in setup.updates if k != "track_profile"]
            st.success(
                f"Detected lattice light-sheet data ({setup.reason}): applied the '{setup.profile}' tracking "
                f"profile to {len(changed)} setting(s): {', '.join(changed)}."
            )
            if setup.kept:
                st.info(
                    "Kept the values you had already set: "
                    + ", ".join(f"{k}={v}" for k, v in sorted(setup.kept.items()))
                )

    detected, reason = detect_tracking_profile(metadata, params)
    if current not in (AUTO, NONE) and current != LATTICE:
        st.caption(f"Tracking profile: **{current}** (applied with 'Apply Preset Only').")
        return
    if current != LATTICE and detected != LATTICE:
        st.caption("Tracking profile: none detected for this dataset; the defaults apply.")
        return
    use = st.checkbox(
        "Use the lattice tracking profile",
        value=current == LATTICE,
        key="track_profile_use_lattice",
        help=(
            "The Figure 5 lattice light-sheet settings: 9.5 um search radius in physical units, 1.8x jump, "
            "10 um z step, size weight 0.5, distance weight 0.03, gap closing over 6 frames, minimum track "
            "length 3, and the fragment-rejoin, merge-split, continuation-merge and division-recovery "
            "repairs. Applied automatically to lattice data; untick to restore the defaults it replaced "
            "(settings you changed since are kept)."
        ),
    )
    if current == LATTICE:
        st.caption(f"Lattice profile in use ({reason}).")
    if use and current != LATTICE:
        setup = apply_profile(LATTICE, params, reason)
        _write_tracking_params(setup.updates)
        st.rerun()
    elif not use and current == LATTICE:
        _write_tracking_params(profile_reverts(LATTICE, params))
        st.rerun()


def _render_bead_switch(params: dict, project_root: Path) -> None:
    sm.checkbox(
        "This dataset contains fiducial beads (filter them out of tracking)",
        "track_bead_filter",
        default=False,
        help=(
            "Tick this when the SAMPLE has fiducial beads. It has nothing to do with the bead stack on "
            "Load Data, which is a separate acquisition used only for channel alignment. After tracking, "
            "beads are removed and the masks are tracked AGAIN, keeping the best few beads as stage-drift "
            "references (see 'Fiducial beads to keep'). A detection is removed only when its whole TRACK "
            "is long-lived, nearly stationary and bright+small throughout: confirmed anaphase nuclei "
            "stayed bright and small for up to 6 frames, so a run-length rule alone deletes real mitotic "
            "figures. Costs a second tracking pass."
        ),
    )

    if sm.get("track_bead_filter"):
        _render_bead_filter_status(params, project_root)
        sm.text_input(
            "Intensity folder (blank = found automatically)",
            "track_bead_image_folder",
            default="",
            help=(
                "Folder of intensity volumes matching the masks by timepoint. Leave blank: the filter "
                "uses the tracking intensity folder, else the preprocessed folder these masks were "
                "segmented from."
            ),
        )
        bead_cols = st.columns(4)
        with bead_cols[0]:
            sm.number_input(
                "Min p99 intensity",
                "track_bead_min_intensity",
                default=0.0,
                min_value=0.0,
                step=1000.0,
                help=(
                    "Absolute p99 at or above which an object may be a bead, in the units of the "
                    "preprocessed volumes (48000 on the AICS61 lattice denoised data, where beads measure "
                    "51-56k and interphase nuclei stay below ~37k). Set it for your camera and "
                    "preprocessing; it is not derived from the data."
                ),
            )
        with bead_cols[1]:
            sm.number_input(
                "Max volume (um^3)",
                "track_bead_max_um3",
                default=600.0,
                min_value=0.0,
                step=50.0,
                help="Objects at or above this volume are nuclei whatever their intensity.",
            )
        with bead_cols[2]:
            sm.number_input(
                "Min track frames",
                "track_bead_min_track_frames",
                default=10,
                min_value=1,
                max_value=500,
                step=1,
                help=(
                    "A fiducial marker persists. Confirmed beads ran 16-200 frames while 7 of 8 confirmed "
                    "non-beads lasted 3-8. Lower this and anaphase daughters start being deleted."
                ),
            )
        with bead_cols[3]:
            sm.number_input(
                "Max motion (um/frame)",
                "track_bead_max_motion_um",
                default=2.5,
                min_value=0.0,
                step=0.5,
                help="Mean centroid step above which the object moves like a nucleus, not a fixed marker.",
            )
            sm.number_input(
                "Fiducial beads to keep",
                "track_bead_keep_fiducials",
                default=5,
                min_value=0,
                max_value=50,
                step=1,
                help=(
                    "Beads KEPT as stage-drift references instead of erased. Deleting every bead destroys "
                    "the fixed markers drift correction depends on. The best few are retained: full length, "
                    "least drift, furthest from any nucleus, nearest the coverslip. 0 erases all of them. "
                    "Retained fiducials are excluded from tracking_statistics.csv, which reports nuclei only."
                ),
            )
            sm.number_input(
                "Fiducial max drift (µm/frame, peak)",
                "track_bead_fiducial_max_drift_um",
                default=3.0,
                min_value=0.0,
                step=0.5,
                help=(
                    "Upper limit on a fiducial's PEAK per-frame displacement. This is NOT 'never moves': "
                    "the stage itself drifts and that drift is the signal being measured. On the AICS61 "
                    "series the fiducials peak at 2.5-2.8 µm per frame while averaging only 0.5, so a limit "
                    "applied to the mean would delete every marker on a drifting stage."
                ),
            )
            sm.number_input(
                "Fiducial min distance from a nucleus (µm)",
                "track_bead_fiducial_min_nucleus_dist_um",
                default=10.0,
                min_value=0.0,
                step=1.0,
                help=(
                    "A phagocytosed bead travels with the cell and is useless as a drift reference. On the "
                    "AICS61 series the three beads that were taken up came within 7.8-8.6 µm of a nucleus, "
                    "while every usable fiducial stayed at least 14.9 µm away."
                ),
            )


def _render_bead_filter_status(params: dict, project_root: Path) -> None:
    """Say where the bead filter will read its volumes, or what it is missing."""
    from bfs2.tracking.file_utils import resolve_bead_image_folder

    masks_folder = get_param(params, "track_masks_folder", None) or ""
    folder, source = resolve_bead_image_folder(
        str(get_param(params, "track_bead_image_folder", "") or ""),
        str(get_param(params, "track_intensity_image_folder", "") or ""),
        project_root / masks_folder if masks_folder else project_root,
    )
    if folder is None:
        st.warning(f"The bead filter cannot run yet: {source}. Set the intensity folder below.")
    else:
        st.caption(f"Bead filter reads intensity volumes from `{folder}` ({source}).")
    try:
        min_intensity = float(get_param(params, "track_bead_min_intensity", 0.0) or 0.0)
    except (TypeError, ValueError):
        min_intensity = 0.0
    if min_intensity <= 0:
        st.warning(
            "Set 'Min p99 intensity' below: the brightness that marks a bead depends on the camera and the "
            "preprocessing, so it is not guessed (48000 on the AICS61 lattice denoised data)."
        )


def render_mask_folder_selection(params: dict, project_root: Path):
    """Render the input mask folder selection UI."""
    section("Input Mask Selection")
    st.caption("Select which segmentation output to use for tracking")

    # Scan for available mask directories
    available_masks = _scan_tracking_mask_options(project_root, params)

    # Add expected mask types from config so tracking can be configured before segmentation runs
    if not available_masks:
        # Build expected options from segmentation config
        run_nuclei = str(get_param(params, "seg_run_nuclei", "true")).lower() == "true"
        run_cyto = str(get_param(params, "seg_run_cyto", "false")).lower() == "true"
        lf_nuclei_idx = _parse_optional_int(get_param(params, "lf_nuclei_channel_index", None))
        lf_cell_idx = _parse_optional_int(get_param(params, "lf_cell_channel_index", None))
        nuclei_idx = _parse_optional_int(get_param(params, "nuclei_channel_index", None))
        cyto_idx = _parse_optional_int(get_param(params, "cyto_channel_index", None))

        if run_nuclei:
            available_masks.append(("Nuclei masks (pending)", "segmented/nuclei", nuclei_idx))
            if lf_nuclei_idx is not None:
                available_masks.append(("Label-Free Nuclei masks (pending)", "segmented/LabelFree", lf_nuclei_idx))
        if run_cyto:
            available_masks.append(("Cell masks (pending)", "segmented/cell", cyto_idx))
            if lf_cell_idx is not None:
                available_masks.append(("Label-Free Cell masks (pending)", "segmented/LabelFree", lf_cell_idx))
        if not available_masks:
            available_masks.append(("Nuclei masks (pending)", "segmented/nuclei", nuclei_idx))

    # Get current selection
    current_selection, current_channel_index = _resolve_tracking_mask_selection(
        params,
        session_seg_output_folder=get_state("seg_output_folder", None),
    )

    # Build options list
    display_names = [name for name, _, _ in available_masks]
    folder_paths = [path for _, path, _ in available_masks]
    channel_indices = [channel_idx for _, _, channel_idx in available_masks]

    # Resolve index from CSV value — never default to 0 when the CSV has a
    # value that simply isn't in the available list yet (pending outputs).
    csv_selection = current_selection  # from _resolve_tracking_mask_selection
    csv_channel = current_channel_index
    current_index = 0
    if csv_selection:
        for idx, (folder_path, channel_idx) in enumerate(zip(folder_paths, channel_indices, strict=False)):
            if folder_path == csv_selection and channel_idx == csv_channel:
                current_index = idx
                break
    else:
        # No CSV selection yet — default to nuclei channel option
        nuclei_ch = _parse_optional_int(get_param(params, "nuclei_channel_index", None))
        if nuclei_ch is not None:
            for idx, (name, channel_idx) in enumerate(zip(display_names, channel_indices, strict=False)):
                if channel_idx == nuclei_ch and "Nuclei" in name:
                    current_index = idx
                    break

    # No widget key — Streamlit cannot cache the value, so `index`
    # (computed from the CSV) always controls the initial display.
    # User changes are detected by comparing the return value to the
    # CSV-derived selection and persisted immediately.
    selected_display = st.selectbox(
        "Segmentation Output",
        options=display_names,
        index=current_index,
        help="Select the segmentation output folder containing masks to track",
    )

    # Map display name back to folder path
    selected_index = display_names.index(selected_display)
    selected_path = folder_paths[selected_index]
    selected_channel_index = channel_indices[selected_index]

    # Persist user changes to the CSV
    import logging as _log_mod

    _widget_log = _log_mod.getLogger("bfs2.widget_sync")
    if selected_path != csv_selection:
        set_param("track_masks_folder", selected_path, save=True)
        set_state("track_masks_folder", selected_path)
        _widget_log.info(
            "ON_CHANGE: track_masks_folder widget=%r -> writing '%s' to CSV",
            selected_path,
            selected_path,
        )
    if selected_channel_index != csv_channel:
        ch_str = "" if selected_channel_index is None else str(selected_channel_index)
        set_param("track_mask_channel_index", ch_str, save=True)
        set_state("track_mask_channel_index", selected_channel_index)
        _widget_log.info(
            "ON_CHANGE: track_mask_channel_index widget=%r -> writing '%s' to CSV",
            selected_channel_index,
            ch_str,
        )

    # Show the selected path
    st.caption(f"Masks path: `{selected_path}`")
    if selected_channel_index is not None:
        st.caption(f"Channel filter: `C{selected_channel_index}`")

    # Count mask files in the selected folder (filtered by nuclei channel)
    masks_dir = project_root / selected_path
    if masks_dir.exists():
        from bfs2.tracking.file_utils import find_mask_files

        mask_files = find_mask_files(masks_dir, channel_filter=selected_channel_index)
        mask_count = len(mask_files)

        if mask_count > 0:
            channel_info = (
                f" (channel C{selected_channel_index})" if selected_channel_index is not None else " (all channels)"
            )
            st.info(f"Found {mask_count} nuclei mask files{channel_info}")
        else:
            if selected_channel_index is not None:
                st.warning(
                    f"No mask files found for channel C{selected_channel_index}. Check the selected segmentation output."
                )
            else:
                st.warning("No mask files found in selected folder")


def render_auto_tune_section(params: dict, project_root: Path):
    """Render the auto-tuning parameter estimation UI section."""
    with st.expander("Auto-Tune Tracking Parameters", expanded=False):
        st.caption("Estimates initial parameters from segmentation masks before tracking.")
        st.markdown("""
        **Automatically estimate optimal tracking parameters** from your data.

        - **Static analysis** (~5 seconds): Estimates parameters from mask properties
        - **Dynamic analysis** (~30 seconds): Runs fast first-pass tracking for motion statistics
        """)

        # Profile selection
        profile_options = [
            "auto - Auto-detect from data",
            "slow_moving - Adherent cells, organoids",
            "fast_moving - Suspension, migrating cells",
            "dividing - Proliferating populations",
            "non_dividing - Neurons, differentiated",
            "dense - High cell density",
            "sparse - Low cell density",
            "lattice - Lattice lightsheet 3D, ~5-min interval",
            "mouse_organoid - Mouse organoid H2B light-sheet, ~10-min interval",
            "mouse_organoid_mitotic - Mouse organoid, masks from the mitotic mask correction",
            "spinning_disk - Spinning-disk confocal 3D",
        ]

        col1, col2 = st.columns([2, 1])

        with col1:
            selected_profile_display = st.selectbox(
                "Data Profile",
                options=profile_options,
                index=0,
                key="autotune_profile_select",
                help="Select a profile that matches your data type, or 'auto' to detect automatically",
            )
            # Extract profile name from display string
            selected_profile = selected_profile_display.split(" - ")[0]

        with col2:
            run_dynamic = st.checkbox(
                "Run Dynamic Tuning",
                value=True,
                key="autotune_run_dynamic",
                help="Run first-pass tracking for motion statistics (more accurate but slower)",
            )

        # Get mask folder and channel info
        track_masks_folder = get_param(params, "track_masks_folder", None)
        nuclei_ch_idx = _get_tracking_mask_channel_index(params, track_masks_folder)

        anisotropy_ratio = get_param(params, "anisotropy_ratio", None)
        if anisotropy_ratio:
            try:
                anisotropy_ratio = float(anisotropy_ratio)
            except (ValueError, TypeError):
                anisotropy_ratio = None

        # Action buttons: full Auto-Tune (mask analysis + profile) vs. preset-only
        at_bar = run_bar(
            "autotune_run_btn",
            run_label="Auto-Tune",
            save_key="autotune_apply_preset_btn",
            save_label="Apply Preset Only",
            save_help=(
                "Stamp this profile's static settings into the CSV without "
                "running mask analysis. Use this when you already know the "
                "dataset type (e.g. lattice, spinning_disk)."
            ),
        )
        run_autotune = at_bar.run
        apply_preset = at_bar.save

        render_job_panel("auto_tuning", project_root, label="auto-tuning", stoppable=False)
        if run_autotune and active_job("auto_tuning", project_root) is not None:
            st.warning("Auto-tuning is already running for this project; its progress is shown above.")
        elif run_autotune:
            if not track_masks_folder:
                st.error("Please select a mask folder first")
            else:
                masks_dir = project_root / track_masks_folder
                if not masks_dir.exists():
                    st.error(f"Mask folder not found: {masks_dir}")
                else:
                    _run_auto_tuning(
                        masks_dir=masks_dir,
                        profile=selected_profile,
                        run_dynamic=run_dynamic,
                        anisotropy_ratio=anisotropy_ratio,
                        channel_filter=nuclei_ch_idx,
                        params=params,
                    )

        if apply_preset:
            try:
                applied = apply_tracking_profile(selected_profile)
            except KeyError as exc:
                st.error(str(exc))
            else:
                if applied:
                    st.success(
                        f"Applied {len(applied)} setting(s) from '{selected_profile}' "
                        f"profile to the CSV: {', '.join(sorted(applied))}"
                    )
                    st.rerun()
                else:
                    st.info(
                        f"Profile '{selected_profile}' has no static settings to "
                        "stamp. Use Auto-Tune to derive values from your masks."
                    )

        # Display results if available
        if "autotune_result" in st.session_state:
            _render_autotune_results(params)

        # Always show the refine from results section (independent of auto-tuning)
        st.divider()
        _render_refine_from_results_section(params, project_root)


def apply_tracking_profile(profile_name: str) -> dict[str, object]:
    """Stamp a TRACKING_PROFILES entry's static settings into CSV + session_state.

    Returns the dict of {param_name: value} that was applied so callers can
    confirm to the user. Profiles whose settings dict is empty (e.g. "auto")
    return an empty dict — the caller should treat that as a no-op. Raises
    KeyError when the profile name isn't registered.
    """
    from bfs2.tracking.auto_tuner import TRACKING_PROFILES

    if profile_name not in TRACKING_PROFILES:
        raise KeyError(f"Unknown tracking profile: {profile_name!r}")

    settings = TRACKING_PROFILES[profile_name]["settings"]
    applied: dict[str, object] = {}
    for name, value in settings.items():
        if name.startswith("_"):
            continue
        set_param(name, value, save=True)
        st.session_state[name] = value
        applied[name] = value
    if applied:
        # Recorded so the Dataset section's auto-detection never layers a second profile on top.
        set_param("track_profile", profile_name, save=True)
        st.session_state["track_profile"] = profile_name
    return applied


def _run_auto_tuning(
    masks_dir: Path,
    profile: str,
    run_dynamic: bool,
    anisotropy_ratio: float | None,
    channel_filter: int | None,
    params: dict,
):
    """Run auto-tuning as a background job and store results in session state."""
    from bfs2.tracking.auto_tuner import run_auto_tuning

    project_root = Path(get_state("project_root", "project"))

    def _autotune_worker(job: JobState) -> dict:
        """On the background thread: no Streamlit calls in here."""

        def _progress(current: int, total: int, message: str) -> None:
            job.update(completed=current, total=max(total, 1), current=message)

        job.update(current="Starting auto-tuning...")
        result = run_auto_tuning(
            mask_dir=masks_dir,
            profile=profile,
            run_dynamic=run_dynamic,
            anisotropy_ratio=anisotropy_ratio,
            channel_filter=channel_filter,
            progress_callback=_progress,
        )
        return {"result": result, "ok": True}

    start_or_attach(
        "auto_tuning",
        project_root,
        _autotune_worker,
        on_complete=_autotune_on_complete,
        render_summary=_render_autotune_summary,
        label="auto-tuning",
    )


def _autotune_on_complete(job: JobState) -> None:
    result = job.result.get("result")
    if job.status == "completed" and result is not None:
        # Store result in session state for the results panel
        st.session_state["autotune_result"] = result


def _render_autotune_summary(job: JobState) -> None:
    result = job.result.get("result")
    if job.status == "completed" and result is not None:
        st.success(
            f"Auto-tuning complete in {result.processing_time_seconds:.1f}s | "
            f"Detected profile: **{result.detected_profile}** | "
            f"Quality score: **{result.quality_score:.2f}**"
        )
    elif job.status == "stopped":
        st.warning("Auto-tuning stopped by request")


def _render_autotune_results(params: dict):
    """Render auto-tuning results with apply button."""

    result = st.session_state.get("autotune_result")
    if result is None:
        return

    # Get pixel size for display
    voxel_xy_um = get_param(params, "voxel_xy_um", None)
    if voxel_xy_um:
        try:
            voxel_xy_um = float(voxel_xy_um)
        except (ValueError, TypeError):
            voxel_xy_um = None

    st.markdown("---")
    section("Estimated Parameters")

    # Organize parameters by source
    static_params = []
    dynamic_params = []
    profile_params = []

    for name, est in result.parameters.items():
        if name.startswith("_"):
            continue  # Skip internal parameters
        if est.source == "static":
            static_params.append((name, est))
        elif est.source == "dynamic":
            dynamic_params.append((name, est))
        elif est.source == "profile":
            profile_params.append((name, est))

    # Display parameters in columns
    col1, col2 = st.columns(2)

    with col1:
        if static_params:
            subsection("From Mask Analysis (Static)")
            for name, est in static_params:
                _render_parameter_estimate(name, est, voxel_xy_um)

        if dynamic_params:
            subsection("From Motion Analysis (Dynamic)")
            for name, est in dynamic_params:
                _render_parameter_estimate(name, est, voxel_xy_um)

    with col2:
        if profile_params:
            st.markdown(f"**From Profile: {result.detected_profile}**")
            for name, est in profile_params:
                _render_parameter_estimate(name, est, voxel_xy_um)

    # Mask statistics
    if result.mask_stats and result.mask_stats.total_objects > 0:
        with st.expander("Mask Statistics"):
            stats = result.mask_stats
            scol1, scol2, scol3 = st.columns(3)
            with scol1:
                st.metric("Median Diameter", f"{stats.median_diameter:.1f} px")
                st.metric("Effective 3D Diam", f"{stats.effective_3d_diameter:.1f} px")
            with scol2:
                st.metric("Objects/Frame", f"{stats.objects_per_frame:.1f}")
                st.metric("Median Spacing", f"{stats.median_spacing:.1f} px")
            with scol3:
                st.metric("Volume CV", f"{stats.volume_cv:.2f}")
                if stats.estimated_anisotropy_ratio:
                    st.metric("Est. Anisotropy", f"{stats.estimated_anisotropy_ratio:.2f}")

    # Motion statistics
    if result.motion_stats and result.motion_stats.median_displacement > 0:
        with st.expander("Motion Statistics"):
            motion = result.motion_stats
            mcol1, mcol2, mcol3 = st.columns(3)
            with mcol1:
                st.metric("Median Displacement", f"{motion.median_displacement:.2f} px")
                st.metric("Mean Displacement", f"{motion.mean_displacement:.2f} px")
            with mcol2:
                st.metric("Displacement CV", f"{motion.displacement_cv:.2f}")
                st.metric("95th %ile Disp", f"{motion.percentile_95_displacement:.2f} px")
            with mcol3:
                st.metric("Median Z Disp", f"{motion.median_z_displacement:.2f} slices")
                st.metric("Directional Motion", "Yes" if motion.has_directional_motion else "No")

    # Warnings
    if result.warnings:
        for warning in result.warnings:
            st.warning(warning)

    # Apply button
    st.markdown("---")

    # Show unit conversion info
    voxel_xy_um = get_param(params, "voxel_xy_um", None)
    if voxel_xy_um:
        try:
            voxel_xy_um = float(voxel_xy_um)
            st.info(f"Pixel size: {voxel_xy_um:.4f} µm/px - values will be converted to physical units")
        except (ValueError, TypeError):
            st.warning("Pixel size not set - values will be in pixels only")
    else:
        st.warning(
            "Pixel size not set - values will be in pixels only. Load an image with metadata to get µm conversion."
        )

    col_apply1, col_apply2, col_apply3 = st.columns([1, 1, 2])

    with col_apply1:
        if st.button(
            "Apply All Parameters", type="primary", width="stretch", key="autotune_apply_all"
        ) or pressed_by_assistant("autotune_apply_all"):
            count = _apply_autotune_params(result, params, high_confidence_only=False)
            st.success(f"Applied {count} parameters!")
            st.rerun()

    with col_apply2:
        if st.button("Apply High-Confidence Only", width="stretch", key="autotune_apply_high") or pressed_by_assistant(
            "autotune_apply_high"
        ):
            count = _apply_autotune_params(result, params, high_confidence_only=True)
            st.success(f"Applied {count} high-confidence parameters!")
            st.rerun()

    with col_apply3:
        if st.button("Clear Results", width="stretch"):
            if "autotune_result" in st.session_state:
                del st.session_state["autotune_result"]
            st.rerun()


def _render_refine_from_results_section(params: dict, project_root: Path):
    """Render the section to refine parameters from completed tracking results."""
    section("Refine from Tracking Results")
    st.caption("Analyzes completed tracking results to suggest targeted fixes.")
    st.markdown("""
    After tracking completes, analyze the results to find parameter improvements.
    This identifies patterns like:
    - Objects that were close but not matched (suggests size weight is too high)
    - High track fragmentation (suggests distance weight needs adjustment)
    - Large displacement variability (suggests max jump factor adjustment)
    """)

    # Check for tracking output
    track_masks_folder = get_param(params, "track_masks_folder", None)
    track_output_folder = get_param(params, "track_output_folder", None)

    # Find tracking JSON files - search multiple potential locations
    tracking_jsons = []

    # 1. Check explicit track output folder if set
    if track_output_folder:
        output_dir = project_root / track_output_folder
        if output_dir.exists():
            tracking_jsons.extend(output_dir.rglob("tracking_data.json"))

    # 2. Check tracked/{masks_folder}_tracked pattern (tracking output in tracked/ subfolder)
    if track_masks_folder and not tracking_jsons:
        masks_path = project_root / track_masks_folder
        # Tracked folder is in tracked/ subfolder (like preprocessed/ and segmented/)
        tracked_dir = project_root / "tracked" / f"{masks_path.name}_tracked"
        if tracked_dir.exists():
            # Check for old structure with nested tracks/ subdir (backwards compatibility)
            tracks_subdir = tracked_dir / "tracks"
            if tracks_subdir.exists():
                tracking_jsons.extend(tracks_subdir.rglob("tracking_data.json"))
            else:
                tracking_jsons.extend(tracked_dir.rglob("tracking_data.json"))

    # 3. Check sibling "tracks" folder
    if track_masks_folder and not tracking_jsons:
        masks_path = project_root / track_masks_folder
        tracks_dir = masks_path.parent / "tracks"
        if tracks_dir.exists():
            tracking_jsons.extend(tracks_dir.rglob("tracking_data.json"))

    # 4. Broader search in project root for any tracking results
    if not tracking_jsons:
        # Search for any tracking_data.json in subdirectories containing "track"
        for subdir in project_root.iterdir():
            if subdir.is_dir() and "track" in subdir.name.lower():
                tracking_jsons.extend(subdir.rglob("tracking_data.json"))

    # Deduplicate
    tracking_jsons = list(set(tracking_jsons))

    if not tracking_jsons:
        st.info("No tracking results found. Run tracking first, then analyze results here.")
        return

    # Select which tracking result to analyze
    json_options = [str(p.relative_to(project_root)) for p in tracking_jsons]
    selected_json = st.selectbox(
        "Select Tracking Results",
        options=json_options,
        key="refine_tracking_json",
        help="Choose which tracking output to analyze for refinement suggestions",
    )

    if st.button(
        "Analyze and Suggest Refinements", key="track_refine_btn", type="secondary", width="stretch"
    ) or pressed_by_assistant("track_refine_btn"):
        if selected_json:
            json_path = project_root / selected_json
            _run_refinement_analysis(json_path, params)

    # Display refinement results if available
    if "refinement_result" in st.session_state:
        _render_refinement_results(st.session_state["refinement_result"], params)


def _run_refinement_analysis(json_path: Path, params: dict):
    """Run refinement analysis on tracking results."""
    from bfs2.tracking.auto_tuner import refine_from_tracking_results

    with st.spinner("Analyzing tracking results..."):
        try:
            # Build current params dict for comparison
            current_params = {
                "track_search_radius": get_param(params, "track_search_radius", 50.0),
                "track_dist_weight_in_cost": get_param(params, "track_dist_weight_in_cost", 0.10),
                "track_size_weight": get_param(params, "track_size_weight", 0.3),
                "track_max_jump_factor": get_param(params, "track_max_jump_factor", 1.5),
                "track_min_overlap_fraction": get_param(params, "track_min_overlap_fraction", 0.03),
            }

            result = refine_from_tracking_results(json_path, current_params)
            st.session_state["refinement_result"] = result

            if result.suggestions:
                st.success(f"Found {len(result.suggestions)} refinement suggestions!")
            else:
                st.info("No refinements needed - tracking parameters look good!")

        except Exception as e:
            st.error(f"Analysis failed: {e}")
            import traceback

            with st.expander("Error details"):
                st.code(traceback.format_exc())


def _render_refinement_results(result, params: dict):
    """Render refinement analysis results."""
    st.markdown("---")

    # Get pixel size for unit conversion
    voxel_xy_um = get_param(params, "voxel_xy_um", None)
    if voxel_xy_um:
        try:
            voxel_xy_um = float(voxel_xy_um)
        except (ValueError, TypeError):
            voxel_xy_um = None

    # Quality assessment
    assessment_color = (
        "green"
        if "Good" in result.quality_assessment
        else ("orange" if "Moderate" in result.quality_assessment else "red")
    )
    st.markdown(f"**Quality Assessment:** :{assessment_color}[{result.quality_assessment}]")

    # Diagnostics
    if result.diagnostics:
        with st.expander("Tracking Diagnostics", expanded=False):
            cols = st.columns(3)
            diag = result.diagnostics
            with cols[0]:
                st.metric("Total Tracks", diag.get("total_tracks", "N/A"))
                st.metric("Avg Track Length", f"{diag.get('avg_track_length', 0):.1f}")
            with cols[1]:
                st.metric("Track Coverage", f"{diag.get('coverage', 0):.1%}" if "coverage" in diag else "N/A")
                st.metric(
                    "Fragmentation",
                    f"{diag.get('track_fragmentation', 0):.1f}x" if "track_fragmentation" in diag else "N/A",
                )
            with cols[2]:
                # Show displacement in both px and µm
                median_disp_px = diag.get("median_displacement", 0)
                if voxel_xy_um:
                    st.metric("Median Displacement", f"{median_disp_px * voxel_xy_um:.1f} µm ({median_disp_px:.1f} px)")
                else:
                    st.metric("Median Displacement", f"{median_disp_px:.1f} px")
                st.metric("Median Area CV", f"{diag.get('median_area_cv', 0):.2f}")

    # Suggestions
    if result.suggestions:
        subsection("Suggested Parameter Changes")

        for suggestion in result.suggestions:
            priority_icon = (
                "[HIGH]" if suggestion.priority == "high" else ("[MED]" if suggestion.priority == "medium" else "[LOW]")
            )

            # Clean parameter name
            display_name = suggestion.parameter.replace("track_", "").replace("_", " ").title()

            # Format values - convert distance parameters to µm for display
            current_val = suggestion.current_value
            suggested_val = suggestion.suggested_value
            unit = ""

            if suggestion.parameter == "track_search_radius" and voxel_xy_um:
                # Convert px to µm for display
                current_val = current_val * voxel_xy_um if current_val else 0
                suggested_val = suggested_val * voxel_xy_um if suggested_val else 0
                unit = " µm"

            # Format the values
            if isinstance(suggested_val, float):
                current_str = f"{current_val:.1f}{unit}"
                suggested_str = f"{suggested_val:.1f}{unit}"
            else:
                current_str = f"{current_val}{unit}"
                suggested_str = f"{suggested_val}{unit}"

            with st.container():
                st.markdown(f"{priority_icon} **{display_name}**: `{current_str}` → `{suggested_str}`")
                st.caption(f"_{suggestion.reason}_")
                if suggestion.expected_impact:
                    st.caption(f"Expected: _{suggestion.expected_impact}_")
                st.markdown("")

        # Apply refinements button
        col1, col2 = st.columns([1, 1])
        with col1:
            if st.button(
                "Apply All Refinements", type="primary", width="stretch", key="refine_apply_all"
            ) or pressed_by_assistant("refine_apply_all"):
                _apply_refinement_suggestions(result.suggestions, params, voxel_xy_um)
                st.success(f"Applied {len(result.suggestions)} refinements!")
                st.rerun()
        with col2:
            if st.button("Clear Analysis", width="stretch"):
                if "refinement_result" in st.session_state:
                    del st.session_state["refinement_result"]
                st.rerun()
    else:
        st.success("No refinements needed - current parameters appear optimal for this data!")

        if st.button("Clear Analysis", width="stretch"):
            if "refinement_result" in st.session_state:
                del st.session_state["refinement_result"]
            st.rerun()


def _apply_refinement_suggestions(suggestions: list, params: dict, voxel_xy_um: float | None = None):
    """Apply refinement suggestions to tracking parameters.

    Parameters
    ----------
    suggestions : list
        List of RefinementSuggestion objects.
    params : dict
        Current parameters dict.
    voxel_xy_um : float | None
        Pixel size in µm for unit conversion.
    """
    for suggestion in suggestions:
        param_name = suggestion.parameter
        value = suggestion.suggested_value  # This is in pixels from the analyzer

        # Handle special cases for distance parameters
        if param_name == "track_search_radius":
            # The analyzer gives us pixels, but the UI uses µm
            # Set the µm version (primary) and px version
            if voxel_xy_um and voxel_xy_um > 0:
                um_value = float(value) * voxel_xy_um
                set_param("track_search_radius_um", um_value, save=True)
                st.session_state["track_search_radius_um"] = um_value

            # Also set pixel version
            set_param("track_search_radius", float(value), save=True)
            st.session_state["track_search_radius"] = float(value)
            continue

        if param_name == "track_dist_weight_in_cost":
            set_param("track_dist_weight_in_cost", float(value), save=True)
            st.session_state["track_dist_weight_in_cost"] = float(value)
            continue

        if param_name == "track_size_weight":
            set_param("track_size_weight", float(value), save=True)
            st.session_state["track_size_weight"] = float(value)
            continue

        if param_name == "track_max_jump_factor":
            set_param("track_max_jump_factor", float(value), save=True)
            st.session_state["track_max_jump_factor"] = float(value)
            continue

        if param_name == "track_min_overlap_fraction":
            set_param("track_min_overlap_fraction", float(value), save=True)
            st.session_state["track_min_overlap_fraction"] = float(value)
            continue

        # Generic case for other parameters
        set_param(param_name, value, save=True)
        st.session_state[param_name] = value


def _render_parameter_estimate(name: str, est, voxel_xy_um: float | None = None):
    """Render a single parameter estimate with confidence indicator."""
    from bfs2.tracking.auto_tuner import Confidence

    # Confidence indicators
    if est.confidence == Confidence.HIGH:
        conf_icon = "[HIGH]"
    elif est.confidence == Confidence.MEDIUM:
        conf_icon = "[MED]"
    else:
        conf_icon = "[LOW]"

    # Format value - show both px and µm for distance parameters
    if isinstance(est.value, float):
        # Check if this is a distance parameter that should show µm
        is_distance_param = name in (
            "track_search_radius",
            "track_max_gap_dist",
            "track_min_displacement",
            "track_max_displacement",
        )
        if is_distance_param and voxel_xy_um and voxel_xy_um > 0:
            um_value = est.value * voxel_xy_um
            value_str = f"{est.value:.1f} px ({um_value:.1f} µm)"
        else:
            value_str = f"{est.value:.2f}"
    else:
        value_str = str(est.value)

    # Clean parameter name for display
    display_name = name.replace("track_", "").replace("_", " ").title()

    st.markdown(f"{conf_icon} **{display_name}**: `{value_str}`")
    st.caption(f"    _{est.rationale}_")


def _apply_autotune_params(result, params: dict, high_confidence_only: bool = False):
    """Apply auto-tuned parameters to tracking settings."""
    from bfs2.tracking.auto_tuner import Confidence

    # Get pixel size for physical units conversion
    voxel_xy_um = get_param(params, "voxel_xy_um", None)
    if voxel_xy_um:
        try:
            voxel_xy_um = float(voxel_xy_um)
        except (ValueError, TypeError):
            voxel_xy_um = None

    # Check if physical units mode is enabled
    use_physical = get_param(params, "track_physical_units", False)
    if isinstance(use_physical, str):
        use_physical = use_physical.lower() == "true"

    applied_count = 0

    for name, est in result.parameters.items():
        if name.startswith("_"):
            continue  # Skip internal parameters

        if high_confidence_only and est.confidence != Confidence.HIGH:
            continue

        value = est.value

        # Handle special cases for distance parameters that need unit conversion
        if name == "track_search_radius":
            # Always set both pixel and µm versions
            set_param("track_search_radius", float(value), save=True)
            st.session_state["track_search_radius"] = float(value)

            if voxel_xy_um and voxel_xy_um > 0:
                search_radius_um = float(value) * voxel_xy_um
                set_param("track_search_radius_um", search_radius_um, save=True)
                st.session_state["track_search_radius_um"] = search_radius_um
            applied_count += 1
            continue

        if name == "track_max_gap_dist":
            # Always set both pixel and µm versions
            set_param("track_max_gap_dist", float(value), save=True)
            st.session_state["track_max_gap_dist"] = float(value)

            if voxel_xy_um and voxel_xy_um > 0:
                max_gap_um = float(value) * voxel_xy_um
                set_param("track_max_gap_dist_um", max_gap_um, save=True)
                st.session_state["track_max_gap_dist_um"] = max_gap_um
            applied_count += 1
            continue

        # Convert value to appropriate type for storage
        if isinstance(value, bool):
            str_value = str(value)
        elif isinstance(value, float):
            str_value = str(value)
        elif isinstance(value, int):
            str_value = str(value)
        else:
            str_value = str(value)

        # Set the parameter
        set_param(name, str_value, save=True)

        # Update session state for immediate UI update
        # Use the actual value type for session state (widgets expect proper types)
        st.session_state[name] = value
        applied_count += 1

    return applied_count


def render_linking_tab(params: dict):
    """Render linking parameters tab."""
    section("Basic Linking Parameters")

    # Auto-estimate button
    project_root = Path(get_state("project_root", "project"))
    track_masks_folder = get_param(params, "track_masks_folder", None)
    nuclei_ch_idx = _get_tracking_mask_channel_index(params, track_masks_folder)

    # Get anisotropy ratio for 3D-aware estimation
    anisotropy_ratio = get_param(params, "anisotropy_ratio", None)
    if anisotropy_ratio:
        try:
            anisotropy_ratio = float(anisotropy_ratio)
        except (ValueError, TypeError):
            anisotropy_ratio = None

    if st.button(
        "Auto-estimate Search Radius",
        key="track_estimate_radius_btn",
        help="Estimate optimal search radius from nucleus sizes in masks (accounts for 3D anisotropy)",
    ) or pressed_by_assistant("track_estimate_radius_btn"):
        if track_masks_folder:
            masks_dir = project_root / track_masks_folder
            if masks_dir.exists():
                with st.spinner("Analyzing nucleus sizes (3D with anisotropy correction)..."):
                    try:
                        from bfs2.tracking.file_utils import estimate_search_radius, find_mask_files

                        mask_files = find_mask_files(masks_dir, channel_filter=nuclei_ch_idx)
                        if mask_files:
                            # Pass anisotropy_ratio for proper 3D estimation
                            estimated_px = estimate_search_radius(
                                [str(f) for f in mask_files[:3]],  # Use first 3 files
                                anisotropy_ratio=anisotropy_ratio,
                            )
                            if estimated_px:
                                # Estimate avg_diameter from search_radius (search_radius = 2.5 * avg_diameter)
                                avg_diameter_px = estimated_px / 2.5

                                # Get pixel size for physical units conversion
                                voxel_xy_um = get_param(params, "voxel_xy_um", None)
                                if voxel_xy_um:
                                    try:
                                        voxel_xy_um = float(voxel_xy_um)
                                    except (ValueError, TypeError):
                                        voxel_xy_um = None

                                # Calculate physical units values
                                if voxel_xy_um and voxel_xy_um > 0:
                                    avg_diameter_um = avg_diameter_px * voxel_xy_um
                                    estimated_um = estimated_px * voxel_xy_um
                                    max_gap_um = estimated_um * 2

                                    aniso_info = (
                                        f" (anisotropy={anisotropy_ratio:.2f})"
                                        if anisotropy_ratio
                                        else " (no anisotropy)"
                                    )
                                    st.success(
                                        f"Estimated effective 3D diameter: {avg_diameter_px:.1f} px ({avg_diameter_um:.1f} µm){aniso_info}"
                                    )
                                    st.info(
                                        f"Recommended search_radius: {estimated_px:.0f} px / {estimated_um:.1f} µm (2.5× diameter)"
                                    )
                                    st.info(
                                        f"Recommended max_gap_distance: {estimated_px * 2:.0f} px / {max_gap_um:.1f} µm"
                                    )

                                    # Update physical units params
                                    set_param("track_search_radius_um", float(estimated_um), save=True)
                                    set_param("track_max_gap_dist_um", float(max_gap_um), save=True)
                                    # Directly set widget session state for immediate UI refresh
                                    st.session_state["track_search_radius_um"] = float(estimated_um)
                                    st.session_state["track_max_gap_dist_um"] = float(max_gap_um)
                                else:
                                    aniso_info = (
                                        f" (anisotropy={anisotropy_ratio:.2f})"
                                        if anisotropy_ratio
                                        else " (no anisotropy)"
                                    )
                                    st.success(f"Estimated effective 3D diameter: {avg_diameter_px:.1f} px{aniso_info}")
                                    st.info(f"Recommended search_radius: {estimated_px:.0f} px (2.5× diameter)")
                                    st.info(f"Recommended max_gap_distance: {estimated_px * 2:.0f} px")
                                    st.warning(
                                        "Pixel size not set - cannot calculate µm values. Load an image with metadata to auto-populate voxel_xy_um."
                                    )

                                # Update pixel params
                                set_param("track_search_radius", float(estimated_px), save=True)
                                set_param("track_max_gap_dist", float(estimated_px * 2), save=True)
                                # Directly set widget session state for immediate UI refresh
                                st.session_state["track_search_radius"] = float(estimated_px)
                                st.session_state["track_max_gap_dist"] = float(estimated_px * 2)
                                st.rerun()
                            else:
                                st.warning("Could not estimate - check mask files")
                        else:
                            st.warning("No mask files found")
                    except Exception as e:
                        st.error(f"Estimation failed: {e}")
            else:
                st.warning("Masks folder not found")
        else:
            st.warning("Select a mask folder first")

    # Get pixel size for unit conversion
    voxel_xy_um = get_param(params, "voxel_xy_um", None)
    if voxel_xy_um:
        try:
            voxel_xy_um = float(voxel_xy_um)
        except (ValueError, TypeError):
            voxel_xy_um = None

    # Physical units checkbox first
    sm.checkbox(
        "Use Physical Units (µm)",
        "track_physical_units",
        default=False,
        help="Use micrometers instead of pixels - scales with objective magnification",
    )

    sm.checkbox(
        "Fragment correction (second tracking pass)",
        "track_fragment_correction",
        default=False,
        help=(
            "After tracking, merge over-segmented pieces back into their parent and track AGAIN. "
            "Uses the one signal a per-frame merger cannot have: how long the object survived. "
            "Volume alone cannot separate a piece from a real mitotic nucleus (both 150-600 um3), "
            "but duration can. Costs a second tracking pass."
        ),
    )

    if sm.get("track_fragment_correction"):
        frag_cols = st.columns(3)
        with frag_cols[0]:
            sm.number_input(
                "Piece max frames",
                "track_fragment_max_frames",
                default=5,
                min_value=1,
                max_value=30,
                step=1,
                help=(
                    "A sub-interphase track this short is treated as a piece. Keep it well BELOW the "
                    "frames a real mitotic figure spans at your cadence (~9-12 at 5 min/frame), or real "
                    "mitotic nuclei get merged away."
                ),
            )
        with frag_cols[1]:
            sm.number_input(
                "Piece max volume (um^3)",
                "track_fragment_max_um3",
                default=600.0,
                min_value=0.0,
                step=50.0,
                help="Only tracks with median volume below this qualify. Set to the bottom of interphase.",
            )
        with frag_cols[2]:
            sm.number_input(
                "Merged max volume (um^3)",
                "track_fragment_union_max_um3",
                default=1600.0,
                min_value=0.0,
                step=100.0,
                help="Piece + parent must stay below this, so a piece is never glued onto a whole nucleus.",
            )

    sm.checkbox(
        "Prophase fragment rejoin (second tracking pass)",
        "track_fragment_rejoin",
        default=False,
        help=(
            "After tracking, rejoin the pieces a prophase nucleus was segmented into, then track AGAIN. "
            "A nucleus that loses a real share of its volume in one frame gets back the small piece that "
            "sits inside its previous footprint and touches it by a clear margin. Refuses a real division, "
            "whose daughters conserve the parent's volume."
        ),
    )

    sm.checkbox(
        "Merge split (second tracking pass)",
        "track_merge_split",
        default=False,
        help=(
            "After tracking, split objects the tracks reveal as two nuclei fused, then track AGAIN. "
            "A merged object jumps to >=1.6x its own recent volume while covering two nuclei that each "
            "have their own history in the previous frame; those two seed a watershed inside it. Refuses "
            "a mitotic nucleus flickering between whole and pieces, and any seed covering less than 30% "
            "of its own volume."
        ),
    )

    if sm.get("track_merge_split"):
        sm.number_input(
            "Frames a seed's track must live",
            "track_merge_split_min_history",
            default=5,
            min_value=1,
            max_value=50,
            step=1,
            help=(
                "Frames a candidate's track must LIVE in total for it to seed a split -- not frames it "
                "had already run when the merge happened. Those differ: a nucleus entering the field and "
                "merging on its second frame has 1 frame of history and 100 frames of life, and judging "
                "it on the former threw away real splits. A transient over-segmentation still fails, "
                "because a 1-2 frame blip has a short track either way. Lower it and mitotic figures "
                "get cut in half."
            ),
        )
        sm.number_input(
            "Split only above this multiple of the nucleus's own median volume",
            "track_merge_split_min_own_median",
            default=1.4,
            min_value=0.0,
            max_value=5.0,
            step=0.1,
            help=(
                "A merged object is split only when its volume reaches this multiple of the merged track's "
                "OWN median volume over its whole life. A chronically large nucleus that dips for one frame "
                "clears the 1.6x-baseline test the moment it returns to its usual size, because the baseline "
                "measured the dip. On the AICS61 series that shape was every reviewer-confirmed false split "
                "(0.87-1.24x their own median, against 1.57-2.68x for every confirmed split). 0 disables it."
            ),
        )
        sm.checkbox(
            "Fall back to the next frame's nuclei (volume-conserving)",
            "track_merge_split_next_frame",
            default=False,
            help=(
                "When the previous frame cannot divide a merge (its nuclei are already fused there, or an "
                "earlier split cut one short), divide it with the NEXT frame's two nuclei instead -- only if "
                "the merged object holds at least 0.9x their usual volumes together and neither is itself "
                "oversized in that frame."
            ),
        )
        sm.checkbox(
            "Split a neighbour swollen by a newborn daughter, backward",
            "track_merge_split_backward",
            default=False,
            help=(
                "A daughter that fuses into a neighbour right after birth makes it swell for a frame or more, "
                'then "divide" into its own size plus her. Splits those swollen frames (up to 3) backward from '
                "the frame they come apart in, so she keeps a mask of her own -- only when the swelling begins "
                "as a nucleus beside it divides."
            ),
        )
        sm.checkbox(
            "Clean the cut (give back plane pieces left on the wrong side)",
            "track_merge_split_clean_cut",
            default=False,
            help=(
                "After a split, the plane pieces its cut leaves stuck to the other nucleus go back to the "
                "nucleus they touch, by the same rule as the segmentation's flow-bleed fix. Only the new "
                "pieces are touched."
            ),
        )

    sm.checkbox(
        "Write corrected segmentation masks",
        "track_write_corrected_masks",
        default=False,
        help=(
            "Also save the segmentation masks AFTER the tracking corrections (beads removed, mitotic "
            "resplit, fragments merged or rejoined, merges split), in segmentation label ids, to "
            "segmented/<segmentation folder>_corrected/. The original Cellpose masks are never overwritten; "
            "pick the corrected folder as the mask set for features or a later harmonization. Written "
            "only when a corrective pass runs."
        ),
    )

    sm.checkbox(
        "Mitotic resplit (second tracking pass)",
        "track_mitotic_resplit",
        default=False,
        help=(
            "After tracking, give a mitotic nucleus back the chromatin the segmentation handed to a touching "
            "interphase neighbour, then track AGAIN. A bright track loses volume while a neighbour swells by "
            "about as much; their masks are re-divided on the image, seeded by each neighbour's footprint in "
            "the frame before. A second chromatin mass becomes a daughter and dim haze is dropped. Built on "
            "mouse organoid H2B light-sheet data (on in the mouse_organoid profile)."
        ),
    )
    if sm.get("track_mitotic_resplit"):
        sm.text_input(
            "Mitotic resplit intensity folder (blank = found automatically)",
            "track_mitotic_resplit_image_folder",
            default="",
            help=(
                "Folder of the intensity volumes the masks were segmented from. Leave blank: the tracking "
                "intensity folder, else the preprocessed folder these masks were segmented from."
            ),
        )

    sm.text_input(
        "Lineage override (curated object_id_to_track_id.csv; blank = off)",
        "track_lineage_override_csv",
        default="",
        help=(
            "A curated object_id_to_track_id.csv (BFS's own format); the tracker's assignment is replaced "
            "by it and every output is rebuilt from it."
        ),
    )

    if sm.get("track_physical_units") and not voxel_xy_um:
        st.warning("Pixel size not set. Load an image with metadata to auto-populate voxel_xy_um for physical units.")

    col1, col2 = st.columns(2)

    with col1:
        if sm.get("track_physical_units"):
            # Physical units mode - µm inputs are primary
            sm.number_input(
                "Search Radius (µm)",
                "track_search_radius_um",
                default=25.0,
                min_value=0.1,
                max_value=500.0,
                step=1.0,
                help="Maximum distance to search for matching objects. Recommended: 1.5-2.5× nucleus diameter",
            )

            # Show calculated pixel value (read-only)
            if voxel_xy_um and voxel_xy_um > 0:
                search_radius_px = sm.get("track_search_radius_um") / voxel_xy_um
                st.caption(f"= {search_radius_px:.1f} pixels (at {voxel_xy_um} µm/px)")
        else:
            # Pixel mode
            sm.number_input(
                "Search Radius (pixels)",
                "track_search_radius",
                default=50.0,
                min_value=1.0,
                max_value=2000.0,
                step=5.0,
                help="Maximum distance to search for matching objects. Recommended: 1.5-2.5× nucleus diameter",
            )

        # Gap frames (always in frames, not distance)
        sm.number_input(
            "Gap Frames",
            "track_gap_frames",
            default=2,
            min_value=0,
            max_value=20,
            help="Maximum frames to skip when linking",
        )

    with col2:
        if sm.get("track_physical_units"):
            # Physical units mode - µm inputs are primary
            sm.number_input(
                "Max Gap Distance (µm)",
                "track_max_gap_dist_um",
                default=50.0,
                min_value=0.1,
                max_value=1000.0,
                step=5.0,
                help="Maximum distance for gap closing. Recommended: 2-4× search radius",
            )

            # Show calculated pixel value (read-only)
            if voxel_xy_um and voxel_xy_um > 0:
                max_gap_dist_px = sm.get("track_max_gap_dist_um") / voxel_xy_um
                st.caption(f"= {max_gap_dist_px:.1f} pixels (at {voxel_xy_um} µm/px)")
        else:
            # Pixel mode
            sm.number_input(
                "Max Gap Distance (pixels)",
                "track_max_gap_dist",
                default=100.0,
                min_value=1.0,
                max_value=5000.0,
                step=10.0,
                help="Maximum distance for gap closing. Recommended: 2-4× search radius",
            )

    st.divider()
    section("Anisotropy Correction")

    sm.checkbox(
        "Enable Anisotropy Correction",
        "track_anisotropy",
        default=True,
        help="Account for different XY vs Z resolution",
    )

    if sm.get("track_anisotropy"):
        # Use anisotropy from load data metadata
        aniso_val = get_param(params, "anisotropy_ratio", None)
        if aniso_val is not None:
            aniso_ratio = float(aniso_val)
            st.number_input(
                "Anisotropy Ratio (Z/XY)",
                value=aniso_ratio,
                format="%.3f",
                key="track_aniso_display",
                disabled=True,
                help="From Load Data metadata",
            )
            st.caption(f"Auto-populated from metadata: {aniso_ratio:.3f}")
        else:
            st.warning("Anisotropy ratio not set — load an image to populate from metadata.")


def render_cost_weights_tab(params: dict):
    """Render cost weight configuration tab."""
    section("Cost Function")
    st.code(
        "cost = d/R + dist_weight × (1 - IoU) + size_weight × |a1-a2|/max(a1,a2)"
        " + motion_weight × ||candidate - predicted|| / R",
        language=None,
    )
    st.caption(
        "d/R = centroid distance (primary signal). "
        "IoU = mask overlap bonus, scaled by dist_weight. "
        "Motion prediction uses velocity from last 2 frames."
    )

    st.divider()
    section("Plausibility Gates")
    st.caption("Weights and constraints for the cost function")

    col1, col2 = st.columns(2)

    with col1:
        sm.slider(
            "Distance Weight in Cost",
            "track_dist_weight_in_cost",
            default=0.10,
            min_value=0.0,
            max_value=1.0,
            step=0.01,
            help="Weight for distance term: cost = (1-IoU) + w*(d/R). Lower values favor IoU matching.",
        )

        sm.slider(
            "Size Weight",
            "track_size_weight",
            default=0.3,
            min_value=0.0,
            max_value=1.0,
            step=0.01,
            help="Penalizes linking nuclei of different sizes. 0 = ignore size.",
        )

        sm.slider(
            "Motion Prediction Weight",
            "track_motion_weight",
            default=0.0,
            min_value=0.0,
            max_value=1.0,
            step=0.01,
            help="Weight for motion prediction term. Predicts next position from velocity of last 2 frames.",
        )
        if sm.get("track_motion_weight") and sm.get("track_motion_weight") > 0:
            st.caption("Useful for fast-moving cells with consistent direction.")

    with col2:
        sm.slider(
            "Min Overlap Fraction",
            "track_min_overlap_fraction",
            default=0.03,
            min_value=0.01,
            max_value=0.5,
            step=0.01,
            help="Minimum overlap (fraction of either mask) to consider a link. Lower catches small shifts.",
        )

        sm.slider(
            "Max Jump Factor",
            "track_max_jump_factor",
            default=1.5,
            min_value=1.0,
            max_value=5.0,
            step=0.1,
            help="Maximum displacement as multiple of avg diameter. Rejects implausible jumps.",
        )

        sm.number_input(
            "Max Z Step (µm)",
            "track_max_z_step",
            default=5.0,
            min_value=0.1,
            max_value=500.0,
            help="Maximum Z movement per frame in micrometers. Converted to voxels using voxel_z_um.",
        )
        voxel_z_val = get_param(params, "voxel_z_um", None)
        try:
            voxel_z_um = float(voxel_z_val) if voxel_z_val not in (None, "") else None
        except (TypeError, ValueError):
            voxel_z_um = None
        if voxel_z_um is not None and voxel_z_um > 0:
            z_step_um = float(sm.get("track_max_z_step"))
            z_step_voxels = z_step_um / voxel_z_um
            st.caption(f"= {z_step_voxels:.1f} Z-slices (at {voxel_z_um} µm/slice)")
        else:
            st.caption("Set voxel_z_um for µm→voxel conversion (falls back to voxels).")

        # Z-Scale is derived from anisotropy ratio (metadata), not user-configurable
        aniso_val = get_param(params, "anisotropy_ratio", None)
        if aniso_val is not None:
            st.caption(f"Z-Scale (from metadata): **{float(aniso_val):.3f}** (= Z-spacing / XY pixel size)")
        else:
            st.warning("Z-Scale not set — load an image to populate from metadata.")

    st.divider()
    section("Matcher Strategy")

    sm.number_input(
        "Global Window Size",
        "track_global_window",
        default=6,
        min_value=0,
        max_value=20,
        step=1,
        help=(
            "Sliding-window optimizer length (frames). 0 = local greedy matching "
            "only. Larger values let the matcher revise recent assignments using "
            "future evidence, which helps when nuclei briefly disappear or jump."
        ),
    )


def render_division_merge_tab(params: dict):
    """Render division (mitosis) handling tab."""
    section("Cell Division (Mitosis)")

    sm.checkbox(
        "Allow Cell Division",
        "track_allow_division",
        default=True,
        help="Enable detection of mother-daughter cell divisions",
    )

    if sm.get("track_allow_division"):
        st.caption(
            "Mitosis is detected automatically during tracking: when an unmatched "
            "current nucleus overlaps a previously-matched parent with both link costs "
            "below the mitosis cost threshold, both are assigned as daughter tracks with "
            "lineage linkage to the parent."
        )
        subsection("Mitosis-precision gates")
        st.caption(
            "Tighten these to reduce falsely-called divisions (volume-conservation "
            "violations); loosen to catch more true divisions."
        )
        mcol1, mcol2 = st.columns(2)
        with mcol1:
            sm.number_input(
                "Mitosis cost threshold",
                "track_mitosis_cost_threshold",
                default=0.7,
                min_value=0.1,
                max_value=1.0,
                step=0.05,
                help="Both parent→daughter link costs must be below this to call a division (lower = stricter).",
            )
            sm.number_input(
                "Daughter max distance factor",
                "track_daughter_max_distance_factor",
                default=2.0,
                min_value=0.5,
                max_value=5.0,
                step=0.25,
                help="Max daughter-from-parent distance as a factor of the base link distance.",
            )
            sm.number_input(
                "Min track length before division (frames)",
                "track_min_track_length_for_mitosis",
                default=3,
                min_value=1,
                max_value=50,
                help="A parent must persist at least this many frames before it may divide.",
            )
        with mcol2:
            sm.number_input(
                "Daughter volume ratio max",
                "track_daughter_volume_ratio_max",
                default=3.0,
                min_value=1.0,
                max_value=10.0,
                step=0.25,
                help="Max allowed volume ratio between the two daughters (lower = more symmetric divisions only).",
            )
            sm.number_input(
                "Mitosis volume percentile",
                "track_mitosis_volume_percentile",
                default=25.0,
                min_value=1.0,
                max_value=99.0,
                step=5.0,
                help="Percentile of a track's volumes defining its normal pre-division volume.",
            )
        subsection("Phenotype validation (orthogonal to volume)")
        sm.checkbox(
            "Validate divisions with the mitotic classifier",
            "track_mitosis_phenotype_validation",
            default=False,
            help=(
                "Use the classifier phenotype (metaphase/anaphase) as a volume-independent "
                "check: recover under-segmented daughters when the parent looks mitotic, and "
                "reject volume-only 'divisions' when the parent is confidently interphase. "
                "Requires classifier predictions (reuses the phenotype-split predictions path)."
            ),
        )
    else:
        st.caption("Division detection disabled. All new nuclei start independent tracks.")

    subsection("Fragmentation cleanup (continuation merge)")
    st.caption(
        "Fold single-child, volume-conserving relabels (track fragmentation) back "
        "into one track. Real ~0.5 half-divisions are left alone."
    )
    sm.checkbox(
        "Merge continuation relabels",
        "track_merge_continuations",
        default=False,
        help="Post-tracking pass that stitches single-child relabels caused by momentary IoU dropout.",
    )
    if sm.get("track_merge_continuations"):
        ccol1, ccol2 = st.columns(2)
        with ccol1:
            sm.number_input(
                "Continuation max gap (frames)",
                "track_continuation_max_gap",
                default=2,
                min_value=1,
                max_value=20,
                help="Max frame gap between a parent's end and the child's start to treat it as a relabel.",
            )
            sm.number_input(
                "Continuation max distance (µm)",
                "track_continuation_max_dist_um",
                default=15.0,
                min_value=1.0,
                max_value=100.0,
                step=1.0,
                help="Max parent→child centroid distance to merge.",
            )
        with ccol2:
            sm.number_input(
                "Volume ratio low",
                "track_continuation_ratio_lo",
                default=0.7,
                min_value=0.1,
                max_value=1.0,
                step=0.05,
                help="Min child/parent volume ratio to treat a single-child link as a relabel.",
            )
            sm.number_input(
                "Volume ratio high",
                "track_continuation_ratio_hi",
                default=1.4,
                min_value=1.0,
                max_value=3.0,
                step=0.05,
                help="Max child/parent volume ratio to treat a single-child link as a relabel.",
            )


def render_postfilter_tab(params: dict):
    """Render post-filtering options tab."""
    section("Track Length Filtering")

    col1, col2 = st.columns(2)

    with col1:
        sm.number_input(
            "Minimum Track Length (frames)",
            "track_min_length",
            default=1,
            min_value=1,
            max_value=100,
            help="Remove tracks shorter than this (1=disabled)",
        )

        sm.number_input(
            "Maximum Track Length (0=unlimited)",
            "track_max_length",
            default=0,
            min_value=0,
            max_value=10000,
            help="Remove tracks longer than this (0 = no limit)",
        )

        sm.number_input(
            "Min Nucleus Volume (µm³, 0=off)",
            "track_min_volume_um3",
            default=0.0,
            min_value=0.0,
            max_value=5000.0,
            step=10.0,
            help=(
                "Drop nuclei below this volume at extraction. Lineage-safe noise filter: "
                "removes small spurious masks (segmentation specks) without deleting full-size "
                "short tracks the way a min-track-length filter does."
            ),
        )

    with col2:
        sm.number_input(
            "Min Total Displacement (pixels)",
            "track_min_displacement",
            default=0.0,
            min_value=0.0,
            max_value=1000.0,
            step=5.0,
            help="Remove stationary tracks",
        )

        sm.number_input(
            "Max Total Displacement (0=unlimited)",
            "track_max_displacement",
            default=0.0,
            min_value=0.0,
            max_value=10000.0,
            step=50.0,
            help="Remove fast-moving tracks (0 = no limit)",
        )

    st.divider()
    section("Temporal Filtering")

    col3, col4 = st.columns(2)

    with col3:
        sm.number_input(
            "Must Start Before Frame",
            "track_start_before",
            default=0,
            min_value=0,
            max_value=1000,
            help="Only keep tracks starting before this frame (0 = disabled)",
        )

        sm.number_input(
            "Must End After Frame",
            "track_end_after",
            default=0,
            min_value=0,
            max_value=1000,
            help="Only keep tracks ending after this frame (0 = disabled)",
        )

    with col4:
        sm.slider(
            "Max Gap Fraction",
            "track_max_gap_frac",
            default=1.0,
            min_value=0.0,
            max_value=1.0,
            step=0.05,
            help="Max fraction of track that can be gaps (1.0 = disabled)",
        )

    st.divider()
    section("Quality Filtering")

    col5, col6 = st.columns(2)

    with col5:
        sm.checkbox(
            "Remove Edge Tracks",
            "track_remove_edge",
            default=False,
            help="Remove tracks touching image edges",
        )

        sm.checkbox(
            "Remove Incomplete Tracks",
            "track_remove_incomplete",
            default=False,
            help="Remove tracks not spanning full time series",
        )

    with col6:
        sm.checkbox(
            "Remove Division Artifacts",
            "track_remove_div_artifacts",
            default=False,
            help="Remove very short daughter tracks",
        )

    st.divider()
    section("Outlier Step Splitting")
    st.caption(
        "Splits a track at any frame where the inter-frame step exceeds "
        "k_sigma × the track's own median step. Useful for catching ID swaps "
        "that survived the cost-function gates."
    )

    col7, col8 = st.columns(2)

    with col7:
        sm.checkbox(
            "Split Tracks on Outlier Step",
            "track_split_on_outlier_step",
            default=True,
            help="Run a post-tracking pass that splits tracks at anomalous jumps.",
        )

    with col8:
        sm.number_input(
            "Outlier k-Sigma Threshold",
            "track_outlier_k_sigma",
            default=3.0,
            min_value=1.0,
            max_value=10.0,
            step=0.5,
            help=(
                "Step is flagged as an outlier when it exceeds k_sigma × "
                "median-absolute-deviation of the track's own steps. Lower = "
                "more aggressive splitting."
            ),
            disabled=not sm.get("track_split_on_outlier_step"),
        )


def render_performance_tab(params: dict):
    """Render performance settings tab."""
    section("GPU Settings")

    col1, col2 = st.columns(2)

    with col1:
        sm.checkbox(
            "Use GPU",
            "track_use_gpu",
            default=True,
            help="GPU acceleration for tracking",
        )

        if sm.get("track_use_gpu"):
            gpus = _cached_detect_gpus()
            if gpus:
                all_gpu_ids_str = ",".join(str(gid) for gid, _, _ in gpus)
                saved_ids_value = get_param(
                    params, "track_gpu_devices", get_param(params, "track_gpu_device", all_gpu_ids_str)
                )
                default_labels, gpu_id_by_label = _gpu_multiselect_defaults(gpus, saved_ids_value)
                # Initialize multiselect state from CSV if not already set
                if "track_gpu_devices_select" not in st.session_state:
                    st.session_state["track_gpu_devices_select"] = default_labels

                def _on_track_gpu_change():
                    sel = st.session_state["track_gpu_devices_select"]
                    sel_ids = sorted(gpu_id_by_label[lbl] for lbl in sel) if sel else [gpus[0][0]]
                    devices_str = ",".join(str(i) for i in sel_ids)
                    set_param("track_gpu_devices", devices_str, save=True)
                    set_param("track_gpu_device", sel_ids[0], save=True)

                st.multiselect(
                    "GPU Devices",
                    options=list(gpu_id_by_label.keys()),
                    key="track_gpu_devices_select",
                    on_change=_on_track_gpu_change,
                    help="Select one or more GPUs for tracking. The first selected GPU is stored as the primary device for compatibility.",
                )
            else:
                st.info("No GPU detected. Tracking will use CPU.")

            sm.number_input(
                "GPU Slots Per Device",
                "track_gpu_slots_per_device",
                default=1,
                min_value=1,
                max_value=16,
                help="Maximum tracking groups in-flight per GPU.",
            )

            sm.checkbox(
                "Auto-Tune GPU Slots",
                "track_gpu_auto_tune",
                default=True,
                help="Automatically cap slots per GPU using available VRAM.",
            )

    st.divider()
    section("CPU Parallelism")

    sm.number_input(
        "Worker Threads",
        "track_workers",
        default=8,
        min_value=1,
        max_value=32,
    )

    st.divider()
    section("Output Options")

    _fmt_options = ["parquet", "csv", "hdf5"]
    sm.selectbox(
        "Output Format",
        "track_output_format",
        options=_fmt_options,
        default="csv",
    )

    sm.checkbox(
        "Save tracked mask TIFFs",
        "track_save_tracked_masks",
        default=True,
        help="Write the per-timepoint *_tracked.tif label masks (track-ID coloured). On by "
        "default. Turn OFF for fast parameter-tuning iterations where you only need the "
        "lineage tree / geff — this skips the largest, slowest output writes.",
    )

    sm.checkbox(
        "Export geff tracking graph",
        "track_export_geff",
        default=True,
        help="Write the tracking lineage graph as a geff (Graph Exchange File Format) "
        "Zarr store (tracking_graph.geff) next to tracking_data.json. Interoperable with "
        "napari tracking, motile, and Trackmate. On by default (skipped if geff isn't installed).",
    )

    st.divider()
    section("Debug Mask Export")
    st.caption("Save isolated masks for napari inspection of detection events.")

    sm.checkbox(
        "Save Merged Object Masks",
        "track_save_merged_masks",
        default=False,
        help="Write a subfolder of TIFF masks containing only nuclei flagged as merged "
        "(volume >= 2x population median). Load in napari to inspect merge detections.",
    )

    sm.checkbox(
        "Save Mitosis Detection Masks",
        "track_save_mitosis_masks",
        default=False,
        help="Write a subfolder of TIFF masks containing mitotic parent and daughter nuclei. "
        "Load in napari to inspect mitosis detections.",
    )


def render_phenotype_splitting_tab(params: dict):
    """Render the Phenotype Splitting tab for post-processing existing tracking output."""
    project_root = Path(get_state("project_root", "project"))

    st.markdown(
        "**Post-processing**: Split existing tracks at phenotype transition points "
        "using classifier predictions. This operates on saved tracking output without "
        "re-running the tracker."
    )

    # --- Tracking output selector ---
    tracked_dir = project_root / "tracked"
    tracking_folders = []
    if tracked_dir.exists():
        for subdir in sorted(tracked_dir.iterdir()):
            if subdir.is_dir():
                # Look for tracking_data.json in subdir or nested position dirs
                if (subdir / "tracking_data.json").exists():
                    tracking_folders.append(subdir)
                else:
                    for nested in subdir.iterdir():
                        if nested.is_dir() and (nested / "tracking_data.json").exists():
                            tracking_folders.append(nested)

    if not tracking_folders:
        st.info("No tracking output found. Run tracking first, then use this tab to post-process.")
        return

    tracking_options = [str(f.relative_to(project_root)) for f in tracking_folders]
    selected_tracking = st.selectbox(
        "Tracking Output",
        options=tracking_options,
        key="pheno_split_tracking_folder",
        help="Select a tracking output directory containing tracking_data.json",
    )

    # --- Predictions file selector ---
    from .classification import scan_prediction_files

    prediction_files = scan_prediction_files(project_root)

    if not prediction_files:
        st.info("No classifier predictions found. Run classification first.")
        return

    prediction_labels = [str(f.relative_to(project_root)) for f in prediction_files]
    selected_pred_idx = st.selectbox(
        "Predictions File",
        options=range(len(prediction_labels)),
        format_func=lambda i: prediction_labels[i],
        key="pheno_split_predictions_model",
        help="Select classifier predictions to use for phenotype splitting",
    )
    predictions_path = prediction_files[selected_pred_idx]
    st.caption(f"Selected: {predictions_path}")

    # --- Transition config ---
    from bfs2.tracking.phenotype_splitter import (
        ERROR_DETECTION_TRANSITIONS,
        MITOTIC_SPLIT_TRANSITIONS,
    )

    preset = st.selectbox(
        "Transition Preset",
        options=["Mitotic -> Interphase", "Error Detection", "Custom"],
        key="pheno_split_preset",
        help="Which phenotype transitions should trigger track splits",
    )

    split_transitions: list[tuple[str, str]] | None = None
    if preset == "Mitotic -> Interphase":
        split_transitions = MITOTIC_SPLIT_TRANSITIONS
        st.caption(f"Transitions: {', '.join(f'{a}->{b}' for a, b in split_transitions)}")
    elif preset == "Error Detection":
        split_transitions = ERROR_DETECTION_TRANSITIONS
        st.caption(f"Transitions: {', '.join(f'{a}->{b}' for a, b in split_transitions)}")
    else:
        # Custom: let user pick from/to labels from predictions
        try:
            import pandas as pd

            pred_df = pd.read_csv(predictions_path)
            unique_classes = sorted(pred_df["predicted_class"].dropna().unique().tolist())
        except Exception:
            unique_classes = []

        if unique_classes:
            col1, col2 = st.columns(2)
            with col1:
                from_labels = st.multiselect(
                    "From Labels",
                    options=unique_classes,
                    key="pheno_split_from_labels",
                    help="Source phenotype(s) before the transition",
                )
            with col2:
                to_labels = st.multiselect(
                    "To Labels",
                    options=unique_classes,
                    key="pheno_split_to_labels",
                    help="Target phenotype(s) after the transition",
                )
            if from_labels and to_labels:
                split_transitions = [(f, t) for f in from_labels for t in to_labels if f != t]
                st.caption(f"Custom transitions: {', '.join(f'{a}->{b}' for a, b in split_transitions)}")
            else:
                st.warning("Select at least one 'From' and one 'To' label")
        else:
            st.warning("Could not read class labels from predictions file")

    # --- Confidence threshold ---
    min_confidence = st.slider(
        "Confidence Threshold",
        min_value=0.0,
        max_value=1.0,
        value=0.5,
        step=0.05,
        key="pheno_split_confidence",
        help="Minimum prediction confidence to consider",
    )

    # --- Run button ---
    if run_bar(
        "run_pheno_split",
        run_label="Run Phenotype Splitting",
        run_disabled=split_transitions is None,
    ).run:
        if selected_tracking is None:
            st.error("No tracking output selected")
            return
        tracking_dir = project_root / selected_tracking
        run_phenotype_split_action(tracking_dir, predictions_path, split_transitions, min_confidence)


def run_phenotype_split_action(
    tracking_dir: Path,
    predictions_path: Path,
    split_transitions: list[tuple[str, str]] | None,
    min_confidence: float,
):
    """Execute phenotype splitting on saved tracking data."""
    import json

    import pandas as pd

    from bfs2.tracking.phenotype_splitter import (
        _regenerate_lut_from_json,
        save_tracking_data_json,
        split_tracks_on_phenotype_transition_json,
    )

    with st.spinner("Running phenotype splitting..."):
        try:
            # Load tracking data
            json_path = tracking_dir / "tracking_data.json"
            with open(json_path) as f:
                tracking_data = json.load(f)

            tracks_before = len(tracking_data.get("tracks", {}))

            # Load LUT if available
            lut_path = tracking_dir / "object_id_to_track_id.csv"
            lut_df = None
            if lut_path.exists():
                lut_df = pd.read_csv(lut_path)

            # Load predictions
            predictions_df = pd.read_csv(predictions_path)

            # Run splitting
            tracking_data, split_count = split_tracks_on_phenotype_transition_json(
                tracking_data=tracking_data,
                predictions_df=predictions_df,
                split_transitions=split_transitions,
                min_confidence=min_confidence,
                lut_df=lut_df,
            )

            if split_count > 0:
                tracks_after = len(tracking_data.get("tracks", {}))

                # Save updated files
                save_tracking_data_json(tracking_data, tracking_dir)

                # Regenerate LUT
                lut_output = tracking_dir / "object_id_to_track_id.csv"
                _regenerate_lut_from_json(tracking_data, lut_output)

                st.success(
                    f"Phenotype splitting complete: {split_count} splits created. "
                    f"Tracks: {tracks_before} -> {tracks_after}"
                )
            else:
                st.info("No phenotype transitions found matching the configured criteria.")

        except Exception as e:
            st.error(f"Phenotype splitting failed: {e}")
            import traceback

            st.code(traceback.format_exc())


def run_tracking_action(params: dict):
    """Run tracking with current parameters."""
    import dataclasses
    import traceback

    from bfs2.adapters import params_to_tracking_request
    from bfs2.api import run_tracking
    from bfs2.config.voxel_sampling import resolve_track_z_scale
    from bfs2.utils.tiff_writer import mask_plane_count

    from ..params import batch_update_params, reload_params_from_csv
    from ..stage_context import apply_force_rerun
    from ..widget_collectors import collect_track_widgets

    # A job started by an earlier script run (one that a reload or a second
    # click tore down) is still the run in progress: attach to it rather than
    # start a second one over the same inputs.
    active = active_job("tracking", Path(get_state("project_root", "project")))
    if active is not None:
        st.warning("Tracking is already running for this project; attaching to it.")
        attach_to_job(active, st.progress(active.progress(), text=active.current or "Running..."), label="tracking")
        return

    # Step 1: Collect all widget values from session_state and save to CSV atomically
    widget_values = collect_track_widgets()
    batch_update_params(widget_values, save=True, backup=True)

    # Step 2: Reload params from CSV to get the freshly saved values
    params = reload_params_from_csv()
    # A run started from the Pipeline page never renders the Dataset section, so the
    # profile set-up runs here too: same rule, same rows, only while track_profile=auto.
    from bfs2.tracking.profiles import raw_input_for_profile, tracking_profile_setup

    raw_input = raw_input_for_profile(params)
    profile_setup = tracking_profile_setup(_cached_profile_metadata(raw_input) if raw_input else {}, params)
    if profile_setup.profile and profile_setup.updates:
        batch_update_params(profile_setup.updates, save=True, backup=True)
        params = reload_params_from_csv()
        st.info(f"Applied the '{profile_setup.profile}' tracking profile ({profile_setup.reason}).")
    # Force Rerun All (Pipeline page) overrides track_skip_existing for this run
    # only — the saved checkbox keeps whatever the user set it to.
    params = apply_force_rerun(params)

    project_root = Path(get_state("project_root", "project"))

    # Get the mask folder from user selection (new parameter)
    # Falls back to seg_output_folder for backwards compatibility
    track_masks_folder, _resolved_channel_index = _resolve_tracking_mask_selection(
        params,
        session_seg_output_folder=get_state("seg_output_folder", "masks"),
    )
    if track_masks_folder:
        # Use the selected masks folder
        masks_folder = track_masks_folder
    else:
        # Backwards compatibility: use seg_output_folder
        seg_output_folder = get_param(params, "seg_output_folder", None) or get_state("seg_output_folder", "masks")
        masks_folder = (
            f"segmented/{seg_output_folder}" if not seg_output_folder.startswith("segmented/") else seg_output_folder
        )

    # Build tracking output folder name from masks folder (needed for skip-existing check)
    from bfs2.utils.folder_naming import get_track_folder_name

    # Extract the folder name (without segmented/ prefix) for output folder naming
    masks_folder_name = (
        masks_folder.replace("segmented/", "") if masks_folder.startswith("segmented/") else masks_folder
    )
    track_output_folder = get_track_folder_name(masks_folder_name)
    # Tracking output goes to tracked/ subfolder (like preprocessed/ and segmented/)
    track_output_dir = project_root / "tracked" / track_output_folder

    # Check skip existing (using proper track folder name)
    if get_param(params, "track_skip_existing", False):
        # Check if any tracking_data.json exists in the track output folder
        if track_output_dir.exists():
            tracking_files = list(track_output_dir.rglob("tracking_data.json"))
            if tracking_files:
                st.warning("Tracking output exists. Skipping (disable 'Skip if exists' to override)")
                return

    # Filelist scene selection: pass selected scene-folder keys to the
    # orchestrator so only selected positions are tracked.
    from bfs2.utils.scene_selection import get_selected_scene_keys

    selected_scene_keys = get_selected_scene_keys(get_state("dataset_paths"))
    if selected_scene_keys is not None:
        if not selected_scene_keys:
            st.error("No rows are marked selected in the file list. Mark at least one row to run tracking.")
            return
        st.info(f"Filtering tracking to {len(selected_scene_keys)} selected scene(s)")

    try:
        # Get nuclei channel index for filtering (only use nuclei masks, not cyto)
        nuclei_ch_idx = _get_tracking_mask_channel_index(params, masks_folder)

        # Build through the SAME adapter `bfs batch` uses, then apply only what the page
        # resolves itself (the mask source's channel, the file-list scene filter). An
        # inline request here dropped track_max_gap / track_gap_closing and a dozen
        # other keys, so a GUI run silently tracked with different settings than the
        # identical CSV run headless.
        # The adapter falls back to an isotropic z_scale of 1.0 in pixel mode when no
        # voxel sampling is set; the page refuses instead (raises into the st.error below).
        resolve_track_z_scale(params, n_planes=mask_plane_count(project_root / masks_folder))
        request = dataclasses.replace(
            params_to_tracking_request(params, masks_dir=project_root / masks_folder, output_dir=track_output_dir),
            nuclei_channel_index=nuclei_ch_idx if nuclei_ch_idx is not None else _resolved_channel_index,
            selected_scene_keys=sorted(selected_scene_keys) if selected_scene_keys else None,
        )
        if request.physical_units:
            st.info(
                f"Using physical units: search_radius={request.search_radius_um}µm "
                f"({float(request.search_radius):.1f}px), max_gap_dist={request.max_gap_distance:.1f}px"
            )

    except Exception as e:  # noqa: BLE001 - a bad request is reported, not raised into Streamlit
        st.error(f"Tracking error: {e}")
        with st.expander("Error details"):
            st.code(traceback.format_exc())
        return

    def _tracking_worker(job: JobState) -> dict:
        """On the background thread: no Streamlit calls in here."""

        def _progress(stage: str, current: int, total: int, message: str = "") -> None:
            job.update(completed=current, total=total, current=f"{stage}: {message}" if message else stage)

        job.update(current="Running tracking...")
        result = run_tracking(request, progress_callback=_progress, output_callback=lambda m: job.log("info", m))
        return {
            "success": bool(result.success),
            "error": result.error_message,
            "result": result.to_dict(),
            "num_tracks": getattr(result, "num_tracks", 0),
        }

    start_or_attach(
        "tracking",
        project_root,
        _tracking_worker,
        on_complete=_tracking_on_complete,
        render_summary=_render_tracking_summary,
        label="tracking",
    )


def _tracking_on_complete(job: JobState) -> None:
    """Session-state side effects of a finished run (page thread only)."""
    r = job.result
    if job.status == "completed" and r.get("success"):
        set_state("tracking_result", r["result"])
        add_completed_stage("tracking")


def _render_tracking_summary(job: JobState) -> None:
    r = job.result
    if job.status == "completed" and r.get("success"):
        st.success(f"Tracking complete! {r.get('num_tracks', 0)} tracks found")
    elif job.status == "stopped":
        st.warning("Tracking stopped by request")
    else:
        st.error(f"Tracking failed: {r.get('error')}")
