# BFS2 Plugin System

The BFS2 plugin system allows you to add custom postprocessing analysis scripts
that integrate seamlessly into the Streamlit GUI and CLI pipeline. Plugins are
auto-discovered, validated at load time, and their parameters are persisted to
the processing_parameters.csv for reproducibility.

## Quick Start

1. **Create** a `plugins/` folder inside your project directory
2. **Copy** an example plugin from `bfs2/plugins/` (any file starting with `plugin_`)
3. **Open** the Streamlit app → Postprocessing → Plugins tab
4. **Select** your plugin, configure parameters, and click Run

```
my_project/
├── configs/
│   └── processing_parameters.csv   ← plugin params saved here
├── plugins/
│   └── plugin_my_analysis.py       ← your plugin goes here
├── preprocessed/
├── segmented/
└── tracked/
```

## Writing a Plugin

### Minimal Example

```python
"""plugin_my_analysis.py - Minimal BFS2 plugin."""

from pathlib import Path
from typing import Any

from bfs2.plugins import BFS2Plugin, PluginWidget, PluginResult


class MyAnalysisPlugin(BFS2Plugin):
    name = "My Analysis"
    description = "A short description of what this does"
    version = "1.0.0"
    author = "Your Name"

    def get_widgets(self) -> list[PluginWidget]:
        return [
            PluginWidget(
                key="threshold",
                label="Threshold",
                widget_type="slider",
                default=0.5,
                min_value=0.0,
                max_value=1.0,
                step=0.01,
                help="Intensity threshold for detection",
            ),
        ]

    def run(self, params, project_root, input_images):
        threshold = params["threshold"]
        masks_dir = input_images.get("segmented")

        # Your analysis logic here...
        output_dir = project_root / "plugin_output" / "my_analysis"
        output_dir.mkdir(parents=True, exist_ok=True)

        return PluginResult(
            success=True,
            output_paths={"results": output_dir / "results.csv"},
            summary={"objects_found": 42},
        )
```

### Naming Convention

| Component | Convention | Example |
|-----------|-----------|---------|
| **File name** | `plugin_<snake_case>.py` | `plugin_threshold_filter.py` |
| **Class name** | `<PascalCase>Plugin` | `ThresholdFilterPlugin` |
| **Plugin name** | Human-readable string | `"Threshold Filter"` |
| **Widget keys** | `snake_case` | `"threshold_value"` |
| **CSV param keys** | Auto-generated | `plugin_threshold_filter_threshold_value` |

Files that don't start with `plugin_` or start with `_` are ignored during
auto-discovery, so you can have helper modules like `_utils.py` alongside
your plugins.

## Plugin Template API

### BFS2Plugin (Base Class)

Every plugin must subclass `BFS2Plugin` and implement two methods:

```python
class BFS2Plugin(ABC):
    # Required class attributes
    name: str          # Human-readable name (MUST override)
    description: str   # Short description
    version: str       # Version string (default: "0.1.0")
    author: str        # Author name

    # Auto-generated properties
    plugin_id: str     # snake_case slug from name (e.g. "intensity_statistics")

    # Required methods
    def get_widgets(self) -> list[PluginWidget]: ...
    def run(self, params, project_root, input_images) -> PluginResult: ...

    # Optional methods
    def validate_inputs(self, params, input_images) -> str | None: ...
    def get_default_params(self) -> dict[str, Any]: ...  # Returns widget defaults
    def csv_key(self, widget_key) -> str: ...  # Returns full CSV parameter key
```

### PluginWidget (Parameter Definition)

Each widget maps to one Streamlit UI control and one row in the CSV:

```python
@dataclass
class PluginWidget:
    key: str           # Unique parameter name
    label: str         # Display label in UI
    widget_type: str   # One of the types below
    default: Any       # Default value
    min_value: float   # For number_input/slider
    max_value: float   # For number_input/slider
    step: float        # For number_input/slider
    options: list[str] # For selectbox
    help: str          # Tooltip text
```

**Supported widget types:**

| Type | Streamlit Widget | Value Type | Required Fields |
|------|-----------------|------------|-----------------|
| `"number_input"` | `st.number_input()` | `int` or `float` | `default`, optionally `min_value`, `max_value`, `step` |
| `"slider"` | `st.slider()` | `float` | `default`, `min_value`, `max_value`, optionally `step` |
| `"checkbox"` | `st.checkbox()` | `bool` | `default` (True/False) |
| `"selectbox"` | `st.selectbox()` | `str` | `default`, `options` (list of strings) |
| `"text_input"` | `st.text_input()` | `str` | `default` |
| `"file_path"` | `st.text_input()` | `str` | `default` (path string) |

### PluginResult (Return Value)

```python
@dataclass
class PluginResult:
    success: bool = True                           # Did it work?
    error_message: str | None = None               # What went wrong?
    output_paths: dict[str, Path] = {}             # Name -> output file/dir
    summary: dict[str, Any] = {}                   # Metrics for the UI
```

### run() Method Signature

```python
def run(
    self,
    params: dict[str, Any],      # Widget values keyed by widget key
    project_root: Path,            # Project directory path
    input_images: dict[str, Path], # Available pipeline outputs
) -> PluginResult:
```

**`params`** contains widget values already type-converted:
```python
{
    "threshold": 0.5,        # from slider
    "method": "otsu",        # from selectbox
    "invert": True,          # from checkbox
    "output_name": "result", # from text_input
}
```

**`input_images`** contains available pipeline output directories:
```python
{
    "raw": Path("/project/raw"),
    "preprocessed": Path("/project/FixedOffsetCorrected"),
    "segmented": Path("/project/segmented/FixedOffsetCorrected_2d_stitched"),
    "tracked": Path("/project/tracked/FixedOffsetCorrected_2d_stitched_tracked"),
    "features": Path("/project/FEATURES"),
}
```

### validate_inputs() (Optional)

Called before `run()`. Return an error message string to block execution,
or `None` if inputs are valid:

```python
def validate_inputs(self, params, input_images):
    if "segmented" not in input_images:
        return "Segmentation masks required. Run segmentation first."
    if params["threshold"] <= 0:
        return "Threshold must be positive"
    return None  # All good
```

## Parameter CSV Persistence

Plugin widget values are automatically saved to `processing_parameters.csv`
when configured in the Streamlit UI. This enables:

- **Session persistence**: Parameters are restored when you reopen the app
- **CLI reproducibility**: Headless scripts can read the same CSV
- **Experiment tracking**: All settings recorded in one file

### CSV Format

Plugin parameters use the naming pattern `plugin_<plugin_id>_<widget_key>`:

```csv
Parameter,Value,Stage,Description
plugin_selected,Threshold Filter,general,Auto-updated: plugin_selected
plugin_threshold_filter_image_source,preprocessed,general,Auto-updated: ...
plugin_threshold_filter_method,global,general,Auto-updated: ...
plugin_threshold_filter_threshold_value,128.0,general,Auto-updated: ...
plugin_threshold_filter_invert,False,general,Auto-updated: ...
```

### Reading Plugin Params in CLI/Headless Mode

```python
import csv
from pathlib import Path
from bfs2.plugins import discover_plugins

# Load params from CSV
params_csv = Path("project/configs/processing_parameters.csv")
csv_params = {}
with open(params_csv) as f:
    reader = csv.DictReader(f)
    for row in reader:
        csv_params[row["Parameter"]] = row["Value"]

# Discover and instantiate plugins
plugins = discover_plugins(Path("project/plugins"))
plugin = plugins["Threshold Filter"]

# Read plugin params from CSV using csv_key()
run_params = {}
for widget in plugin.get_widgets():
    csv_key = plugin.csv_key(widget.key)
    if csv_key in csv_params:
        run_params[widget.key] = csv_params[csv_key]
    else:
        run_params[widget.key] = widget.default

# Or use defaults directly
run_params = plugin.get_default_params()

# Collect input images
input_images = {
    "preprocessed": Path("project/preprocessed"),
    "segmented": Path("project/segmented"),
}

# Run
result = plugin.run(run_params, Path("project"), input_images)
print(f"Success: {result.success}")
```

## Included Example Plugins

BFS2 ships with seven example plugins in `bfs2/plugins/`:

### 1. Threshold Filter (`plugin_threshold_filter.py`)

Applies global or Otsu intensity thresholding to create binary masks.

**Widgets:**
- Image source
- Threshold method (global/otsu)
- Threshold value
- Invert toggle
- Minimum object size filter

**Output:** `plugin_output/threshold_filter/*.tif`

### 2. Mask Overlay Export (`plugin_mask_overlay_export.py`)

Creates composite images with mask contour overlays for visual QC and figures.

**Widgets:**
- Image/mask source selection
- Z slice index for 3D volumes
- Contour thickness and color
- Brightness percentile for contrast

**Output:** `plugin_output/mask_overlay/*_overlay.png`

### 3. Cell Sorting Kinetics (`plugin_cell_sorting_kinetics.py`)

Measures spatial organization of two classified populations over time. Use one scene and one mask compartment with unique `(object_id, timepoint)` keys. Every classified object must have a matching feature row. A complete `gpu_centroid_*_um` triplet is preferred; otherwise a complete voxel-coordinate triplet is used. BFS's own features table has neither: it carries one intensity-weighted triplet per channel and compartment (`gpu_centroid_{z,y,x}_um_C<n>_<compartment>`), and the plugin then reads the nuclei compartment (another single compartment is accepted, two or more are refused) from the channel the masks were segmented from, as recorded in the `processing_parameters_<ts>.csv` snapshot beside the table (the merged channel in dual-nuclei mode, otherwise `nuclei_channel_index`), or else from the lowest measured channel. The result records `coordinate_units` and `neighbor_distance`. For anisotropic volumes, use calibrated physical coordinates. This analysis does not establish a sorting mechanism.

**Widgets:**
- Class source (`predictions` / `intensity`)
- Classification CSV and Features CSV/Parquet file paths
- Neighbor distance threshold, min classification confidence
- Permutations for H_random, class A/B names (auto-detected if empty)
- Class A/B intensity channels and intensity ratio margin (intensity class source)
- GPU toggle, output mode (CSV Only / CSV + Graphs)
- Individual graph toggles (sorting index, cluster metrics, Moran's I, cell counts, dashboard)
- Figure DPI

**Intensity class source.** When the two populations carry different markers and no classifier exists, set `class_source` to `intensity`; the plugin then needs only the features table. Each object's intensity in `intensity_channel_a` (default 0) and `intensity_channel_b` (default 1) is read from the first statistic measured for both channels, in the order `gpu_int_mean`, `gpu_int_median`, `gpu_int_sum`, `cp_Intensity_MeanIntensity`, `cp_Intensity_MedianIntensity`, `cp_Intensity_IntegratedIntensity` (columns `<statistic>_C<n>_<compartment>[_<image chain>]`). Each channel is divided by the 90th percentile of its positive values in the same timepoint, so a uniform brightness change of one channel (laser power, exposure, bleaching) does not move the split. An object is class A when its normalized A/B ratio is above 1 + `intensity_margin` (default 0.5), class B below 1 / (1 + margin), and `uncertain` (excluded) in between or without signal. Empty class names become `C<channel>`. The derived predictions are written to `tables/intensity_predictions.csv` with the predictions-CSV columns; `confidence` is the larger channel's share of the two normalized values, so `min_probability` above 0.5 tightens the margin. Measure features on offset-free (background-corrected or denoised) images: a camera offset pulls every ratio toward 1. A population under about 10% of a frame lowers its channel's scale to background and makes the other population uncertain. A table with both channels measured on two compartments or image sources is refused, as is one missing either channel; the error lists the intensity columns the table has.

**Output:** `plugin_output/cell_sorting_kinetics/tables/sorting_kinetics.csv` (and `intensity_predictions.csv` with the intensity class source) + optional PNG figures in `plots/`.

Follow the [complete sorting exercise](workflows/training/seg-cell-sorting-plugin.md) for input preparation and validation.

### 4. Spheroid Fluidization Metrics (`plugin_spheroid_fluidization.py`)

Quantifies tissue "fluidization" for cells migrating within a 3D epithelium
(round acinar spheroid). Ingests tracking JSON and optional 3D labeled masks.
Computes kinematic, collective, rearrangement, and glassy dynamics metrics.

**Metrics:**
- MSD and cage-relative MSD with power-law exponent α
- Non-Gaussian parameter α2 (Van Hove tails)
- Velocity autocorrelation and spatial velocity correlation with correlation length ξ_v
- Polarization order parameter over time
- T1-like neighbor exchange rate (topological rearrangements)
- Self-overlap Q(a, Δt) and four-point susceptibility χ4 (glassy dynamics)
- Shape index from cell masks (optional)

**Widgets:**
- Tracking JSON path
- Nuclei/cell mask directories and filename templates (optional)
- Start/end timepoints, voxel sizes (Z/Y/X µm)
- K neighbors, cage length fraction
- Output mode (CSV Only / CSV + Graphs), figure DPI

**Output:** `plugin_output/spheroid_fluidization/` containing:
- `tracks_corrected_with_velocities.csv` — drift-corrected tracks with velocity components
- `metrics_summary.json` — key scalar metrics (α, ξ_v, etc.)
- `polarization_timeseries.csv`, `t1_rate_timeseries.csv` — per-timepoint series
- PNG plots: MSD, crMSD, α2, velocity autocorrelation, spatial correlation, polarization, T1 rate, Q curve, χ4
- `report.html` and `report.pdf` — consolidated reports

### 5. Spheroid Thickness Metrics (`plugin_spheroid_thickness.py`)

Quantifies 3D epithelial spheroid geometry from labeled mask volumes. Computes
core geometry, directional thickness maps, asymmetry, and optional cell-based
inner diameter predictions. Supports single-file and batch mode.

**Metrics:**
- Solid/lumen/shell volumes, occupancy & lumen fractions
- Equivalent-sphere diameters (outer, inner) and diameter ratio
- Spherical thickness map T(θ, φ) with mean/std/min/max/CV
- Top vs bottom hemisphere asymmetry
- Principal-axis diameters (ellipsoid approximation)
- Cell-based inner diameter prediction (optional, from cells CSV)

**Widgets:**
- Labels TIFF path (single file) or directory (batch mode)
- Voxel spacing (z,y,x µm), theta/phi bins
- Label ID range (min/max)
- Save thickness map PNGs toggle
- Cells CSV for prediction (optional)
- Timepoint regex, batch glob pattern, worker count

**Output:** `plugin_output/spheroid_thickness/` containing:
- `<basename>_spheroid_metrics.csv` — per-label metrics table
- `<basename>_meta.json` — run metadata
- `per_label/<basename>/label_####_thickness_map.png` — thickness heatmaps
- `per_label/<basename>/label_####_theta_profile.png` — θ profiles
- `per_label/<basename>/*.npy` — raw thickness/R_inner/R_outer arrays
- `spheroid_metrics_all.csv` — combined table (batch mode)

### 6. Epithelium Thickness (`plugin_epithelium_thickness.py`)

Measures Z-directed thickness from one ZYX integer TIFF or a selected folder of filled cell/tissue masks. Adjacent positive labels form a continuous tissue column. A run of N occupied voxels has thickness N × Z sampling between voxel faces. Background, columns touching either Z boundary, and columns with internal empty voxels are excluded from thickness statistics and stored as NaN in the map. This is axial extent for a sheet aligned with XY, not a surface-normal measurement.

Select the actual labels path/pattern and enter positive XY and Z sampling in micrometers. Nuclei and unfilled membrane outlines are not tissue boundaries. The plugin writes `tables/epithelium_thickness.csv`, `arrays/*_axial_thickness_um.tif`, and `labels/*_thickness_qc.tif` below `plugin_output/epithelium_thickness/`. QC values are 0 background, 1 measured, 2 clipped, 3 discontinuous, and 4 both. The table includes occupied/measured column counts, excluded-column counts, projected/measured area, volume, and thickness statistics. Clipped and discontinuous counts can overlap.

The [complete epithelium exercise](workflows/training/zeiss-20x-labelfree-epithelium.md) covers prediction prerequisites, cell segmentation, manual comparison, and coverage QC. A result with zero measured columns requires investigation even when files were written successfully.

### 7. Spheroid Migration Null Model (`plugin_spheroid_null_model.py`)

Simulates a physics-based null model for cells migrating on a hollow acinar
spheroid: active Brownian particles constrained to a sphere, with soft Hertzian
steric exclusion, short-range Morse adhesion and tunable self-propulsion speed
and persistence time. The sphere radius, centre and cell count can be fitted
from an empirical `tracking_data.json`, or set by hand.

**Output:** `plugin_output/spheroid_null_model/` containing:
- `arrays/trajectory_zyx.npy` — `(T, N, 3)` `(z, y, x)` micrometer trajectory
- `tables/tracks.csv` — long-form `track_id,timepoint,z,y,x` table
- `metadata/tracking_data.json` — tracks in the layout the Spheroid Fluidization
  Metrics plugin reads, so the null can be scored with the same metrics as real tracks
- `metadata/null_model.simularium` — optional viewer file for
  [simularium.allencell.org](https://simularium.allencell.org) (needs the optional
  `simulariumio` package; skipped with a note when it is absent)
- `metadata/null_model_result.json` — run metadata

## Plugin Discovery and Validation

### How Discovery Works

1. The Plugins tab scans `<project_root>/plugins/` and the built-in `bfs2/plugins/`
   directory for `plugin_*.py` files; a project plugin whose `name` matches a
   built-in one overrides it
2. Other files (helper modules such as `_my_helpers.py`) are not imported as plugins
3. Each file is imported and inspected for `BFS2Plugin` subclasses
4. Each candidate class is validated (see below)
5. Valid plugins appear in the dropdown

### Validation Checks

At discovery time, each plugin class is checked for:

- Is a proper subclass of `BFS2Plugin` (not the base class itself)
- Has a `name` attribute that overrides the default `"Unnamed Plugin"`
- Can be instantiated with no arguments
- `get_widgets()` returns a `list` of `PluginWidget` instances
- All widget keys are unique within the plugin

Invalid plugins are logged as warnings and silently skipped.

### Debugging Plugin Issues

If your plugin doesn't appear in the dropdown:

1. Check the terminal/console for warning messages
2. Ensure the file is named `plugin_*.py` (other filenames are not scanned)
3. Verify `name` is set to something other than `"Unnamed Plugin"`
4. Test your plugin independently:

```python
from bfs2.plugins import validate_plugin
from your_plugin_file import YourPlugin

errors = validate_plugin(YourPlugin)
if errors:
    print("Validation errors:", errors)
else:
    print("Plugin is valid!")
```

## Best Practices

### Output Directory Convention

Always write outputs to `plugin_output/<plugin_slug>/`:

```python
output_dir = project_root / "plugin_output" / "my_analysis"
output_dir.mkdir(parents=True, exist_ok=True)
```

### Error Handling

Return `PluginResult(success=False, error_message="...")` instead of raising
exceptions. The UI will display the error message to the user:

```python
def run(self, params, project_root, input_images):
    try:
        # ... analysis ...
    except FileNotFoundError as e:
        return PluginResult(success=False, error_message=f"File not found: {e}")
    except Exception as e:
        return PluginResult(success=False, error_message=f"Unexpected error: {e}")
```

### Using Pipeline Outputs

Access images through the `input_images` dict. Always check that the
required data exists:

```python
def validate_inputs(self, params, input_images):
    if "tracked" not in input_images:
        return "Tracked masks not found. Run tracking first."
    return None

def run(self, params, project_root, input_images):
    mask_dir = input_images["tracked"]
    tiff_files = sorted(mask_dir.glob("*.tif"))
    # ...
```

### Dependencies

Plugins run in the same Python environment as BFS2. If your plugin needs
additional packages, use lazy imports with helpful error messages:

```python
def run(self, params, project_root, input_images):
    try:
        import scipy.ndimage
    except ImportError:
        return PluginResult(
            success=False,
            error_message="This plugin requires scipy. Install with: pip install scipy",
        )
    # ... use scipy ...
```

### Helper Modules

Place shared utility code in `_`-prefixed files that won't be auto-discovered:

```
plugins/
├── _helpers.py              ← Shared utilities (not discovered)
├── plugin_analysis_a.py     ← Plugin A (discovered)
└── plugin_analysis_b.py     ← Plugin B (discovered)
```

```python
# In plugin_analysis_a.py
from _helpers import compute_features  # Import from helper
```

## Architecture Overview

```
Streamlit UI                          CLI / Script
     │                                     │
     ▼                                     ▼
┌─────────────────┐              ┌──────────────────┐
│  Plugins Tab    │              │  discover_plugins │
│  (postproc.py)  │              │  + CSV params     │
└────────┬────────┘              └────────┬─────────┘
         │                                │
         ▼                                ▼
┌─────────────────┐              ┌──────────────────┐
│ discover_plugins│              │  plugin.run()    │
│ render widgets  │              │  (headless)      │
│ save to CSV     │              └──────────────────┘
│ plugin.run()    │
└────────┬────────┘
         │
         ▼
┌─────────────────────────────────────┐
│  processing_parameters.csv          │
│  plugin_<id>_<key> = value          │
│  (shared between GUI and CLI)       │
└─────────────────────────────────────┘
```
