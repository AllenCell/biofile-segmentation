# Spheroid Thickness Metrics — Column Reference

This document defines every column in the CSV output produced by the
**Spheroid Thickness Metrics** plugin (`plugin_spheroid_thickness.py`).

All length units are **µm** (micrometres) and all volume units are **µm³**
unless otherwise stated. Angles follow ISO spherical-coordinate convention:
θ ∈ [0, π] (polar, 0 = top/+Z), φ ∈ [−π, π] (azimuthal).

---

## Notation

| Symbol | Meaning |
|--------|---------|
| $V_\text{vox}$ | Single-voxel volume: $\Delta z \cdot \Delta y \cdot \Delta x$ (µm³) |
| $S$ | Set of shell (colony wall) voxels for one label |
| $L$ | Set of lumen (interior cavity) voxels, found by `binary_fill_holes(S) \ S` |
| $F = S \cup L$ | Filled solid: shell + lumen |
| $\bar{R}_\text{in}$, $\bar{R}_\text{out}$ | Mean inner / outer radial distance from the centroid over all angular bins |
| DT | Euclidean distance transform |
| $N_\theta$, $N_\phi$ | Number of polar / azimuthal bins in the spherical grid |

---

## Identification & Context

| Column | Type | Definition |
|--------|------|------------|
| `label` | int | Connected-component label ID for this colony (≥ 1). |
| `source_path` | str | Full filesystem path to the input TIFF. |
| `source_name` | str | Filename portion of `source_path`. |
| `timepoint_index` | int/NaN | Integer timepoint extracted from the filename via `_T(\d+)` regex. NaN if not found. |
| `timepoint_str` | str | Raw matched string of the timepoint (e.g. `"005"`). Empty string if not found. |
| `spacing_z_um` | float | Voxel spacing along Z (µm) used for this file. |
| `spacing_y_um` | float | Voxel spacing along Y (µm) used for this file. |
| `spacing_x_um` | float | Voxel spacing along X (µm) used for this file. |

---

## Core Geometry — Volumes

| Column | Unit | Definition |
|--------|------|------------|
| `solid_volume_um3` | µm³ | Volume of the filled solid (shell + lumen): $V_\text{solid} = \|F\| \cdot V_\text{vox}$ |
| `lumen_volume_um3` | µm³ | Volume of the interior cavity: $V_\text{lumen} = \|L\| \cdot V_\text{vox}$ |
| `shell_volume_um3` | µm³ | Volume occupied by cell material only: $V_\text{shell} = \|S\| \cdot V_\text{vox}$ |
| `occupancy_fraction` | dimensionless | Fraction of the filled solid occupied by cells: $f_\text{occ} = V_\text{shell} / V_\text{solid}$ |
| `lumen_fraction` | dimensionless | Fraction of the filled solid that is lumen: $f_\text{lumen} = V_\text{lumen} / V_\text{solid}$ |

---

## Core Geometry — Equivalent-Sphere Diameters

These diameters treat the volume as a perfect sphere and solve for the
diameter that yields the same volume.

| Column | Unit | Definition |
|--------|------|------------|
| `outer_eq_diam_um` | µm | Equivalent-sphere diameter of the filled solid: $d_\text{outer} = 2 \left(\frac{3\,V_\text{solid}}{4\pi}\right)^{1/3}$ |
| `inner_eq_diam_um` | µm | Equivalent-sphere diameter of the lumen: $d_\text{inner} = 2 \left(\frac{3\,V_\text{lumen}}{4\pi}\right)^{1/3}$ |
| `equiv_inner_outer_diam_ratio` | dimensionless | Ratio of equivalent-sphere diameters: $d_\text{inner} / d_\text{outer}$. Values near 1 indicate a thin shell; near 0 indicates small or absent lumen. |

---

## Radial Geometry — Measured Diameter Ratio

| Column | Unit | Definition |
|--------|------|------------|
| `measured_inner_outer_diam_ratio` | dimensionless | Ratio of the mean inner to mean outer centroid-ray distance: $\bar{R}_\text{in} / \bar{R}_\text{out}$, where $\bar{R}_\text{in}$ and $\bar{R}_\text{out}$ are the angular-bin means of the min-R and max-R centroid-ray maps respectively. |

---

## Principal-Axis Diameters (Ellipsoid Approximation)

Computed via PCA on the physical-space coordinates of voxels. The three
axis lengths are $a_k = 2\sqrt{5\,\lambda_k}$ where $\lambda_k$ are the
eigenvalues of the covariance matrix, sorted in descending order.

| Column | Unit | Definition |
|--------|------|------------|
| `outer_axis1_um` | µm | Longest principal-axis diameter of the filled solid. |
| `outer_axis2_um` | µm | Second-longest principal-axis diameter of the filled solid. |
| `outer_axis3_um` | µm | Shortest principal-axis diameter of the filled solid. |
| `inner_axis1_um` | µm | Longest principal-axis diameter of the lumen. NaN if no lumen. |
| `inner_axis2_um` | µm | Second-longest principal-axis diameter of the lumen. NaN if no lumen. |
| `inner_axis3_um` | µm | Shortest principal-axis diameter of the lumen. NaN if no lumen. |

---

## Surface-Normal Thickness (Primary)

The primary thickness metric uses the 3D Euclidean distance transform.
For each inner-boundary (lumen-wall) voxel, the DT gives the shortest
Euclidean distance to any exterior (non-solid) voxel — the true
wall-normal thickness at that point. Statistics are computed over all
inner-boundary voxel samples (not the binned heatmap) to avoid bin-averaging bias.

| Column | Unit | Definition |
|--------|------|------------|
| `thickness_method` | str | Always `"surface_normal"`. Indicates which algorithm produced the primary thickness columns. |
| `thickness_mean_um` | µm | $\bar{t} = \frac{1}{N}\sum_{i=1}^{N} t_i$ where $t_i$ = DT value at the $i$-th inner-boundary voxel. |
| `thickness_std_um` | µm | $\sigma_t = \sqrt{\frac{1}{N}\sum_{i=1}^{N}(t_i - \bar{t})^2}$ |
| `thickness_min_um` | µm | $t_\min = \min_i\, t_i$ |
| `thickness_max_um` | µm | $t_\max = \max_i\, t_i$ |
| `thickness_cv` | dimensionless | Coefficient of variation: $\text{CV} = \sigma_t / \bar{t}$. Higher values indicate more uneven wall thickness. |
| `thickness_n_inner_samples` | int | Number of inner-boundary voxels ($N$) over which the above statistics were computed. |

---

## Centroid-Ray (Radial) Thickness (Secondary)

A complementary thickness computed by casting rays from the centroid of
the lumen (or shell, if no lumen). For each angular bin (θ, φ) in the
spherical grid, the radial thickness is the difference between the
outermost and innermost shell voxel distances along that ray:
$t_\text{radial}(\theta,\phi) = R_\text{outer}(\theta,\phi) - R_\text{inner}(\theta,\phi)$.

| Column | Unit | Definition |
|--------|------|------------|
| `radial_thickness_mean_um` | µm | Mean of $t_\text{radial}$ over all finite angular bins. |
| `radial_thickness_std_um` | µm | Standard deviation of $t_\text{radial}$ over all finite angular bins. |
| `radial_thickness_min_um` | µm | Minimum of $t_\text{radial}$ over all finite angular bins. |
| `radial_thickness_max_um` | µm | Maximum of $t_\text{radial}$ over all finite angular bins. |

---

## Top / Bottom Asymmetry

The surface-normal thickness heatmap $T(\theta,\phi)$ is split at the
equator ($\theta = \pi/2$). "Top" is the upper hemisphere ($\theta < \pi/2$,
towards +Z); "Bottom" is the lower hemisphere ($\theta \geq \pi/2$).

| Column | Unit | Definition |
|--------|------|------------|
| `top_mean_thickness_um` | µm | $\bar{T}_\text{top} = \text{mean}\bigl(T(\theta,\phi) \mid \theta < \pi/2\bigr)$ |
| `bottom_mean_thickness_um` | µm | $\bar{T}_\text{bot} = \text{mean}\bigl(T(\theta,\phi) \mid \theta \geq \pi/2\bigr)$ |
| `top_minus_bottom_um` | µm | $\Delta T = \bar{T}_\text{top} - \bar{T}_\text{bot}$. Positive when the top hemisphere is thicker. |
| `top_div_bottom` | dimensionless | $\bar{T}_\text{top} / \bar{T}_\text{bot}$. Values > 1 indicate a top-heavy asymmetry. |

---

## Cell-Based Predictions (Optional)

When a features CSV is provided (or auto-detected), these columns use
the cell count and mean cell volume to predict the inner diameter from
a volume-conservation constraint.

The prediction assumes the shell volume equals $N \cdot \bar{V}_\text{cell}$:

$$R_\text{in,pred} = \left( R_\text{out}^3 - \frac{3\,N\,\bar{V}_\text{cell}}{4\pi} \right)^{1/3}$$

where $R_\text{out} = d_\text{outer}/2$ and the term under the cube root
is clamped to zero if the predicted cell volume exceeds the solid volume.

| Column | Unit | Definition |
|--------|------|------------|
| `cells_csv_N_cells` | count | $N$ — number of cells for this colony from the features CSV. NaN if unavailable. |
| `cells_csv_mean_cell_vol_um3` | µm³ | $\bar{V}_\text{cell}$ — mean cell volume from the features CSV. NaN if unavailable. |
| `pred_inner_diam_um_from_cells` | µm | $d_\text{in,pred} = 2\,R_\text{in,pred}$ — predicted inner diameter from cell-volume conservation. |
| `pred_vs_meas_inner_diam_resid_um` | µm | Residual: $d_\text{in,meas} - d_\text{in,pred}$. Positive means the measured lumen is larger than predicted (cells are packing less densely than assumed). |

---

## Per-Cell Multilayering Classification (Optional)

When the input is a multi-label Cellpose instance mask (each cell has a
unique integer), the plugin classifies every cell by which colony surfaces
it contacts. A 1-voxel dilation of the exterior (basal) and lumen (apical)
boundaries defines the contact bands; a cell must have ≥ `min_cell_contact_voxels`
voxels in a band to count as "touching" that surface.

### CSV columns

| Column | Unit | Definition |
|--------|------|------------|
| `n_cells` | count | Number of cells classified for this colony (from instance segmentation). |
| `frac_both` | dimensionless | Fraction of cells touching **both** basal and apical surfaces (simple-columnar cells). Starts near 1.0 for monolayers. |
| `frac_basal_only` | dimensionless | Fraction touching the exterior surface only. |
| `frac_apical_only` | dimensionless | Fraction touching the lumen surface only. |
| `frac_neither` | dimensionless | Fraction touching neither surface (fully interior cells). |
| `stratification_index` | dimensionless | $\text{SI} = 1 - f_\text{both}$. 0 = perfect monolayer; 1 = no cells span both surfaces. |
| `multilayering_index` | dimensionless | $\text{MI} = f_\text{neither}$. The fraction of cells with no surface contact — the unambiguous multilayering signal. |

### Cell interface mask TIFF

The plugin also writes `<stem>_cell_interface_mask.tif`, a 3D volume where
each cell is painted with its interface class label:

| Value | Class | Meaning |
|-------|-------|---------|
| 0 | background | Not part of any cell |
| 1 | basal_only | Cell touches exterior surface only |
| 2 | apical_only | Cell touches lumen surface only |
| 3 | both | Cell touches both basal and apical surfaces |
| 4 | neither | Fully interior cell, no surface contact |

---

## Notes

- **NaN values**: columns report `NaN` when the prerequisite data is
  unavailable (e.g. no lumen detected → inner axis diameters are NaN;
  no features CSV → cell-prediction columns are NaN).
- **Lumen detection** uses `scipy.ndimage.binary_fill_holes` in 3D,
  with a 2D per-slice fallback when the shell has thin gaps.
- **Spacing**: auto-detected from `processing_parameters.csv`
  (`voxel_z_um`, `voxel_xy_um`) or from OME-TIFF metadata. Falls back
  to 1.0 µm per axis if neither is available.
