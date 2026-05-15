# Spheroid Fluidization Metrics — Reference

This document defines every metric produced by the **Spheroid Fluidization
Metrics** plugin (`bfs2/plugins/plugin_spheroid_fluidization.py`). It is
the canonical companion to the in-app **Metric Reference** expander, which
is wired from the `METRIC_DEFINITIONS` dict in
`bfs2/plugins/_fluidization_metrics_registry.py`.

All length units are **µm**; time units are **frames** of the input
tracking JSON (convert with the experimental frame interval if needed).
Coordinates follow the BFS2 convention `(z, y, x)` matching
`bfs2/tracking/nucleus_tracker.py`.

---

## How to use

1. Run the plugin from the Postprocessing page (or headlessly via
   `SpheroidFluidizationPlugin().run(...)`).
2. Outputs are written to `<project>/plugin_output/spheroid_fluidization/`:
   - `tables/` — per-cell + per-time CSVs.
   - `plots/` — PNG figures and bundled `report.html` / `report.pdf`.
   - `metadata/metrics_summary.json` — scalar summary of all metrics.
3. Use the **Metric families** multiselect to opt out of expensive
   computations (Steinhardt Q_l and the velocity-gradient tensor are
   O(N · T)).

---

## Notation

| Symbol | Meaning |
|---|---|
| $\mathbf{r}_i(t)$ | Drift-corrected centroid of cell $i$ at frame $t$ (µm) |
| $\Delta\mathbf{r}_i(\Delta t) = \mathbf{r}_i(t+\Delta t) - \mathbf{r}_i(t)$ | Displacement |
| $\mathbf{v}_i(t)$ | Centred-difference velocity (µm / frame) |
| $\mathbf{u}_i$ | Cell long-axis unit vector (from PCA on the voxel cloud) |
| $k$ | Number of nearest neighbours used for kNN graph and gradient fits |
| $a$ | Cage length, $a_\text{fraction} \cdot d_\text{NN,median}$ |
| $q^* = 2\pi / d_\text{NN,median}$ | Cage-scale wavevector |
| $\langle\cdot\rangle$ | Average over valid (frame, cell) pairs |

---

## Kinematics

### `MSD(lag)` — mean squared displacement

$$\text{MSD}(\Delta t) = \big\langle \|\Delta\mathbf{r}_i(\Delta t)\|^2 \big\rangle$$

Plotted log-log; the slope $\alpha$ classifies motion:

- $\alpha < 1$ — sub-diffusive (caged / glassy)
- $\alpha = 1$ — diffusive (Brownian)
- $1 < \alpha < 2$ — super-diffusive
- $\alpha = 2$ — ballistic

Refs: [Einstein1905, Berthier+2011].

- **`alpha_from_MSD`**: robust log-log slope, residuals trimmed at 95th percentile.
- **`c_from_MSD`**: prefactor in $\text{MSD}(t) = c \cdot t^\alpha$.

### `crMSD(lag)` — cage-relative MSD

MSD computed after subtracting the mean displacement of each cell's $k$
nearest neighbours over the same lag. Suppresses bulk drift; isolates
genuine cage-breaking. Ref: [Berthier+2011].

### `D_eff` — effective diffusion coefficient

Long-time tail of MSD via Einstein relation $\text{MSD}(t) = 2 d D t$ with
$d=3$. Linear least-squares fit over lags greater than `tau_cage` (or the
upper half of the lag range if `tau_cage` is undefined). Units: µm² /
frame. Ref: [Einstein1905].

### `tau_cage` — caging time

Lag at which the local log-log MSD slope first drops below 1.5, marking
the ballistic-to-diffusive crossover. NaN if MSD never plateaus within the
observation window. Ref: [Berthier+2011].

---

## Glassy dynamics

### `alpha2(lag)` — non-Gaussian parameter

$$\alpha_2(\Delta t) = \frac{3 \langle \Delta r^4 \rangle}{5 \langle \Delta r^2 \rangle^2} - 1$$

Zero for purely Gaussian Van Hove distributions; positive in glassy
regimes where rare cage-breaking jumps fatten the tails. Refs:
[Berthier+2011, Lacevic+2003].

### `Van_Hove(dr, lag)` — Van Hove distribution

$P(|\Delta\mathbf{r}|, \Delta t)$ histogram of displacement magnitudes at
fixed lag. Saved as one CSV per representative lag
(`van_hove_lag_<L>.csv`). Refs: [vanHove1954, Angelini+2011].

### `F_s(q*, lag)` — self-intermediate scattering function

Rotationally averaged (isotropic) form:

$$F_s(q, \Delta t) = \big\langle j_0(q \, |\Delta\mathbf{r}_i(\Delta t)|) \big\rangle, \quad j_0(x) = \frac{\sin x}{x}$$

evaluated at the cage-scale wavevector $q^* = 2\pi / d_\text{NN,median}$.
For 3D Brownian motion this gives $F_s(q^*, t) = \exp(-q^{*2} \sigma^2 t / 2)$.
A plateau in $F_s$ indicates trapping in cages. Refs:
[Berthier+2011, Lacevic+2003].

### `tau_alpha_from_Fs`, `tau_alpha_from_Q` — alpha-relaxation time

Lag at which $F_s(q^*, \tau_\alpha) = 1/e$ (or $Q(\tau_\alpha) = 1/e$).
Diverges when the tissue jams; large values flag slow, glassy dynamics.
Ref: [Berthier+2011].

### `Q(a, lag)` — self-overlap order parameter

$$Q(a, \Delta t) = \big\langle \Theta(a - \|\Delta\mathbf{r}_i(\Delta t)\|) \big\rangle$$

Binary indicator: 1 if displacement < cage length $a$, 0 otherwise.
Decays from 1 as cells diffuse out of their cages. Ref: [Lacevic+2003].

### `chi4(lag)` — four-point susceptibility

$$\chi_4(\Delta t) = N \cdot (\langle Q^2 \rangle - \langle Q \rangle^2)$$

Peaks at the relaxation time; reports the *number* of cooperatively
rearranging cells. Ref: [Lacevic+2003].

### `G4(r, lag)`, `xi4_per_lag` — dynamic heterogeneity length

Spatial four-point correlator
$G_4(r, \Delta t) = \langle \delta q_i \, \delta q_j \rangle_{\|r_i - r_j\| = r}$
with $\delta q = q - \langle q \rangle$. Fitted to $A \exp(-r/\xi_4)$;
$\xi_4(\Delta t)$ measures the *size* of cooperatively rearranging
regions. Ref: [Lacevic+2003].

---

## Velocity field & collective motion

### `C_v(tau)` — velocity autocorrelation

$$C_v(\tau) = \frac{\langle \mathbf{v}(t) \cdot \mathbf{v}(t+\tau) \rangle}{\langle |\mathbf{v}(t)|^2 \rangle}$$

Equals 1 at $\tau=0$; decays with the persistence time. Ref: [Selmeczi+2005].

### `persistence_time`, `persistence_length`

$$\tau_p = \int_0^{\tau_\text{zero}} C_v(\tau) d\tau, \quad L_p = \langle |\mathbf{v}| \rangle \cdot \tau_p$$

where $\tau_\text{zero}$ is the first lag at which $C_v$ crosses zero.
Refs: [Selmeczi+2005, Wu+2014].

### `Cvv(r)`, `xi_v_correlation_length`

$$C_{vv}(r) = \frac{\langle \mathbf{v}_i \cdot \mathbf{v}_j \rangle_{\|r_i - r_j\| = r}}{\langle |\mathbf{v}|^2 \rangle}$$

Larger `xi_v` (the distance at which $C_{vv}$ drops below $1/e$) indicates
longer-ranged coherent flow. Ref: [Angelini+2011].

### `polarization`

$$P(t) = \Big\| \frac{1}{N_\text{movers}} \sum_i \hat{\mathbf{v}}_i \Big\|$$

Per-frame collective alignment; $P=1$ for perfectly co-aligned flow.
Denominator counts only cells with nonzero velocity (regression for the
v2.0 fix where stationary cells artificially deflated the order
parameter). Ref: [Angelini+2011].

### Velocity-gradient diagnostics — strain rate, vorticity

For each cell at each frame, fit
$\mathbf{v}(\mathbf{r}_j) \approx \mathbf{v}_i + L (\mathbf{r}_j - \mathbf{r}_i)$
by least-squares from $k$ nearest neighbours, then decompose:

$$D = \tfrac{1}{2}(L + L^\top) \quad \text{(symmetric: strain rate)}$$
$$W = \tfrac{1}{2}(L - L^\top) \quad \text{(antisymmetric: vorticity)}$$

- **`divergence_per_cell`** = $\text{tr}(D)$ — local expansion / compaction.
- **`shear_rate_per_cell`** = $\|D - \tfrac{1}{3} \text{tr}(D) \cdot I\|_F$ — pure shear.
- **`vorticity_magnitude_per_cell`** = $\|W\|_F$.
- **`vorticity_z_per_cell`** = $L_{xy} - L_{yx}$ — signed $z$-component of curl.

Refs: [Blanchard+2009, Streichan+2018].

---

## Rearrangement

### `t1_rate`

$$\text{T1}(t) = \frac{|E(t) \triangle E(t+1)|}{\max(1, N_\text{present}(t))}$$

Symmetric-difference cardinality of the kNN edge sets at consecutive
frames, normalised by cells present. Spikes mark T1-like topological
rearrangements. Ref: [Bi+2015].

### `neighbour_survival(lag)`

Fraction of $t=0$ edges still present at $t = \Delta t$, averaged over
time origins. Decays from 1; the half-life is a coarse rearrangement
timescale. Ref: [DoliwaHeuer2000].

---

## Vertex / shape physics

### `shape_index`

$$q_i = \frac{\text{SA}_i}{V_i^{2/3}}$$

Per-cell dimensionless shape index from segmented cell masks. Refs:
[Atia+2018, Park+2015].

### `shape_index_std_per_time`, `shape_index_iqr_per_time`

Width of the per-cell shape-index distribution per frame. Broad
distributions are themselves a fluidization indicator. Ref: [Atia+2018].

### `p0_threshold`, `fraction_above_p0`, `jamming_classification`

3D vertex-model critical shape index from Merkel & Manning (2018):
$p_0^\text{3D} \approx 5.413$. Cells with $q > p_0$ are predicted fluid-like.
The summary reports the fraction above and a heuristic
`jamming_classification ∈ {fluid, solid}` based on the mean shape index.
Ref: [MerkelManning2018].

### `aspect_ratio`

Per-cell elongation $\text{AR} = \sqrt{\lambda_\max / \lambda_\min}$ from
PCA on the cell's voxel cloud (in physical units). $\text{AR} = 1$ for
isotropic cells. Ref: [Atia+2018].

### `nematic_order_S`

Leading eigenvalue of the per-frame nematic Q-tensor

$$Q_{ab} = \big\langle u_a u_b - \tfrac{1}{3}\delta_{ab} \big\rangle$$

over cell long-axis unit vectors $\mathbf{u}_i$. $S = 0$ isotropic; $S =
2/3$ perfectly aligned 3D. Refs: [Saw+2017, Duclos+2018].

---

## Structural / packing

### `g(r)`

Pair correlation function:

$$g(r) = \frac{V/N^2 \cdot \langle \text{pairs in } [r, r+dr] \rangle}{4\pi r^2 dr}$$

System volume estimated from per-frame bounding box (suitable for confined
clusters like spheroids). Liquid profiles peak near the nearest-neighbour
distance and decay to 1; crystalline profiles show multiple sharp peaks.
Ref: [HansenMcDonald2013].

### `Q4_per_cell`, `Q6_per_cell` — Steinhardt bond-orientational order

$$Q_l(i) = \sqrt{\frac{4\pi}{2l+1} \sum_{m=-l}^{l} |q_{lm}(i)|^2}$$

with $q_{lm}(i) = \frac{1}{k} \sum_{j \in \text{kNN}(i)} Y_{lm}(\theta_{ij}, \phi_{ij})$.

Reference values for ideal lattices:

| Structure | $Q_4$ | $Q_6$ |
|---|---|---|
| FCC | 0.190 | 0.575 |
| BCC | 0.036 | 0.510 |
| ICOS | 0 | 0.663 |
| Liquid | small | small |

Distinguishes crystalline vs amorphous local order. Ref: [Steinhardt+1983].

### `local_density`

Per-cell density estimate
$\rho_i = k / (\tfrac{4}{3}\pi r_k^3)$
where $r_k$ is the distance from cell $i$ to its $k$-th nearest neighbour.
Units: cells / µm³. Ref: [HansenMcDonald2013].

---

## Pipeline metadata

| Key | Meaning |
|---|---|
| `median_nn_distance` | Median nearest-neighbour distance across all timepoints (µm). Sets the cage length and $q^*$. |
| `a_length_for_Q` | Cage length used in $Q$ and $\chi_4$: $a = a_\text{fraction} \cdot d_\text{NN,median}$. |
| `mean_speed` | Mean cell speed across the analysis window (µm / frame). |
| `metric_families_computed` | Subset of `{kinematics, glassy_dynamics, collective_motion, rearrangement, velocity_gradient, structural, shape}` actually computed. |
| `timepoints_analyzed` | Number of unique timepoints in the input range. |
| `total_tracks` | Number of unique track IDs in the input range. |
| `voxel_size_zyx_um` | Voxel sizes in micrometers, in $(z, y, x)$ order. |
| `backend` | Array backend used: `numpy` or `cupy`. |

---

## Output files

| File | Content |
|---|---|
| `tables/tracks_corrected_with_velocities.csv` | Per-cell, per-frame: position, drift-corrected position, radial decomposition, velocity components, plus per-track means of velocity-gradient diagnostics (`divergence_per_cell`, `shear_rate_per_cell`, `vorticity_magnitude_per_cell`, `vorticity_z_per_cell`), `local_density`, `Q4`, `Q6`. |
| `tables/polarization_timeseries.csv` | `timepoint, polarization` |
| `tables/t1_rate_timeseries.csv` | `timepoint, t1_rate` |
| `tables/cell_shape_metrics.csv` | Per-cell `label, volume, surface_area, shape_index, aspect_ratio, timepoint`. Only when cell mask TIFFs are provided. |
| `tables/shape_index_summary.csv` | Per-frame `mean, median, std` of shape index. |
| `tables/nematic_order_S_per_time.csv` | `timepoint, S` |
| `tables/fs_curve.csv` | `lag, F_s` |
| `tables/van_hove_lag_<L>.csv` | `r, P_dr` for representative lag $L$. |
| `tables/g4_lag_<L>.csv` | `r, G4` for representative lag $L$. |
| `tables/neighbour_survival.csv` | `lag, survival` |
| `tables/g_of_r.csv` | `r, g_r` |
| `metadata/metrics_summary.json` | All scalar summary metrics. |
| `plots/*.png` | One per metric curve (MSD, crMSD, vac, Cvv, polarization over time, T1 rate, Q, χ4, alpha2 bars, shape index over time). |
| `plots/report.html`, `plots/report.pdf` | Bundled report with all figures + summary. |

---

## Worked example (headless)

```python
import json
import numpy as np
from pathlib import Path
from bfs2.plugins.plugin_spheroid_fluidization import SpheroidFluidizationPlugin

# Build a synthetic ballistic tracking_data.json (each cell has its own velocity).
rng = np.random.default_rng(0)
T, N = 30, 40
starts = rng.uniform(-10, 10, size=(N, 3))
vels = rng.normal(scale=1.5, size=(N, 3))
pos = starts[None] + vels[None] * np.arange(T)[:, None, None]

tracks = {}
for i in range(N):
    tracks[str(i)] = [
        {
            "timepoint": int(t),
            "track_id": i,
            "centroid": [float(pos[t, i, 0]), float(pos[t, i, 1]), float(pos[t, i, 2])],
            "area": 100.0,
            "track_length": T,
            "parent_id": None,
            "children_ids": [],
        }
        for t in range(T)
    ]

proj = Path("/tmp/fluid_demo")
proj.mkdir(exist_ok=True)
(proj / "tracking_data.json").write_text(
    json.dumps({"tracks": tracks, "next_track_id": N})
)

plugin = SpheroidFluidizationPlugin()
result = plugin.run(
    {
        "tracks_json": "tracking_data.json",
        "voxel_size_z": 0.4, "voxel_size_y": 0.108, "voxel_size_x": 0.108,
        "k_neighbors": 6, "a_fraction": 0.3,
        "use_gpu": "auto",
        "metrics_to_compute": [
            "kinematics", "glassy_dynamics", "collective_motion",
            "rearrangement", "velocity_gradient", "structural",
        ],
        "output_mode": "CSV + Graphs",
        "figure_dpi": "150",
        "t_start": 0, "t_end": 0,
    },
    project_root=proj,
    input_images={},
)
print(result.summary["alpha_from_MSD"])     # ~ 2.0
print(result.summary["tau_alpha_from_Fs"])  # ~ N frames
```

---

## References

[Angelini+2011] Angelini, T. E. et al. Glass-like dynamics of collective cell migration. PNAS 108, 4714-4719 (2011).

[Atia+2018] Atia, L. et al. Geometric constraints during epithelial jamming. Nat. Phys. 14, 613-620 (2018).

[Berthier+2011] Berthier, L. & Biroli, G. Theoretical perspective on the glass transition and amorphous materials. Rev. Mod. Phys. 83, 587 (2011).

[Bi+2015] Bi, D., Lopez, J. H., Schwarz, J. M. & Manning, M. L. A density-independent rigidity transition in biological tissues. Nat. Phys. 11, 1074-1079 (2015).

[Blanchard+2009] Blanchard, G. B. et al. Tissue tectonics: morphogenetic strain rates, cell shape change and intercalation. Nat. Methods 6, 458-464 (2009).

[DoliwaHeuer2000] Doliwa, B. & Heuer, A. Cooperativity and spatial correlations near the glass transition. Phys. Rev. E 61, 6898-6908 (2000).

[Duclos+2018] Duclos, G. et al. Spontaneous shear flow in confined cellular nematics. Nat. Phys. 14, 728-732 (2018).

[Einstein1905] Einstein, A. Über die von der molekularkinetischen Theorie der Wärme geforderte Bewegung von in ruhenden Flüssigkeiten suspendierten Teilchen. Annalen der Physik 17, 549-560 (1905).

[HansenMcDonald2013] Hansen, J.-P. & McDonald, I. R. Theory of Simple Liquids: With Applications to Soft Matter (4th ed., Academic Press, 2013).

[Lacevic+2003] Lacevic, N., Starr, F. W., Schroder, T. B. & Glotzer, S. C. Spatially heterogeneous dynamics investigated via a time-dependent four-point density correlation function. J. Chem. Phys. 119, 7372-7387 (2003).

[MerkelManning2018] Merkel, M. & Manning, M. L. A geometrically controlled rigidity transition in a model for confluent 3D tissues. New J. Phys. 20, 022002 (2018).

[Park+2015] Park, J.-A. et al. Unjamming and cell shape in the asthmatic airway epithelium. Nat. Mater. 14, 1040-1048 (2015).

[Saw+2017] Saw, T. B. et al. Topological defects in epithelia govern cell death and extrusion. Nature 544, 212-216 (2017).

[Selmeczi+2005] Selmeczi, D., Mosler, S., Hagedorn, P. H., Larsen, N. B. & Flyvbjerg, H. Cell motility as persistent random motion: theories from experiments. Biophys. J. 89, 912-931 (2005).

[Steinhardt+1983] Steinhardt, P. J., Nelson, D. R. & Ronchetti, M. Bond-orientational order in liquids and glasses. Phys. Rev. B 28, 784-805 (1983).

[Streichan+2018] Streichan, S. J., Lefebvre, M. F., Noll, N., Wieschaus, E. F. & Shraiman, B. I. Global morphogenetic flow is accurately predicted by the spatial distribution of myosin motors. eLife 7, e27454 (2018).

[vanHove1954] van Hove, L. Correlations in space and time and Born approximation scattering in systems of interacting particles. Phys. Rev. 95, 249-262 (1954).

[Wu+2014] Wu, P.-H., Giri, A., Sun, S. X. & Wirtz, D. Three-dimensional cell migration does not follow a random walk. PNAS 111, 3949-3954 (2014).

[Kabsch1976] Kabsch, W. A solution for the best rotation to relate two sets of vectors. Acta Cryst. A 32, 922-923 (1976).

[Helmholtz1858] Helmholtz, H. Über Integrale der hydrodynamischen Gleichungen, welche den Wirbelbewegungen entsprechen. J. Reine Angew. Math. 55, 25-55 (1858).

[Vicsek+1995] Vicsek, T., Czirók, A., Ben-Jacob, E., Cohen, I. & Shochet, O. Novel type of phase transition in a system of self-driven particles. Phys. Rev. Lett. 75, 1226-1229 (1995).

[GorelikGautreau2014] Gorelik, R. & Gautreau, A. Quantitative and unbiased analysis of directional persistence in cell migration. Nat. Protoc. 9, 1931-1943 (2014).

---

## v3.1 additions: sphere geometry, drift modes, geodesic metrics

### Sphere fit & filtering

- **`fit_sphere`** (default True) — least-squares fit a sphere to all cell
  centroids in each frame. Outputs `sphere_fit_per_time.csv` with
  `(timepoint, centre_z, centre_y, centre_x, radius, n_cells, residual_rms,
  surface_density, volume_density)`.
- **`max_off_sphere_um`** (default 10.0) — drop cells whose
  `|distance_to_sphere|` exceeds this threshold. Skipped automatically when
  the fit residual RMS exceeds 50 % of the radius (no real spherical
  structure detected). Dropped rows logged to `outlier_filter_log.csv`.

### Drift removal modes

- **`per_frame_mean`** (default) — subtract the centroid of cells per frame.
- **`rigid_body_rotation`** — Kabsch fit between consecutive frames around
  the per-frame sphere centre; subtracts the cumulative bulk-rotation drift.
  Diagnostic for whole-spheroid spinning. Reference: [Kabsch1976].
- **`reference_tracks`** — subtract the cumulative mean displacement of
  the user-listed `reference_track_ids` (intended for static beads or
  outer-shell debris that should not be moving biologically).
- **`none`** — copy raw coordinates into `*_corr` (diagnostic only).

### Diagnostics

- **`cumulative_translation.csv`** — running sum of mean cell displacement
  between consecutive frames. Coherent linear trend ⇒ stage drift.
- **`apparent_drift_fraction.csv`** — `||Σv|| / Σ||v||` per frame.
- **`spheroid_eccentricity_per_time.csv`** — PCA eigenvalues of the
  centroid cloud + eccentricity = `sqrt(1 − λ₃ / λ₁)`.
- **`distance_to_sphere_histogram.csv`** — per-frame histogram heatmap of
  off-sphere distances.

### Geodesic / spherical-surface metrics (`spherical` family)

- **`Cvv_geodesic.csv`**, **`g_of_r_geodesic.csv`** — same kernels as the
  Euclidean Cvv and g(r), with arc-length distance `s = R · θ`.
- **`C_long_geodesic.csv`** — longitudinal velocity correlation
  `<(v_i · ê_ij)(v_j · ê_ji)>` projected onto the great-circle direction.
  References: [Angelini+2011].
- **`spherical_flow_field.csv`** — time-averaged tangent flow on a (lat,
  lon) grid: columns `latitude, longitude, v_lat, v_lon, magnitude,
  angle_rad`. Reference: [Streichan+2018].
- **`helmholtz_decomposition.csv`** — surface divergence and curl of the
  averaged tangent flow, computed by central differences on the (lat, lon)
  grid. Helps separate rotational artifacts from extensional biological
  motion. References: [Helmholtz1858, Streichan+2018].
- **`velocity_orientation_correlation.csv`** — `<cos θ_ij>` binned by
  separation; magnitude-free alignment metric. Reference: [Vicsek+1995].

### Velocity PDF & VAC variants

- **`velocity_pdf.csv`** — density-normalised histogram of cell speeds.
- **`vac_variants.csv`** — four VAC curves per run:
  `vac_raw_all, vac_corr_all, vac_raw_long, vac_corr_long` (the `_long`
  pair only present when `vac_min_track_length > 0`). Splitting by
  drift-removal × track-length helps isolate persistent global modes
  from real per-cell persistence.
