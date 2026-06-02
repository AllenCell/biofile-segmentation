"""
Metric registry for the Spheroid Fluidization plugin.

Single source of truth for the in-app "Metric Reference" panel
(``SpheroidFluidizationPlugin.metric_definitions``) and the docs file
``docs/plugins/spheroid_fluidization_metrics.md``. Each metric description
is a multi-paragraph markdown blob with the same structure throughout:

    **What it measures:** brief definition.
    **How to interpret:** what high / low values mean biologically.
    **Typical range:** expected magnitudes for healthy tissue.
    **Watch out for:** common artifacts that bias the metric.
    **Reference:** bracketed citation keys; full bibliography in REFERENCES.

A unit test enforces that every key in ``METRIC_DEFINITIONS`` (excluding a
small allowlist of pipeline-metadata keys) carries at least one citation
and that every cited key resolves to an entry in ``REFERENCES``.
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Bibliography
# ---------------------------------------------------------------------------

REFERENCES: list[str] = [
    "[Angelini+2011] Angelini, T. E. et al. Glass-like dynamics of collective "
    "cell migration. PNAS 108, 4714-4719 (2011).",
    "[Atia+2018] Atia, L. et al. Geometric constraints during epithelial jamming. Nat. Phys. 14, 613-620 (2018).",
    "[Berthier+2011] Berthier, L. & Biroli, G. Theoretical perspective on the "
    "glass transition and amorphous materials. Rev. Mod. Phys. 83, 587 (2011).",
    "[Bi+2015] Bi, D., Lopez, J. H., Schwarz, J. M. & Manning, M. L. A density-"
    "independent rigidity transition in biological tissues. Nat. Phys. 11, "
    "1074-1079 (2015).",
    "[Blanchard+2009] Blanchard, G. B. et al. Tissue tectonics: morphogenetic "
    "strain rates, cell shape change and intercalation. Nat. Methods 6, "
    "458-464 (2009).",
    "[DoliwaHeuer2000] Doliwa, B. & Heuer, A. Cooperativity and spatial "
    "correlations near the glass transition. Phys. Rev. E 61, 6898-6908 (2000).",
    "[Duclos+2018] Duclos, G. et al. Spontaneous shear flow in confined "
    "cellular nematics. Nat. Phys. 14, 728-732 (2018).",
    "[Einstein1905] Einstein, A. Uber die von der molekularkinetischen Theorie "
    "der Warme geforderte Bewegung von in ruhenden Flussigkeiten suspendierten "
    "Teilchen. Annalen der Physik 17, 549-560 (1905).",
    "[HansenMcDonald2013] Hansen, J.-P. & McDonald, I. R. Theory of Simple "
    "Liquids: With Applications to Soft Matter (4th ed., Academic Press, 2013).",
    "[Lacevic+2003] Lacevic, N., Starr, F. W., Schroder, T. B. & Glotzer, "
    "S. C. Spatially heterogeneous dynamics investigated via a time-dependent "
    "four-point density correlation function. J. Chem. Phys. 119, 7372-7387 "
    "(2003).",
    "[MerkelManning2018] Merkel, M. & Manning, M. L. A geometrically "
    "controlled rigidity transition in a model for confluent 3D tissues. "
    "New J. Phys. 20, 022002 (2018).",
    "[Park+2015] Park, J.-A. et al. Unjamming and cell shape in the asthmatic "
    "airway epithelium. Nat. Mater. 14, 1040-1048 (2015).",
    "[Saw+2017] Saw, T. B. et al. Topological defects in epithelia govern "
    "cell death and extrusion. Nature 544, 212-216 (2017).",
    "[Selmeczi+2005] Selmeczi, D., Mosler, S., Hagedorn, P. H., Larsen, N. B. "
    "& Flyvbjerg, H. Cell motility as persistent random motion: theories from "
    "experiments. Biophys. J. 89, 912-931 (2005).",
    "[Steinhardt+1983] Steinhardt, P. J., Nelson, D. R. & Ronchetti, M. "
    "Bond-orientational order in liquids and glasses. Phys. Rev. B 28, "
    "784-805 (1983).",
    "[Streichan+2018] Streichan, S. J., Lefebvre, M. F., Noll, N., Wieschaus, "
    "E. F. & Shraiman, B. I. Global morphogenetic flow is accurately predicted "
    "by the spatial distribution of myosin motors. eLife 7, e27454 (2018).",
    "[vanHove1954] van Hove, L. Correlations in space and time and Born "
    "approximation scattering in systems of interacting particles. Phys. Rev. "
    "95, 249-262 (1954).",
    "[Wu+2014] Wu, P.-H., Giri, A., Sun, S. X. & Wirtz, D. Three-dimensional "
    "cell migration does not follow a random walk. PNAS 111, 3949-3954 (2014).",
    "[Kabsch1976] Kabsch, W. A solution for the best rotation to relate two "
    "sets of vectors. Acta Cryst. A 32, 922-923 (1976).",
    "[Helmholtz1858] Helmholtz, H. Uber Integrale der hydrodynamischen "
    "Gleichungen, welche den Wirbelbewegungen entsprechen. J. Reine Angew. "
    "Math. 55, 25-55 (1858).",
    "[Vicsek+1995] Vicsek, T., Czirok, A., Ben-Jacob, E., Cohen, I. & "
    "Shochet, O. Novel type of phase transition in a system of self-driven "
    "particles. Phys. Rev. Lett. 75, 1226-1229 (1995).",
    "[GorelikGautreau2014] Gorelik, R. & Gautreau, A. Quantitative and "
    "unbiased analysis of directional persistence in cell migration. "
    "Nat. Protoc. 9, 1931-1943 (2014).",
]


# ---------------------------------------------------------------------------
# Helper to keep entries compact yet uniformly structured.
# ---------------------------------------------------------------------------


def _interp(
    what: str,
    how: str,
    typical: str,
    watch: str,
    refs: str,
) -> str:
    """Format a structured metric description for the in-app reference panel.

    Returns a multi-paragraph markdown string with **What it measures**,
    **How to interpret**, **Typical range**, **Watch out for**, and
    **Reference** sections. Used to keep every entry in
    ``METRIC_DEFINITIONS`` uniformly structured.
    """
    return (
        f"**What it measures:** {what}\n\n"
        f"**How to interpret:** {how}\n\n"
        f"**Typical range:** {typical}\n\n"
        f"**Watch out for:** {watch}\n\n"
        f"**Reference:** {refs}"
    )


# ---------------------------------------------------------------------------
# Metric definitions
# ---------------------------------------------------------------------------

METRIC_DEFINITIONS: dict[str, str] = {
    # =====================================================================
    # Identification & context (pipeline metadata; concise one-liners)
    # =====================================================================
    "timepoint": "Frame index from the input tracking JSON.",
    "track_id": "Stable per-cell identifier across frames.",
    "z, y, x": (
        "Centroid coordinates in micrometers, scaled from voxel units by the "
        "configured ``voxel_size_z/y/x``. Read from the tracker's centroid "
        "field in (z, y, x) order."
    ),
    "z_corr, y_corr, x_corr": (
        "Drift-corrected centroid coordinates: the chosen drift mode's "
        "estimated bulk motion is subtracted to leave per-cell rearrangement."
    ),
    "r": "Radial distance of the cell from the spheroid centre (median of drift-corrected centroids).",
    "erz, ery, erx": "Unit radial vector pointing from the spheroid centre to the cell.",
    "vz, vy, vx": (
        "Centred-difference velocities in (um / frame). Computed via "
        "np.gradient on the dense (T, N, 3) position tensor with NaN-safe "
        "boundary handling for tracks that enter or exit mid-experiment."
    ),
    "v": "Speed = ||(vz, vy, vx)||, in um/min when the Timelapse Interval is set (um/frame at the default interval of 1).",
    "vr": "Radial velocity component (positive = moving outward).",
    "vt": "Tangential speed = ||v - vr * er||; signature of rotational motion.",
    "area": "Nucleus size as a raw 3D voxel count (volume in voxels) carried straight from the tracker; use ``volume_um3`` for physical units.",
    "volume_um3": "Nucleus volume in micrometers^3 = ``area`` (voxel count) x voxel_z x voxel_y x voxel_x.",
    "voxel_size_zyx_um": "Voxel sizes in micrometers, in (z, y, x) order, as configured by the user.",
    "backend": "Array backend used for vectorized kernels: ``numpy`` or ``cupy``.",
    "median_nn_distance": (
        "Median nearest-neighbour distance across all timepoints (um). Sets "
        "the cage length scale a = a_fraction * median_nn_distance and the "
        "wavevector q* = 2 * pi / median_nn_distance."
    ),
    "a_length_for_Q": "Cage length used in Q and chi4: a = a_fraction * median_nn_distance.",
    "timepoints_analyzed": "Number of unique timepoints in the input range.",
    "total_tracks": "Number of unique track IDs in the input range.",
    "metrics_to_compute": (
        "Multi-select widget controlling which metric families to compute. "
        "Disable expensive families (e.g. mask-dependent Q_l) to speed up "
        "iteration."
    ),
    # =====================================================================
    # Kinematic metrics
    # =====================================================================
    "MSD(lag)": _interp(
        what="Mean squared displacement at lag dt: MSD(L) = <||r_i(t+L) - r_i(t)||^2> averaged over all valid (t, i).",
        how="Plotted log-log; the slope alpha classifies motion. alpha = 2 is ballistic (directed), alpha = 1 is diffusive (random walk), alpha < 1 is subdiffusive (caged / glassy), and 1 < alpha < 2 is superdiffusive (active motion with persistence).",
        typical="alpha in [0.7, 1.5] for healthy epithelial tissue at intermediate lags. alpha approaches 2 at very short lags (ballistic regime before first collision) and 1 at long lags (effective diffusion).",
        watch="Stage drift inflates alpha toward 2; always check the cumulative_translation diagnostic. Cage-relative MSD removes most drift contamination.",
        refs="[Einstein1905, Berthier+2011]",
    ),
    "alpha_from_MSD": (
        "**What it measures:** Robust log-log slope of MSD(lag); residuals "
        "trimmed at the 95th percentile to suppress outliers.\n\n"
        "**How to interpret:** Single-number summary of MSD. Same regime "
        "classification as MSD itself (2 ballistic, 1 diffusive, < 1 "
        "subdiffusive)."
    ),
    "c_from_MSD": (
        "**What it measures:** Prefactor c such that MSD(lag) = c * lag^alpha "
        "from the same fit.\n\n"
        "**How to interpret:** Larger c at fixed alpha means absolutely "
        "faster motion. Useful for comparing two conditions with the same "
        "regime."
    ),
    "D_eff": _interp(
        what="Effective diffusion coefficient extracted from the long-time tail of MSD via the Einstein relation MSD(t) = 2 d D t with d = 3 (linear fit for lag > tau_cage).",
        how="Sets the absolute diffusion timescale once the cage breaks. Higher D_eff = faster long-time exploration.",
        typical="0.001 - 0.1 um^2 / frame for confluent epithelium (um^2/min when the Timelapse Interval is set). Compare across conditions, not in absolute units.",
        watch="If tau_cage is NaN the fit uses the upper half of the lag range; the slope can then be biased by the ballistic regime. Sub-diffusive regimes (alpha < 1) make D_eff ill-defined.",
        refs="[Einstein1905, Berthier+2011]",
    ),
    "tau_cage": _interp(
        what="Caging time: the lag at which the local log-log MSD slope first drops below 1.5, marking the ballistic-to-diffusive crossover.",
        how="Time a cell spends rattling within its cage before escaping. Larger tau_cage = stronger caging / more solid-like.",
        typical="A few frames for fluid tissues, tens of frames or more for jammed tissues, NaN if the tissue stays ballistic (reported in minutes when the Timelapse Interval is set).",
        watch="Returned as NaN when MSD never plateaus within the observation window. Short experiments may not capture tau_cage even when the tissue is caged.",
        refs="[Berthier+2011]",
    ),
    "crMSD(lag)": _interp(
        what="Cage-relative MSD: standard MSD computed after subtracting the mean displacement of each cell's k nearest neighbours over the same lag.",
        how="Suppresses bulk drift and isolates true rearrangement. If MSD shows alpha ~ 2 but crMSD plateaus, the cells aren't actually moving relative to each other -- the apparent ballistic motion is bulk drift.",
        typical="crMSD <= MSD always. Approaches MSD when there's no coordinated bulk motion; diverges from MSD when there is.",
        watch="Sensitive to k_neighbors choice (small k -> noisier; large k -> over-subtracts real flow).",
        refs="[Berthier+2011]",
    ),
    "median_persistence_ratio": _interp(
        what="Median across cells of (path length) / (end-to-end displacement). Each cell's path length is the sum of consecutive-frame step lengths; end-to-end is ||last_pos - first_pos||.",
        how="1.0 = perfectly straight motion (purely directed migration); larger = more tortuous (random-walk-like). Limit values: 1.0 ballistic, >> 1 random walk, infinity if cells return to their starting point.",
        typical="1.5 - 4 for migrating epithelial cells; > 10 for confined / jammed cells.",
        watch="Highly sensitive to track length: short tracks under-estimate the ratio. Compare only across runs with comparable track-length distributions.",
        refs="[GorelikGautreau2014, Wu+2014]",
    ),
    "persistence_ratio": "Per-cell version of median_persistence_ratio (one row per track in the velocities CSV). See median_persistence_ratio for interpretation. [GorelikGautreau2014]",
    # =====================================================================
    # Glassy dynamics
    # =====================================================================
    "alpha2(lag)": _interp(
        what="Non-Gaussian parameter alpha2 = 3 <dr^4> / (5 <dr^2>^2) - 1.",
        how="Zero for purely Gaussian Van Hove distributions (random walk). Positive in glassy regimes where rare cage-breaking 'jumps' fatten the tails.",
        typical="0 - 0.5 for liquid-like tissues; 0.5 - 5 in glassy regimes. Peaks near tau_alpha.",
        watch="Highly sensitive to outlier displacements (rare big jumps dominate <dr^4>). One mis-tracked cell can spike alpha2.",
        refs="[Berthier+2011, Lacevic+2003]",
    ),
    "Van_Hove(dr, lag)": _interp(
        what="Van Hove self-correlation P(|dr|, dt): histogram of cell displacement magnitudes at fixed lag.",
        how="A Gaussian shape means liquid-like motion. Exponential or fat tails imply rare hopping events characteristic of glassy dynamics.",
        typical="Approximately Maxwell-Boltzmann (3D Gaussian magnitude) for diffusive motion; fat tail at large dr in glassy systems.",
        watch="Bin width affects shape interpretation; the plugin uses 5 * d_NN as the maximum bin edge by default.",
        refs="[vanHove1954, Angelini+2011]",
    ),
    "F_s(q*, lag)": _interp(
        what="Self-intermediate scattering function F_s(q, t) = <j_0(q |dr|)> evaluated at the cage-scale wavevector q* = 2 pi / d_NN. Rotationally averaged using the spherical Bessel j_0.",
        how="Decays from 1 at lag 0 toward 0 at long lag. A plateau (slow decay) indicates trapping in cages -- the tissue is glassy. Smooth exponential-like decay indicates liquid-like dynamics.",
        typical="Exponential decay with timescale tau_alpha (set by F_s = 1/e). Plateau height up to ~0.7 for strongly caged systems.",
        watch="The choice of q* matters: q* = 2 pi / d_NN probes cage-scale dynamics; larger q probes intra-cage motion, smaller q probes long-range flow.",
        refs="[Berthier+2011, Lacevic+2003]",
    ),
    "tau_alpha_from_Fs": _interp(
        what="Alpha-relaxation time extracted from F_s(q*, tau_alpha) = 1/e.",
        how="Diverges when the tissue jams. Large tau_alpha = slow, glassy dynamics; small = fast liquid relaxation.",
        typical="A few frames for liquid tissues; tens to hundreds for glassy. NaN if F_s never crosses 1/e in the observation window.",
        watch="Window-truncation bias: if tau_alpha exceeds the observation window, the curve is flat above 1/e and the value is NaN -- interpret as 'too slow to measure' rather than 'fast'.",
        refs="[Berthier+2011]",
    ),
    "tau_alpha_from_Q": _interp(
        what="Alpha-relaxation time extracted from Q(tau_alpha) = 1/e using the self-overlap order parameter.",
        how="Real-space analog of tau_alpha_from_Fs. Should agree with tau_alpha_from_Fs to within a small factor; large disagreement suggests the cage scale a is mis-set.",
        typical="Same units as tau_alpha_from_Fs. Ratio tau_Q / tau_Fs typically in [0.5, 2].",
        watch="Depends on the cage length a = a_fraction * d_NN. If a_fraction is too small, Q is always near 0; too large and Q is always near 1.",
        refs="[Lacevic+2003]",
    ),
    "Q(a, lag)": _interp(
        what="Self-overlap order parameter Q(a, L) = <Theta(a - ||dr_i(L)||)>: fraction of cells whose displacement at lag L is smaller than a.",
        how="1 means no cell has moved beyond its cage; decays toward 0 as cells diffuse out of their cages.",
        typical="1 at lag 0; reaches 1/e at tau_alpha; approaches 0 at long lag.",
        watch="Sensitive to the cage length a; sweep a_fraction to check robustness. Q(a, L) is a step function in displacement, so single mis-tracked cells produce step-like artifacts.",
        refs="[Lacevic+2003]",
    ),
    "chi4(lag)": _interp(
        what="Four-point susceptibility chi4(L) = N * (<Q^2> - <Q>^2): the variance of the self-overlap multiplied by the number of samples.",
        how="Peaks at the relaxation time and quantifies the *number* of cooperatively rearranging cells. Larger peak = more collective dynamics.",
        typical="Peaks of order N_cells / 10 to N_cells / 2 for glassy tissues.",
        watch="Statistical noise dominates if tracks per timepoint < ~20. The peak position is more reliable than its amplitude.",
        refs="[Lacevic+2003]",
    ),
    "G4(r, lag)": _interp(
        what="Spatial four-point correlator G_4(r, L) = <delta q_i(L) delta q_j(L)> binned by pair distance ||r_i - r_j||.",
        how="Decays exponentially in r. The decay length xi_4 is the size of cooperatively rearranging regions.",
        typical="Positive at small r; should approach 0 at large r. Negative tails are usually statistical noise.",
        watch="Computed at representative lags (1, mid, max). Best signal at lags near the chi4 peak.",
        refs="[Lacevic+2003]",
    ),
    "xi4_per_lag": _interp(
        what="Dynamic heterogeneity correlation length: exponential fit G_4(r, L) = A exp(-r / xi_4(L)).",
        how="Larger xi_4 = larger cooperatively rearranging clusters. Tracks how 'cooperative' rearrangements are at each lag.",
        typical="Order of magnitude 1 - 5 cell diameters. Largest xi_4 typically occurs near the alpha-relaxation lag.",
        watch="Fit returns NaN when fewer than 3 positive samples exist or when G_4 is flat/non-decreasing. The exponential model is a heuristic; use it for trends, not absolute lengths.",
        refs="[Lacevic+2003]",
    ),
    "representative_alpha2": "alpha2 evaluated at three representative lags (1, len/3, max) for quick reference; see alpha2(lag) for full interpretation. [Berthier+2011]",
    # =====================================================================
    # Velocity field & collective motion
    # =====================================================================
    "C_v(tau)": _interp(
        what="Velocity autocorrelation C_v(tau) = <v(t) . v(t+tau)> / <|v(t)|^2>.",
        how="Equals 1 at tau=0; decays with the persistence time. Negative lobes indicate oscillatory or anti-persistent motion (e.g. rebound after collisions).",
        typical="Decays exponentially with timescale tau_p (a few frames in liquid-like tissues; tens in jammed). Negative lobes 5-15 % deep are common.",
        watch="A C_v that never decays to zero is a strong signature of stage drift or slow whole-spheroid rotation. Compare against the rigid-body-removed VAC variant.",
        refs="[Selmeczi+2005]",
    ),
    "persistence_time": _interp(
        what="tau_p = integral of C_v(tau) over tau from 0 to the first zero crossing.",
        how="Mean time before a cell forgets its direction. Larger tau_p = more directed migration.",
        typical="1 - 20 frames for actively migrating cells; close to 1 for diffusive motion.",
        watch="Sensitive to the chosen integration cutoff; if VAC has no zero crossing, the integral runs over the full lag range and tau_p may be overestimated.",
        refs="[Selmeczi+2005, Wu+2014]",
    ),
    "persistence_length": (
        "**What it measures:** L_p = <speed> * tau_p.\n\n"
        "**How to interpret:** Mean physical distance traveled before a "
        "direction reset. Useful as an absolute-units measure of "
        "directionality.\n\n"
        "**Typical range:** Microns; comparable to a few cell diameters for "
        "active migration."
    ),
    "Cvv(r)": _interp(
        what="Spatial velocity correlation Cvv(r) = <v_i . v_j>_{||r_i - r_j||=r} / <|v|^2>, binned by Euclidean pair distance.",
        how="Positive at small r means coherent flow. Decay length xi_v sets the scale of correlated motion.",
        typical="Starts at order 0.1 - 0.5 (positive coherence) and decays to ~0 at xi_v ~ a few cell diameters.",
        watch="Bulk drift inflates the small-r value uniformly. Use the rigid-body-removed coordinates to get a clean signal.",
        refs="[Angelini+2011]",
    ),
    "xi_v_correlation_length": _interp(
        what="Distance at which Cvv(r) first drops below 1/e.",
        how="Larger xi_v = longer-ranged coherent motion (collective migration). Approaching the spheroid radius means whole-tissue rotation.",
        typical="A few to ~10 cell diameters in healthy epithelium.",
        watch="Returned as NaN when Cvv never crosses 1/e (perfect coherence over the range, or no coherence at all).",
        refs="[Angelini+2011]",
    ),
    "polarization": _interp(
        what="Per-frame collective alignment P(t) = || (1/N_movers) sum_i v_hat_i ||, with denominator restricted to cells with nonzero velocity.",
        how="P = 1 for perfectly co-aligned flow, P ~ 0 for isotropic motion. Time series of P shows when bulk flow turns on / off.",
        typical="0 - 0.3 for typical liquid-like tissues; > 0.5 in directional migration episodes.",
        watch="Stage drift gives spurious P close to 1. Cross-check with apparent_drift_fraction.",
        refs="[Angelini+2011, Vicsek+1995]",
    ),
    "divergence_per_cell": _interp(
        what="Trace of the local strain-rate tensor D = (L + L^T) / 2, where L is the velocity gradient fitted from kNN.",
        how="Positive = local expansion (cells moving apart); negative = compaction (cells crowding together).",
        typical="Order 0.001 - 0.1 / frame in active tissues; near zero in jammed tissue.",
        watch="Sensitive to kNN choice; small k gives noisy gradients, large k over-smooths spatial gradients.",
        refs="[Blanchard+2009, Streichan+2018]",
    ),
    "shear_rate_per_cell": _interp(
        what="Frobenius norm of the deviatoric strain rate D - (1/3) tr(D) I.",
        how="Magnitude of pure shear independent of expansion / compaction. High = strong sliding between cells.",
        typical="Comparable in magnitude to divergence; positive-only because it's a norm.",
        watch="Always non-negative -- to test for biological significance, compare to a shuffled-velocity null model.",
        refs="[Blanchard+2009]",
    ),
    "vorticity_magnitude_per_cell": _interp(
        what="Frobenius norm of the antisymmetric vorticity tensor W = (L - L^T) / 2; equivalent to the local angular velocity magnitude (times sqrt(2)).",
        how="Non-zero values indicate rotational motion in each cell's neighbourhood. Spheroid-wide pattern indicates rigid-body rotation.",
        typical="Non-negative; same order as divergence in active tissues.",
        watch="Whole-spheroid rigid rotation produces uniform vorticity_magnitude. Use rigid_body_rotation drift mode to suppress.",
        refs="[Blanchard+2009, Streichan+2018]",
    ),
    "vorticity_z_per_cell": (
        "**What it measures:** z-component of curl(v) at each cell, "
        "computed as L[1, 2] - L[2, 1] from the velocity gradient.\n\n"
        "**How to interpret:** Signed: positive for counter-clockwise "
        "rotation viewed from +z. A non-zero spatial average implies "
        "whole-spheroid rotation about the z-axis."
    ),
    "mean_apparent_drift_fraction": "Mean over time of apparent_drift_fraction; see ``apparent_drift_fraction`` for interpretation. [Vicsek+1995]",
    # =====================================================================
    # Rearrangement
    # =====================================================================
    "t1_rate": _interp(
        what="Per-(t -> t+1) topological neighbour exchange rate: |E(t) symmetric_difference E(t+1)| / max(1, N_present(t)), where E(t) is the kNN edge set.",
        how="Spikes mark T1-like rearrangements. High baseline = active fluid; low baseline = jammed.",
        typical="0 in jammed tissues, up to ~1 / frame in actively rearranging tissues.",
        watch="Sensitive to k_neighbors: small k -> only nearest changes count, large k -> noisier. Mis-tracking flips edges artificially -- check tracking quality first.",
        refs="[Bi+2015]",
    ),
    "neighbour_survival(lag)": _interp(
        what="Fraction of t = 0 edges still present at t = lag, averaged over time origins.",
        how="Decays from 1; the half-life is a coarse rearrangement timescale. Slow decay = stable neighbour structure (jammed); fast decay = active rearrangement.",
        typical="50-80 % survival at lag = a few frames for healthy tissue; near 100 % for jammed.",
        watch="Edges are defined by kNN graph at each frame; non-monotone curves near lag = 0 indicate noisy neighbour assignment.",
        refs="[DoliwaHeuer2000]",
    ),
    # =====================================================================
    # Vertex / shape physics
    # =====================================================================
    "shape_index": _interp(
        what="Per-cell q = SA / V^(2/3) computed from segmented cell masks.",
        how="Dimensionless, scale-invariant elongation / compactness measure. q = (36 pi)^(1/3) ~ 4.84 for a sphere; higher for elongated cells.",
        typical="4.8 - 5.5 in confluent epithelium. The 3D vertex-model fluid threshold is p0_3D ~= 5.413.",
        watch="Mask quality is critical: under-segmented cells inflate SA (fake elongation); over-segmented cells deflate it. Check the per-cell volume distribution first.",
        refs="[Atia+2018, Park+2015, MerkelManning2018]",
    ),
    "shape_index_std_per_time": _interp(
        what="Standard deviation of the per-cell shape index distribution within each frame.",
        how="Width itself is a fluidization indicator: liquid-like tissues exhibit broader q distributions than jammed ones.",
        typical="0.1 - 0.4. Increases during unjamming transitions.",
        watch="Sensitive to outlier cells (debris, mis-segmented). Pair with shape_index_iqr for a robust read.",
        refs="[Atia+2018]",
    ),
    "shape_index_iqr_per_time": (
        "**What it measures:** Interquartile range of per-cell shape index "
        "per frame.\n\n"
        "**How to interpret:** Robust alternative to "
        "shape_index_std_per_time; same fluidization signature without "
        "outlier sensitivity."
    ),
    "p0_threshold": _interp(
        what="Critical 3D shape index from the Merkel-Manning vertex model, p0_3D ~= 5.413.",
        how="Cells with q above this threshold are predicted by the model to be in a fluid-like state.",
        typical="Constant 5.413; reported in the summary for traceability.",
        watch="The 2D threshold is ~3.81; do not confuse the two. p0 is a model prediction, not a hard biological law.",
        refs="[MerkelManning2018, Bi+2015]",
    ),
    "fraction_above_p0": (
        "**What it measures:** Fraction of cells whose shape index exceeds "
        "p0_threshold.\n\n"
        "**How to interpret:** Heuristic for tissue-scale unjamming: "
        ">= 0.5 leans fluid, < 0.5 leans solid.\n\n"
        "**Typical range:** 0 to 1. Many tissues sit near 0.5 during "
        "transitions."
    ),
    "jamming_classification": (
        "**What it measures:** Discrete label 'fluid' if mean shape index "
        ">= p0_threshold else 'solid'.\n\n"
        "**How to interpret:** Quick categorical summary for dashboards; "
        "always cross-check with shape_index_std_per_time + actual "
        "rearrangement metrics (t1_rate, tau_alpha)."
    ),
    "aspect_ratio": _interp(
        what="Per-cell elongation sqrt(lambda_max / lambda_min) where lambda_* are eigenvalues of the cell voxel cloud's covariance matrix.",
        how="1.0 = isotropic; large values indicate strongly anisotropic cells. Tracks how stretched cells are.",
        typical="1 - 3 in confluent epithelium; > 3 in migratory or strained tissue.",
        watch="PCA is sensitive to mask noise -- single dropout voxels inflate aspect ratio. Filter cells with very few voxels (< 10) before interpreting.",
        refs="[Atia+2018]",
    ),
    "nematic_order_S": _interp(
        what="Leading eigenvalue of the per-frame nematic Q-tensor Q_ab = <u_a u_b - delta_ab / 3>, where u is each cell's long-axis unit vector.",
        how="S = 0 = isotropic; S = 2/3 = perfectly aligned (uniaxial). Captures global directional alignment of elongated cells.",
        typical="0 - 0.3 for confluent tissue; > 0.3 indicates organised flow / pre-defect alignment.",
        watch="Requires at least 10-20 cells per frame for a stable estimate. Cells whose long axis is poorly defined (aspect ~ 1) add noise.",
        refs="[Saw+2017, Duclos+2018]",
    ),
    # =====================================================================
    # Structural / packing
    # =====================================================================
    "g(r)": _interp(
        what="Pair correlation function g(r) = (V/N^2) <pairs in [r, r+dr]> / (4 pi r^2 dr).",
        how="Liquid-like profiles peak near the nearest-neighbour distance and decay to 1; solid-like profiles show multiple sharp peaks at integer multiples of d_NN.",
        typical="Peak height 1.5 - 3 at r ~ d_NN; decays to ~1 by 3 d_NN.",
        watch="System volume estimated from per-frame bounding box; works for compact spheroids but can be biased by extreme outliers. Use the geodesic version on the sphere surface for cleaner statistics.",
        refs="[HansenMcDonald2013]",
    ),
    "Q4_per_cell": _interp(
        what="Steinhardt bond-orientational order at l = 4: per-cell Q_4 = sqrt(4 pi / 9 * sum_m |q_4m|^2).",
        how="Probes 4-fold local order. FCC ~ 0.19, BCC ~ 0.04, ICOS ~ 0, liquid: small.",
        typical="< 0.2 in disordered tissues; well-formed crystalline domains push toward FCC value.",
        watch="Requires a stable kNN graph; tissues with rapidly switching neighbours produce noisy Q_l.",
        refs="[Steinhardt+1983]",
    ),
    "Q6_per_cell": _interp(
        what="Steinhardt bond-orientational order at l = 6.",
        how="Distinguishes crystalline vs amorphous local order. FCC ~ 0.575, BCC ~ 0.510, ICOS ~ 0.663, liquid: small.",
        typical="< 0.3 in disordered tissues; > 0.4 indicates structural order.",
        watch="The signal is per-cell; report mean and distribution. Beware cells near the spheroid surface where neighbour counts drop.",
        refs="[Steinhardt+1983]",
    ),
    "local_density": _interp(
        what="Per-cell local density estimated as k / (4 pi / 3 r_k^3), where r_k is the distance to the k-th nearest neighbour.",
        how="Local concentration around each cell. Spatial gradients indicate compaction / expansion fronts.",
        typical="0.001 - 0.01 cells / um^3 for typical epithelial monolayers (in 2D-equivalent units).",
        watch="The k = 8 default mixes nearby and slightly distant cells; for spheroid surfaces the volume normalisation is approximate -- use the geodesic surface_density for a 2D-shell-aware measure.",
        refs="[HansenMcDonald2013]",
    ),
    # =====================================================================
    # Sphere geometry & filtering
    # =====================================================================
    "sphere_centre_zyx": "Per-timepoint least-squares sphere centre fitted through cell centroids, in (cz, cy, cx) micrometers. Used to derive radial distance, latitude / longitude, and tangent basis.",
    "sphere_radius": _interp(
        what="Per-timepoint sphere radius from the least-squares fit (um).",
        how="Tracking R(t) over time reveals net spheroid growth or shrinkage; pairing with N(t) lets you check whether density stays constant during growth.",
        typical="20 - 60 um for typical 3D spheroid models.",
        watch="Fit quality degrades when cells deviate from a true shell (e.g. central lumen filled with cells). The residual_rms field flags this; if rms / R > 0.5 the sphere fit is unreliable.",
        refs="[HansenMcDonald2013]",
    ),
    "distance_to_sphere": (
        "**What it measures:** Signed distance ||centroid - centre|| - "
        "radius (um). Negative = inside the fitted shell.\n\n"
        "**How to interpret:** Used by the max_off_sphere_um filter to "
        "discard cells far from the spheroid. Distribution width tracks the "
        "shell thickness."
    ),
    "max_off_sphere_um": "Outlier threshold (um) for the shell filter. 0 disables. Default 10 um.",
    "surface_density_per_time": _interp(
        what="Per-frame n_cells / (4 pi R^2) (cells / um^2).",
        how="Surface density on the spheroid shell. Constant during isotropic growth (collaborator's observation); changes during compaction or layer formation.",
        typical="0.001 - 0.01 cells / um^2 in epithelial spheroids.",
        watch="Assumes a single confluent shell; multilayered spheroids inflate the count without changing R, biasing density upward.",
        refs="[HansenMcDonald2013]",
    ),
    "volume_density_per_time": "Per-frame n_cells / (4/3 pi R^3) (cells / um^3). See surface_density_per_time for context. [HansenMcDonald2013]",
    # =====================================================================
    # Drift removal modes
    # =====================================================================
    "drift_removal_mode": (
        "Selects how bulk / global motion is removed before kinematics. "
        "Options: ``per_frame_mean`` (subtract the mean centroid per frame, "
        "default), ``rigid_body_rotation`` (Kabsch best-fit rotation between "
        "consecutive frames -- removes spheroid spinning), "
        "``reference_tracks`` (subtract mean displacement of user-listed or "
        "auto-resolved track_ids -- emulates a static fiducial bead), "
        "``none`` (no correction; useful for diagnostic comparisons)."
    ),
    "reference_track_ids": (
        "Comma-separated track_id values to treat as drift references. Used "
        "when drift_removal_mode = ``reference_tracks``. Their mean "
        "displacement at each frame is subtracted from all cells. Designed "
        "for static beads or other non-biological markers; outer-shell "
        "cells excluded by max_off_sphere_um also work."
    ),
    "predictions_csv": (
        "Optional path to a BFS2 predictions CSV (columns: ``object_id``, "
        "``predicted_class``; optional ``timepoint``, ``scene_id``). "
        "Combined with ``reference_classes`` to auto-populate "
        "reference_track_ids by joining the CSV against the tracking JSON."
    ),
    "reference_classes": (
        "Class labels (e.g. 'apoptotic, dead, debris') whose tracks should "
        "be treated as drift references. Composes with predictions_csv to "
        "auto-resolve which track_ids count as references."
    ),
    "rigid_body_rotation_axis": "Per-frame axis-angle representation of the Kabsch rigid-body fit. [Kabsch1976]",
    # =====================================================================
    # Diagnostic outputs
    # =====================================================================
    "cumulative_translation": _interp(
        what="Frame-by-frame running sum of the mean displacement of cells matched between consecutive frames.",
        how="A flat curve = no bulk drift; a coherent linear trend = stage drift or coordinated whole-spheroid translation. Use this to choose the right drift_removal_mode.",
        typical="Order 1 um cumulative drift over a full experiment in a well-aligned setup.",
        watch="Counts only cells present at both consecutive frames; rapid track turnover can bias the average.",
        refs="[Vicsek+1995]",
    ),
    "apparent_drift_fraction": _interp(
        what="Per-frame ||sum_i v_i(t)|| / sum_i ||v_i(t)||.",
        how="1.0 = perfectly coherent translation (everyone moving the same way); 0 = no net flow. Quick scalar overlay for the cumulative-translation diagnostic.",
        typical="< 0.2 for healthy random / collective tissues; spikes > 0.5 indicate stage drift or true bulk migration.",
        watch="Time series rather than mean; brief spikes are often biological, sustained values mean drift.",
        refs="[Vicsek+1995]",
    ),
    "distance_to_sphere_histogram": "Per-frame histogram of distance_to_sphere, stacked into a (T, n_bins) heatmap. Diagnoses cells leaving the spheroid shell over time. [HansenMcDonald2013]",
    # =====================================================================
    # Velocity PDF and VAC variants
    # =====================================================================
    "velocity_pdf": _interp(
        what="Density-normalised histogram of cell speeds across all (cell, time) rows.",
        how="The peak tracks the modal speed; the tail length tracks active outliers. Bimodal distributions hint at two cell populations (e.g. dividing vs migratory).",
        typical="Single-peaked, right-skewed shape with mode around 0.3 - 1 um / frame.",
        watch="Aggregated across time and cells; if dynamics change in time, separate per-frame PDFs are more informative.",
        refs="[Selmeczi+2005]",
    ),
    "vac_min_track_length": "Minimum frames a track must span to contribute to the long-track VAC variant; 0 disables filtering.",
    "vac_variants": (
        "**What it measures:** Four VAC curves per run -- "
        "(raw velocities, drift-removed velocities) X "
        "(all tracks, tracks longer than vac_min_track_length).\n\n"
        "**How to interpret:** If raw VAC plateaus above zero but the "
        "drift-removed variant decays cleanly, the residual was bulk "
        "motion. If long-track VAC differs substantially from all-track "
        "VAC, short tracks (often noisy / mis-tracked) are biasing the "
        "ensemble.\n\n"
        "**Reference:** [Selmeczi+2005, Berthier+2011]"
    ),
    # =====================================================================
    # Geodesic / surface-projected metrics
    # =====================================================================
    "use_geodesic": "Toggle for surface-projected metrics (geodesic Cvv / g(r) / C_long, spherical flow field). Requires fit_sphere = True.",
    "Cvv_geodesic(s)": _interp(
        what="Spatial velocity correlation Cvv(s) using geodesic distance s = R * theta instead of Euclidean.",
        how="Same physical content as Cvv(r) but on the curved sphere surface. Useful when 3D Cvv is biased by the curvature of the spheroid (cells on opposite sides of the sphere are 'close' in Euclidean sense, far on the surface).",
        typical="Decays to ~0 by s ~ a few cell diameters. Should agree with Cvv(r) at small distances.",
        watch="Requires a good sphere fit; if residual_rms / R > 0.5 the geodesic distances are meaningless.",
        refs="[Angelini+2011]",
    ),
    "g_geodesic(s)": _interp(
        what="Pair correlation g(s) using geodesic distance.",
        how="Liquid / crystalline classification on the spheroid surface itself. Ideal-gas reference uses the surface area of an annular geodesic band (2 pi R sin(s/R) ds).",
        typical="Peak at s ~ d_NN; decays to 1 at moderate s. Multiple peaks indicate crystalline ordering on the shell.",
        watch="Bins span 0 to pi R (half-circumference) -- antipodal pairs have geodesic distance pi R.",
        refs="[HansenMcDonald2013]",
    ),
    "C_long(s)": _interp(
        what="Longitudinal velocity correlation: project each cell's velocity onto the great-circle direction to its pair, then bin by geodesic distance: C_L(s) = <(v_i . e_ij)(v_j . e_ji)> / <|v|^2>.",
        how="Sensitive to extensional / compressional flow modes (positive at small s) versus rotational ones (negative). Complements scalar Cvv which mixes parallel and perpendicular.",
        typical="Starts positive (~0.1 - 0.4), decays to zero with the same scale as Cvv.",
        watch="The sign convention here is parallel co-flow gives positive C_L; check this against the underlying flow field if results disagree with Cvv.",
        refs="[Angelini+2011]",
    ),
    "spherical_flow_field": _interp(
        what="Time-averaged tangent flow on a regular (latitude, longitude) grid: per-bin v_lat, v_lon, magnitude, and direction angle.",
        how="Spatial map of where on the sphere flow is fast / slow / aligned. Persistent vortices appear as ring patterns; bulk flow as uniform colour.",
        typical="Smooth fields in healthy tissue; sharp features often indicate sphere-fit errors.",
        watch="Strongly biased by sphere fit residuals -- mis-fit spheres produce phantom tangential flow. Compare against rigid-body-removed coordinates.",
        refs="[Streichan+2018]",
    ),
    "velocity_orientation_correlation": _interp(
        what="<cos theta_ij>(s): magnitude-free alignment correlation binned by separation.",
        how="Removes velocity-magnitude weighting from Cvv. Pure alignment (regardless of speed) = 1; isotropic orientations = 0; anti-aligned = -1.",
        typical="Decays from ~0.3 - 0.6 at small r to ~0 at xi_v.",
        watch="Sensitive to short tracks where centred-difference velocity is poorly defined. Filter to long tracks for cleaner signal.",
        refs="[Vicsek+1995]",
    ),
    # =====================================================================
    # Helmholtz decomposition of tangent flow
    # =====================================================================
    "tangent_divergence": _interp(
        what="Surface divergence of the time-averaged tangent flow on the (lat, lon) grid: (1/(R cos lat)) d v_lon / d lon + (1/R) d v_lat / d lat - (tan lat / R) v_lat.",
        how="Positive = local expansion on the surface; negative = compaction. Connects to morphogenesis: extension front has positive divergence ahead, negative behind.",
        typical="Order 1e-3 - 1e-1 / frame in active tissues; near zero in jammed tissues.",
        watch="Geometric singularity at the poles (cos lat -> 0); the kernel masks |cos lat| < 1e-3.",
        refs="[Helmholtz1858, Streichan+2018]",
    ),
    "tangent_curl": _interp(
        what="Surface curl (z-component) of the time-averaged tangent flow on the (lat, lon) grid.",
        how="Non-zero values indicate rotational flow on the sphere surface. Pure rigid-body rotation produces uniform curl.",
        typical="Same magnitude as divergence in active tissues.",
        watch="Helps separate rotational artifacts from extensional biological motion: predominantly curl => suspect rigid-body rotation; predominantly divergence => suspect biological extension.",
        refs="[Helmholtz1858]",
    ),
    "tangent_divergence_rms": "Root-mean-square of the surface divergence over the grid; single-scalar summary. [Streichan+2018]",
    "tangent_curl_rms": "Root-mean-square of the surface curl over the grid; single-scalar summary. [Helmholtz1858]",
    # =====================================================================
    # Spheroid eccentricity
    # =====================================================================
    "spheroid_eccentricity": _interp(
        what="Per-frame eccentricity of the cell cloud from PCA: sqrt(1 - lambda3 / lambda1) with descending eigenvalues of the centroid covariance.",
        how="0 = isotropic (sphere); 1 = needle-like. Tracks anisotropic growth or deformation.",
        typical="0.1 - 0.4 for spheroids; rising eccentricity over time indicates lopsided growth or attachment artifacts.",
        watch="Sensitive to outlier cells far from the bulk; pair with the outlier filter for stable estimates. Needs at least ~100 cells for stable eigenvalue ratios.",
        refs="[HansenMcDonald2013]",
    ),
    "mean_eccentricity": "Mean over time of spheroid_eccentricity; single-scalar summary. [HansenMcDonald2013]",
    "mean_sphere_radius": "Mean over time of sphere_radius. [HansenMcDonald2013]",
    "mean_surface_density": "Mean over time of surface_density_per_time. [HansenMcDonald2013]",
    "mean_volume_density": "Mean over time of volume_density_per_time. [HansenMcDonald2013]",
}


__all__ = ["METRIC_DEFINITIONS", "REFERENCES"]
