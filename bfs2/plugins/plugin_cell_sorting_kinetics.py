"""
BFS2 Plugin: Cell Sorting Kinetics.

Quantifies cadherin-mediated cell sorting dynamics in 3D spheroids by
computing sorting metrics over time from tracked + classified cells.

Metrics computed per timepoint:
    - **Sorting Index**: S(t) = 1 - (H_observed / H_random), where H is the
      fraction of heterotypic contacts. S=0 is random, S=1 is fully sorted.
    - **Largest Cluster Fraction**: For each cell type, fraction of cells in
      the largest connected component of same-type neighbors.
    - **Number of Clusters**: Connected components of same-type neighbors.
    - **Mean Cluster Size**: Average cells per same-type cluster.
    - **Moran's I**: Spatial autocorrelation of cell type on the neighbor graph,
      with z-score for significance.

Naming convention:
    - File: ``plugin_cell_sorting_kinetics.py``
    - Class: ``CellSortingKineticsPlugin``
    - Name: ``"Cell Sorting Kinetics"``

Copy this file into your project's ``plugins/`` directory to use it.
See docs/PLUGINS.md for full documentation.
"""

from __future__ import annotations

import csv
import logging
from pathlib import Path
from typing import Any

import numpy as np

from bfs2.plugins.base import BFS2Plugin, PluginResult, PluginWidget
from bfs2.utils.xp import HAS_CUPY, asnumpy, get_array_module

logger = logging.getLogger(__name__)


class CellSortingKineticsPlugin(BFS2Plugin):
    """Quantify cell sorting kinetics in 3D spheroid timelapse data.

    Reads classification predictions and feature centroids, builds a
    distance-threshold neighbor graph per timepoint, and computes
    sorting metrics including the heterotypic interface index, cluster
    statistics, and Moran's I spatial autocorrelation.
    """

    name = "Cell Sorting Kinetics"
    output_slug = "cell_sorting_kinetics"
    description = (
        "Compute sorting index, cluster metrics, and Moran's I spatial "
        "autocorrelation over time from tracked + classified cells. "
        "Quantifies cadherin-mediated cell sorting dynamics in 3D spheroids."
    )
    version = "1.1.0"
    author = "BFS2 Team"

    def get_widgets(self) -> list[PluginWidget]:
        return [
            PluginWidget(
                key="classification_file",
                label="Classification CSV",
                widget_type="file_path",
                default="",
                help=(
                    "Path to classification predictions CSV. "
                    "Expected columns: object_id, timepoint, predicted_class, confidence. "
                    "Relative paths resolved from project root."
                ),
            ),
            PluginWidget(
                key="features_file",
                label="Features CSV/Parquet",
                widget_type="file_path",
                default="",
                help=(
                    "Path to features file with centroid columns "
                    "(gpu_centroid_x/y/z or centroid_x/y/z). "
                    "Relative paths resolved from project root."
                ),
            ),
            PluginWidget(
                key="neighbor_distance",
                label="Neighbor Distance (coordinate units)",
                widget_type="slider",
                default=30.0,
                min_value=5.0,
                max_value=200.0,
                step=5.0,
                help="Micrometers with a complete gpu_centroid_*_um triplet; otherwise voxel coordinates. See output coordinate_units.",
            ),
            PluginWidget(
                key="min_probability",
                label="Min Classification Confidence",
                widget_type="slider",
                default=0.5,
                min_value=0.0,
                max_value=1.0,
                step=0.05,
                help="Exclude cells with classification confidence below this",
            ),
            PluginWidget(
                key="n_permutations",
                label="Permutations for H_random",
                widget_type="number_input",
                default=100,
                min_value=10,
                max_value=10000,
                step=10,
                help="Random label permutations for estimating H_random in sorting index",
            ),
            PluginWidget(
                key="class_a",
                label="Class A Name",
                widget_type="text_input",
                default="",
                help=(
                    "Name of cell type A (must match predicted_class). "
                    "Leave empty to auto-detect the two most frequent classes."
                ),
            ),
            PluginWidget(
                key="class_b",
                label="Class B Name",
                widget_type="text_input",
                default="",
                help=(
                    "Name of cell type B (must match predicted_class). "
                    "Leave empty to auto-detect the two most frequent classes."
                ),
            ),
            PluginWidget(
                key="use_gpu",
                label="Use GPU (CuPy)",
                widget_type="checkbox",
                default=True,
                help="GPU-accelerate distance computation and permutation tests",
            ),
            # --- Output & Visualization ---
            PluginWidget(
                key="output_mode",
                label="Output Mode",
                widget_type="selectbox",
                default="CSV + Graphs",
                options=["CSV Only", "CSV + Graphs"],
                help="CSV Only saves metrics table; CSV + Graphs also generates figures",
            ),
            PluginWidget(
                key="graph_sorting_index",
                label="Plot: Sorting Index vs Time",
                widget_type="checkbox",
                default=True,
                help="Line plot of sorting index S(t) over timepoints",
            ),
            PluginWidget(
                key="graph_cluster_metrics",
                label="Plot: Cluster Metrics vs Time",
                widget_type="checkbox",
                default=True,
                help="Number of clusters and largest cluster fraction per cell type",
            ),
            PluginWidget(
                key="graph_morans_i",
                label="Plot: Moran's I vs Time",
                widget_type="checkbox",
                default=True,
                help="Spatial autocorrelation with significance z-score",
            ),
            PluginWidget(
                key="graph_cell_counts",
                label="Plot: Cell Counts vs Time",
                widget_type="checkbox",
                default=True,
                help="Population dynamics of each cell type over time",
            ),
            PluginWidget(
                key="graph_dashboard",
                label="Plot: Combined Dashboard",
                widget_type="checkbox",
                default=True,
                help="All-in-one 2x2 multi-panel overview figure",
            ),
            PluginWidget(
                key="figure_dpi",
                label="Figure DPI",
                widget_type="selectbox",
                default="150",
                options=["72", "150", "300"],
                help="Resolution: 72 (screen), 150 (default), 300 (publication)",
            ),
        ]

    def validate_inputs(
        self,
        params: dict[str, Any],
        input_images: dict[str, Path],
    ) -> str | None:
        if not params.get("classification_file", "").strip():
            return "Classification CSV path is required"
        if not params.get("features_file", "").strip():
            return "Features CSV/Parquet path is required"
        return None

    def run(
        self,
        params: dict[str, Any],
        project_root: Path,
        input_images: dict[str, Path],
    ) -> PluginResult:
        neighbor_distance = float(params["neighbor_distance"])
        min_probability = float(params["min_probability"])
        n_permutations = int(params["n_permutations"])
        class_a = params.get("class_a", "").strip()
        class_b = params.get("class_b", "").strip()
        use_gpu = bool(params.get("use_gpu", True)) and HAS_CUPY

        # Resolve file paths (relative to project root)
        classification_path = _resolve_path(params["classification_file"], project_root)
        features_path = _resolve_path(params["features_file"], project_root)

        # Load and merge data
        try:
            merged_df, class_a, class_b = _load_and_merge(
                classification_path,
                features_path,
                min_probability,
                class_a,
                class_b,
            )
        except Exception as exc:
            return PluginResult(success=False, error_message=str(exc))

        # Process each timepoint
        timepoints = sorted(merged_df["timepoint"].unique())
        results_rows: list[dict[str, Any]] = []

        for tp in timepoints:
            tp_df = merged_df[merged_df["timepoint"] == tp]
            centroids = tp_df[["cz", "cy", "cx"]].values.astype(np.float32)
            labels = (tp_df["predicted_class"].values == class_b).astype(np.int32)

            n_a = int(np.sum(labels == 0))
            n_b = int(np.sum(labels == 1))

            if len(centroids) < 2:
                logger.warning("Timepoint %s: fewer than 2 cells, skipping", tp)
                continue

            # Build neighbor graph
            adjacency = _build_neighbor_graph(centroids, neighbor_distance, use_gpu)
            n_edges = int(np.sum(np.triu(adjacency, k=1)))

            if n_edges == 0:
                logger.warning(
                    "Timepoint %s: no neighbors at distance %.1f",
                    tp,
                    neighbor_distance,
                )

            # Compute all metrics
            sorting_index = _compute_sorting_index(adjacency, labels, n_permutations, use_gpu)
            cluster_metrics = _compute_cluster_metrics(adjacency, labels)
            morans_i, morans_z = _compute_morans_i(adjacency, labels, use_gpu)

            results_rows.append(
                {
                    "timepoint": int(tp),
                    "coordinate_units": merged_df.attrs["coordinate_units"],
                    "neighbor_distance": neighbor_distance,
                    "n_cells_total": len(tp_df),
                    "n_cells_A": n_a,
                    "n_cells_B": n_b,
                    "n_edges": n_edges,
                    "sorting_index": round(sorting_index, 6),
                    "largest_cluster_frac_A": round(cluster_metrics["largest_cluster_frac_A"], 6),
                    "largest_cluster_frac_B": round(cluster_metrics["largest_cluster_frac_B"], 6),
                    "n_clusters_A": cluster_metrics["n_clusters_A"],
                    "n_clusters_B": cluster_metrics["n_clusters_B"],
                    "mean_cluster_size_A": round(cluster_metrics["mean_cluster_size_A"], 4),
                    "mean_cluster_size_B": round(cluster_metrics["mean_cluster_size_B"], 4),
                    "morans_i": round(morans_i, 6),
                    "morans_z": round(morans_z, 4),
                }
            )

        if not results_rows:
            return PluginResult(
                success=False,
                error_message="No timepoints had enough cells to analyze",
            )

        # Write output
        layout = self.output_layout(project_root)
        layout.ensure("tables")
        out_path = layout.tables / "sorting_kinetics.csv"

        fieldnames = list(results_rows[0].keys())
        with open(out_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(results_rows)

        output_paths: dict[str, Path] = {"kinetics_csv": out_path}

        # Generate figures if requested
        output_mode = params.get("output_mode", "CSV + Graphs")
        if output_mode != "CSV Only":
            dpi = int(params.get("figure_dpi", "150"))
            enabled = {
                "sorting_index": bool(params.get("graph_sorting_index", True)),
                "cluster_metrics": bool(params.get("graph_cluster_metrics", True)),
                "morans_i": bool(params.get("graph_morans_i", True)),
                "cell_counts": bool(params.get("graph_cell_counts", True)),
                "dashboard": bool(params.get("graph_dashboard", True)),
            }
            layout.ensure("plots")
            fig_paths = _generate_figures(results_rows, class_a, class_b, enabled, dpi, layout.plots)
            output_paths.update(fig_paths)

        # Summary for UI
        first = results_rows[0]
        last = results_rows[-1]
        n_figures = len(output_paths) - 1  # subtract CSV

        return PluginResult(
            success=True,
            output_paths=output_paths,
            summary={
                "timepoints_analyzed": len(results_rows),
                "class_A": class_a,
                "class_B": class_b,
                "sorting_index_start": first["sorting_index"],
                "sorting_index_end": last["sorting_index"],
                "gpu_used": use_gpu,
                "coordinate_units": merged_df.attrs["coordinate_units"],
                "figures_generated": n_figures,
                "output_dir": str(layout.root),
            },
        )


# ============================================================================
# Helper Functions
# ============================================================================


def _resolve_path(path_str: str, project_root: Path) -> Path:
    """Resolve a file path, treating relative paths as relative to project root."""
    p = Path(path_str.strip())
    if not p.is_absolute():
        p = project_root / p
    return p


def _load_and_merge(
    classification_path: Path,
    features_path: Path,
    min_probability: float,
    class_a: str,
    class_b: str,
) -> tuple[Any, str, str]:
    """Load classification and feature data, merge on (object_id, timepoint).

    Returns:
        (merged_df, resolved_class_a, resolved_class_b)
    """
    import pandas as pd

    # Load classification
    if not classification_path.exists():
        raise FileNotFoundError(f"Classification file not found: {classification_path}")

    cls_df = pd.read_csv(classification_path)

    # Validate required columns
    required_cls = {"object_id", "timepoint", "predicted_class"}
    missing = required_cls - set(cls_df.columns)
    if missing:
        raise ValueError(f"Classification CSV missing columns: {missing}. Found: {list(cls_df.columns)}")

    # Load features
    if not features_path.exists():
        raise FileNotFoundError(f"Features file not found: {features_path}")

    if features_path.suffix == ".parquet":
        feat_df = pd.read_parquet(features_path)
    else:
        feat_df = pd.read_csv(features_path)

    # A recipe run is one field of view and one mask compartment. Repeated IDs
    # would multiply rows in a many-to-many join and create false neighbors.
    merge_cols = ["object_id", "timepoint"]
    for name, frame in (("Classification", cls_df), ("Features", feat_df)):
        missing = set(merge_cols) - set(frame.columns)
        if missing:
            raise ValueError(f"{name} table missing join columns: {sorted(missing)}")
        if frame[merge_cols].isna().any().any() or frame.duplicated(merge_cols).any():
            raise ValueError(
                f"{name} must have unique nonempty (object_id, timepoint) keys; select one scene and mask compartment"
            )
        for scene_column in ("scene", "scene_id", "scene_path", "file_stem"):
            if scene_column in frame and frame[scene_column].nunique(dropna=False) > 1:
                raise ValueError(f"{name} contains multiple scenes; select one scene before sorting")

    for scene_column in ("scene", "scene_id", "scene_path", "file_stem"):
        if scene_column in cls_df and scene_column in feat_df:
            if set(cls_df[scene_column].dropna()) != set(feat_df[scene_column].dropna()):
                raise ValueError(f"Classification and features identify different scenes in {scene_column}")

    # Choose a complete coordinate family: mixing calibrated X/Y with voxel Z
    # silently changes which cells are neighbors.
    coordinate_units = "voxels"
    for template, units in (("gpu_centroid_{}_um", "um"), ("gpu_centroid_{}", "voxels"), ("centroid_{}", "voxels")):
        columns = [template.format(axis) for axis in ("z", "y", "x")]
        if all(column in feat_df for column in columns):
            coordinate_units = units
            centroid_map = dict(zip(columns, ("cz", "cy", "cx"), strict=True))
            break
    else:
        raise ValueError(
            "Features file missing centroid column triplet; provide all Z/Y/X columns in the same coordinate units"
        )
    feat_df = feat_df.rename(columns=centroid_map)
    if not np.isfinite(feat_df[["cz", "cy", "cx"]].to_numpy(dtype=float)).all():
        raise ValueError("Centroid coordinates must be finite")
    merged = pd.merge(
        cls_df,
        feat_df[merge_cols + ["cz", "cy", "cx"]],
        on=merge_cols,
        how="inner",
        validate="one_to_one",
    )
    if len(merged) != len(cls_df):
        raise ValueError(
            "Some classified objects have no matching feature row; use predictions and features from the same masks"
        )
    merged.attrs["coordinate_units"] = coordinate_units

    if len(merged) == 0:
        raise ValueError(
            "No rows after merging classification and features. "
            "Check that object_id and timepoint columns match between files."
        )

    # Filter by confidence
    if "confidence" in merged.columns and min_probability > 0:
        merged = merged[merged["confidence"] >= min_probability]

    # Filter out "uncertain" predictions
    merged = merged[merged["predicted_class"] != "uncertain"]

    if len(merged) == 0:
        raise ValueError(f"No cells remaining after filtering (min_probability={min_probability})")

    # Auto-detect classes if not provided
    class_counts = merged["predicted_class"].value_counts()
    if not class_a or not class_b:
        if len(class_counts) < 2:
            raise ValueError(f"Need at least 2 cell classes, found: {list(class_counts.index)}")
        top_two = class_counts.index[:2].tolist()
        class_a = class_a or top_two[0]
        class_b = class_b or top_two[1]

    if class_a == class_b or class_a not in class_counts or class_b not in class_counts:
        raise ValueError("Choose two distinct classes present after confidence filtering")

    # Filter to only the two classes of interest
    merged = merged[merged["predicted_class"].isin([class_a, class_b])]

    if len(merged) == 0:
        raise ValueError(
            f"No cells with classes '{class_a}' or '{class_b}'. Available classes: {list(class_counts.index)}"
        )

    logger.info(
        "Loaded %d cells across %d timepoints (class_A=%s: %d, class_B=%s: %d)",
        len(merged),
        merged["timepoint"].nunique(),
        class_a,
        int((merged["predicted_class"] == class_a).sum()),
        class_b,
        int((merged["predicted_class"] == class_b).sum()),
    )

    return merged, class_a, class_b


def _build_neighbor_graph(
    centroids: np.ndarray,
    distance_threshold: float,
    use_gpu: bool,
) -> np.ndarray:
    """Build boolean adjacency matrix from centroid distance threshold.

    Uses GPU-accelerated pairwise distance when available.

    Args:
        centroids: (N, 3) array of (z, y, x) coordinates.
        distance_threshold: Max distance for two cells to be neighbors.
        use_gpu: Whether to use CuPy.

    Returns:
        (N, N) boolean adjacency matrix. Diagonal is False.
    """
    xp = get_array_module("gpu" if use_gpu else "cpu")
    coords = xp.asarray(centroids, dtype=xp.float32)

    # Pairwise squared Euclidean distance via broadcasting
    # diff[i,j,k] = coords[i,k] - coords[j,k]
    diff = coords[:, None, :] - coords[None, :, :]  # (N, N, 3)
    dist_sq = xp.sum(diff * diff, axis=2)  # (N, N)
    threshold_sq = xp.float32(distance_threshold**2)

    adjacency = dist_sq <= threshold_sq
    # Remove self-connections
    xp.fill_diagonal(adjacency, False)

    return asnumpy(adjacency)


def _compute_sorting_index(
    adjacency: np.ndarray,
    labels: np.ndarray,
    n_permutations: int,
    use_gpu: bool,
) -> float:
    """Compute sorting index S(t) = 1 - (H_observed / H_random).

    H = fraction of heterotypic (cross-type) contacts in the neighbor graph.
    H_random is estimated by averaging H over random label permutations.

    Args:
        adjacency: (N, N) boolean adjacency matrix.
        labels: (N,) binary labels (0 = class A, 1 = class B).
        n_permutations: Number of random permutations for H_random.
        use_gpu: Whether to use CuPy.

    Returns:
        Sorting index in [0, 1]. 0 = random mixing, 1 = fully sorted.
    """
    xp = get_array_module("gpu" if use_gpu else "cpu")
    adj = xp.asarray(adjacency)
    labs = xp.asarray(labels)

    # Get upper-triangle edge indices (count each edge once)
    i_idx, j_idx = xp.nonzero(xp.triu(adj, k=1))
    n_edges = len(i_idx)

    if n_edges == 0:
        return 0.0

    # H_observed: fraction of edges connecting different cell types
    heterotypic_obs = xp.sum(labs[i_idx] != labs[j_idx])
    h_observed = float(asnumpy(heterotypic_obs)) / n_edges

    # H_random: average heterotypic fraction over random label permutations
    n_cells = len(labs)
    h_random_sum = 0.0

    for _ in range(n_permutations):
        perm_idx = xp.random.permutation(n_cells)
        shuffled = labs[perm_idx]
        h_perm = xp.sum(shuffled[i_idx] != shuffled[j_idx])
        h_random_sum += float(asnumpy(h_perm))

    h_random = h_random_sum / (n_permutations * n_edges)

    if h_random < 1e-10:
        return 0.0

    sorting_index = 1.0 - (h_observed / h_random)
    return float(max(0.0, min(1.0, sorting_index)))


def _compute_cluster_metrics(
    adjacency: np.ndarray,
    labels: np.ndarray,
) -> dict[str, float]:
    """Compute cluster metrics per cell type via connected components.

    For each cell type, extracts the subgraph of same-type neighbors
    and finds connected components using scipy sparse graph algorithms.

    Returns:
        Dict with keys: largest_cluster_frac_A/B, n_clusters_A/B,
        mean_cluster_size_A/B.
    """
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    results: dict[str, float] = {}

    for type_val, suffix in [(0, "A"), (1, "B")]:
        mask = labels == type_val
        n_type = int(np.sum(mask))

        if n_type == 0:
            results[f"largest_cluster_frac_{suffix}"] = 0.0
            results[f"n_clusters_{suffix}"] = 0
            results[f"mean_cluster_size_{suffix}"] = 0.0
            continue

        # Extract subgraph of same-type cells
        idx = np.where(mask)[0]
        sub_adj = adjacency[np.ix_(idx, idx)]

        # Find connected components
        sparse_adj = csr_matrix(sub_adj.astype(np.int8))
        n_components, comp_labels = connected_components(sparse_adj, directed=False)

        # Cluster sizes
        _, counts = np.unique(comp_labels, return_counts=True)
        largest = int(np.max(counts))

        results[f"largest_cluster_frac_{suffix}"] = largest / n_type
        results[f"n_clusters_{suffix}"] = int(n_components)
        results[f"mean_cluster_size_{suffix}"] = float(np.mean(counts))

    return results


def _compute_morans_i(
    adjacency: np.ndarray,
    labels: np.ndarray,
    use_gpu: bool,
) -> tuple[float, float]:
    """Compute Moran's I spatial autocorrelation and z-score.

    Uses binary cell-type label on the neighbor graph. Positive I indicates
    spatial clustering (sorted), negative I indicates dispersion.

    Args:
        adjacency: (N, N) boolean adjacency matrix.
        labels: (N,) binary labels (0 or 1).
        use_gpu: Whether to use CuPy.

    Returns:
        (morans_i, z_score) tuple.
    """
    xp = get_array_module("gpu" if use_gpu else "cpu")
    w = xp.asarray(adjacency, dtype=xp.float64)
    x = xp.asarray(labels, dtype=xp.float64)

    n = len(x)
    if n < 3:
        return 0.0, 0.0

    x_bar = xp.mean(x)
    z = x - x_bar  # deviations from mean

    W = xp.sum(w)
    W_val = float(asnumpy(W))
    if W_val < 1e-10:
        return 0.0, 0.0

    # Moran's I = (N / W) * (z^T W z) / (z^T z)
    numerator = xp.sum(w * xp.outer(z, z))
    denominator = xp.sum(z * z)
    denom_val = float(asnumpy(denominator))

    if denom_val < 1e-10:
        return 0.0, 0.0

    morans_i = (n / W) * (numerator / denominator)
    I_val = float(asnumpy(morans_i))

    # Expected value under null hypothesis
    E_I = -1.0 / (n - 1)

    # Variance under randomization assumption
    w_sym = w + w.T
    S1 = float(asnumpy(xp.sum(w_sym**2))) / 2.0
    row_col_sums = xp.sum(w, axis=0) + xp.sum(w, axis=1)
    S2 = float(asnumpy(xp.sum(row_col_sums**2)))

    m2 = denom_val / n
    m4 = float(asnumpy(xp.sum(z**4))) / n

    if m2 < 1e-10:
        return I_val, 0.0

    b2 = m4 / (m2**2)  # kurtosis

    A = n * ((n**2 - 3 * n + 3) * S1 - n * S2 + 3 * W_val**2)
    B = b2 * ((n**2 - n) * S1 - 2 * n * S2 + 6 * W_val**2)
    C = (n - 1) * (n - 2) * (n - 3) * W_val**2

    if abs(C) < 1e-10:
        return I_val, 0.0

    Var_I = (A - B) / C - E_I**2

    if Var_I <= 0:
        return I_val, 0.0

    z_score = (I_val - E_I) / (Var_I**0.5)

    return I_val, z_score


# ============================================================================
# Visualization Functions
# ============================================================================

# Consistent colors: class A = blue, class B = orange
_COLOR_A = "#1f77b4"
_COLOR_B = "#ff7f0e"


def _generate_figures(
    results_rows: list[dict[str, Any]],
    class_a: str,
    class_b: str,
    enabled: dict[str, bool],
    dpi: int,
    output_dir: Path,
) -> dict[str, Path]:
    """Generate enabled figures and return map of name to file path."""
    import matplotlib

    matplotlib.use("Agg")

    paths: dict[str, Path] = {}

    if enabled.get("sorting_index"):
        p = output_dir / "sorting_index_vs_time.png"
        _plot_sorting_index(results_rows, class_a, class_b, dpi, p)
        paths["sorting_index_plot"] = p

    if enabled.get("cluster_metrics"):
        p = output_dir / "cluster_metrics_vs_time.png"
        _plot_cluster_metrics(results_rows, class_a, class_b, dpi, p)
        paths["cluster_metrics_plot"] = p

    if enabled.get("morans_i"):
        p = output_dir / "morans_i_vs_time.png"
        _plot_morans_i(results_rows, class_a, class_b, dpi, p)
        paths["morans_i_plot"] = p

    if enabled.get("cell_counts"):
        p = output_dir / "cell_counts_vs_time.png"
        _plot_cell_counts(results_rows, class_a, class_b, dpi, p)
        paths["cell_counts_plot"] = p

    if enabled.get("dashboard"):
        p = output_dir / "sorting_dashboard.png"
        _plot_dashboard(results_rows, class_a, class_b, dpi, p)
        paths["dashboard"] = p

    logger.info("Generated %d figures in %s", len(paths), output_dir)
    return paths


def _plot_sorting_index(
    rows: list[dict[str, Any]],
    class_a: str,
    class_b: str,
    dpi: int,
    out_path: Path,
) -> None:
    """Line plot of Sorting Index S(t) over time."""
    import matplotlib.pyplot as plt

    tp = [r["timepoint"] for r in rows]
    si = [r["sorting_index"] for r in rows]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(tp, si, "o-", color="#2ca02c", linewidth=2, markersize=5, label="S(t)")
    ax.axhline(0, color="gray", linestyle="--", linewidth=0.8, label="Random (S=0)")
    ax.axhline(1, color="gray", linestyle=":", linewidth=0.8, label="Fully sorted (S=1)")
    ax.fill_between(tp, 0, si, alpha=0.15, color="#2ca02c")

    ax.set_xlabel("Timepoint")
    ax.set_ylabel("Sorting Index S(t)")
    ax.set_title(f"Cell Sorting Index: {class_a} vs {class_b}")
    ax.set_ylim(-0.05, 1.05)
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _plot_cluster_metrics(
    rows: list[dict[str, Any]],
    class_a: str,
    class_b: str,
    dpi: int,
    out_path: Path,
) -> None:
    """Two-panel plot: cluster counts and largest cluster fraction over time."""
    import matplotlib.pyplot as plt

    tp = [r["timepoint"] for r in rows]
    n_clust_a = [r["n_clusters_A"] for r in rows]
    n_clust_b = [r["n_clusters_B"] for r in rows]
    frac_a = [r["largest_cluster_frac_A"] for r in rows]
    frac_b = [r["largest_cluster_frac_B"] for r in rows]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 8), sharex=True)

    # Top: number of clusters
    ax1.plot(tp, n_clust_a, "o-", color=_COLOR_A, linewidth=2, markersize=5, label=class_a)
    ax1.plot(tp, n_clust_b, "s-", color=_COLOR_B, linewidth=2, markersize=5, label=class_b)
    ax1.set_ylabel("Number of Clusters")
    ax1.set_title(f"Cluster Metrics: {class_a} vs {class_b}")
    ax1.legend(loc="best")
    ax1.grid(True, alpha=0.3)

    # Bottom: largest cluster fraction
    ax2.plot(tp, frac_a, "o-", color=_COLOR_A, linewidth=2, markersize=5, label=class_a)
    ax2.plot(tp, frac_b, "s-", color=_COLOR_B, linewidth=2, markersize=5, label=class_b)
    ax2.set_xlabel("Timepoint")
    ax2.set_ylabel("Largest Cluster Fraction")
    ax2.set_ylim(-0.05, 1.05)
    ax2.legend(loc="best")
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _plot_morans_i(
    rows: list[dict[str, Any]],
    class_a: str,
    class_b: str,
    dpi: int,
    out_path: Path,
) -> None:
    """Moran's I over time with z-score significance shading."""
    import matplotlib.pyplot as plt

    tp = [r["timepoint"] for r in rows]
    mi = [r["morans_i"] for r in rows]
    mz = [r["morans_z"] for r in rows]

    fig, ax1 = plt.subplots(figsize=(8, 5))

    # Moran's I line
    ax1.plot(tp, mi, "o-", color="#9467bd", linewidth=2, markersize=5, label="Moran's I")
    ax1.axhline(0, color="gray", linestyle="--", linewidth=0.8)
    ax1.set_xlabel("Timepoint")
    ax1.set_ylabel("Moran's I", color="#9467bd")
    ax1.tick_params(axis="y", labelcolor="#9467bd")
    ax1.grid(True, alpha=0.3)

    # Z-score on secondary axis
    ax2 = ax1.twinx()
    ax2.bar(tp, mz, alpha=0.3, color="#d62728", width=0.6, label="z-score")
    ax2.axhline(1.96, color="#d62728", linestyle=":", linewidth=0.8, label="p=0.05")
    ax2.axhline(-1.96, color="#d62728", linestyle=":", linewidth=0.8)
    ax2.set_ylabel("z-score", color="#d62728")
    ax2.tick_params(axis="y", labelcolor="#d62728")

    ax1.set_title(f"Moran's I Spatial Autocorrelation: {class_a} vs {class_b}")

    # Combined legend
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="best")

    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _plot_cell_counts(
    rows: list[dict[str, Any]],
    class_a: str,
    class_b: str,
    dpi: int,
    out_path: Path,
) -> None:
    """Stacked area chart of cell populations over time."""
    import matplotlib.pyplot as plt

    tp = [r["timepoint"] for r in rows]
    n_a = [r["n_cells_A"] for r in rows]
    n_b = [r["n_cells_B"] for r in rows]
    n_total = [r["n_cells_total"] for r in rows]

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.fill_between(tp, 0, n_a, alpha=0.4, color=_COLOR_A, label=class_a)
    ax.fill_between(tp, n_a, [a + b for a, b in zip(n_a, n_b, strict=False)], alpha=0.4, color=_COLOR_B, label=class_b)
    ax.plot(tp, n_total, "k--", linewidth=1.5, label="Total")

    ax.set_xlabel("Timepoint")
    ax.set_ylabel("Cell Count")
    ax.set_title(f"Cell Populations: {class_a} vs {class_b}")
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _plot_dashboard(
    rows: list[dict[str, Any]],
    class_a: str,
    class_b: str,
    dpi: int,
    out_path: Path,
) -> None:
    """Combined 2x2 dashboard with all key metrics."""
    import matplotlib.pyplot as plt

    tp = [r["timepoint"] for r in rows]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f"Cell Sorting Dashboard: {class_a} vs {class_b}", fontsize=14, fontweight="bold")

    # Top-left: Sorting Index
    ax = axes[0, 0]
    si = [r["sorting_index"] for r in rows]
    ax.plot(tp, si, "o-", color="#2ca02c", linewidth=2, markersize=4)
    ax.fill_between(tp, 0, si, alpha=0.15, color="#2ca02c")
    ax.axhline(0, color="gray", linestyle="--", linewidth=0.8)
    ax.axhline(1, color="gray", linestyle=":", linewidth=0.8)
    ax.set_ylabel("Sorting Index S(t)")
    ax.set_title("Sorting Index")
    ax.set_ylim(-0.05, 1.05)
    ax.grid(True, alpha=0.3)

    # Top-right: Largest Cluster Fraction
    ax = axes[0, 1]
    frac_a = [r["largest_cluster_frac_A"] for r in rows]
    frac_b = [r["largest_cluster_frac_B"] for r in rows]
    ax.plot(tp, frac_a, "o-", color=_COLOR_A, linewidth=2, markersize=4, label=class_a)
    ax.plot(tp, frac_b, "s-", color=_COLOR_B, linewidth=2, markersize=4, label=class_b)
    ax.set_ylabel("Largest Cluster Fraction")
    ax.set_title("Cluster Consolidation")
    ax.set_ylim(-0.05, 1.05)
    ax.legend(loc="best", fontsize=9)
    ax.grid(True, alpha=0.3)

    # Bottom-left: Moran's I
    ax = axes[1, 0]
    mi = [r["morans_i"] for r in rows]
    mz = [r["morans_z"] for r in rows]
    ax.plot(tp, mi, "o-", color="#9467bd", linewidth=2, markersize=4, label="Moran's I")
    ax.axhline(0, color="gray", linestyle="--", linewidth=0.8)
    ax_z = ax.twinx()
    ax_z.bar(tp, mz, alpha=0.25, color="#d62728", width=0.6)
    ax_z.axhline(1.96, color="#d62728", linestyle=":", linewidth=0.8)
    ax_z.axhline(-1.96, color="#d62728", linestyle=":", linewidth=0.8)
    ax_z.set_ylabel("z-score", fontsize=9, color="#d62728")
    ax_z.tick_params(axis="y", labelsize=8, labelcolor="#d62728")
    ax.set_xlabel("Timepoint")
    ax.set_ylabel("Moran's I", color="#9467bd")
    ax.tick_params(axis="y", labelcolor="#9467bd")
    ax.set_title("Spatial Autocorrelation")
    ax.grid(True, alpha=0.3)

    # Bottom-right: Cell Counts
    ax = axes[1, 1]
    n_a = [r["n_cells_A"] for r in rows]
    n_b = [r["n_cells_B"] for r in rows]
    n_total = [r["n_cells_total"] for r in rows]
    ax.fill_between(tp, 0, n_a, alpha=0.4, color=_COLOR_A, label=class_a)
    ax.fill_between(tp, n_a, [a + b for a, b in zip(n_a, n_b, strict=False)], alpha=0.4, color=_COLOR_B, label=class_b)
    ax.plot(tp, n_total, "k--", linewidth=1.5, label="Total")
    ax.set_xlabel("Timepoint")
    ax.set_ylabel("Cell Count")
    ax.set_title("Cell Populations")
    ax.legend(loc="best", fontsize=9)
    ax.grid(True, alpha=0.3)

    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
