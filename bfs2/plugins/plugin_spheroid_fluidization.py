"""
BFS2 Plugin: Spheroid Fluidization Metrics.

Quantifies tissue "fluidization" for cells migrating within a 3D epithelium
(round acinar spheroid). Ingests tracking JSON and optional 3D labeled masks
for nuclei and cells. Computes kinematic, collective, rearrangement, and
glassy metrics with visualization.

Metrics computed:
    - **MSD / Cage-relative MSD**: Mean squared displacement with log-log
      power-law exponent alpha (sub/super-diffusive classification).
    - **Non-Gaussian parameter alpha2**: Van Hove tail deviation from Gaussian.
    - **Velocity autocorrelation**: Temporal persistence of velocity.
    - **Spatial velocity correlation**: Cvv(r) with correlation length xi_v.
    - **Polarization**: Collective alignment order parameter over time.
    - **T1-like neighbor exchange rate**: Topological rearrangement frequency.
    - **Self-overlap Q(a, dt)**: Glassy dynamics order parameter.
    - **Four-point susceptibility chi4**: Dynamic heterogeneity measure.
    - **Shape index** (optional): From cell masks if provided.

Naming convention:
    - File: ``plugin_spheroid_fluidization.py``
    - Class: ``SpheroidFluidizationPlugin``
    - Name: ``"Spheroid Fluidization Metrics"``
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial import cKDTree

from bfs2.plugins.base import BFS2Plugin, PluginResult, PluginWidget

logger = logging.getLogger(__name__)


class SpheroidFluidizationPlugin(BFS2Plugin):
    """Quantify tissue fluidization in 3D spheroid timelapse data.

    Reads tracking JSON, removes rigid-body drift, decomposes into radial
    and tangential components, and computes a standardized panel of
    kinematic, collective, rearrangement, and glassy dynamics metrics.
    """

    name = "Spheroid Fluidization Metrics"
    output_slug = "spheroid_fluidization"
    description = (
        "Compute MSD, cage-relative MSD, velocity autocorrelation, spatial "
        "velocity correlation, polarization, T1 exchange rates, overlap Q, "
        "chi4, and optional shape index from tracked 3D spheroid data."
    )
    version = "1.0.0"
    author = "BFS2 Team"

    def get_widgets(self) -> list[PluginWidget]:
        return [
            PluginWidget(
                key="tracks_json",
                label="Tracking JSON",
                widget_type="file_path",
                default="",
                help=("Path to tracking_data.json with tracks dict. Relative paths resolved from project root."),
            ),
            PluginWidget(
                key="nuclei_dir",
                label="Nuclei Masks Directory",
                widget_type="file_path",
                default="",
                help="Directory containing nuclei mask TIFFs (optional)",
            ),
            PluginWidget(
                key="nuclei_template",
                label="Nuclei Filename Template",
                widget_type="text_input",
                default="",
                help="Template with {t:02d} for timepoint, e.g. 'H2B..._T{t:02d}_tracked.tif'",
            ),
            PluginWidget(
                key="cells_dir",
                label="Cell Masks Directory",
                widget_type="file_path",
                default="",
                help="Directory containing cell label TIFFs for shape index (optional)",
            ),
            PluginWidget(
                key="cells_template",
                label="Cell Filename Template",
                widget_type="text_input",
                default="",
                help="Template with {t:02d} for timepoint, e.g. 'H2B..._T{t:02d}.tif'",
            ),
            PluginWidget(
                key="t_start",
                label="Start Timepoint",
                widget_type="number_input",
                default=1,
                min_value=0,
                max_value=10000,
                step=1,
                help="First timepoint to include (inclusive)",
            ),
            PluginWidget(
                key="t_end",
                label="End Timepoint",
                widget_type="number_input",
                default=100,
                min_value=1,
                max_value=10000,
                step=1,
                help="Last timepoint to include (inclusive, 0 = all)",
            ),
            PluginWidget(
                key="voxel_size_z",
                label="Voxel Size Z (µm)",
                widget_type="number_input",
                default=1.0,
                min_value=0.01,
                max_value=100.0,
                step=0.01,
                help="Z voxel spacing in micrometers",
            ),
            PluginWidget(
                key="voxel_size_y",
                label="Voxel Size Y (µm)",
                widget_type="number_input",
                default=1.0,
                min_value=0.01,
                max_value=100.0,
                step=0.01,
                help="Y voxel spacing in micrometers",
            ),
            PluginWidget(
                key="voxel_size_x",
                label="Voxel Size X (µm)",
                widget_type="number_input",
                default=1.0,
                min_value=0.01,
                max_value=100.0,
                step=0.01,
                help="X voxel spacing in micrometers",
            ),
            PluginWidget(
                key="k_neighbors",
                label="K Neighbors",
                widget_type="number_input",
                default=8,
                min_value=2,
                max_value=50,
                step=1,
                help="Number of nearest neighbors for neighbor graph",
            ),
            PluginWidget(
                key="a_fraction",
                label="Cage Length Fraction",
                widget_type="slider",
                default=0.3,
                min_value=0.05,
                max_value=1.0,
                step=0.05,
                help="Fraction of median NN distance for overlap parameter a",
            ),
            # --- Output & Visualization ---
            PluginWidget(
                key="output_mode",
                label="Output Mode",
                widget_type="selectbox",
                default="CSV + Graphs",
                options=["CSV Only", "CSV + Graphs"],
                help="CSV Only saves metrics; CSV + Graphs also generates figures",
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
        if not params.get("tracks_json", "").strip():
            return "Tracking JSON path is required"
        return None

    def run(
        self,
        params: dict[str, Any],
        project_root: Path,
        input_images: dict[str, Path],
    ) -> PluginResult:
        tracks_path = _resolve_path(params["tracks_json"], project_root)
        if not tracks_path.exists():
            return PluginResult(success=False, error_message=f"Tracking JSON not found: {tracks_path}")

        nuclei_dir = params.get("nuclei_dir", "").strip() or None
        nuclei_template = params.get("nuclei_template", "").strip() or None
        cells_dir = params.get("cells_dir", "").strip() or None
        cells_template = params.get("cells_template", "").strip() or None
        t_start = int(params.get("t_start", 1))
        t_end = int(params.get("t_end", 100))
        k_neighbors = int(params.get("k_neighbors", 8))
        a_fraction = float(params.get("a_fraction", 0.3))

        layout = self.output_layout(project_root)
        layout.ensure("tables", "metadata")

        try:
            results = _run_fluidization_analysis(
                tracks_path=tracks_path,
                nuclei_dir=nuclei_dir,
                nuclei_template=nuclei_template,
                cells_dir=cells_dir,
                cells_template=cells_template,
                t_start=t_start,
                t_end=t_end if t_end > 0 else None,
                k_neighbors=k_neighbors,
                a_fraction=a_fraction,
                tables_dir=layout.tables,
                metadata_dir=layout.metadata,
            )
        except Exception as exc:
            logger.exception("Fluidization analysis failed")
            return PluginResult(success=False, error_message=str(exc))

        output_paths: dict[str, Path] = {
            "tracks_csv": results["tracks_csv_path"],
            "summary_json": results["summary_json_path"],
        }
        for key, path in results.get("timeseries_csvs", {}).items():
            output_paths[key] = path

        # Generate figures if requested
        output_mode = params.get("output_mode", "CSV + Graphs")
        if output_mode != "CSV Only":
            dpi = int(params.get("figure_dpi", "150"))
            layout.ensure("plots")
            fig_paths = _generate_all_figures(results, dpi, layout.plots)
            output_paths.update(fig_paths)

        # Generate HTML report
        layout.ensure("plots")
        layout.ensure("tables")
        layout.ensure("metadata")
        report_paths = _generate_reports(layout.plots, tables_dir=layout.tables, metadata_dir=layout.metadata)
        output_paths.update(report_paths)

        summary = results.get("summary", {})
        summary["figures_generated"] = len(output_paths) - 2  # subtract csv + json
        summary["output_dir"] = str(layout.root)

        return PluginResult(
            success=True,
            output_paths=output_paths,
            summary=summary,
        )


# ============================================================================
# Helper Functions
# ============================================================================


def _resolve_path(path_str: str, project_root: Path) -> Path:
    p = Path(path_str.strip())
    if not p.is_absolute():
        p = project_root / p
    return p


# ---------------------------------------------------------------------------
# Data ingestion
# ---------------------------------------------------------------------------


def _load_tracks_json(path: Path) -> pd.DataFrame:
    with open(path) as f:
        data = json.load(f)
    rows = []
    tracks = data.get("tracks", {})
    for _tid_str, points in tracks.items():
        for p in points:
            c = p.get("centroid", [np.nan, np.nan, np.nan])
            rows.append(
                {
                    "timepoint": int(p["timepoint"]),
                    "track_id": int(p["track_id"]),
                    "x": float(c[0]),
                    "y": float(c[1]),
                    "z": float(c[2]),
                    "area": float(p.get("area", np.nan)),
                    "track_length": int(p.get("track_length", 0)),
                    "parent_id": p.get("parent_id", None),
                    "children_ids": p.get("children_ids", []),
                }
            )
    return pd.DataFrame(rows).sort_values(["track_id", "timepoint"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Drift removal and spherical decomposition
# ---------------------------------------------------------------------------


def _remove_rigid_body_motion(df: pd.DataFrame) -> pd.DataFrame:
    dfc = df.copy()
    dfc[["x_corr", "y_corr", "z_corr"]] = dfc[["x", "y", "z"]].values
    for t in range(int(dfc["timepoint"].min()), int(dfc["timepoint"].max()) + 1):
        g = dfc[dfc["timepoint"] == t]
        if len(g) == 0:
            continue
        shift = g[["x_corr", "y_corr", "z_corr"]].mean(axis=0).values
        dfc.loc[g.index, ["x_corr", "y_corr", "z_corr"]] -= shift
    return dfc


def _spherical_decompose(df: pd.DataFrame, center: np.ndarray) -> pd.DataFrame:
    X = df[["x_corr", "y_corr", "z_corr"]].values
    V = X - center[None, :]
    r = np.linalg.norm(V, axis=1)
    er = np.zeros_like(V)
    nonzero = r > 0
    er[nonzero] = (V[nonzero].T / r[nonzero]).T
    out = df.copy()
    out["r"] = r
    out[["erx", "ery", "erz"]] = er
    return out


# ---------------------------------------------------------------------------
# Neighbors
# ---------------------------------------------------------------------------


def _build_neighbors(df_t: pd.DataFrame, k: int = 8) -> dict[int, list[int]]:
    ids = df_t["track_id"].values
    X = df_t[["x_corr", "y_corr", "z_corr"]].values
    if len(X) == 0:
        return {}
    tree = cKDTree(X)
    d, idx = tree.query(X, k=min(k + 1, len(X)))
    return {int(ids[i]): [int(ids[j]) for j in idx[i][1:] if j != i] for i in range(len(ids))}


# ---------------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------------


def _logspace_lags(max_lag: int, n: int = 20) -> np.ndarray:
    if max_lag < 1:
        return np.array([], dtype=int)
    vals = np.unique(np.clip(np.round(np.logspace(0, np.log10(max_lag), n)), 1, max_lag).astype(int))
    return vals


def _central_diff(x: np.ndarray, dt: float = 1.0) -> np.ndarray:
    v = np.zeros_like(x)
    if len(x) < 2:
        return v
    v[1:-1] = (x[2:] - x[:-2]) / (2 * dt)
    v[0] = (x[1] - x[0]) / dt
    v[-1] = (x[-1] - x[-2]) / dt
    return v


def _robust_polyfit_loglog(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    mask = (x > 0) & (y > 0)
    x, y = x[mask], y[mask]
    if len(x) < 3:
        return np.nan, np.nan
    lx, ly = np.log(x), np.log(y)
    slope, intercept, _, _, _ = stats.linregress(lx, ly)
    resid = np.abs(ly - (slope * lx + intercept))
    th = np.quantile(resid, 0.95)
    keep = resid <= th
    if keep.sum() >= 3:
        lx, ly = lx[keep], ly[keep]
        slope, intercept, _, _, _ = stats.linregress(lx, ly)
    return slope, intercept


def _pairwise_dist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a2 = np.sum(a * a, axis=1, keepdims=True)
    b2 = np.sum(b * b, axis=1, keepdims=True).T
    return np.sqrt(np.maximum(a2 + b2 - 2 * a @ b.T, 0.0))


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def _compute_velocities(df: pd.DataFrame, dt: float = 1.0) -> pd.DataFrame:
    dfs = []
    for _tid, g in df.sort_values(["track_id", "timepoint"]).groupby("track_id"):
        X = g[["x_corr", "y_corr", "z_corr"]].values
        V = np.zeros_like(X) if len(g) < 2 else _central_diff(X, dt=dt)
        gg = g.copy()
        gg[["vx", "vy", "vz"]] = V
        gg["v"] = np.linalg.norm(V, axis=1)
        er = g[["erx", "ery", "erz"]].values
        vr = np.sum(V * er, axis=1)
        vt_vec = V - (vr[:, None] * er)
        vt = np.linalg.norm(vt_vec, axis=1)
        gg["vr"] = vr
        gg["vt"] = vt
        dfs.append(gg)
    return pd.concat(dfs, ignore_index=True)


def _msd(
    df: pd.DataFrame,
    lags: np.ndarray,
    use_cage: bool = False,
    neighs: dict[int, dict[int, list[int]]] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    results = []
    by_tid = {tid: g[["timepoint", "x_corr", "y_corr", "z_corr"]].values for tid, g in df.groupby("track_id")}
    time_groups = dict(df.groupby("timepoint"))
    for lag in lags:
        disps = []
        for tid, arr in by_tid.items():
            times = arr[:, 0].astype(int)
            pos = arr[:, 1:4]
            t_set = set(times)
            for t in times:
                if (t + lag) not in t_set:
                    continue
                i = np.where(times == t)[0][0]
                j = np.where(times == (t + lag))[0][0]
                d = pos[j] - pos[i]
                if use_cage and neighs is not None:
                    neigh_t = neighs.get(int(t), {})
                    ids = neigh_t.get(int(tid), [])
                    if len(ids) > 0:
                        g0 = time_groups[int(t)].set_index("track_id")
                        g1 = time_groups[int(t + lag)].set_index("track_id")
                        common = [n for n in ids if n in g0.index and n in g1.index]
                        if len(common) > 0:
                            X0 = g0.loc[common][["x_corr", "y_corr", "z_corr"]].values
                            X1 = g1.loc[common][["x_corr", "y_corr", "z_corr"]].values
                            d -= X1.mean(axis=0) - X0.mean(axis=0)
                disps.append((d * d).sum())
        results.append(np.mean(disps) if len(disps) > 0 else np.nan)
    return lags, np.array(results, dtype=float)


def _non_gaussian_parameter(df: pd.DataFrame, lag: int) -> float:
    by_tid = {tid: g[["timepoint", "x_corr", "y_corr", "z_corr"]].values for tid, g in df.groupby("track_id")}
    disps = []
    for _tid, arr in by_tid.items():
        times = arr[:, 0].astype(int)
        pos = arr[:, 1:4]
        t_set = set(times)
        for t in times:
            if (t + lag) not in t_set:
                continue
            i = np.where(times == t)[0][0]
            j = np.where(times == (t + lag))[0][0]
            d = pos[j] - pos[i]
            disps.append(float((d * d).sum()))
    if len(disps) < 3:
        return np.nan
    dr2 = np.array(disps)
    mean2 = dr2.mean()
    mean4 = (dr2**2).mean()
    return 3 * mean4 / (5 * mean2 * mean2) - 1.0


def _velocity_autocorr(df: pd.DataFrame, max_lag: int) -> tuple[np.ndarray, np.ndarray]:
    lags = np.arange(0, max_lag + 1, dtype=int)
    results = []
    by_tid = {tid: g[["timepoint", "vx", "vy", "vz", "v"]].values for tid, g in df.groupby("track_id")}
    for lag in lags:
        dots = []
        vs = []
        for _tid, arr in by_tid.items():
            times = arr[:, 0].astype(int)
            vel = arr[:, 1:4]
            speed2 = np.sum(vel * vel, axis=1)
            t_set = set(times)
            for t in times:
                if (t + lag) not in t_set:
                    continue
                i = np.where(times == t)[0][0]
                j = np.where(times == (t + lag))[0][0]
                dots.append(float(vel[i].dot(vel[j])))
                vs.append(float(speed2[i]))
        results.append(np.nan if (len(dots) < 3 or np.sum(vs) == 0) else np.nanmean(dots) / np.nanmean(vs))
    return lags, np.array(results, dtype=float)


def _spatial_velocity_correlation(df_t: pd.DataFrame, bins: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    X = df_t[["x_corr", "y_corr", "z_corr"]].values
    V = df_t[["vx", "vy", "vz"]].values
    rs = 0.5 * (bins[:-1] + bins[1:])
    if len(X) < 2:
        return rs, np.full(len(bins) - 1, np.nan)
    D = _pairwise_dist(X, X)
    VV = V @ V.T
    v2 = (V * V).sum(axis=1).mean() if len(V) > 0 else np.nan
    if not np.isfinite(v2) or v2 == 0:
        return rs, np.full(len(bins) - 1, np.nan)
    iu = np.triu_indices_from(D, k=1)
    dvals = D[iu]
    vvvals = VV[iu]
    inds = np.digitize(dvals, bins) - 1
    C = np.full(len(bins) - 1, np.nan)
    for b in range(len(C)):
        m = inds == b
        if np.any(m):
            C[b] = np.mean(vvvals[m]) / v2
    return rs, C


def _polarization(df_t: pd.DataFrame) -> float:
    V = df_t[["vx", "vy", "vz"]].values
    if len(V) == 0:
        return np.nan
    norms = np.linalg.norm(V, axis=1)
    mask = norms > 0
    if mask.sum() == 0:
        return np.nan
    vhat = (V[mask].T / norms[mask]).T
    vec = vhat.sum(axis=0)
    return float(np.linalg.norm(vec) / len(V))


def _order_parameter_Q(df: pd.DataFrame, a: float, lag: int) -> float:
    by_tid = {tid: g[["timepoint", "x_corr", "y_corr", "z_corr"]].values for tid, g in df.groupby("track_id")}
    vals = []
    for _tid, arr in by_tid.items():
        times = arr[:, 0].astype(int)
        pos = arr[:, 1:4]
        t_set = set(times)
        for t in times:
            if (t + lag) not in t_set:
                continue
            i = np.where(times == t)[0][0]
            j = np.where(times == (t + lag))[0][0]
            d = pos[j] - pos[i]
            vals.append(1.0 if np.linalg.norm(d) < a else 0.0)
    return float(np.mean(vals)) if len(vals) > 0 else np.nan


def _four_point_susceptibility(df: pd.DataFrame, a: float, lag: int) -> float:
    by_tid = {tid: g[["timepoint", "x_corr", "y_corr", "z_corr"]].values for tid, g in df.groupby("track_id")}
    qs: list[float] = []
    for _tid, arr in by_tid.items():
        times = arr[:, 0].astype(int)
        pos = arr[:, 1:4]
        t_set = set(times)
        for t in times:
            if (t + lag) not in t_set:
                continue
            i = np.where(times == t)[0][0]
            j = np.where(times == (t + lag))[0][0]
            d = pos[j] - pos[i]
            qs.append(1.0 if np.linalg.norm(d) < a else 0.0)
    if len(qs) == 0:
        return np.nan
    q = np.array(qs, dtype=float)
    return float(len(q) * (np.mean(q * q) - np.mean(q) ** 2))


def _t1_events_rate(neigh_t: dict[int, list[int]], neigh_t1: dict[int, list[int]]) -> float:
    def edges(neigh: dict[int, list[int]]) -> set[tuple[int, int]]:
        E: set[tuple[int, int]] = set()
        for i, lst in neigh.items():
            for j in lst:
                E.add((min(i, j), max(i, j)))
        return E

    E0 = edges(neigh_t)
    E1 = edges(neigh_t1)
    changed = E0.symmetric_difference(E1)
    N = max(1, len(neigh_t))
    return float(len(changed)) / float(N)


# ---------------------------------------------------------------------------
# Shape metrics (optional masks)
# ---------------------------------------------------------------------------


def _cell_shape_metrics_from_labels(lbl: np.ndarray, voxel_size: tuple[float, float, float]) -> pd.DataFrame:
    try:
        from skimage.morphology import ball, erosion
    except ImportError:
        return pd.DataFrame(columns=["label", "volume", "surface_area", "shape_index"])

    zsz, ysz, xsz = voxel_size
    labels = np.unique(lbl)
    labels = labels[labels > 0]
    results = []
    selem = ball(1)
    for lab in labels:
        m = lbl == lab
        vol_vox = int(m.sum())
        if vol_vox == 0:
            continue
        vol_um3 = vol_vox * zsz * ysz * xsz
        er = erosion(m, selem)
        boundary_vox = m & (~er)
        face_area_xy = xsz * ysz
        face_area_yz = ysz * zsz
        face_area_zx = zsz * xsz
        sa_um2 = boundary_vox.sum() * (face_area_xy + face_area_yz + face_area_zx)
        shape_index = sa_um2 / (vol_um3 ** (2.0 / 3.0)) if vol_um3 > 0 else np.nan
        results.append({"label": int(lab), "volume": vol_um3, "surface_area": sa_um2, "shape_index": shape_index})
    return pd.DataFrame(results)


# ---------------------------------------------------------------------------
# Main analysis pipeline
# ---------------------------------------------------------------------------


def _run_fluidization_analysis(
    tracks_path: Path,
    nuclei_dir: str | None,
    nuclei_template: str | None,
    cells_dir: str | None,
    cells_template: str | None,
    t_start: int,
    t_end: int | None,
    k_neighbors: int,
    a_fraction: float,
    tables_dir: Path,
    metadata_dir: Path,
) -> dict[str, Any]:
    df = _load_tracks_json(tracks_path)
    if t_start is not None:
        df = df[df["timepoint"] >= t_start]
    if t_end is not None:
        df = df[df["timepoint"] <= t_end]
    df = df.reset_index(drop=True)

    if len(df) == 0:
        raise ValueError("No tracks in the specified timepoint range")

    # Drift removal and spherical decomposition
    df_corr = _remove_rigid_body_motion(df)
    center = np.array([df_corr["x"].median(), df_corr["y"].median(), df_corr["z"].median()])
    df_corr = _spherical_decompose(df_corr, center=center)

    # Velocities
    df_vel = _compute_velocities(df_corr, dt=1.0)
    tracks_csv = tables_dir / "tracks_corrected_with_velocities.csv"
    df_vel.to_csv(tracks_csv, index=False)

    # Neighbor graph per timepoint
    neighs_by_time: dict[int, dict[int, list[int]]] = {}
    for t, g in df_vel.groupby("timepoint"):
        neighs_by_time[int(t)] = _build_neighbors(g, k=k_neighbors)

    # Characteristic length (median nearest-neighbor distance)
    nn_dists = []
    for _t, g in df_vel.groupby("timepoint"):
        X = g[["x_corr", "y_corr", "z_corr"]].values
        if len(X) < 2:
            continue
        tree = cKDTree(X)
        d, _idx = tree.query(X, k=min(2, len(X)))
        if len(d.shape) == 1:
            continue
        nn_dists.append(d[:, 1])
    median_nn = float(np.median(np.concatenate(nn_dists))) if len(nn_dists) > 0 else np.nan
    a_len = a_fraction * median_nn if np.isfinite(median_nn) else np.nan

    # MSD
    max_track_span = int(df_vel.groupby("track_id")["timepoint"].agg(lambda x: x.max() - x.min()).max())
    lags = _logspace_lags(max(1, max_track_span // 2), n=15)

    msd_lags, msd_vals = _msd(df_vel, lags)
    _, crmsd_vals = _msd(df_vel, lags, use_cage=True, neighs=neighs_by_time)
    alpha, logc = _robust_polyfit_loglog(msd_lags.astype(float), msd_vals.astype(float))

    # Non-Gaussian parameter
    rep_lags = np.unique(np.clip([1, max(1, int(len(lags) / 3)), lags[-1]], 1, lags[-1]))
    alpha2_vals = {f"L={int(lag)}": _non_gaussian_parameter(df_vel, int(lag)) for lag in rep_lags}

    # Velocity autocorrelation
    max_lag = min(int(lags[-1]), 50) if len(lags) > 0 else 10
    vac_lags, vac = _velocity_autocorr(df_vel, max_lag=max_lag)

    # Spatial velocity correlation
    if np.isfinite(median_nn) and median_nn > 0:
        bins = np.linspace(0, 10 * median_nn, 21)
    else:
        bins = np.linspace(0, 100.0, 21)

    rs_list, C_list, pol_list, t1_list = [], [], [], []
    times_sorted = sorted(df_vel["timepoint"].unique())
    for i, t in enumerate(times_sorted):
        g = df_vel[df_vel["timepoint"] == t]
        rs, C = _spatial_velocity_correlation(g, bins=bins)
        rs_list.append(rs)
        C_list.append(C)
        pol_list.append(_polarization(g))
        if (i + 1) < len(times_sorted):
            t1rate = _t1_events_rate(neighs_by_time[int(t)], neighs_by_time[int(times_sorted[i + 1])])
            t1_list.append((int(t), t1rate))

    C_stack = np.array(C_list)
    C_mean = np.nanmean(C_stack, axis=0) if C_stack.size > 0 else np.full(len(bins) - 1, np.nan)
    rs = rs_list[0] if rs_list else 0.5 * (bins[:-1] + bins[1:])

    xi_v = np.nan
    if np.any(np.isfinite(C_mean)):
        below = np.where(C_mean < 1.0 / np.e)[0]
        if len(below) > 0:
            xi_v = float(rs[below[0]])

    # Q and Chi4
    Q_curve: dict[int, float] = {}
    Chi4_curve: dict[int, float] = {}
    if np.isfinite(a_len) and a_len > 0 and len(lags) > 0:
        for lag in lags:
            Q_curve[int(lag)] = _order_parameter_Q(df_vel, a=a_len, lag=int(lag))
            Chi4_curve[int(lag)] = _four_point_susceptibility(df_vel, a=a_len, lag=int(lag))

    # Shape index (optional masks)
    shape_metrics = pd.DataFrame(columns=["label", "volume", "surface_area", "shape_index", "timepoint"])
    if cells_dir and cells_template:
        try:
            from skimage.io import imread
        except ImportError:
            imread = None
        if imread is not None:
            for t in times_sorted:
                try:
                    name = cells_template.format(t=int(t))
                except Exception:
                    continue
                fpath = os.path.join(cells_dir, name)
                if os.path.exists(fpath):
                    lbl = imread(fpath)
                    if lbl.ndim > 3:
                        lbl = lbl[..., 0]
                    dfshape = _cell_shape_metrics_from_labels(lbl, (1.0, 1.0, 1.0))
                    if len(dfshape) > 0:
                        dfshape["timepoint"] = int(t)
                        shape_metrics = pd.concat([shape_metrics, dfshape], ignore_index=True)
            if len(shape_metrics) > 0:
                shape_metrics.to_csv(tables_dir / "cell_shape_metrics.csv", index=False)

    # Summary JSON
    def _safe_float(v: Any) -> Any:
        if isinstance(v, float) and np.isfinite(v):
            return v
        return None

    summary = {
        "alpha_from_MSD": _safe_float(alpha),
        "c_from_MSD": _safe_float(float(np.exp(logc))) if np.isfinite(logc) else None,
        "median_nn_distance": _safe_float(median_nn),
        "a_length_for_Q": _safe_float(a_len),
        "xi_v_correlation_length": _safe_float(xi_v),
        "representative_alpha2": {k: _safe_float(v) for k, v in alpha2_vals.items()},
        "timepoints_analyzed": len(times_sorted),
        "total_tracks": df_vel["track_id"].nunique(),
    }
    summary_json_path = metadata_dir / "metrics_summary.json"
    with open(summary_json_path, "w") as f:
        json.dump(summary, f, indent=2)

    # Timeseries CSVs
    timeseries_csvs: dict[str, Path] = {}

    pol_csv = tables_dir / "polarization_timeseries.csv"
    pd.DataFrame({"timepoint": times_sorted[: len(pol_list)], "polarization": pol_list}).to_csv(pol_csv, index=False)
    timeseries_csvs["polarization_csv"] = pol_csv

    if len(t1_list) > 0:
        t1_csv = tables_dir / "t1_rate_timeseries.csv"
        pd.DataFrame(t1_list, columns=["timepoint", "t1_rate"]).to_csv(t1_csv, index=False)
        timeseries_csvs["t1_rate_csv"] = t1_csv

    if len(shape_metrics) > 0 and "shape_index" in shape_metrics.columns:
        si_summary = shape_metrics.groupby("timepoint")["shape_index"].agg(["mean", "median"]).reset_index()
        si_csv = tables_dir / "shape_index_summary.csv"
        si_summary.to_csv(si_csv, index=False)
        timeseries_csvs["shape_index_csv"] = si_csv

    return {
        "tracks_csv_path": tracks_csv,
        "summary_json_path": summary_json_path,
        "summary": summary,
        "timeseries_csvs": timeseries_csvs,
        # Data needed for plotting
        "msd_lags": msd_lags,
        "msd_vals": msd_vals,
        "crmsd_vals": crmsd_vals,
        "alpha2_vals": alpha2_vals,
        "vac_lags": vac_lags,
        "vac": vac,
        "rs": rs,
        "C_mean": C_mean,
        "times_sorted": times_sorted,
        "pol_list": pol_list,
        "t1_list": t1_list,
        "Q_curve": Q_curve,
        "Chi4_curve": Chi4_curve,
        "shape_metrics": shape_metrics,
    }


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------


def _save_plot(fig: Any, outpath: Path) -> None:
    fig.tight_layout()
    fig.savefig(outpath, dpi=200, bbox_inches="tight")
    import matplotlib.pyplot as plt

    plt.close(fig)


def _generate_all_figures(results: dict[str, Any], dpi: int, output_dir: Path) -> dict[str, Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    paths: dict[str, Path] = {}

    lags = results["msd_lags"]
    msd_vals = results["msd_vals"]
    crmsd_vals = results["crmsd_vals"]

    # MSD
    if len(lags) > 0:
        fig, ax = plt.subplots()
        ax.loglog(lags, msd_vals, marker="o")
        ax.set_xlabel("lag (frames)")
        ax.set_ylabel("MSD")
        ax.set_title("Mean Squared Displacement")
        p = output_dir / "msd.png"
        fig.savefig(p, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        paths["msd_plot"] = p

        fig, ax = plt.subplots()
        ax.loglog(lags, crmsd_vals, marker="o")
        ax.set_xlabel("lag (frames)")
        ax.set_ylabel("crMSD")
        ax.set_title("Cage-relative MSD")
        p = output_dir / "crmsd.png"
        fig.savefig(p, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        paths["crmsd_plot"] = p

    # Alpha2
    alpha2_vals = results["alpha2_vals"]
    if len(alpha2_vals) > 0:
        xs = np.arange(len(alpha2_vals))
        ys = np.array(list(alpha2_vals.values()), dtype=float)
        fig, ax = plt.subplots()
        ax.bar(xs, ys)
        ax.set_xticks(xs)
        ax.set_xticklabels(list(alpha2_vals.keys()), rotation=45)
        ax.set_ylabel("Non-Gaussian parameter α2")
        ax.set_title("Van Hove tails (α2)")
        p = output_dir / "alpha2.png"
        fig.savefig(p, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        paths["alpha2_plot"] = p

    # VAC
    vac_lags = results["vac_lags"]
    vac = results["vac"]
    fig, ax = plt.subplots()
    ax.plot(vac_lags, vac, marker="o")
    ax.set_xlabel("lag (frames)")
    ax.set_ylabel("C_v(τ)")
    ax.set_title("Velocity Autocorrelation")
    p = output_dir / "vel_autocorr.png"
    fig.savefig(p, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    paths["vac_plot"] = p

    # Spatial velocity correlation
    rs = results["rs"]
    C_mean = results["C_mean"]
    fig, ax = plt.subplots()
    ax.plot(rs, C_mean, marker="o")
    ax.set_xlabel("r (distance units)")
    ax.set_ylabel("Cvv(r)")
    ax.set_title("Spatial Velocity Correlation (mean over time)")
    p = output_dir / "spatial_vel_corr.png"
    fig.savefig(p, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    paths["spatial_vel_corr_plot"] = p

    # Polarization
    times_sorted = results["times_sorted"]
    pol_list = results["pol_list"]
    if len(pol_list) > 0:
        fig, ax = plt.subplots()
        ax.plot(times_sorted[: len(pol_list)], pol_list, marker="o")
        ax.set_xlabel("timepoint")
        ax.set_ylabel("Polarization P")
        ax.set_title("Polarization over time")
        p = output_dir / "polarization_over_time.png"
        fig.savefig(p, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        paths["polarization_plot"] = p

    # T1 rate
    t1_list = results["t1_list"]
    if len(t1_list) > 0:
        tt = [t for t, _ in t1_list]
        rr = [r for _, r in t1_list]
        fig, ax = plt.subplots()
        ax.plot(tt, rr, marker="o")
        ax.set_xlabel("timepoint")
        ax.set_ylabel("T1-like rate (per cell)")
        ax.set_title("Neighbor exchange rate over time")
        p = output_dir / "t1_rate_over_time.png"
        fig.savefig(p, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        paths["t1_rate_plot"] = p

    # Q and Chi4
    Q_curve = results["Q_curve"]
    Chi4_curve = results["Chi4_curve"]
    if len(Q_curve) > 0:
        Lx = np.array(sorted(Q_curve.keys()))
        Qy = np.array([Q_curve[lag] for lag in Lx], dtype=float)
        fig, ax = plt.subplots()
        ax.plot(Lx, Qy, marker="o")
        ax.set_xlabel("lag (frames)")
        ax.set_ylabel("Q(a,Δt)")
        ax.set_title("Self-overlap order parameter")
        p = output_dir / "Q_curve.png"
        fig.savefig(p, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        paths["Q_plot"] = p

    if len(Chi4_curve) > 0:
        Lx = np.array(sorted(Chi4_curve.keys()))
        Cy = np.array([Chi4_curve[lag] for lag in Lx], dtype=float)
        fig, ax = plt.subplots()
        ax.plot(Lx, Cy, marker="o")
        ax.set_xlabel("lag (frames)")
        ax.set_ylabel("χ4(Δt)")
        ax.set_title("Four-point susceptibility")
        p = output_dir / "chi4_curve.png"
        fig.savefig(p, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        paths["chi4_plot"] = p

    # Shape index
    shape_metrics = results["shape_metrics"]
    if len(shape_metrics) > 0 and "shape_index" in shape_metrics.columns:
        g = shape_metrics.groupby("timepoint")["shape_index"].agg(["mean", "median"]).reset_index()
        fig, ax = plt.subplots()
        ax.plot(g["timepoint"].values, g["mean"].values, marker="o", label="mean")
        ax.plot(g["timepoint"].values, g["median"].values, marker="o", label="median")
        ax.set_xlabel("timepoint")
        ax.set_ylabel("shape index")
        ax.set_title("Shape index over time")
        ax.legend()
        p = output_dir / "shape_index_over_time.png"
        fig.savefig(p, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        paths["shape_index_plot"] = p

    logger.info("Generated %d figures in %s", len(paths), output_dir)
    return paths


# ---------------------------------------------------------------------------
# HTML / PDF report
# ---------------------------------------------------------------------------


def _generate_reports(
    plots_dir: Path,
    tables_dir: Path | None = None,
    metadata_dir: Path | None = None,
) -> dict[str, Path]:
    import base64

    tables_dir = tables_dir if tables_dir is not None else plots_dir
    metadata_dir = metadata_dir if metadata_dir is not None else plots_dir

    summary_path = metadata_dir / "metrics_summary.json"
    plot_names = [
        "msd.png",
        "crmsd.png",
        "alpha2.png",
        "vel_autocorr.png",
        "spatial_vel_corr.png",
        "polarization_over_time.png",
        "t1_rate_over_time.png",
        "Q_curve.png",
        "chi4_curve.png",
        "shape_index_over_time.png",
    ]
    plots = [p for p in plot_names if (plots_dir / p).exists()]

    summary: dict[str, Any] = {}
    if summary_path.exists():
        with open(summary_path) as f:
            summary = json.load(f)

    # HTML
    parts = [
        "<!doctype html><html><head><meta charset='utf-8'>",
        "<title>Spheroid Fluidization Report</title>",
        "<style>body{font-family:Arial,sans-serif;max-width:960px;margin:32px auto;"
        "line-height:1.4} h1,h2{margin-top:24px} img{max-width:100%;height:auto;"
        "border:1px solid #ddd;padding:4px}</style></head><body>",
        "<h1>Spheroid Fluidization Metrics</h1><h2>Key Numbers</h2><ul>",
    ]

    def _li(k: str, v: Any) -> str:
        if v is None:
            return f"<li><b>{k}</b>: n/a</li>"
        if isinstance(v, float):
            return f"<li><b>{k}</b>: {v:.4g}</li>"
        return f"<li><b>{k}</b>: {v}</li>"

    for key in ["alpha_from_MSD", "c_from_MSD", "median_nn_distance", "a_length_for_Q", "xi_v_correlation_length"]:
        parts.append(_li(key, summary.get(key)))

    rep_a2 = summary.get("representative_alpha2", {})
    if rep_a2:
        parts.append("<li><b>representative_alpha2</b>:<ul>")
        for k, v in rep_a2.items():
            parts.append(f"<li>{k}: {'n/a' if v is None else f'{v:.4g}'}</li>")
        parts.append("</ul></li>")
    parts.append("</ul>")

    csvs = [
        "tracks_corrected_with_velocities.csv",
        "polarization_timeseries.csv",
        "t1_rate_timeseries.csv",
        "cell_shape_metrics.csv",
        "shape_index_summary.csv",
    ]
    csvs = [c for c in csvs if (tables_dir / c).exists()]
    if csvs:
        parts.append("<h2>Data Tables</h2><ul>")
        # report.html lives in plots/; tables/ is a sibling directory
        tables_rel = "../tables" if tables_dir != plots_dir else "."
        for c in csvs:
            href = f"{tables_rel}/{c}"
            parts.append(f"<li><a href='{href}' download>{c}</a></li>")
        parts.append("</ul>")

    parts.append("<h2>Figures</h2>")
    for p in plots:
        img_path = plots_dir / p
        try:
            b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
            parts.append(f"<div><h3>{p}</h3><img src='data:image/png;base64,{b64}' alt='{p}'/></div>")
        except Exception as e:
            parts.append(f"<p>Could not embed {p}: {e}</p>")
    parts.append("</body></html>")

    html_path = plots_dir / "report.html"
    html_path.write_text("\n".join(parts), encoding="utf-8")

    result: dict[str, Path] = {"report_html": html_path}

    # PDF (optional)
    if plots:
        try:
            import matplotlib.image as mpimg
            import matplotlib.pyplot as plt
            from matplotlib.backends.backend_pdf import PdfPages

            pdf_path = plots_dir / "report.pdf"
            with PdfPages(pdf_path) as pdf:
                fig, ax = plt.subplots()
                ax.axis("off")
                lines = ["Spheroid Fluidization Metrics"]
                for key in [
                    "alpha_from_MSD",
                    "c_from_MSD",
                    "median_nn_distance",
                    "a_length_for_Q",
                    "xi_v_correlation_length",
                ]:
                    v = summary.get(key)
                    lines.append(f"{key}: {'n/a' if v is None else f'{v:.4g}'}")
                ax.text(0.05, 0.95, "\n".join(lines), va="top", ha="left", wrap=True)
                pdf.savefig(fig, bbox_inches="tight")
                plt.close(fig)
                for p in plots:
                    try:
                        img = mpimg.imread(str(plots_dir / p))
                        fig, ax = plt.subplots()
                        ax.imshow(img)
                        ax.axis("off")
                        ax.set_title(p)
                        pdf.savefig(fig, bbox_inches="tight")
                        plt.close(fig)
                    except Exception:
                        pass
            result["report_pdf"] = pdf_path
        except Exception:
            logger.warning("PDF generation failed (matplotlib PdfPages unavailable)")

    return result
