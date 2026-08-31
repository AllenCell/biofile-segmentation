"""
BFS2 Plugin: Spheroid Migration Null Model (ABP on a sphere).

Generates a physics-based *null model* for cells migrating on a hollow acinar
spheroid, to compare against empirical 24-48 h tracking timelapses. Cells are
simulated as Active Brownian Particles constrained to a sphere:

    * **Steric exclusion** -- soft, finite *Hertzian* repulsion (not a stiff
      LJ ``r^-12`` core), so deformable cells tolerate small overlaps.
    * **Adhesion** -- short-ranged *Morse* attraction (not LJ's long ``r^-6``
      tail, whose liquid-gas phase separation produces the spurious
      clumps-and-voids artifact seen in naive LJ spheroid models).
    * **Migration** -- active *self-propulsion* with tunable directional
      persistence, rather than passive thermal equilibrium.

Outputs a ``(T, N, 3)`` ``(z, y, x)`` micrometer trajectory in the exact layout
consumed by the Spheroid Fluidization Metrics plugin, so the null can be scored
against real tracks with the metrics already in the repo, plus an optional
``.simularium`` file viewable at https://simularium.allencell.org.

Naming convention:
    - File: ``plugin_spheroid_null_model.py``
    - Class: ``SpheroidNullModelPlugin``
    - Name: ``"Spheroid Migration Null Model"``
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np

from bfs2.plugins._null_model_core import fit_sphere_from_tracks, simulate_abp_sphere
from bfs2.plugins._null_model_simularium import simulariumio_available, trajectory_to_simularium
from bfs2.plugins.base import BFS2Plugin, PluginArtifact, PluginResult, PluginWidget
from bfs2.types.requests import NullModelRequest, as_literal
from bfs2.types.results import ArtifactManifest, NullModelResult

logger = logging.getLogger(__name__)


def _seed_acquisition_overrides(project_root: Path) -> dict[str, float]:
    """Read voxel spacing / frame interval from processing_parameters.csv.

    Returns ``{widget_key: value}`` for ``voxel_xy_um``, ``voxel_z_um`` and
    ``frame_interval_min`` so those widgets auto-seed from acquisition metadata
    (canonical CSV keys), matching the Spheroid Fluidization plugin's behaviour.
    """
    overrides: dict[str, float] = {}
    candidates = [
        project_root / "configs" / "processing_parameters.csv",
        project_root / "processing_parameters.csv",
    ]
    csv_path = next((c for c in candidates if c.exists()), None)
    if csv_path is None:
        return overrides
    try:
        from bfs2.config.params_io import load_params_csv

        params = load_params_csv(csv_path)
    except Exception as exc:  # pragma: no cover - defensive
        logger.debug("Could not read acquisition metadata from %s: %s", csv_path, exc)
        return overrides

    def _pos(*keys: str) -> float | None:
        for key in keys:
            raw = params.get(key)
            if raw in (None, ""):
                continue
            try:
                value = float(raw)
            except (TypeError, ValueError):
                continue
            if value > 0:
                return value
        return None

    xy = _pos("voxel_xy_um", "voxel_size_xy_um")
    if xy is not None:
        overrides["voxel_xy_um"] = xy
    z = _pos("voxel_z_um", "voxel_size_z_um")
    if z is not None:
        overrides["voxel_z_um"] = z
    minutes = _pos("frame_interval_min", "time_interval_min")
    if minutes is not None:
        overrides["frame_interval_min"] = minutes
    return overrides


def _discover_tracking_json_options(project_root: Path) -> list[str]:
    """List ``tracking_data*.json`` under ``tracked/`` as project-relative paths."""
    tracked = project_root / "tracked"
    if not tracked.is_dir():
        return []
    by_dir: dict[Path, Path] = {}
    for name in ("tracking_data_filtered.json", "tracking_data.json"):
        for match in tracked.rglob(name):
            by_dir.setdefault(match.parent, match)
    matches = sorted(by_dir.values(), key=lambda p: p.stat().st_mtime, reverse=True)
    options: list[str] = []
    for p in matches:
        try:
            options.append(str(p.relative_to(project_root)))
        except ValueError:
            options.append(str(p))
    return options


def _msd_alpha(trajectory_zyx: np.ndarray) -> tuple[float, float]:
    """Return ``(msd_alpha, mean_step_speed)`` from a (T, N, 3) trajectory.

    MSD(lag) is averaged over all particles and start times (every particle is
    valid in a simulation), and ``alpha`` is the slope of a log-log linear fit;
    ``alpha ~ 1`` is diffusive, ``> 1`` super-diffusive (persistent migration),
    ``< 1`` sub-diffusive (caged). ``mean_step_speed`` is the mean per-frame
    displacement magnitude.
    """
    traj = np.asarray(trajectory_zyx, dtype=float)
    n_t = traj.shape[0]
    if n_t < 3:
        return float("nan"), float("nan")
    lags = np.arange(1, n_t)
    msd = np.empty(len(lags), dtype=float)
    for i, lag in enumerate(lags):
        disp = traj[lag:] - traj[:-lag]
        msd[i] = float((disp * disp).sum(axis=-1).mean())
    step = traj[1:] - traj[:-1]
    mean_speed = float(np.sqrt((step * step).sum(axis=-1)).mean())
    good = (msd > 0) & np.isfinite(msd)
    if good.sum() < 2:
        return float("nan"), mean_speed
    slope = np.polyfit(np.log(lags[good].astype(float)), np.log(msd[good]), 1)[0]
    return float(slope), mean_speed


def _write_tracks_csv(trajectory_zyx: np.ndarray, path: Path) -> None:
    """Write a long-form ``track_id,timepoint,z,y,x`` CSV (micrometers)."""
    traj = np.asarray(trajectory_zyx, dtype=float)
    n_t, n_n, _ = traj.shape
    lines = ["track_id,timepoint,z,y,x"]
    for t in range(n_t):
        for i in range(n_n):
            z, y, x = traj[t, i]
            lines.append(f"{i},{t},{z:.6f},{y:.6f},{x:.6f}")
    path.write_text("\n".join(lines) + "\n")


def _write_tracks_json(trajectory_zyx: np.ndarray, path: Path) -> None:
    """Write a tracking_data.json the Fluidization plugin can auto-discover.

    Emits ``centroid = (z, y, x)`` in the same micrometer units as the
    trajectory; score with the Fluidization plugin using voxel sizes 1.0.
    """
    traj = np.asarray(trajectory_zyx, dtype=float)
    n_t, n_n, _ = traj.shape
    tracks: dict[str, list[dict[str, Any]]] = {}
    for i in range(n_n):
        points = []
        for t in range(n_t):
            z, y, x = traj[t, i]
            points.append(
                {
                    "timepoint": int(t),
                    "track_id": int(i),
                    "centroid": [float(z), float(y), float(x)],
                    "area": 0.0,
                    "track_length": int(n_t),
                }
            )
        tracks[str(i)] = points
    path.write_text(json.dumps({"tracks": tracks}))


class SpheroidNullModelPlugin(BFS2Plugin):
    """Simulate an ABP-on-sphere migration null model for a spheroid timelapse."""

    name = "Spheroid Migration Null Model"
    output_slug = "spheroid_null_model"
    description = (
        "Physics-based null model for cells migrating on a hollow acinar "
        "spheroid: active Brownian particles constrained to a sphere with soft "
        "Hertzian steric exclusion, short-range Morse adhesion, and tunable "
        "self-propulsion/persistence. Emits a (T, N, 3) (z, y, x) micrometer "
        "trajectory (scored by the Spheroid Fluidization Metrics plugin) plus "
        "an optional .simularium file for simularium.allencell.org. Replaces "
        "the Lennard-Jones null whose long-range attraction causes spurious "
        "clumping and voids."
    )
    version = "0.1.0"
    author = "BFS2 Team"

    def get_widgets(self) -> list[PluginWidget]:
        """Widgets mapping 1:1 to the NullModelRequest scalar fields."""
        return [
            PluginWidget(
                key="fit_from_tracks_path",
                label="Fit sphere from tracking JSON",
                widget_type="selectbox",
                default="",
                options=[],
                help=(
                    "Optional: fit the spheroid radius, centre and cell count from "
                    "an empirical tracking_data.json. Leave blank to use the radius "
                    "and particle count set below."
                ),
            ),
            PluginWidget(
                key="n_particles",
                label="Number of cells",
                widget_type="number_input",
                default=200,
                min_value=2,
                max_value=20000,
                step=1,
                help="Particle count (overridden by the fitted median when fitting from tracks).",
            ),
            PluginWidget(
                key="radius_um",
                label="Spheroid radius (um)",
                widget_type="number_input",
                default=50.0,
                min_value=1.0,
                max_value=1000.0,
                step=1.0,
                format="%.2f",
                help="Radius of the hollow spheroid surface (ignored when fitting from tracks).",
            ),
            PluginWidget(
                key="seeding",
                label="Initial placement",
                widget_type="selectbox",
                default="fibonacci",
                options=["fibonacci", "random"],
                help="Fibonacci = near-uniform deterministic seeding; random = uniform random.",
            ),
            PluginWidget(
                key="v0_um_per_min",
                label="Self-propulsion speed (um/min)",
                widget_type="number_input",
                default=1.0,
                min_value=0.0,
                max_value=100.0,
                step=0.1,
                format="%.3f",
                help="Active crawling speed. Set 0 for a passive (no-migration) null.",
            ),
            PluginWidget(
                key="tau_min",
                label="Persistence time (min)",
                widget_type="number_input",
                default=10.0,
                min_value=0.01,
                max_value=10000.0,
                step=0.5,
                format="%.3f",
                help="Directional persistence time; rotational diffusion Dr = 1/tau.",
            ),
            PluginWidget(
                key="sigma_um",
                label="Contact diameter (um)",
                widget_type="number_input",
                default=10.0,
                min_value=0.1,
                max_value=200.0,
                step=0.5,
                format="%.3f",
                help="Hertzian contact diameter; display radius is sigma/2.",
            ),
            PluginWidget(
                key="k_rep",
                label="Repulsion stiffness",
                widget_type="number_input",
                default=10.0,
                min_value=0.0,
                max_value=100000.0,
                step=5.0,
                help=(
                    "Hertzian soft-repulsion stiffness (steric exclusion). Keep "
                    "mu*k_rep*dt*sqrt(sigma) well below sigma for a stable, "
                    "non-teleporting integrator; ~10 works for the defaults."
                ),
            ),
            PluginWidget(
                key="morse_depth",
                label="Adhesion depth",
                widget_type="number_input",
                default=1.0,
                min_value=0.0,
                max_value=1000.0,
                step=0.1,
                format="%.3f",
                help="Morse adhesion well depth D_e (0 disables cell-cell adhesion).",
            ),
            PluginWidget(
                key="morse_range_um",
                label="Adhesion range (um)",
                widget_type="number_input",
                default=3.0,
                min_value=0.1,
                max_value=100.0,
                step=0.5,
                format="%.3f",
                help="Morse tail range (a = 1/range). Keep SHORT for contact-like adhesion.",
            ),
            PluginWidget(
                key="morse_r_e_um",
                label="Adhesion equilibrium (um)",
                widget_type="number_input",
                default=10.0,
                min_value=0.1,
                max_value=200.0,
                step=0.5,
                format="%.3f",
                help="Separation of minimum adhesion energy (~ contact diameter).",
            ),
            PluginWidget(
                key="mobility_mu",
                label="Force mobility",
                widget_type="number_input",
                default=1.0,
                min_value=0.0,
                max_value=1000.0,
                step=0.1,
                format="%.3f",
                help="Overdamped mobility coefficient converting force to velocity.",
            ),
            PluginWidget(
                key="trans_noise_D",
                label="Translational diffusion",
                widget_type="number_input",
                default=0.0,
                min_value=0.0,
                max_value=1000.0,
                step=0.1,
                format="%.3f",
                help="Thermal translational diffusion (0 = active-only, athermal).",
            ),
            PluginWidget(
                key="dt_min",
                label="Timestep (min)",
                widget_type="number_input",
                default=0.1,
                min_value=0.0001,
                max_value=60.0,
                step=0.05,
                format="%.4f",
                help="Integration timestep. Reduce if particles jitter or overlap heavily.",
            ),
            PluginWidget(
                key="n_steps",
                label="Number of steps",
                widget_type="number_input",
                default=2000,
                min_value=1,
                max_value=1000000,
                step=100,
                help="Total integration steps.",
            ),
            PluginWidget(
                key="record_stride",
                label="Record every N steps",
                widget_type="number_input",
                default=10,
                min_value=1,
                max_value=100000,
                step=1,
                help="Frames recorded every this many steps (T = steps / stride).",
            ),
            PluginWidget(
                key="seed",
                label="Random seed",
                widget_type="number_input",
                default=0,
                min_value=0,
                max_value=2**31 - 1,
                step=1,
                help="Deterministic RNG seed (reproducible on CPU and GPU).",
            ),
            PluginWidget(
                key="write_simularium",
                label="Write Simularium file",
                widget_type="checkbox",
                default=True,
                help="Export a .simularium viewer file (requires the optional simulariumio package).",
            ),
            PluginWidget(
                key="frame_interval_min",
                label="Frame interval (min)",
                widget_type="number_input",
                default=1.0,
                min_value=0.001,
                max_value=1440.0,
                step=0.1,
                help="Minutes per recorded frame (Simularium / metrics time axis).",
            ),
            PluginWidget(
                key="voxel_xy_um",
                label="Voxel Size XY (um)",
                widget_type="number_input",
                default=1.0,
                min_value=0.001,
                max_value=100.0,
                step=0.001,
                format="%.3f",
                advanced=True,
                help="XY voxel spacing; scales tracking centroids to um when fitting from tracks.",
            ),
            PluginWidget(
                key="voxel_z_um",
                label="Voxel Size Z (um)",
                widget_type="number_input",
                default=1.0,
                min_value=0.001,
                max_value=100.0,
                step=0.001,
                format="%.3f",
                advanced=True,
                help="Z voxel spacing; used when fitting the sphere from tracks.",
            ),
            PluginWidget(
                key="use_gpu",
                label="Array backend",
                widget_type="selectbox",
                default="auto",
                options=["auto", "on", "off"],
                help="auto = GPU if CuPy is installed, else CPU. 'on' forces GPU, 'off' forces CPU.",
            ),
        ]

    def get_widgets_for_render(self, project_root: Path | None = None) -> list[PluginWidget]:
        """Seed voxel/frame-interval from CSV and populate the tracking-JSON picker."""
        widgets = self.get_widgets()
        if project_root is None:
            return widgets
        project_root = Path(project_root)
        overrides = _seed_acquisition_overrides(project_root)
        track_options = _discover_tracking_json_options(project_root)
        for widget in widgets:
            if widget.key in overrides:
                widget.default = overrides[widget.key]
                widget.help = f"{widget.help} (auto-seeded from processing_parameters.csv: {overrides[widget.key]:g})"
            elif widget.key == "fit_from_tracks_path":
                widget.options = [""] + track_options
        return widgets

    def _build_request(
        self,
        params: dict[str, Any],
        project_root: Path,
        output_dir: Path,
    ) -> NullModelRequest:
        """Translate widget params into a typed :class:`NullModelRequest`."""
        fit_raw = str(params.get("fit_from_tracks_path", "") or "").strip()
        fit_path: Path | None = None
        if fit_raw:
            fit_path = Path(fit_raw)
            if not fit_path.is_absolute():
                fit_path = project_root / fit_path
        return NullModelRequest(
            project_root=project_root,
            output_dir=output_dir,
            n_particles=int(params.get("n_particles", 200)),
            radius_um=float(params.get("radius_um", 50.0)),
            fit_from_tracks_path=fit_path,
            seeding=as_literal(
                str(params.get("seeding", "fibonacci")),
                (
                    "fibonacci",
                    "random",
                ),
                field="seeding",
            ),
            v0_um_per_min=float(params.get("v0_um_per_min", 1.0)),
            tau_min=float(params.get("tau_min", 10.0)),
            sigma_um=float(params.get("sigma_um", 10.0)),
            k_rep=float(params.get("k_rep", 10.0)),
            morse_depth=float(params.get("morse_depth", 1.0)),
            morse_range_um=float(params.get("morse_range_um", 3.0)),
            morse_r_e_um=float(params.get("morse_r_e_um", 10.0)),
            r_cut_um=float(params.get("r_cut_um", 0.0)),
            mobility_mu=float(params.get("mobility_mu", 1.0)),
            trans_noise_D=float(params.get("trans_noise_D", 0.0)),
            dt_min=float(params.get("dt_min", 0.1)),
            n_steps=int(params.get("n_steps", 2000)),
            record_stride=int(params.get("record_stride", 10)),
            seed=int(params.get("seed", 0)),
            use_gpu=str(params.get("use_gpu", "auto")),
            write_simularium=bool(params.get("write_simularium", True)),
            frame_interval_min=float(params.get("frame_interval_min", 1.0)),
            voxel_xy_um=float(params.get("voxel_xy_um", 1.0)),
            voxel_z_um=float(params.get("voxel_z_um", 1.0)),
        )

    def run(
        self,
        params: dict[str, Any],
        project_root: Path,
        input_images: dict[str, Path],
    ) -> PluginResult:
        """Simulate the null model and write trajectory / tracks / Simularium outputs."""
        del input_images  # not needed; inputs come from widgets
        started = time.time()
        project_root = Path(project_root)
        layout = self.output_layout(project_root)
        layout.ensure("arrays", "tables", "metadata")

        try:
            request = self._build_request(params, project_root, layout.root)
        except ValueError as exc:
            return PluginResult(success=False, error_message=str(exc))

        xp, backend_label = _resolve_backend(request.use_gpu)

        # Resolve sphere geometry: fit from tracks if requested, else use widgets.
        centre_zyx = np.zeros(3, dtype=float)
        radius_um = request.radius_um
        n_particles = request.n_particles
        fit_from_tracks = False
        if request.fit_from_tracks_path is not None:
            if not request.fit_from_tracks_path.exists():
                return PluginResult(
                    success=False,
                    error_message=f"Tracking JSON not found: {request.fit_from_tracks_path}",
                )
            try:
                centre_zyx, radius_um, median_count = fit_sphere_from_tracks(
                    request.fit_from_tracks_path,
                    voxel_zyx=(request.voxel_z_um, request.voxel_xy_um, request.voxel_xy_um),
                )
            except ValueError as exc:
                return PluginResult(success=False, error_message=str(exc))
            fit_from_tracks = True
            if int(params.get("n_particles", 200)) == 200 and median_count >= 2:
                n_particles = median_count
            logger.info(
                "Fitted sphere from %s: centre=%s radius=%.2f um, median cells=%d",
                request.fit_from_tracks_path,
                np.round(centre_zyx, 2).tolist(),
                radius_um,
                median_count,
            )

        result = simulate_abp_sphere(
            n_particles=n_particles,
            radius_um=radius_um,
            centre_zyx=centre_zyx,
            v0=request.v0_um_per_min,
            tau=request.tau_min,
            sigma=request.sigma_um,
            k_rep=request.k_rep,
            morse_depth=request.morse_depth,
            morse_range=request.morse_range_um,
            morse_re=request.morse_r_e_um,
            r_cut=request.r_cut_um,
            mu=request.mobility_mu,
            trans_noise_D=request.trans_noise_D,
            dt=request.dt_min,
            n_steps=request.n_steps,
            record_stride=request.record_stride,
            seed=request.seed,
            seeding=request.seeding,
            xp=xp,
        )

        trajectory = result["trajectory_zyx"]
        radii = result["radii_um"]
        n_timepoints = int(trajectory.shape[0])

        # --- write artifacts ---
        artifacts: list[PluginArtifact] = []
        manifest = ArtifactManifest()

        traj_path = layout.arrays / "trajectory_zyx.npy"
        np.save(traj_path, trajectory)
        artifacts.append(PluginArtifact(path=traj_path, kind="arrays", description="(T, N, 3) (z, y, x) um trajectory"))
        manifest.add_artifact("trajectory", traj_path)

        csv_path = layout.tables / "tracks.csv"
        _write_tracks_csv(trajectory, csv_path)
        artifacts.append(
            PluginArtifact(path=csv_path, kind="tables", description="Long-form track_id,timepoint,z,y,x table")
        )
        manifest.add_artifact("tracks_csv", csv_path)

        json_path = layout.metadata / "tracking_data.json"
        _write_tracks_json(trajectory, json_path)
        artifacts.append(
            PluginArtifact(path=json_path, kind="metadata", description="tracking_data.json for Fluidization scoring")
        )
        manifest.add_artifact("tracks_json", json_path)

        simularium_path: Path | None = None
        simularium_note = ""
        if request.write_simularium and n_timepoints > 0:
            if simulariumio_available():
                box_edge = 2.0 * radius_um + 4.0 * request.sigma_um
                try:
                    simularium_path = trajectory_to_simularium(
                        trajectory,
                        radii,
                        layout.metadata / "null_model.simularium",
                        box_size_um=box_edge,
                        time_step_min=request.frame_interval_min,
                    )
                    artifacts.append(
                        PluginArtifact(path=simularium_path, kind="metadata", description="Simularium viewer file")
                    )
                    manifest.add_artifact("simularium", simularium_path)
                except Exception as exc:  # pragma: no cover - depends on optional dep runtime
                    simularium_note = f"Simularium export failed: {exc}"
                    logger.warning(simularium_note)
            else:
                simularium_note = "simulariumio not installed; skipped .simularium export"
                logger.info(simularium_note)

        msd_alpha, mean_speed = _msd_alpha(trajectory)
        summary_metrics = {
            "n_particles": int(n_particles),
            "n_timepoints": n_timepoints,
            "radius_um": float(radius_um),
            "r_cut_um": float(result["r_cut_um"]),
            "msd_alpha": msd_alpha,
            "mean_step_speed_um": mean_speed,
            "backend": backend_label,
            "fit_from_tracks": fit_from_tracks,
        }

        null_result = NullModelResult(
            analysis_id=request.analysis_id,
            run_id=request.run_id,
            success=True,
            trajectory_path=traj_path,
            tracks_csv_path=csv_path,
            tracks_json_path=json_path,
            simularium_path=simularium_path,
            n_particles=int(n_particles),
            radius_um=float(radius_um),
            centre_zyx=(float(centre_zyx[0]), float(centre_zyx[1]), float(centre_zyx[2])),
            n_timepoints=n_timepoints,
            fit_from_tracks=fit_from_tracks,
            artifacts=manifest,
            summary_metrics=summary_metrics,
            duration_seconds=time.time() - started,
        )
        meta_path = layout.metadata / "null_model_result.json"
        meta_path.write_text(json.dumps(null_result.to_dict(), indent=2))
        artifacts.append(PluginArtifact(path=meta_path, kind="metadata", description="NullModelResult summary"))

        summary = dict(summary_metrics)
        if simularium_note:
            summary["simularium_note"] = simularium_note
        return PluginResult(
            success=True,
            output_paths={
                "trajectory": traj_path,
                "tracks_csv": csv_path,
                "tracks_json": json_path,
                **({"simularium": simularium_path} if simularium_path else {}),
            },
            artifacts=artifacts,
            summary=summary,
        )


def _resolve_backend(use_gpu: str | bool) -> tuple[Any, str]:
    """Resolve the ``use_gpu`` widget value into ``(xp, backend_label)``.

    "auto" -> GPU if CuPy is installed else CPU; "on"/"off" force the backend
    (with a CPU fallback + warning if GPU is requested but CuPy is unavailable).
    """
    from bfs2.utils.xp import HAS_CUPY, get_array_module

    if isinstance(use_gpu, bool):
        mode = "on" if use_gpu else "off"
    else:
        mode = str(use_gpu).strip().lower() or "auto"
    if mode in ("auto", ""):
        mode = "on" if HAS_CUPY else "off"
    if mode in ("on", "gpu", "cupy", "true", "1", "yes"):
        try:
            return get_array_module("gpu"), "cupy"
        except ImportError as exc:
            logger.warning("Requested GPU backend but CuPy unavailable (%s); using numpy", exc)
    return np, "numpy"
