"""
Simularium export for the ABP-on-sphere null model.

Converts a ``(T, N, 3)`` ``(z, y, x)`` micrometer trajectory (plus per-particle
radii) into a ``.simularium`` file viewable at https://simularium.allencell.org.

``simulariumio`` is an *optional* dependency (extra ``simularium``): the import
is lazy and raises a clear, actionable error if the package is missing, so a
plugin run without it still writes the raw ``.npy``/``.csv`` trajectory and only
skips this viewer artifact.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def simulariumio_available() -> bool:
    """Return True if the optional ``simulariumio`` dependency is importable."""
    try:
        import simulariumio  # noqa: F401
    except ImportError:
        return False
    return True


def trajectory_to_simularium(
    trajectory_zyx: np.ndarray,
    radii_um: np.ndarray,
    out_path: Path,
    *,
    box_size_um: float | tuple[float, float, float],
    time_step_min: float,
    type_name: str = "cell",
) -> Path:
    """Write ``trajectory_zyx`` to a ``.simularium`` file and return its path.

    Args:
        trajectory_zyx: ``(T, N, 3)`` positions in ``(z, y, x)`` micrometers.
        radii_um: ``(N,)`` per-particle display radii in micrometers.
        out_path: Output path; a ``.simularium`` suffix is ensured.
        box_size_um: Bounding-box edge length(s) in micrometers (scalar or
            ``(x, y, z)``).
        time_step_min: Minutes between recorded frames (for the time axis).
        type_name: Agent type label shown in the viewer.

    Raises:
        ImportError: If the optional ``simulariumio`` package is not installed.
        ValueError: If ``trajectory_zyx`` is not a ``(T, N, 3)`` array.
    """
    try:
        from simulariumio import (
            DISPLAY_TYPE,  # noqa: N811 -- library constant name
            AgentData,
            DisplayData,
            MetaData,
            TrajectoryConverter,
            TrajectoryData,
            UnitData,
        )
    except ImportError as exc:  # pragma: no cover - exercised via monkeypatch
        raise ImportError(
            "Simularium export requires the optional 'simulariumio' package. "
            "Install it with: pip install 'simulariumio>=1.11' "
            "(or install BFS2 with the 'simularium' extra)."
        ) from exc

    traj = np.asarray(trajectory_zyx, dtype=float)
    if traj.ndim != 3 or traj.shape[2] != 3:
        raise ValueError(
            f"trajectory_zyx must have shape (T, N, 3); got {traj.shape}. "
            f"Emit the (T, N, 3) (z, y, x) tensor from simulate_abp_sphere."
        )
    n_timepoints, n_agents, _ = traj.shape

    # Simularium world axes are (x, y, z); our tensor is (z, y, x) -> reverse.
    positions_xyz = traj[:, :, ::-1]

    radii = np.asarray(radii_um, dtype=float).reshape(-1)
    if radii.size == 1:
        radii = np.repeat(radii, n_agents)
    elif radii.size != n_agents:
        raise ValueError(f"radii_um length ({radii.size}) must be 1 or match the agent count ({n_agents}).")
    radii_per_frame = np.tile(radii[None, :], (n_timepoints, 1))
    mean_radius = float(radii.mean()) if radii.size else 1.0

    times = np.arange(n_timepoints, dtype=float) * float(time_step_min)
    counts = np.full(n_timepoints, n_agents, dtype=float)
    unique_ids = np.tile(np.arange(n_agents, dtype=float)[None, :], (n_timepoints, 1))
    type_names = [[type_name] * n_agents for _ in range(n_timepoints)]

    if isinstance(box_size_um, (int, float)):
        box = np.array([float(box_size_um)] * 3, dtype=float)
    else:
        box = np.asarray(box_size_um, dtype=float)

    agent_data = AgentData(
        times=times,
        n_agents=counts,
        viz_types=np.full((n_timepoints, n_agents), 1000.0),
        unique_ids=unique_ids,
        types=type_names,
        positions=positions_xyz,
        radii=radii_per_frame,
        display_data={
            type_name: DisplayData(name=type_name, display_type=DISPLAY_TYPE.SPHERE, radius=mean_radius),
        },
    )
    traj_data = TrajectoryData(
        meta_data=MetaData(box_size=box),
        agent_data=agent_data,
        time_units=UnitData("min"),
        spatial_units=UnitData("um"),
    )

    out_path = Path(out_path)
    stem = out_path.with_suffix("")  # .save appends .simularium
    # binary=False writes a human-readable JSON .simularium (viewer accepts both);
    # null-model files are small so the extra size is negligible.
    TrajectoryConverter(traj_data).save(str(stem), binary=False)
    return stem.with_suffix(".simularium")


__all__ = ["simulariumio_available", "trajectory_to_simularium"]
