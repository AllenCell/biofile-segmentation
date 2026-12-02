"""Synthetic batch designs with known answers, for the batch-QC tests.

One cell table: ``batch`` (B0, B1, ...), ``scene_key`` (unit within batch),
``Metadata_Well`` (physical well; shared between batches for a bridge),
``predicted_class``, ``object_id``, ``centroid_z``, two intensity channels,
morphology and density features. Each feature is ``mean + sd * (well effect +
noise)``; technical effects touch only the intensity features, so a test
knows exactly which group should move and why.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

INTENSITY_C0 = ("gpu_int_mean_C0_nuclei", "cp_Intensity_MedianIntensity_C0_nuclei", "cp_Contrast_3_00_64_C0_nuclei")
INTENSITY_C1 = ("gpu_int_mean_C1_nuclei", "cp_Intensity_MedianIntensity_C1_nuclei")
MORPHOLOGY = ("gpu_volume_um3_C0_nuclei", "cp_Solidity_C0_nuclei", "cp_MajorAxisLength_C0_nuclei")
DENSITY = ("cp_FirstClosestDistance_C0_nuclei", "cp_NumberOfNeighbors_C0_nuclei")
FEATURES = INTENSITY_C0 + INTENSITY_C1 + MORPHOLOGY + DENSITY

_MEAN = 100.0
_SD = 10.0


def make_batches(
    *,
    n_batches: int = 3,
    units_per_batch: int = 4,
    cells_per_unit: int = 250,
    seed: int = 0,
    shift: float = 0.0,
    scale: float = 1.0,
    gain: float = 1.0,
    shape: bool = False,
    unit_sd: float = 0.0,
    unit_batch_shift: float = 0.0,
    bridge: bool = False,
    confounded_classes: bool = False,
    technical_channels: tuple[str, ...] = ("C0", "C1"),
) -> pd.DataFrame:
    """A cell table with known batch effects.

    Technical effects (batch ``b`` = 0, 1, ...; batch 0 is the reference), on
    the intensity features of ``technical_channels`` only:

    - ``shift``: additive ``shift * b`` SDs (location);
    - ``scale``: deviations multiplied by ``scale ** b`` (spread);
    - ``gain``: values multiplied by ``gain ** b`` (laser/exposure gain);
    - ``shape``: odd batches become bimodal at +-1.5 SD around the same centre.

    Between-unit (biological) effects, on every feature:

    - ``unit_sd``: each well's mean is offset by ``unit_sd * N(0, 1)`` SDs;
    - ``unit_batch_shift``: wells first imaged in batch ``b`` are offset by
      ``unit_batch_shift * b`` SDs (plating density confounded with plate row).

    ``bridge=True`` makes the first well of batch ``b + 1`` the same well as
    the last well of batch ``b``: same well effect, so only a technical effect
    can make it differ. ``confounded_classes`` sets ``predicted_class`` to the
    batch (Cramér's V = 1); otherwise two classes are drawn at random.
    """
    rng = np.random.default_rng(seed)
    well_effect: dict[str, float] = {}
    frames = []
    previous_last_well: str | None = None
    for b in range(n_batches):
        wells = [f"{chr(ord('B') + b)}{u + 1:02d}" for u in range(units_per_batch)]
        if bridge and previous_last_well is not None:
            wells[0] = previous_last_well
        for well in wells:
            if well not in well_effect:
                well_effect[well] = unit_batch_shift * b + unit_sd * rng.standard_normal()
        previous_last_well = wells[-1]
        for u, well in enumerate(wells):
            n = cells_per_unit
            data: dict[str, object] = {
                "batch": f"B{b}",
                "scene_key": f"S{u}",
                "Metadata_Well": well,
                "object_id": np.arange(1, n + 1),
                "centroid_z": rng.uniform(0, 50, n),
                "predicted_class": f"class{b}" if confounded_classes else rng.choice(["interphase", "mitotic"], n),
            }
            for feature in FEATURES:
                noise = rng.standard_normal(n)
                technical = feature in INTENSITY_C0 and "C0" in technical_channels
                technical |= feature in INTENSITY_C1 and "C1" in technical_channels
                if technical and shape and b % 2 == 1:
                    noise = np.where(rng.random(n) < 0.5, -1.5, 1.5) + 0.2 * noise
                deviation = well_effect[well] + noise
                if technical:
                    deviation = deviation * scale**b + shift * b
                values = _MEAN + _SD * deviation
                data[feature] = values * gain**b if technical else values
            frames.append(pd.DataFrame(data))
    return pd.concat(frames, ignore_index=True)


__all__ = ["DENSITY", "FEATURES", "INTENSITY_C0", "INTENSITY_C1", "MORPHOLOGY", "make_batches"]
