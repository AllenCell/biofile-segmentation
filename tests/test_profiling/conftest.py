"""Synthetic plate feature tables for the profiling tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


def make_plate_table(
    *,
    n_batches: int = 3,
    n_compounds: int = 6,
    sites: int = 2,
    objects: int = 3,
    n_emb: int = 4,
    n_gpu: int = 3,
    controls_per_plate: int = 2,
    seed: int = 0,
) -> pd.DataFrame:
    """One plate per batch; every compound in every plate (two wells for compound 0), plus DMSO wells.

    Each compound has its own signal direction, so retrieval has something to find.
    """
    rng = np.random.default_rng(seed)
    signal = rng.normal(size=(n_compounds + 1, n_emb + n_gpu)) * 3
    rows = []
    for b in range(n_batches):
        plate = f"P{b}"
        wells = [(f"A{c + 1:02d}", c) for c in range(n_compounds)] + [("B01", 0)]
        wells += [(f"H{k + 1:02d}", n_compounds) for k in range(controls_per_plate)]
        for well, c in wells:
            control = c == n_compounds
            for s in range(sites):
                scene = f"{plate}_{well}_site{s + 1}_S0"
                for o in range(objects):
                    values = signal[c] + rng.normal(size=n_emb + n_gpu) + b * 0.5
                    row = {
                        "scene_id": scene,
                        "timepoint": 1,
                        "object_id": o + 1,
                        "Metadata_Batch": f"batch{b}",
                        "Metadata_Plate": plate,
                        "Metadata_Well": well,
                        "Metadata_Site": str(s + 1),
                        "Metadata_broad_sample": None if control else f"BRD-{c}",
                        "Metadata_paper_target": None if control else f"T{c // 2}",
                        "Metadata_control_type": "negcon" if control else None,
                    }
                    row |= {f"emb_m_{i}": values[i] for i in range(n_emb)}
                    row |= {f"gpu_f{i}": values[n_emb + i] for i in range(n_gpu)}
                    rows.append(row)
    table = pd.DataFrame(rows)
    meta = [c for c in table.columns if c.startswith("Metadata_")]
    table[meta] = table[meta].astype("string")
    return table


@pytest.fixture
def plate_table() -> pd.DataFrame:
    return make_plate_table()
