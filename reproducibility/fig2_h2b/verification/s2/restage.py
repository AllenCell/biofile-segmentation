"""Re-stage the six Figure S2 alternative-model section files into OUT and compare bytes.

Same steps as scripts/stage_alternative_model_sections.py for figure 2 (that script
writes into the checkout's data/ folder for figures 2 AND 3, so it is not run as is):
check each mask against stack_scores.csv, read_sections() at the metadata.json
coordinates, np.savez_compressed with the same key order, then compare the new
file's sha256 with alternative_models.json's asset_sha256.
usage (from a bfs-paper-figures checkout): uv run --extra images python -I restage.py <checkout> <OUT>
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

repo, out = Path(sys.argv[1]), Path(sys.argv[2])
sys.path[:0] = [str(repo / "src"), str(repo / "scripts")]
from render_figure2_orthogonal_preview import digest, read_sections  # noqa: E402

d = repo / "data/figure2_matched"
meta = json.loads((d / "metadata.json").read_text())
alt = json.loads((d / "alternative_models.json").read_text())
scores = pd.read_csv(repo / alt["score_table"])
assert digest(repo / alt["score_table"]) == alt["score_table_sha256"]
out.mkdir(parents=True, exist_ok=True)
bad = 0
for model in ("cpsam_v2", "cpdino", "cpdino-vitb"):
    for power, saved in meta["powers"].items():
        info = saved["metadata"]
        data = {}
        for condition in ("raw", "restored"):
            row = scores[(scores["stack"] == info["scene"]) & (scores.model == model) & (scores.input == condition)].iloc[0]
            path = Path(row.prediction_path)
            assert digest(path) == row.prediction_sha256, path
            for index, section in enumerate(read_sections(path, info["sections"], info["shape_zyx"])):
                for plane, array in section.items():
                    data[f"{condition}_pred_{index}_{plane}"] = array
        target = out / f"{model}_{power}_sections.npz"
        np.savez_compressed(target, **data)
        want = alt["models"][model][power]["asset_sha256"]
        got = hashlib.sha256(target.read_bytes()).hexdigest()
        bad += got != want
        print(f"{target.name}: restaged {got[:16]} frozen {want[:16]} {'IDENTICAL' if got == want else 'DIFFERENT'}")
sys.exit(1 if bad else 0)
