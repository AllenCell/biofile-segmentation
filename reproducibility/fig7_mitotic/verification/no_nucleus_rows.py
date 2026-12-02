"""Why the denoised table has more rows than the other three, and which annotations that affects.

The denoised stage was measured on the nuclei and the cell masks, joined on object id; the other stages on the
nuclei mask only. This counts the denoised rows absent from the raw table, checks that every one of them has every
nuclei column empty (a cell with no nucleus of its id), and lists the annotated objects among them. For each, it
counts nucleus centres inside the cell's bounding box and gives the nearest nucleus.
python no_nucleus_rows.py <project root holding features/ and annotations/> <annotation export>
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

root, export = Path(sys.argv[1]), Path(sys.argv[2])
keys = ["scene_id", "timepoint", "object_id"]
stem = "BROffsetCorrected_AttenuationCorrected_Denoised_Crop"
denoised = root / "features" / f"{stem}_features.csv"
raw = pd.concat(pd.read_csv(root / "features" / "Raw_Crop_features.csv", usecols=keys, chunksize=300_000))
header = pd.read_csv(denoised, nrows=0).columns
nuclei = [c for c in header if "_nuclei" in c]
centre = [f"cp_Center_{a}_um_C1_{m}" for m in ("nuclei", "cell") for a in "XYZ"]
box = [f"gpu_bbox_{a}{e}_um_C1_cell_{stem}" for a in "xyz" for e in ("min", "max")]
cell_centre = [c for c in centre if c not in nuclei]
parts = []
for chunk in pd.read_csv(denoised, usecols=[*keys, *nuclei, *cell_centre, *box], chunksize=100_000):
    parts.append(chunk[[*keys, *centre, *box]].assign(n_nuclei_values=chunk[nuclei].notna().sum(axis=1)))
d = pd.concat(parts)
d["in_raw"] = d.merge(raw.assign(found=1), on=keys, how="left")["found"].notna().to_numpy()
extra = d[~d["in_raw"]]
raw_only = len(raw) - int(d["in_raw"].sum())
print(f"denoised rows {len(d)}, raw rows {len(raw)}")
print(f"denoised rows absent from raw {len(extra)}, raw rows absent from denoised {raw_only}")
print(f"of the {len(nuclei)} nuclei columns, how many have a value:")
print(f"  rows absent from raw: {extra['n_nuclei_values'].min()} to {extra['n_nuclei_values'].max()}")
print(f"  rows in raw: {d.loc[d['in_raw'], 'n_nuclei_values'].min()} to {d.loc[d['in_raw'], 'n_nuclei_values'].max()}")
both = d[d["in_raw"]]
gap = np.sqrt(sum((both[f"cp_Center_{a}_um_C1_nuclei"] - both[f"cp_Center_{a}_um_C1_cell"]) ** 2 for a in "XYZ"))
print(f"nucleus-to-cell centre distance where both exist (um): {gap.quantile([0.5, 0.9, 0.99]).round(2).to_dict()}")
ann = pd.read_csv(export)
review = pd.read_csv(root / "annotations" / "mitotic_annotations_review.csv")
bad = review.loc[review["mask_qc"] == "bad_mask", keys].assign(bad_mask=True)
hit = ann.merge(extra, on=keys).merge(bad, on=keys, how="left")
print(f"\n{export.name}: {len(ann)} rows; {len(hit)} are cell-only ids {hit['label'].value_counts().to_dict()},")
print(f"of which {int(hit['bad_mask'].notna().sum())} are marked bad_mask")
nuc = d[d["n_nuclei_values"] > 0]
for _, r in hit.iterrows():
    n = nuc[nuc["scene_id"] == r["scene_id"]]
    inside = np.ones(len(n), bool)
    for a in "xyz":
        c = n[f"cp_Center_{a.upper()}_um_C1_nuclei"]
        inside &= c.between(r[f"gpu_bbox_{a}min_um_C1_cell_{stem}"], r[f"gpu_bbox_{a}max_um_C1_cell_{stem}"])
    dist = np.sqrt(sum((n[f"cp_Center_{a}_um_C1_nuclei"] - r[f"cp_Center_{a}_um_C1_cell"]) ** 2 for a in "XYZ"))
    j = dist.idxmin()
    print(
        f"{r['scene_id']} object {r['object_id']:>3} {r['label']}{' (bad_mask)' if pd.notna(r['bad_mask']) else ''}: "
        f"{int(inside.sum())} nucleus centres in its box; nearest nucleus {int(n.loc[j, 'object_id'])} "
        f"at {dist[j]:.1f} um"
    )
